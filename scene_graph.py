#!/usr/bin/env python3
"""
Scene Graph Generation and Symbolic Reasoning  (v2.0)
=====================================================

SceneGraphGenerator  turns validated tracks into Prolog-style facts.
PrologReasoner       asserts the facts into SWI-Prolog (via PySwip) and
                     queries EVERY rule in surveillance_rules.pl; with
                     backend='python' (or when Prolog is unavailable and
                     backend='auto') it uses PythonRuleEngine, a line-for-line
                     mirror of the same rules. Both backends attach the same
                     scores from rule_weights.py.

All pixel thresholds are at the 1280x720 reference and multiplied by `scale`
(see pruning.resolution_scale).

v2.0 fixes (see CHANGES_v2.md):
  - near/3 now uses the gap between bounding boxes with no lower bound
    (previously centre distance in [150, 300] px, so touching objects were
    never 'near' and too_close/contact rules could never fire).
  - new contact/2 fact (box gap <= contact threshold).
  - new was_static/1: theft rules require the object to have been at rest,
    so a person walking with their own bag is no longer 'theft'.
  - disappeared/3 is emitted once per object (was: every frame for 30
    frames) and not when the object leaves through the frame border.
  - teleported/2 is detected by re-appearance of the same class far away
    (the old per-track jump test was unreachable: the tracker never links
    detections more than 100 px apart, but the jump threshold was 200 px).
  - proximity history is windowed (it used to grow forever).
  - theft_movement requires a person to have been near the object.
  - Prolog now queries all rules (it only queried theft/3 before).
  - pickpocket confidence formula restored, as the event 'score'.
"""

import re
import math
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

from rule_weights import RULE_WEIGHTS, PREDICATE_TO_TYPE


def box_gap(b1, b2) -> float:
    """Euclidean gap between two [x1,y1,x2,y2] boxes (0 if they overlap)."""
    dx = max(0.0, max(b1[0], b2[0]) - min(b1[2], b2[2]))
    dy = max(0.0, max(b1[1], b2[1]) - min(b1[3], b2[3]))
    return math.hypot(dx, dy)


def center_dist(c1, c2) -> float:
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1])


class SceneGraphGenerator:

    VALUABLE_CLASSES = {'backpack', 'handbag', 'laptop', 'tv', 'cell phone', 'car'}
    PORTABLE_CLASSES = VALUABLE_CLASSES - {'car'}
    BAG_CLASSES = {'backpack', 'handbag'}

    def __init__(self,
                 near_threshold: Optional[Tuple[float, float]] = None,
                 scale: float = 1.0,
                 distance_mode: str = 'gap',
                 near_max: float = 100.0,
                 contact_max: float = 10.0,
                 movement_threshold: float = 30.0,
                 teleport_distance: float = 200.0,
                 proximity_window: int = 20,
                 reappear_window: int = 30,
                 border_margin: float = 0.03,
                 frame_size: Optional[Tuple[int, int]] = None,
                 verbose: bool = True):
        """
        Args (pixel values at the 1280x720 reference, multiplied by `scale`):
            near_threshold: legacy (min, max) centre-distance range. If given,
                            distance_mode is forced to 'center' and near_max
                            to its upper bound (lower bound ignored, see v2.0 notes).
            distance_mode:  'gap' (box-to-box gap, default) or 'center'.
            near_max:       near(A,B) if distance <= near_max
            contact_max:    contact(A,B) if distance <= contact_max
            movement_threshold: moved_from_origin if displaced more than this
            teleport_distance:  min distance for a re-appearance to be a teleport
            proximity_window:   frames a person-object proximity is remembered
            reappear_window:    frames a vanished object is remembered
            border_margin:  fraction of width/height treated as the frame border
            frame_size:     (width, height); enables the border test
        """
        if near_threshold is not None:
            distance_mode = 'center'
            near_max = float(near_threshold[1])
        self.scale = float(scale)
        self.distance_mode = distance_mode
        self.near_max = near_max * self.scale
        self.contact_max = contact_max * self.scale
        self.movement_threshold = movement_threshold * self.scale
        self.teleport_distance = teleport_distance * self.scale
        self.proximity_window = proximity_window
        self.reappear_window = reappear_window
        self.border_margin = border_margin
        self.frame_size = frame_size

        # Backwards-compatible attribute names
        self.near_min = 0.0
        self.position_jump_threshold = self.teleport_distance

        self.reset(verbose=False)
        if verbose:
            print(f"[SCENE_GRAPH] mode={distance_mode}, near<={self.near_max:.1f}px, "
                  f"contact<={self.contact_max:.1f}px, scale={self.scale:.3f}")

    # ------------------------------------------------------------------
    def reset(self, verbose: bool = True):
        self.fact_history = []
        self.object_last_seen: Dict[int, Dict] = {}     # id -> last info while tracked
        self.vanished: Dict[int, Dict] = {}             # id -> info at disappearance
        self.proximity_history = defaultdict(deque)     # (person, obj) -> frames near
        self.object_initial_positions: Dict[int, Dict] = {}
        self.disappearance_events: List[Dict] = []      # recent, for detect_pickpocket
        self._pending_pickpocket: List[Dict] = []
        self._seen_ids = set()
        if verbose:
            print("[SCENE_GRAPH] History reset")

    # ------------------------------------------------------------------
    def _distance(self, d1: Dict, d2: Dict) -> float:
        if self.distance_mode == 'center':
            return center_dist(d1['center'], d2['center'])
        return box_gap(d1['bbox'], d2['bbox'])

    def _at_border(self, center) -> bool:
        if not self.frame_size:
            return False
        w, h = self.frame_size
        mx, my = self.border_margin * w, self.border_margin * h
        x, y = center
        return x <= mx or y <= my or x >= w - mx or y >= h - my

    def _bbox_at_border(self, bbox) -> bool:
        if not self.frame_size:
            return False
        w, h = self.frame_size
        mx, my = self.border_margin * w, self.border_margin * h
        return bbox[0] <= mx or bbox[1] <= my or bbox[2] >= w - mx or bbox[3] >= h - my

    # ------------------------------------------------------------------
    def extract_facts(self, tracks: Dict[int, Dict], frame: int) -> List[str]:
        facts = [f"current_frame({frame})"]
        current_ids = set(tracks.keys())

        # --- per-object facts -------------------------------------------
        for tid, t in tracks.items():
            cls = t['class_name']
            facts.append(f"exists('{cls}', {tid}, {frame})")
            moving = bool(t.get('is_moving', False))
            facts.append(f"moving({tid})" if moving else f"stationary({tid})")

            was_static = bool(t.get('was_static', False))
            if was_static:
                facts.append(f"was_static({tid})")

            if cls in self.VALUABLE_CLASSES:
                # Origin = where the object was first seen at rest.
                if tid not in self.object_initial_positions and (was_static or not moving):
                    self.object_initial_positions[tid] = {
                        'center': tuple(t['center']), 'frame': frame, 'class': cls}
                if tid in self.object_initial_positions:
                    d = center_dist(self.object_initial_positions[tid]['center'], t['center'])
                    if d > self.movement_threshold:
                        facts.append(f"moved_from_origin({tid}, {d:.1f})")

            prev = self.object_last_seen.get(tid)
            last_real = frame if not t.get('is_predicted', False) else (
                prev['last_real_frame'] if prev else frame)
            self.object_last_seen[tid] = {
                'frame': frame, 'class': cls, 'bbox': list(t['bbox']),
                'center': tuple(t['center']), 'was_static': was_static,
                'is_moving': moving, 'last_real_frame': last_real,
                'last_real_bbox': list(t['bbox']) if not t.get('is_predicted', False)
                else (prev['last_real_bbox'] if prev else list(t['bbox'])),
            }

        # --- teleport: a new valuable track appears far from where a
        #     same-class static valuable recently vanished / is coasting -----
        for tid, t in tracks.items():
            if tid in self._seen_ids:
                continue
            self._seen_ids.add(tid)
            cls = t['class_name']
            if cls not in self.VALUABLE_CLASSES:
                continue
            for old_id, info in list(self.vanished.items()):
                if (info['class'] == cls and info['was_static']
                        and frame - info['frame'] <= self.reappear_window
                        and not info.get('teleport_used')
                        and center_dist(info['center'], t['center']) > self.teleport_distance):
                    facts.append(f"teleported({tid}, {frame})")
                    info['teleport_used'] = True
                    break

        # --- pairwise spatial relations -----------------------------------
        items = list(tracks.items())
        for i in range(len(items)):
            id1, d1 = items[i]
            for j in range(i + 1, len(items)):
                id2, d2 = items[j]
                dist = self._distance(d1, d2)
                if dist <= self.near_max:
                    facts.append(f"near({id1}, {id2}, {dist:.1f})")
                    facts.append(f"near({id2}, {id1}, {dist:.1f})")
                    if dist <= self.contact_max:
                        facts.append(f"contact({id1}, {id2})")
                        facts.append(f"contact({id2}, {id1})")
                    c1, c2 = d1['class_name'], d2['class_name']
                    if c1 == 'person' and c2 in self.VALUABLE_CLASSES:
                        self.proximity_history[(id1, id2)].append(frame)
                    elif c2 == 'person' and c1 in self.VALUABLE_CLASSES:
                        self.proximity_history[(id2, id1)].append(frame)

        # window the proximity history
        horizon = frame - max(self.proximity_window, 30)
        for key in list(self.proximity_history.keys()):
            dq = self.proximity_history[key]
            while dq and dq[0] < horizon:
                dq.popleft()
            if not dq:
                del self.proximity_history[key]

        # was_near_recently(P, O) for objects currently tracked
        for (pid, oid), dq in self.proximity_history.items():
            if oid in current_ids and dq and frame - dq[-1] <= self.proximity_window:
                facts.append(f"was_near_recently({pid}, {oid})")

        # --- disappearances (emitted once, on the frame the track is lost) --
        for oid, info in list(self.object_last_seen.items()):
            if oid in current_ids:
                continue
            del self.object_last_seen[oid]
            self._seen_ids.discard(oid)
            cls = info['class']
            if cls in self.VALUABLE_CLASSES:
                self.vanished[oid] = {**info, 'frame': frame}
            if cls not in self.VALUABLE_CLASSES:
                continue
            if self._bbox_at_border(info['last_real_bbox']):
                continue  # left through the frame edge: not a disappearance
            facts.append(f"disappeared('{cls}', {oid}, {frame})")
            if info['was_static']:
                facts.append(f"was_static({oid})")
            ref = info['last_real_frame']
            people = []
            for (pid, o2), dq in self.proximity_history.items():
                if o2 == oid and dq and ref - dq[-1] <= self.proximity_window:
                    people.append(pid)
                    facts.append(f"was_near_before_disappearance({pid}, {oid})")
            self.disappearance_events.append({
                'object_id': oid, 'class': cls, 'disappeared_frame': frame,
                'last_real_frame': ref, 'last_bbox': info['last_real_bbox'],
                'last_center': info['center'], 'was_static': info['was_static'],
                'candidates': people, 'scored': False})

        # forget old vanished objects / events
        for oid in [k for k, v in self.vanished.items()
                    if frame - v['frame'] > self.reappear_window]:
            del self.vanished[oid]
        self.disappearance_events = [e for e in self.disappearance_events
                                     if frame - e['disappeared_frame'] <= 30]

        self.fact_history.append({'frame': frame, 'facts': facts})
        if len(self.fact_history) > 100:
            self.fact_history.pop(0)
        return facts

    # ------------------------------------------------------------------
    def detect_pickpocket(self, tracks: Dict[int, Dict], frame: int) -> List[Dict]:
        """
        Scored pickpocket events (Python, used by both reasoning backends).
        Emitted once per (person, object), on the frame the object is lost.

        score = 0.30 * [person was near the object on >= 3 recent frames]
              + 0.25 if the last proximity was <= 5 frames before the object's
                last real detection, else 0.15 if <= 10
              + 0.30 * [person is near a backpack/handbag]
              + 0.15 * [person is moving]
        capped at 0.99; emitted only if score > 0.30. Weights are hand-set.
        """
        events = []
        for ev in self.disappearance_events:
            if ev['scored']:
                continue
            ev['scored'] = True
            oid, ref = ev['object_id'], ev['last_real_frame']
            for (pid, o2), dq in list(self.proximity_history.items()):
                if o2 != oid or not dq:
                    continue
                gap = ref - dq[-1]
                if gap > 10:
                    continue
                recent = [f for f in dq if ref - 30 <= f <= ref]
                score = 0.0
                if len(recent) >= 3:
                    score += 0.30
                score += 0.25 if gap <= 5 else 0.15
                if self._person_has_bag(pid, tracks):
                    score += 0.30
                pinfo = tracks.get(pid) or self.object_last_seen.get(pid)
                if pinfo and pinfo.get('is_moving', False):
                    score += 0.15
                score = min(score, 0.99)
                if score > 0.30:
                    events.append({'type': 'pickpocket', 'rule': 'pickpocket',
                                   'person_id': pid, 'object_id': oid,
                                   'object_class': ev['class'], 'frame': frame,
                                   'score': round(score, 4)})
        return events

    def _person_has_bag(self, pid: int, tracks: Dict[int, Dict]) -> bool:
        p = tracks.get(pid)
        if p is None:
            return False
        for tid, t in tracks.items():
            if tid != pid and t['class_name'] in self.BAG_CLASSES:
                if self._distance(p, t) <= self.near_max:
                    return True
        return False

    def get_recent_facts(self, window: int = 10) -> List[str]:
        out = []
        for entry in self.fact_history[-window:]:
            out.extend(entry['facts'])
        return out


# ======================================================================
# Fact parsing (shared by the Python engine and the tests)
# ======================================================================
_FACT_RE = re.compile(r"^\s*([a-z_][a-zA-Z0-9_]*)\((.*)\)\s*$")


def parse_fact(fact: str):
    m = _FACT_RE.match(fact)
    if not m:
        return None, ()
    name, body = m.group(1), m.group(2)
    args, cur, inq = [], '', False
    for ch in body:
        if ch == "'":
            inq = not inq
            cur += ch
        elif ch == ',' and not inq:
            args.append(cur.strip())
            cur = ''
        else:
            cur += ch
    if cur.strip():
        args.append(cur.strip())
    out = []
    for a in args:
        if a.startswith("'") and a.endswith("'"):
            out.append(a[1:-1])
        else:
            try:
                out.append(int(a))
            except ValueError:
                try:
                    out.append(float(a))
                except ValueError:
                    out.append(a)
    return name, tuple(out)


# ======================================================================
# Python mirror of surveillance_rules.pl
# ======================================================================
class PythonRuleEngine:
    """Line-for-line mirror of surveillance_rules.pl. Returns the same
    (predicate, args) solutions as the Prolog queries."""

    VALUABLE = SceneGraphGenerator.VALUABLE_CLASSES
    PORTABLE = SceneGraphGenerator.PORTABLE_CLASSES

    def solve(self, facts: List[str]) -> List[Tuple[str, Tuple]]:
        db = defaultdict(set)
        for f in facts:
            name, args = parse_fact(f)
            if name:
                db[name].add(args)

        frames = [a[0] for a in db['current_frame']]
        exists = db['exists']
        cls_of = defaultdict(set)
        for c, i, _ in exists:
            cls_of[i].add(c)
        persons = {i for i, cs in cls_of.items() if 'person' in cs}
        portable = {i for i, cs in cls_of.items() if cs & self.PORTABLE}
        valuable = {i for i, cs in cls_of.items() if cs & self.VALUABLE}
        cars = {i for i, cs in cls_of.items() if 'car' in cs}
        moving = {a[0] for a in db['moving']}
        stationary = {a[0] for a in db['stationary']}
        was_static = {a[0] for a in db['was_static']}
        near = {(a[0], a[1]) for a in db['near']}
        contact = {(a[0], a[1]) for a in db['contact']}
        moved = {a[0] for a in db['moved_from_origin']}
        near_recent = {(a[0], a[1]) for a in db['was_near_recently']}
        near_before = {(a[0], a[1]) for a in db['was_near_before_disappearance']}

        out = set()
        for F in frames:
            for (p, o) in near:
                if p in persons and o in portable and o in moving and o in was_static:
                    out.add(('theft', (p, o, F)))
                if p in persons and o in cars and o in moving and o in was_static:
                    out.add(('car_theft', (p, o, F)))
                if p in persons and o in portable and (
                        cls_of[o] & self.PORTABLE) - {'tv'}:
                    out.add(('suspicious_proximity', (p, o, F)))
            for (p, o) in contact:
                if p in persons and o in portable and o in moving and o in was_static:
                    out.add(('contact_theft', (p, o, F)))
                if p in persons and o in cars and o in stationary and o in was_static:
                    out.add(('car_break_in', (p, o, F)))
            for (p, o) in near_recent:
                if o in portable and o in was_static and o in moved:
                    out.add(('theft_by_movement', (p, o, F)))
            for p in persons:
                cands = sorted(o for o in portable if (p, o) in near
                               and o in moving and o in was_static)
                if len(cands) >= 2:
                    out.add(('multiple_objects_stolen', (p, F)))
        for (c, o, F) in db['disappeared']:
            if c in self.VALUABLE and o in was_static:
                for (p, o2) in near_before:
                    if o2 == o:
                        out.add(('theft_by_disappearance', (p, o, F)))
        for (o, F) in db['teleported']:
            if o in valuable:
                out.add(('theft_by_teleport', (o, F)))
        return sorted(out, key=lambda x: (x[0], x[1]))


# ======================================================================
# Reasoner
# ======================================================================
QUERIES = {
    'theft': ('theft(P, O, F)', ('P', 'O', 'F')),
    'contact_theft': ('contact_theft(P, O, F)', ('P', 'O', 'F')),
    'theft_by_movement': ('theft_by_movement(P, O, F)', ('P', 'O', 'F')),
    'theft_by_disappearance': ('theft_by_disappearance(P, O, F)', ('P', 'O', 'F')),
    'theft_by_teleport': ('theft_by_teleport(O, F)', ('O', 'F')),
    'car_theft': ('car_theft(P, O, F)', ('P', 'O', 'F')),
    'car_break_in': ('car_break_in(P, O, F)', ('P', 'O', 'F')),
    'multiple_objects_stolen': ('multiple_objects_stolen(P, F)', ('P', 'F')),
    'suspicious_proximity': ('suspicious_proximity(P, O, F)', ('P', 'O', 'F')),
}

DYNAMIC_PREDICATES = [
    ('current_frame', 1), ('exists', 3), ('moving', 1), ('stationary', 1),
    ('was_static', 1), ('near', 3), ('contact', 2), ('moved_from_origin', 2),
    ('was_near_recently', 2), ('disappeared', 3),
    ('was_near_before_disappearance', 2), ('teleported', 2),
]


def solutions_to_events(solutions, facts: List[str],
                        weights: Optional[Dict[str, float]] = None) -> List[Dict]:
    weights = weights or RULE_WEIGHTS
    cls_of = {}
    for f in facts:
        name, args = parse_fact(f)
        if name == 'exists':
            cls_of[args[1]] = args[0]
        elif name == 'disappeared':
            cls_of.setdefault(args[1], args[0])
    events = []
    for pred, args in solutions:
        etype = PREDICATE_TO_TYPE[pred]
        if len(args) == 3:
            p, o, F = args
        elif pred == 'theft_by_teleport':
            p, (o, F) = None, args
        else:
            (p, F), o = args, None
        events.append({'type': etype, 'rule': pred, 'person_id': p,
                       'object_id': o, 'object_class': cls_of.get(o, 'unknown') if o is not None else None,
                       'frame': F, 'score': float(weights.get(etype, 0.5))})
    return events


class PrologReasoner:
    """
    backend:
        'auto'   - use SWI-Prolog if PySwip loads, otherwise the Python mirror
        'prolog' - require Prolog; raise if unavailable or a query fails
        'python' - always use the Python mirror
    """

    def __init__(self, rules_file: str = 'surveillance_rules.pl',
                 backend: str = 'auto', verbose: bool = True):
        self.rules_file = rules_file
        self.backend = backend
        self.prolog = None
        self.use_mock = backend == 'python'
        self.python_engine = PythonRuleEngine()
        self.verbose = verbose
        if backend == 'python':
            if verbose:
                print("[REASONER] Python rule engine (mirror of surveillance_rules.pl)")
            return
        try:
            from pyswip import Prolog
            self.prolog = Prolog()
            self.prolog.consult(rules_file)
            if verbose:
                print(f"[REASONER] SWI-Prolog loaded {rules_file}")
        except Exception as e:
            if backend == 'prolog':
                raise RuntimeError(f"Prolog backend requested but unavailable: {e}")
            if verbose:
                print(f"[REASONER] Prolog unavailable ({e}); using Python rule engine")
            self.use_mock = True
            self.prolog = None

    @property
    def mode(self) -> str:
        return 'python' if (self.use_mock or self.prolog is None) else 'prolog'

    def solve(self, facts: List[str]):
        if self.mode == 'python':
            return self.python_engine.solve(facts)
        try:
            return self._prolog_solve(facts)
        except Exception as e:
            if self.backend == 'prolog':
                raise
            print(f"[REASONER] Prolog query failed ({str(e)[:120]}); "
                  f"switching to the Python rule engine for the rest of the run")
            self.use_mock = True
            self.prolog = None
            return self.python_engine.solve(facts)

    def _prolog_solve(self, facts: List[str]):
        p = self.prolog
        for name, arity in DYNAMIC_PREDICATES:
            list(p.query(f"retractall({name}({', '.join(['_'] * arity)}))"))
        for f in facts:
            p.assertz(f)
        out = set()
        for pred, (q, vars_) in QUERIES.items():
            for r in p.query(q):
                out.add((pred, tuple(_to_py(r[v]) for v in vars_)))
        return sorted(out, key=lambda x: (x[0], x[1]))

    def detect_anomalies(self, facts: List[str],
                         weights: Optional[Dict[str, float]] = None) -> List[Dict]:
        return solutions_to_events(self.solve(facts), facts, weights)


def _to_py(v):
    if isinstance(v, (int, float, str)):
        return v
    try:
        return int(str(v))
    except ValueError:
        return str(v)


if __name__ == '__main__':
    sg = SceneGraphGenerator()
    tracks = {
        1: {'class_name': 'person', 'center': (300, 400), 'bbox': [260, 300, 340, 500],
            'is_moving': True},
        2: {'class_name': 'laptop', 'center': (360, 420), 'bbox': [340, 400, 380, 440],
            'is_moving': True, 'was_static': True},
    }
    facts = sg.extract_facts(tracks, frame=100)
    print("\n".join(facts))
    for backend in ('python', 'auto'):
        r = PrologReasoner(backend=backend)
        print(backend, r.mode, r.detect_anomalies(facts))
