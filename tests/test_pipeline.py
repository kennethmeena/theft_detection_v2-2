"""
Regression tests for the v2.0 fixes and the experiment tooling.

    cd /Users/kennymeinz/Documents/Kenny/theft_detection_v2 && python -m pytest -q tests/

Prolog tests are skipped automatically if SWI-Prolog / PySwip is missing.
"""
import json
import os
import random
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'experiments'))

from pruning import SpatioTemporalPruner, resolution_scale  # noqa: E402
from scene_graph import (SceneGraphGenerator, PrologReasoner, PythonRuleEngine,  # noqa: E402
                         parse_fact, box_gap)
from pipeline import FramePipeline, load_config  # noqa: E402
from scoring import apply_decay, raw_scores  # noqa: E402

RULES = os.path.join(ROOT, 'surveillance_rules.pl')


def _prolog_available():
    try:
        PrologReasoner(RULES, backend='prolog', verbose=False)
        return True
    except Exception:
        return False


HAS_PROLOG = _prolog_available()


def det(cls_id, name, x1, y1, x2, y2, conf=0.9):
    return {'class_id': cls_id, 'class_name': name, 'bbox': [x1, y1, x2, y2],
            'center': ((x1 + x2) // 2, (y1 + y2) // 2), 'confidence': conf}


# ---------------------------------------------------------------- pruning
def test_moving_object_is_marked_moving():
    p = SpatioTemporalPruner(min_lifetime=3, verbose=False)
    for f in range(1, 15):
        x = 300 + 10 * f
        tracks = p.update([det(63, 'laptop', x, 300, x + 60, 340)], f)
    assert list(tracks.values())[0]['is_moving'] is True


def test_stationary_object_becomes_was_static():
    p = SpatioTemporalPruner(min_lifetime=3, static_min_frames=10, verbose=False)
    for f in range(1, 15):
        tracks = p.update([det(63, 'laptop', 300, 300, 360, 340)], f)
    t = list(tracks.values())[0]
    assert t['is_moving'] is False and t['was_static'] is True


def test_nearby_same_class_objects_get_separate_tracks():
    p = SpatioTemporalPruner(min_lifetime=3, verbose=False)
    for f in range(1, 10):
        tracks = p.update([det(63, 'laptop', 300, 300, 360, 340),
                           det(63, 'laptop', 340, 300, 400, 340)], f)
    assert len(tracks) == 2


def test_person_height_scales_with_resolution():
    s = resolution_scale(320, 240)
    assert 0.27 < s < 0.28
    p = SpatioTemporalPruner(min_lifetime=1, scale=s, verbose=False)
    tracks = {}
    for f in range(1, 4):   # a 40 px tall person in 320x240 video
        tracks = p.update([det(0, 'person', 100 + f, 100, 118 + f, 140)], f)
    assert len(tracks) == 1, "40 px person should pass at 320x240 (min height 80*0.27=22 px)"


def test_track_coasts_then_dies():
    p = SpatioTemporalPruner(min_lifetime=1, max_missed=3, verbose=False)
    p.update([det(63, 'laptop', 0, 0, 10, 10)], 1)
    for f in range(2, 5):
        assert len(p.update([], f)) == 1
    assert len(p.update([], 5)) == 0


# ---------------------------------------------------------------- scene graph
def test_near_includes_touching_objects():
    sg = SceneGraphGenerator(verbose=False)
    tracks = {1: {'class_name': 'person', 'center': (300, 400), 'bbox': [260, 300, 340, 500], 'is_moving': True},
              2: {'class_name': 'laptop', 'center': (320, 420), 'bbox': [300, 400, 340, 440], 'is_moving': False}}
    facts = sg.extract_facts(tracks, 1)
    assert 'near(1, 2, 0.0)' in facts and 'contact(1, 2)' in facts


def _replay(seq, sg=None):
    sg = sg or SceneGraphGenerator(frame_size=(1280, 720), verbose=False)
    out = []
    for f, tracks in enumerate(seq, 1):
        out.append(sg.extract_facts(tracks, f))
    return sg, out


def _t(name, box, moving=False, static=False, pred=False):
    x1, y1, x2, y2 = box
    return {'class_name': name, 'bbox': list(box), 'center': ((x1 + x2) // 2, (y1 + y2) // 2),
            'is_moving': moving, 'was_static': static, 'is_predicted': pred}


def test_disappearance_emitted_once_and_not_at_border():
    person = _t('person', (500, 300, 560, 450))
    lap = _t('laptop', (565, 400, 600, 430), static=True)
    seq = [{1: person, 2: lap}] * 5 + [{1: person}] * 5
    sg, facts = _replay(seq)
    dis = [f for fs in facts for f in fs if f.startswith('disappeared')]
    assert len(dis) == 1
    assert any(f.startswith('was_near_before_disappearance(1, 2)') for fs in facts for f in fs)
    # an object leaving through the frame border is not a disappearance
    edge = _t('laptop', (0, 400, 30, 430), static=True)
    sg2, facts2 = _replay([{1: person, 3: edge}] * 5 + [{1: person}] * 3)
    assert not any(f.startswith('disappeared') for fs in facts2 for f in fs)


def test_teleport_via_reappearance():
    lap = _t('laptop', (100, 100, 140, 130), static=True)
    far = _t('laptop', (900, 500, 940, 530))
    seq = [{2: lap}] * 3 + [{}] + [{7: far}]
    _, facts = _replay(seq)
    assert any(f.startswith('teleported(7,') for fs in facts for f in fs)


def test_pickpocket_score_formula():
    sg = SceneGraphGenerator(frame_size=(1280, 720), verbose=False)
    person = _t('person', (500, 300, 560, 450), moving=True)
    bag = _t('backpack', (560, 320, 590, 380))
    phone = _t('cell phone', (565, 400, 580, 420))
    for f in range(1, 6):
        sg.extract_facts({1: person, 2: bag, 3: phone}, f)
        sg.detect_pickpocket({1: person, 2: bag, 3: phone}, f)
    sg.extract_facts({1: person, 2: bag}, 6)
    ev = sg.detect_pickpocket({1: person, 2: bag}, 6)
    assert len(ev) == 1 and ev[0]['score'] == pytest.approx(0.99)
    assert sg.detect_pickpocket({1: person, 2: bag}, 7) == []   # emitted once


# ---------------------------------------------------------------- rules
def test_theft_requires_previously_static_object():
    eng = PythonRuleEngine()
    base = ["current_frame(5)", "exists('person', 1, 5)", "exists('backpack', 2, 5)",
            "near(1, 2, 3.0)", "moving(2)"]
    assert not any(p == 'theft' for p, _ in eng.solve(base))          # own bag being carried
    assert any(p == 'theft' for p, _ in eng.solve(base + ["was_static(2)"]))


def _random_facts(rng):
    ids = list(range(1, rng.randint(2, 7)))
    classes = ['person', 'person', 'car', 'backpack', 'handbag', 'tv', 'laptop', 'cell phone']
    F = rng.randint(1, 500)
    facts = [f"current_frame({F})"]
    cls = {}
    for i in ids:
        cls[i] = rng.choice(classes)
        facts.append(f"exists('{cls[i]}', {i}, {F})")
        facts.append(f"moving({i})" if rng.random() < .5 else f"stationary({i})")
        if rng.random() < .5:
            facts.append(f"was_static({i})")
        if rng.random() < .3:
            facts.append(f"moved_from_origin({i}, {rng.uniform(10, 300):.1f})")
    for a in ids:
        for b in ids:
            if a < b and rng.random() < .5:
                d = rng.uniform(0, 100)
                facts += [f"near({a}, {b}, {d:.1f})", f"near({b}, {a}, {d:.1f})"]
                if d < 10:
                    facts += [f"contact({a}, {b})", f"contact({b}, {a})"]
            if a != b and rng.random() < .2:
                facts.append(f"was_near_recently({a}, {b})")
    if rng.random() < .5:
        o = 100 + rng.randint(0, 5)
        c = rng.choice(classes[2:])
        facts.append(f"disappeared('{c}', {o}, {F})")
        if rng.random() < .7:
            facts.append(f"was_static({o})")
        for p in ids:
            if rng.random() < .5:
                facts.append(f"was_near_before_disappearance({p}, {o})")
    if rng.random() < .3:
        facts.append(f"teleported({rng.choice(ids)}, {F})")
    return facts


@pytest.mark.skipif(not HAS_PROLOG, reason="SWI-Prolog / PySwip not available")
def test_prolog_python_parity_randomized():
    pro = PrologReasoner(RULES, backend='prolog', verbose=False)
    py = PrologReasoner(RULES, backend='python', verbose=False)
    rng = random.Random(0)
    fired = set()
    for _ in range(400):
        facts = _random_facts(rng)
        a, b = pro.solve(facts), py.solve(facts)
        assert a == b, f"mismatch on {facts}\nprolog={a}\npython={b}"
        fired |= {p for p, _ in a}
    # every rule must have fired at least once in the random scenes
    assert fired == {'theft', 'contact_theft', 'theft_by_movement', 'theft_by_disappearance',
                     'theft_by_teleport', 'car_theft', 'car_break_in',
                     'multiple_objects_stolen', 'suspicious_proximity'}


@pytest.mark.skipif(not HAS_PROLOG, reason="SWI-Prolog / PySwip not available")
def test_prolog_facts_do_not_leak_between_frames():
    pro = PrologReasoner(RULES, backend='prolog', verbose=False)
    f1 = ["current_frame(1)", "exists('person', 1, 1)", "exists('laptop', 2, 1)",
          "near(1, 2, 1.0)", "moving(2)", "was_static(2)"]
    assert pro.solve(f1)
    assert pro.solve(["current_frame(2)", "exists('person', 1, 2)"]) == []


def test_parse_fact_handles_quoted_spaces():
    assert parse_fact("exists('cell phone', 3, 10)") == ('exists', ('cell phone', 3, 10))


# ---------------------------------------------------------------- end-to-end synthetic theft
def test_pipeline_detects_synthetic_theft():
    cfg = load_config(overrides={'reasoning_backend': 'python'})
    pipe = FramePipeline(cfg, 1280, 720, verbose=False)
    types = set()
    for f in range(1, 80):
        px = 200 + 4 * f if f < 40 else 360 + 6 * (f - 40)
        dets = [det(0, 'person', px, 250, px + 80, 450)]
        lx, ly = (450, 400) if f < 40 else (px + 60, 380)
        dets.append(det(63, 'laptop', lx, ly, lx + 50, ly + 30))
        _, _, ev = pipe.process(dets, f)
        types |= {e['type'] for e in ev['python']}
    assert {'theft', 'contact_theft'} & types, types


def test_pipeline_no_theft_for_person_carrying_own_bag():
    cfg = load_config(overrides={'reasoning_backend': 'python'})
    pipe = FramePipeline(cfg, 1280, 720, verbose=False)
    types = set()
    for f in range(1, 80):
        px = 100 + 8 * f
        dets = [det(0, 'person', px, 250, px + 80, 450), det(24, 'backpack', px + 20, 300, px + 60, 360)]
        _, _, ev = pipe.process(dets, f)
        types |= {e['type'] for e in ev['python']}
    assert not types & {'theft', 'contact_theft', 'theft_movement', 'multiple_theft'}, types


# ---------------------------------------------------------------- scoring / evaluation
def test_decay_linear_and_pre_window():
    raw = np.zeros(10); raw[3] = 1.0
    s = apply_decay(raw, 4, 'linear')
    assert np.allclose(s, [0, 0, 0, 1, .75, .5, .25, 0, 0, 0])
    s2 = apply_decay(raw, 2, 'constant', pre_window=2)
    assert np.allclose(s2, [0, 1, 1, 1, 1, 0, 0, 0, 0, 0])


def test_raw_scores_take_max_and_reweight():
    ev = [[2, 'suspicious_proximity', 0.2, 1, 2], [2, 'theft', 0.85, 1, 2], [4, 'pickpocket', 0.5, 1, 3]]
    assert np.allclose(raw_scores(6, ev), [0, 0, .85, 0, .5, 0])
    assert np.allclose(raw_scores(6, ev, {'theft': 0.1, 'pickpocket': 2.0}), [0, 0, .2, 0, 1.0, 0])


def test_annotation_file_is_official_format():
    from ucf_crime_utils import load_annotations, filter_by_tier
    ann = load_annotations()
    assert len(ann) == 290
    assert sum(a.is_anomalous for a in ann.values()) == 140
    t1 = filter_by_tier(ann, 1, verbose=False)
    assert len(t1) == 194 and sum(a.is_anomalous for a in t1.values()) == 44
    lab = ann['Abuse028_x264.mp4'].to_frame_labels(300)
    assert lab[164] == 0 and lab[165] == 1 and lab[240] == 1 and lab[241] == 0


def test_evaluator_matches_sklearn(tmp_path):
    from evaluate_auc import evaluate
    from sklearn.metrics import roc_auc_score
    from ucf_crime_utils import load_annotations, filter_by_tier
    ann = filter_by_tier(load_annotations(), 1, verbose=False)
    rng = np.random.default_rng(1)
    counts, S, Y = {}, [], []
    d = tmp_path / 'scores'; d.mkdir()
    for k, a in ann.items():
        n = int(rng.integers(50, 120)) if not a.is_anomalous else max(a.intervals[-1][1] + 20, 60)
        counts[k] = n
        y = a.to_frame_labels(n)
        s = rng.random(n) + 0.5 * y
        S.append(s); Y.append(y)
        (d / (k[:-4] + '.json')).write_text(json.dumps({'video': k, 'num_frames': n, 'frame_scores': s.tolist()}))
    r = evaluate(1, counts, {'x': str(d)}, B=0)
    assert r['systems']['x']['auc'] == pytest.approx(roc_auc_score(np.concatenate(Y), np.concatenate(S)))


def test_eventvad_adapter_reproduces_eventvad_fill():
    from eventvad_adapter import segments_to_frames
    s = segments_to_frames([(0, 5, 0.1), (5, 9, 0.9)], 10)
    assert np.allclose(s, [.1, .1, .1, .1, .1, .9, .9, .9, .9, 0])
    s = segments_to_frames([(0, 5, -1), (5, 9, 0.9)], 10, failed='zero')
    assert s[0] == 0
