# v2.0: fixes and what they mean for Chapter 4

v1.4 is the version you uploaded. All bugs below were confirmed by running the v1.4 code, or by reading it where noted. Every fix has a regression test in `tests/test_pipeline.py`.

## A. Bugs that changed what the system detects

| # | v1.4 behaviour | v2.0 | Where |
|---|---|---|---|
| A1 | **`is_moving` was always False** for every non-person object and every validated person: an `else: self.is_moving = False` branch ran after the motion test. A laptop moving 10 px/frame was "stationary". The core `theft` rule (needs `moving(Object)`) could never fire. | Motion state computed for every track. | `pruning.py` |
| A2 | **Tracker merged nearby objects.** Two detections could update the same track in one frame. Two laptops 40 px apart became one track. | One-to-one greedy matching, globally sorted by distance. New tracks are created only after matching. | `pruning.py` |
| A3 | **Absolute pixel thresholds.** They were tuned on 720p footage. On 320×240 UCF-Crime, the 80 px person-height filter rejects most people, and 150–300 px "near" covers most of the frame. | All thresholds are stated at 1280×720 and multiplied by `diag(frame)/diag(1280×720)` (×0.27 for 320×240). | `pruning.py`, `scene_graph.py` |
| A4 | **`near` excluded close objects.** Centre distance had to be 150–300 px, so a person touching a laptop was not near it. `too_close` (<100 px) could never be true, so `contact_theft` and `car_break_in` never fired. | `near` = box-to-box gap ≤ 100 px (scaled). New `contact/2` fact for gap ≤ 10 px. | `scene_graph.py`, `.pl` |
| A5 | **Prolog only queried `theft/3`.** Nine other rules were never evaluated in either mode. The Python fallback had a different rule set (it included `theft_movement`, which the Prolog path never produced). | Every rule in the `.pl` file is queried. The Python engine mirrors each rule. Parity is tested on 400 random scenes and is identical. | `scene_graph.py`, `.pl` |
| A6 | **No ownership.** A person walking with their own bag satisfies "person near a moving valuable", so the core rule fires constantly on normal footage (once A1 is fixed). | Theft rules require `was_static(O)`: the object rested for ≥ 10 frames before moving. This is the "picked up" condition `state_change_theft` described but never implemented. | `pruning.py`, `.pl` |
| A7 | **`theft_movement` needed no person.** It fired every frame for any valuable more than 30 px from its first position: every car that moved after pausing, forever. | Requires `was_static(O)` and that a person was near the object within the last 20 frames. | `.pl` |
| A8 | **Duplicate disappearances.** The `disappeared` fact and a `disappearance_event` were emitted on every one of the 30 frames after an object vanished. Objects leaving through the frame edge counted as disappearances. | Emitted once, on the frame the track is lost. Not emitted if its last box touched the frame border (3% margin). `theft_by_disappearance` also requires `was_static`. | `scene_graph.py` |
| A9 | **`teleported` was unreachable.** The tracker never links detections more than 100 px apart, but a teleport needed a jump of over 200 px within one track. | A teleport is now a resting valuable that vanishes, followed by a same-class object appearing more than 200 px (scaled) away within 30 frames. | `scene_graph.py` |
| A10 | Proximity history grew forever; "≥3 proximity frames" counted the whole video. | Windowed (last 30 frames). | `scene_graph.py` |
| A11 | **No scores.** v1.4 removed all confidences, so the batch runner gave every alert 0.5 (1.0 in Prolog mode). Frame-level AUC therefore depended almost only on the decay window. | Each event type has a prior score (`rule_weights.py`), the same for both backends. The pickpocket formula is restored as its score. | `rule_weights.py`, `scene_graph.py` |
| A12 | Motion was measured as average path length, which grows with box jitter. | Net displacement over the last 5 positions. | `pruning.py` |

## B. Engineering and app fixes
- `pipeline.py`: one parameter set (defaults + `config.yaml`) used by the GUI, the web app and the experiments. **`config.yaml` is now actually loaded** (before, nothing read it).
- `gluecode.py`: `--video` / `--config` / `--backend` arguments. No hardcoded `/Users/kennymeinz/...` path.
- Web app: dedup now works (keyed on type, person, object). `"0"` / `"1"` open cameras. Port is 8080 everywhere (override with `PORT=`). Debug mode is off and the app listens on 127.0.0.1 by default (Flask's debugger allows remote code execution if exposed; `HOST=0.0.0.0` to share on your network). Alerts below `alert_threshold` are not shown.
- Removed dead code (unreachable block in `pruning.py`, duplicated loop in `get_recent_facts`).
- Prolog: facts are cleared with `retractall` each frame. Errors in forced-Prolog mode now raise instead of silently switching to Python.

## C. Experiment tooling (new)
`experiments/`: detection cache, reasoning replay (both backends at once), scoring with decay, AUC/AP with bootstrap CIs, dev-split calibration, ablations A1–A5, efficiency report, YOLO pilot, EventVAD adapter. EventVAD: `eventvad_patched/` plus a Colab notebook (see its `PATCHES.md`).

The annotation file was verified against the official copy: 290 videos (150 Normal, 140 anomalous); Tier 1 = 44 theft videos + 150 Normal. The 6-field format with -1 for "none" matches the old parser's assumption.

## D. What to update in the paper / Chapter 4

- **§3.3 Pruning:** one-to-one matching; net-displacement motion test; resolution scaling (formula above); `was_static`.
- **§3.4 Facts:** `near` = box gap (no lower bound); new `contact`, `was_static`, `was_near_recently`, `moved_from_origin`; `disappeared` once and not at the border; teleport by re-appearance.
- **§3.5 Rules:** the nine rules in `surveillance_rules.pl`. The Python fallback is now genuinely equivalent (parity-tested), so the "behaviourally-equivalent" claim is true.
- **§3.6 Scores:** prior weights table (`rule_weights.py`) and the pickpocket formula. Both were hand-set before any test data was seen. Calibration is ablation A2.
- **§4.2:** decay `S(t) = C·max(0, 1 − (t−t0)/W)`, W = 30, max-combination. `pre_window` (backward spread) is reported only as an ablation.
- **Limitations:** ownership is a heuristic (a person picking up their own bag after setting it down is flagged). COCO YOLO on low-resolution CCTV is a perception bottleneck (pilot numbers). Several rules depend on small objects (phones) that are hard to detect at 320×240.
- **The demo and v1.x docs** describe v1.x behaviour. Any numbers in the old docs (e.g. "+20% detection rate", "85–95% F1") were never measured. Do not cite them.
