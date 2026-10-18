# Neuro-Symbolic Theft Detection (v2.0)

YOLO11m perception → spatio-temporal tracking → symbolic facts → Prolog rules (with a parity-tested Python mirror) → scored theft events.

```
frame ─▶ YOLODetector ─▶ SpatioTemporalPruner ─▶ SceneGraphGenerator ─▶ PrologReasoner ─▶ events {type, person, object, score}
         gluecode.py      pruning.py              scene_graph.py         surveillance_rules.pl + rule_weights.py
```

What changed from v1.4, and why it matters for the paper: **[CHANGES_v2.md](CHANGES_v2.md)**.
Running the UCF-Crime comparison with EventVAD: **[EXPERIMENTS.md](EXPERIMENTS.md)**.

## Install

```bash
cd /Users/kennymeinz/Documents/Kenny/theft_detection_v2
brew install swi-prolog            # optional: without it the Python rule engine is used
pip install -r requirements.txt
python setup_check.py
python -m pytest -q tests/
```

## Use

```bash
python gluecode.py --video path/to/clip.mp4          # desktop GUI (click an object to zoom)
python gluecode.py --video 0                         # webcam
python gluecode.py --video clip.mp4 --backend prolog # require SWI-Prolog

python app.py                                        # web app -> http://localhost:8080  (PORT=... to change)
```

All parameters live in `config.yaml` and are documented there. Pixel thresholds are written for 1280×720 and scaled to the video's resolution automatically.

## Detected classes and rules

Classes (COCO): person, car, backpack, handbag, tv, laptop, cell phone.

| Event | Rule (surveillance_rules.pl) | Prior score |
|---|---|---|
| contact_theft | person touching a previously-resting object that is now moving | 0.90 |
| multiple_theft | person near ≥2 previously-resting valuables that are moving | 0.90 |
| theft | person near a previously-resting object that is now moving | 0.85 |
| car_theft | person near a previously-parked car that starts moving | 0.85 |
| theft_disappearance | resting object vanishes (not at the frame edge) after a person was near | 0.80 |
| theft_teleport | resting object vanishes; same class re-appears far away | 0.75 |
| theft_movement | resting object displaced from its origin after a person was near | 0.70 |
| car_break_in | person in contact with a parked car | 0.40 |
| suspicious_proximity | person near a portable valuable | 0.20 |
| pickpocket | (Python) object lost right after close proximity; multi-factor score | 0.30–0.99 |

Weights are hand-set priors (`rule_weights.py`). `experiments/calibrate.py` fits them on training videos.

## Layout

| Path | Contents |
|---|---|
| `pipeline.py` | config loading + the per-frame pipeline shared by GUI, web app and experiments |
| `gluecode.py` | YOLO detector + desktop GUI |
| `pruning.py`, `scene_graph.py`, `surveillance_rules.pl`, `rule_weights.py` | the system |
| `app.py`, `detection_worker.py`, `templates/` | web app |
| `experiments/` | UCF-Crime evaluation pipeline (see EXPERIMENTS.md) |
| `eventvad_patched/` | runnable EventVAD re-implementation + Colab notebook |
| `evaluation.py`, `ground_truth_sample.json` | per-frame precision/recall against a hand-made JSON (live demo metric) |
| `demo.py` | synthetic scenario (needs a display) |
| `config.py` | v1.4 scenario presets (not used by the pipeline; kept for reference) |
| `docs/legacy_v1/` | old v1.x documents (outdated) |
