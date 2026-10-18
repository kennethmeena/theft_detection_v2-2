# Running the experiments: your system vs EventVAD on UCF-Crime

Everything runs from the project folder, `/Users/kennymeinz/Documents/Kenny/theft_detection_v2`. Open a Terminal and `cd` there first (step 0). Step numbers match the scripts' docstrings.

```
videos ─▶ 1 extract_detections ─▶ cache/ ─▶ 2 run_reasoning ─▶ events/ ─▶ 3 scoring ─▶ scores/ ─┐
                                                                                                ├─▶ 4 evaluate_auc ─▶ results/
EventVAD (Colab) ─▶ scored.txt ─▶ eventvad_adapter ─▶ scores_eventvad/ ─────────────────────────┘
```

YOLO runs **once** (step 1). Every later step reads cached files, so ablations, decay windows and weights take minutes, not hours.

---

## 0. Setup (Mac, once)

```bash
cd /Users/kennymeinz/Documents/Kenny/theft_detection_v2
brew install swi-prolog
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python setup_check.py               # all 7 checks should pass, including "PySwip loads surveillance_rules.pl"
python -m pytest -q tests/          # 20 tests; includes Prolog/Python parity on 400 random scenes
```

`yolo11m.pt` is included. Ultralytics would otherwise download it on first use.

## 1. Get the data

- **Test split (290 videos)**: download the UCF-Crime test videos from the official page (https://www.crcv.ucf.edu/projects/real-world/) into e.g. `~/data/UCF_Crime/test/`. Subfolders are fine; files are matched by name, e.g. `Shoplifting001_x264.mp4`.
- **Annotations**: already in `data/` (official `Temporal_Anomaly_Annotation_for_Testing_Videos.txt`, 290 lines, verified, and `Anomaly_Train.txt`).
- **Dev subset (training videos, for calibration only)**:
  ```bash
  python experiments/make_dev_split.py --per-category 10 --normal 40 --out data/dev_split.txt
  # add --all-categories for a Tier-2 calibration set
  ```
  Download only those files into e.g. `~/data/UCF_Crime/dev/`.

Check free disk space first. The full dataset is far larger than the test split, and EventVAD (step 7) also writes segment clips.

## 2. Pilot (do this before anything else, ~10 videos)

```bash
ls ~/data/UCF_Crime/test | grep -E "Shoplifting00[1-4]|Robbery|Burglary00[1-2]|Normal_Videos_00[3-6]" > data/pilot.txt
python experiments/extract_detections.py --videos-dir ~/data/UCF_Crime/test --list data/pilot.txt --out cache/
python experiments/pilot_yolo.py --cache cache/ --videos-dir ~/data/UCF_Crime/test --out results/pilot
```

Open `results/pilot/contact_sheet.jpg` and `pilot_report.json`. Check:
- Are people found on grainy CCTV? If `frac_person_boxes_too_small` or `..._bad_aspect` is high, adjust `person_min_height` / `person_aspect_*` in `config.yaml` (persons seen from above are often squat).
- Are valuables (bags, phones, laptops) detected at all? If they are almost never detected, the theft rules cannot fire. That is a finding to report, not something to hide.
- Note `yolo_fps` and `wall_seconds` in `cache/*.meta.json`, and scale up by video length to estimate the full run. Test videos vary from under a minute to tens of minutes.

Make any changes now. Record them in your methods log.

## 3. Calibration on the dev subset (training videos only)

```bash
python experiments/extract_detections.py --videos-dir ~/data/UCF_Crime/dev --out cache_dev/
python experiments/run_reasoning.py --cache cache_dev/ --out events_dev/ --backend prolog
python experiments/calibrate.py --mode dev --events events_dev/ --categories theft --out results/weights_theft.json
python experiments/calibrate.py --mode dev --events events_dev/ --categories all   --out results/weights_all.json   # needs --all-categories dev split
```

Use the dev set to sanity-check parameters too (e.g. `--set near_max=150`). **Then freeze** `config.yaml`, the weights and the decay window, and write them down with the date **before** running anything on the test set. This is what makes the test numbers credible.

Headline configuration, fixed before testing: `config.yaml` as shipped, hand-set weights (`rule_weights.py`), linear decay with W = 30 frames, Prolog backend. Calibrated weights are ablation A2.

## 4. Main run on the test set

```bash
# All 290 videos (Tier 2 includes Tier 1). Overnight on the M1 Pro; safe to stop and restart.
caffeinate -i python experiments/extract_detections.py --videos-dir ~/data/UCF_Crime/test --tier 2 --out cache/

python experiments/run_reasoning.py --cache cache/ --out events/ --backend both --workers 4
#   'both' = Prolog and Python on identical facts (A1). The final line prints mismatching frames (expected: 0).

python experiments/scoring.py --events events/ --out scores/ --backend prolog --decay-window 30
```

Speed tips if YOLO is too slow: `--batch 16` (MPS), or `--stride 2` (every other frame; tracker thresholds adapt automatically, but report it).

## 5. EventVAD (Google Colab, GPU)

Zip the `eventvad_patched/` folder (it sits at `/Users/kennymeinz/Documents/Kenny/theft_detection_v2/eventvad_patched/`), put it and the annotation file (`data/Temporal_Anomaly_Annotation_for_Testing_Videos.txt` in the same project folder) on Google Drive, then open `eventvad_patched/EventVAD_colab.ipynb` in Colab and run it top to bottom. Use an A100 or L4 runtime; on a T4, set `LOAD_4BIT = True`. Both stages resume after disconnects. Read `eventvad_patched/PATCHES.md` first. It explains why this counts as a re-implementation.

Then, back on the Mac:
```bash
cd /Users/kennymeinz/Documents/Kenny/theft_detection_v2
python experiments/eventvad_adapter.py --scored eventvad_out/scored.txt \
    --frame-counts cache/frame_counts.json --out scores_eventvad/
```

Sanity check: the notebook's last cell prints EventVAD's own-protocol AUC over all 290 videos. Compare it with the published **82.03%**. A large gap means the re-implementation differs, and must be discussed.

## 6. Results

```bash
python experiments/evaluate_auc.py --tier 1 --frame-counts cache/frame_counts.json \
    --system Ours=scores/ --system EventVAD=scores_eventvad/ --bootstrap 1000 --output results/tier1.json
python experiments/evaluate_auc.py --tier 2 --frame-counts cache/frame_counts.json \
    --system Ours=scores/ --system EventVAD=scores_eventvad/ --bootstrap 1000 --output results/tier2.json
```

Each run prints AUC with a 95% CI, AP, per-category AUC, and the paired CI of the AUC difference. If that CI excludes 0, the difference is significant at the video level.

## 7. Ablations and efficiency

```bash
python experiments/run_ablations.py --events events/ --cache cache/ --tier 1 --tier 2 \
    --weights results/weights_theft.json --workers 4 --out results/ablations
#   A1 Prolog vs Python | A2 weights | A3 decay W & mode | A4 YOLO conf 0.25/0.35/0.45 | A5 per-rule

python experiments/report_efficiency.py --cache cache/ --events events/ \
    --eventvad-timing eventvad_out/timing.jsonl --out results/efficiency
```

Optional reference (uses test labels, so label it as an upper bound only):
```bash
python experiments/calibrate.py --mode test-cv --events events/ --tier 1 --frame-counts cache/frame_counts.json
```

---

## What to report

| Table | Source |
|---|---|
| Main: Tier 1 & Tier 2 AUC (95% CI) — Ours, EventVAD (our re-impl.), EventVAD (published, overall only) | `results/tier1.json`, `tier2.json` |
| Per-category AUC | same files |
| A1–A5 | `results/ablations.md` |
| Efficiency (params, s/video, memory, hardware) | `results/efficiency.md` |

Points that need to be written down:
- EventVAD numbers come from a **re-implementation** (`PATCHES.md`). Give the published 82.03% alongside.
- Robbery and Stealing have only **5 test videos each**, so per-category AUCs there are noisy. Show the CIs.
- The decay window turns discrete alerts into frame scores. W was fixed before testing; A3 shows how sensitive the result is to it.
- Both systems are scored on exactly the same frames and labels (decoded frame counts, official annotation, the same AUC code).
- Hardware differs (M1 Pro vs Colab GPU). State both.

## File map

| Path | What it is |
|---|---|
| `pipeline.py` | Parameters (defaults + `config.yaml`) and the per-frame pipeline used by every entry point |
| `pruning.py`, `scene_graph.py`, `surveillance_rules.pl`, `rule_weights.py` | The system |
| `experiments/` | Steps 1–7 above |
| `eventvad_patched/` | Patched EventVAD sources, Colab notebook, `PATCHES.md` |
| `tests/` | Regression tests |
| `data/` | Official annotation file, training list, dev split |
| `CHANGES_v2.md` | Every fix and its consequence for the methods chapter |
