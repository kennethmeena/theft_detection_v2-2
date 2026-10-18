# EventVAD: what was changed and why

Source: https://github.com/YihuaJerry/EventVAD (cloned 2026-10-13; it matches the files you uploaded byte for byte).
`src/` here goes on top of the original repo's `src/`. Every change is marked `PATCH` in the code.

## Gaps in the public release (it cannot run as published)

| # | Problem in the release | What we did | Faithful? |
|---|---|---|---|
| 1 | `uniseg_processor.py` imports `graph_propagation` from `graph_operations.py`. That file is a copy of `video_processing.py`, and the function is not defined anywhere. Stage 1 fails with an ImportError (and a circular import). | **Re-implemented** `graph_propagation` from the paper's description: graph attention over the dynamic graph, with a fixed orthogonal projection (`ortho_dim=64`, `gat_iters=1`, both already in the released `config.py`) and a residual mix. | **Reconstruction.** Must be disclosed. |
| 2 | `event_score.py` sends the literal string `"prompt"` to the MLLM. The hierarchical prompts are not released. | **Wrote** a two-step prompt in `score/prompts.py` (describe the clip, then rate anomaly 0–1), following the paper's description. A one-step variant is available with `--mode single`. | **Reconstruction.** Quote the prompts in an appendix. |
| 3 | RAFT is built with `RAFT(args)`, but the checkpoint is never loaded (`/path/raft-things.pth` is only a placeholder argument). The released code therefore computes optical flow with **random weights**. | Loads trained raft-things weights. The default is torchvision `raft_large` with `C_T_V1` weights (same Chairs→Things training). The original RAFT repo can be used with `EVENTVAD_RAFT_BACKEND=princeton`. | Matches the paper. Differs from the released code, which is broken here. |
| 4 | `build_dynamic_graph` creates nodes through `add_edge` before `add_node(i)`, so `G.nodes` is in edge-insertion order. `detect_boundaries` then differences consecutive nodes as if they were consecutive frames. | `graph_propagation` returns a graph with nodes in frame order. | Bug fix. |
| 5 | `evaluate.py` line 45: `for line in f:s` (syntax error). Annotation path hard-coded to `/tag.txt`. | Fixed the typo. Added an `--annotation` argument. AUC logic unchanged. | Faithful. |
| 6 | LAVIS and RAFT are missing from the requirements. `requirements.txt` contains conda `file://` lines, so `pip install -r` fails. The VideoLLaMA2 install line is commented out. | CLIP ViT-B/16 loads through `open_clip` with the same OpenAI weights LAVIS uses (`EVENTVAD_CLIP_BACKEND=lavis` uses LAVIS). The notebook installs VideoLLaMA2 at the commit pinned in the release. | Same weights. |
| 7 | `device="cuda"` and `cuda:0` are hard-coded. | Device is chosen automatically (cuda / mps / cpu), or set with `EVENTVAD_DEVICE`. | Faithful. |
| 8 | `dynamic_k = ... i//(n//10)` raises ZeroDivisionError for videos with fewer than 10 frames. | Guarded with `max(1, n//10)`. | Faithful. |

## Engineering changes (no effect on outputs)
- CLIP and RAFT are loaded once instead of once per video.
- RAFT runs on batches of frame pairs (`EVENTVAD_RAFT_BATCH`, default 8). Same flow, faster.
- Segment clips are written in one sequential pass instead of seeking per segment.
- Frame counts come from decoding, not from the container header.
- Both stages resume after a disconnect. `timing.jsonl` records seconds, peak GPU memory and parameter counts for each video and stage.
- The scorer de-duplicates the manifest, logs raw MLLM replies, and parses `0.7`, `7/10` and `70` style answers (failed parses are scored -1, as in the release).

## Optional deviations (off by default; report them if used)
- `EVENTVAD_FRAME_STRIDE=N`: analyse every Nth frame. Boundaries are mapped back to original frame indices.
- `EVENTVAD_AUTO_STRIDE_MAX_FRAMES=M`: apply a stride only to videos longer than M frames.
- `EVENTVAD_GRAPH_WINDOW_BLOCKS=K`: only connect frame blocks within ±K×200 frames. Without it, graph size grows roughly quadratically on long videos.
- `--load_4bit` / `--load_8bit`: quantize VideoLLaMA2 for GPUs under 20 GB.

## Known differences that remain
- `clip_weight = 0.8` in the released config. The paper states α = 0.75. We keep the released value.
- The flow feature is the frame-mean of the 2-D flow vector, projected to 128-d by a fixed random matrix, exactly as released. It is not a learned 128-d motion descriptor.
- Paper-level details not in the code (exact prompts, any prompt ensembling or self-consistency, the exact graph-propagation formulation) cannot be recovered. That is why the paper should report the published **82.03%** next to our re-implementation's number.

## How to describe it in the paper (suggested wording)
> "The public EventVAD implementation omits the graph-propagation module and the scoring prompts, and does not load its optical-flow weights. We re-implemented the missing components from the paper's description (Appendix X) and fixed the remaining defects. We report both the published UCF-Crime AUC (82.03%) and the AUC of our re-implementation on the same test videos. All tier-level comparisons use our re-implementation, since the published number is not broken down by category."
