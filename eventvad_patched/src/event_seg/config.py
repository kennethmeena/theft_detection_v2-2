import os


def _auto_device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class Config:
    # PATCH: device was hard-coded to "cuda"; now auto (override with EVENTVAD_DEVICE)
    device = os.environ.get("EVENTVAD_DEVICE", _auto_device())
    fp16_enabled = False

    # 特征提取 (feature extraction)
    # PATCH: CLIP backend. 'open_clip' loads the same OpenAI CLIP ViT-B/16
    # weights as LAVIS' "clip"/"ViT-B-16" without LAVIS' dependency pins;
    # set EVENTVAD_CLIP_BACKEND=lavis to use LAVIS exactly as released.
    clip_backend = os.environ.get("EVENTVAD_CLIP_BACKEND", "open_clip")
    clip_model_name = "clip"
    feature_dim = 640

    # PATCH: RAFT backend. 'torchvision' = raft_large with C_T_V1 weights
    # (FlyingChairs + FlyingThings, i.e. the raft-things checkpoint).
    # 'princeton' = original RAFT repo + raft-things.pth at raft_weights.
    raft_backend = os.environ.get("EVENTVAD_RAFT_BACKEND", "torchvision")
    raft_weights = os.environ.get("EVENTVAD_RAFT_WEIGHTS", "models/raft-things.pth")
    raft_batch = int(os.environ.get("EVENTVAD_RAFT_BATCH", "8"))

    # 动态图参数 (dynamic graph) - unchanged from the release
    time_decay = 0.05
    clip_weight = 0.8          # NB: the paper states alpha = 0.75; the released code uses 0.8

    # 边界检测参数 (boundary detection) - unchanged
    ema_window = 2.0

    # 系统 (system) - unchanged
    max_resolution = (1280, 720)
    chunk_size = 500
    graph_block_size = 200
    ortho_dim = 64
    gat_iters = 1
    mad_multiplier = 3.0
    min_segment_gap = 2.0
    raft_iters = 20

    # PATCH: optional deviations for very long videos (default = faithful).
    # frame_stride > 1 analyses every Nth frame; boundaries are mapped back to
    # original frame indices. graph_window_blocks limits graph edges to +/- N
    # blocks of 200 frames (None = all blocks, as released). Both are logged.
    frame_stride = int(os.environ.get("EVENTVAD_FRAME_STRIDE", "1"))
    auto_stride_max_frames = int(os.environ.get("EVENTVAD_AUTO_STRIDE_MAX_FRAMES", "0"))  # 0 = off
    graph_window_blocks = (int(os.environ["EVENTVAD_GRAPH_WINDOW_BLOCKS"])
                           if os.environ.get("EVENTVAD_GRAPH_WINDOW_BLOCKS") else None)
