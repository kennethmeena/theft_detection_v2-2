import numpy as np
import torch
import torch.nn.functional as F_nn
from tqdm import tqdm
from PIL import Image
from argparse import Namespace
from config import Config

# ---------------------------------------------------------------------------
# PATCHES vs. the released file (all marked "PATCH"):
#  1. CLIP: optional open_clip backend (same OpenAI ViT-B/16 weights as LAVIS'
#     "clip" ViT-B-16) because LAVIS pins old transformers/torch versions.
#  2. RAFT: the released code builds RAFT(args) but NEVER loads the checkpoint
#     (args.model is only a placeholder path), so its optical flow comes from
#     randomly initialised weights. We load trained raft-things weights, which
#     is what the paper describes. Default backend: torchvision raft_large
#     C_T_V1 (= FlyingChairs+FlyingThings, the raft-things training schedule).
#  3. RAFT runs on batches of frame pairs (same outputs, faster).
#  4. Device-agnostic (cuda / mps / cpu).
# Everything else (pooling, random orthogonal 2->128 projection with seed 42,
# 0.8 / 0.2 weighting) is unchanged.
# ---------------------------------------------------------------------------


def _empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class FeatureExtractor:
    def __init__(self, pretrained=None):
        if pretrained is None:   # EVENTVAD_PRETRAINED=0 only for offline plumbing tests
            import os
            pretrained = os.environ.get('EVENTVAD_PRETRAINED', '1') == '1'
        dev = Config.device
        if Config.clip_backend == 'lavis':
            from lavis.models import load_model_and_preprocess
            model_info = load_model_and_preprocess(
                name=Config.clip_model_name, model_type="ViT-B-16", is_eval=True, device=dev)
            self.clip_model = model_info[0].float()
            proc = model_info[1]["eval"]
            self.preprocess = proc
        else:  # PATCH: open_clip
            import open_clip
            model, _, preprocess = open_clip.create_model_and_transforms(
                'ViT-B-16', pretrained='openai' if pretrained else None)
            self.clip_model = model.to(dev).eval().float()
            self.preprocess = preprocess

        if Config.raft_backend == 'princeton':
            from RAFT.core.raft import RAFT
            raft_args = Namespace(model=Config.raft_weights, small=False,
                                  mixed_precision=False, alternate_corr=False, dropout=0.0)
            raft = RAFT(raft_args)
            if pretrained:  # PATCH: actually load the checkpoint
                sd = torch.load(Config.raft_weights, map_location='cpu')
                sd = {k.replace('module.', '', 1): v for k, v in sd.items()}
                raft.load_state_dict(sd)
            self.raft_model = raft.to(dev).eval().float()
            self._raft_tv = False
        else:  # PATCH: torchvision RAFT
            from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
            w = Raft_Large_Weights.C_T_V1 if pretrained else None
            self.raft_model = raft_large(weights=w, progress=False).to(dev).eval().float()
            self._raft_tv = True
        self.flow_proj = self._init_random_ortho(2, 128)

    def _init_random_ortho(self, in_dim, out_dim):
        np.random.seed(42)
        q, _ = np.linalg.qr(np.random.randn(max(in_dim, out_dim), max(in_dim, out_dim)))
        return q[:in_dim, :out_dim].astype(np.float32)

    def num_parameters(self):
        return {'clip': int(sum(p.numel() for p in self.clip_model.parameters())),
                'raft': int(sum(p.numel() for p in self.raft_model.parameters()))}

    def extract_clip_features(self, frames):
        features = []
        for i in range(0, len(frames), Config.chunk_size):
            chunk = frames[i:i + Config.chunk_size]
            with torch.no_grad():
                processed = torch.stack([
                    self.preprocess(Image.fromarray(f)) for f in chunk
                ]).to(Config.device).float()
                chunk_feats = self.clip_model.encode_image(processed)
                features.append(chunk_feats.float().cpu().numpy())
            del processed, chunk_feats
            _empty_cache()
        return np.concatenate(features)

    def _raft_pairs(self, a, b):
        """a, b: uint8 tensors (B, H, W, 3) on device -> mean flow (B, 2)."""
        a = a.permute(0, 3, 1, 2).float()
        b = b.permute(0, 3, 1, 2).float()
        if self._raft_tv:
            a = 2 * (a / 255.0) - 1
            b = 2 * (b / 255.0) - 1
            H, W = a.shape[-2:]
            ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
            if ph or pw:
                a = F_nn.pad(a, (0, pw, 0, ph), mode='replicate')
                b = F_nn.pad(b, (0, pw, 0, ph), mode='replicate')
            flow = self.raft_model(a, b, num_flow_updates=Config.raft_iters)[-1]
            flow = flow[..., :H, :W]
        else:
            flow = self.raft_model(a, b, iters=Config.raft_iters)[-1]
        return torch.mean(flow, dim=[2, 3]).cpu().numpy()

    def extract_flow_features(self, frames):
        if len(frames) < 2:
            return np.zeros((len(frames), 128))
        flow_features = []
        B = max(1, Config.raft_batch)
        with torch.no_grad():
            for i in tqdm(range(1, len(frames), B), desc="光流特征提取"):
                j = min(len(frames), i + B)
                prev = torch.from_numpy(np.ascontiguousarray(frames[i - 1:j - 1])).to(Config.device)
                curr = torch.from_numpy(np.ascontiguousarray(frames[i:j])).to(Config.device)
                flow_features.extend(list(self._raft_pairs(prev, curr)))
                del prev, curr
                if (i // B) % 50 == 0:
                    _empty_cache()
        flow_features.insert(0, np.zeros_like(flow_features[0]))
        projected = np.dot(np.array(flow_features), self.flow_proj)
        return projected.reshape(len(frames), -1)

    def extract_features(self, frames):
        clip_feats = self.extract_clip_features(frames)
        flow_feats = self.extract_flow_features(frames)
        assert clip_feats.shape[0] == flow_feats.shape[0]
        return np.concatenate([
            Config.clip_weight * clip_feats,
            (1 - Config.clip_weight) * flow_feats
        ], axis=1).astype(np.float32)
