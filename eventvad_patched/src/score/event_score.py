"""EventVAD Stage 2 - score each event segment with VideoLLaMA2 (patched).

    python event_score.py --input_csv eventvad_out/segment_manifest.txt \
                          --output_csv eventvad_out/scored.txt [--load_4bit]

PATCHES vs. the release (see ../../PATCHES.md):
  * prompt: the release passes the literal string "prompt"; we use the
    reconstructed hierarchical prompts in prompts.py (describe -> score).
  * robust score parsing (first number in the reply, rescaled if the model
    answers on a 0-10 or 0-100 scale); raw replies are logged.
  * resumable: finished segments are kept in <output_csv>.jsonl and skipped.
  * device / 4-bit options; per-video timing appended to timing.jsonl.
  * the output format is unchanged: "<segment path> <start> <end> <score>",
    with -1 for a failed segment.
"""
import os
import re
import json
import time
import argparse
from collections import defaultdict, OrderedDict

import torch
from tqdm import tqdm

from prompts import DESCRIBE_PROMPT, SCORE_PROMPT, SINGLE_PROMPT

MODEL_PATH = 'DAMO-NLP-SG/VideoLLaMA2.1-7B-16F'   # as in the release
_NUM = re.compile(r'(?<![\d.])(\d+(?:\.\d+)?)')


def parse_score(text):
    m = _NUM.search(text or '')
    if not m:
        return None
    v = float(m.group(1))
    if v > 1.0:
        v = v / 10.0 if v <= 10.0 else (v / 100.0 if v <= 100.0 else None)
    return v


def init_model(device, load_4bit=False, load_8bit=False):
    from videollama2 import model_init
    from videollama2.utils import disable_torch_init
    disable_torch_init()
    kw = {}
    if load_4bit:
        kw['load_4bit'] = True
    if load_8bit:
        kw['load_8bit'] = True
    model, processor, tokenizer = model_init(MODEL_PATH, device_map=device, **kw)
    if not (load_4bit or load_8bit):
        model = model.half()
    return model.eval(), processor, tokenizer


def main(input_csv, output_csv, device, mode, load_4bit, load_8bit, max_new_tokens):
    from videollama2 import mm_infer
    entries = []
    with open(input_csv) as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 3:
                entries.append((p[0], p[1], p[2]))
    entries = list(OrderedDict(((e[0], e) for e in entries)).values())   # de-duplicate
    out_dir = os.path.dirname(os.path.abspath(output_csv))
    os.makedirs(out_dir, exist_ok=True)
    log_path = output_csv + '.jsonl'
    done = {}
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                r = json.loads(line)
                done[r['path']] = r
    todo = [e for e in entries if e[0] not in done]
    print(f"{len(entries)} segments, {len(done)} already scored, {len(todo)} to go")

    model, processor, tokenizer = init_model(device, load_4bit, load_8bit)
    n_params = int(sum(p.numel() for p in model.parameters()))
    per_video = defaultdict(float)
    peak = 0.0
    with open(log_path, 'a') as log:
        for path, s, e in tqdm(todo, desc="Scoring"):
            t0 = time.time()
            rec = {'path': path, 'start': int(s), 'end': int(e)}
            try:
                if not os.path.exists(path):
                    raise FileNotFoundError(path)
                video = processor['video'](path)
                with torch.no_grad():
                    if mode == 'hierarchical':
                        desc = mm_infer(video, DESCRIBE_PROMPT, model=model, tokenizer=tokenizer,
                                        do_sample=False, modal='video', max_new_tokens=max_new_tokens)
                        reply = mm_infer(video, SCORE_PROMPT.format(description=desc.strip()),
                                         model=model, tokenizer=tokenizer, do_sample=False,
                                         modal='video', max_new_tokens=16)
                        rec['description'] = desc
                    else:
                        reply = mm_infer(video, SINGLE_PROMPT, model=model, tokenizer=tokenizer,
                                         do_sample=False, modal='video', max_new_tokens=16)
                score = parse_score(reply)
                rec.update({'reply': reply, 'score': score if score is not None else -1,
                            'status': 'success' if score is not None else 'unparsable'})
            except Exception as ex:
                rec.update({'score': -1, 'status': f'error: {ex}'})
            finally:
                if torch.cuda.is_available():
                    peak = max(peak, torch.cuda.max_memory_allocated() / 2**20)
                    torch.cuda.empty_cache()
            rec['seconds'] = round(time.time() - t0, 3)
            per_video[os.path.basename(os.path.dirname(path))] += rec['seconds']
            log.write(json.dumps(rec) + "\n")
            log.flush()
            done[path] = rec

    with open(output_csv, 'w') as f:
        for path, s, e in entries:
            f.write(f"{path} {s} {e} {done.get(path, {}).get('score', -1)}\n")
    with open(os.path.join(out_dir, 'timing.jsonl'), 'a') as f:
        for vdir, secs in per_video.items():
            f.write(json.dumps({'stage': 'scoring', 'video': vdir.replace('_segments', '') + '.mp4',
                                'seconds': round(secs, 2), 'device': device, 'mode': mode,
                                'peak_gpu_mem_mb': round(peak, 1),
                                'params': {'mllm': n_params}}) + "\n")
    failed = sum(1 for p, *_ in entries if done.get(p, {}).get('score', -1) == -1)
    print(f"wrote {output_csv}; failed/unparsable segments: {failed}/{len(entries)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True, help="segment_manifest.txt from stage 1")
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mode", choices=['hierarchical', 'single'], default='hierarchical')
    ap.add_argument("--load_4bit", action='store_true', help="for GPUs with < 20 GB")
    ap.add_argument("--load_8bit", action='store_true')
    ap.add_argument("--max_new_tokens", type=int, default=128)
    a = ap.parse_args()
    main(a.input_csv, a.output_csv, a.device, a.mode, a.load_4bit, a.load_8bit, a.max_new_tokens)
