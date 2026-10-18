"""EventVAD Stage 1 - event segmentation (patched, see ../../PATCHES.md).

    python main.py --input /path/to/videos --output /path/to/eventvad_out [--list names.txt]

Writes <output>/<rel>/<video>_segments/segment_XXXX.mp4, appends
"<abs segment path> <start> <end>" lines to <output>/segment_manifest.txt,
and one JSON line per video to <output>/timing.jsonl. Re-running skips
videos that already have segments, so it can be resumed after a disconnect.
"""
import os
import sys
import json
import glob
import time
import pathlib
import argparse

project_root = pathlib.Path(__file__).parent.resolve()
sys.path.insert(0, str(project_root))

from config import Config  # noqa: E402
from video_processing import process_video, get_processor  # noqa: E402


def _peak_mem_reset():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _peak_mem_mb():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**20, 1)
        if torch.backends.mps.is_available():
            return round(torch.mps.driver_allocated_memory() / 2**20, 1)
    except Exception:
        pass
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="输入视频目录路径 (input video folder)")
    parser.add_argument("--output", required=True, help="输出根目录路径 (output folder)")
    parser.add_argument("--list", default=None, help="optional file of video names to process")
    args = parser.parse_args()

    manifest_path = os.path.join(args.output, "segment_manifest.txt")
    empty_log_path = os.path.join(args.output, "empty_videos.log")
    timing_path = os.path.join(args.output, "timing.jsonl")
    os.makedirs(args.output, exist_ok=True)
    wanted = None
    if args.list:
        with open(args.list) as f:
            wanted = {os.path.basename(l.strip()) for l in f if l.strip()}

    videos = []
    for root, dirs, files in os.walk(args.input):
        for file in sorted(files):
            if file.split('.')[-1].lower() in ['mp4', 'avi', 'mov']:
                if wanted is None or file in wanted:
                    videos.append((root, file))
    print(f"{len(videos)} videos, device={Config.device}, clip={Config.clip_backend}, "
          f"raft={Config.raft_backend}, stride={Config.frame_stride}")
    params = None
    for vi, (root, file) in enumerate(sorted(videos, key=lambda x: x[1]), 1):
        input_path = os.path.join(root, file)
        rel_path = os.path.relpath(root, args.input)
        video_name = os.path.splitext(file)[0]
        output_dir = os.path.join(args.output, rel_path, f"{video_name}_segments")
        done_flag = os.path.join(output_dir, "_done")
        if os.path.exists(done_flag):
            print(f"已跳过 (skip): {input_path}")
            continue
        try:
            os.makedirs(output_dir, exist_ok=True)
            for old in glob.glob(os.path.join(output_dir, "segment_*.mp4")):
                os.remove(old)   # partial output from an interrupted run
            _peak_mem_reset()
            t0 = time.time()
            info = {}
            segment_info = process_video(input_path, output_dir, info=info)
            secs = time.time() - t0
            if params is None:
                params = get_processor().extractor.num_parameters()
            if not segment_info:
                with open(empty_log_path, "a") as ef:
                    ef.write(f"{input_path}\n")
                continue
            with open(manifest_path, "a") as f:
                for seg_idx, (start_frame, end_frame) in enumerate(segment_info):
                    seg_path = os.path.abspath(os.path.join(output_dir, f"segment_{seg_idx:04d}.mp4"))
                    f.write(f"{seg_path} {start_frame} {end_frame}\n")
            with open(timing_path, "a") as f:
                f.write(json.dumps({'stage': 'segmentation', 'video': file, 'seconds': round(secs, 2),
                                    'device': Config.device, 'peak_gpu_mem_mb': _peak_mem_mb(),
                                    'params': params, **info}) + "\n")
            open(done_flag, 'w').close()
            print(f"[{vi}/{len(videos)}] {file}: {len(segment_info)} segments, {secs:.0f}s "
                  f"(stride {info.get('stride')})")
        except Exception as e:
            print(f"处理失败 (failed): {input_path} - {str(e)}")
            continue
    print(f"处理完成！清单文件 (manifest): {manifest_path}")
