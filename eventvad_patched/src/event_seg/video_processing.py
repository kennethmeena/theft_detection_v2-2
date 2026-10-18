import os
import cv2
import math
import time
from config import Config
from utils import video_to_frames
from uniseg_processor import UniSegProcessor

# PATCH: the release built a new UniSegProcessor (reloading CLIP and RAFT)
# for every video; load it once.
_PROCESSOR = None


def get_processor():
    global _PROCESSOR
    if _PROCESSOR is None:
        _PROCESSOR = UniSegProcessor()
    return _PROCESSOR


def process_video(input_path, output_dir, write_segments=True, info=None):
    """Returns [(start_frame, end_frame), ...] in ORIGINAL frame indices.
    PATCH: optional stride (Config.frame_stride / auto stride), decoded frame
    count instead of the container's, segment writing can be skipped (the
    scoring stage needs the segment clips, so the default keeps it), and
    timing info is returned through `info`."""
    processor = get_processor()
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        cap = cv2.VideoCapture(input_path, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件：{input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    est_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    stride = max(1, Config.frame_stride)
    if Config.auto_stride_max_frames and est_frames > Config.auto_stride_max_frames:
        stride = max(stride, math.ceil(est_frames / Config.auto_stride_max_frames))

    t0 = time.time()
    frames, fps, new_size, total_frames = video_to_frames(input_path, stride)
    t_read = time.time() - t0
    boundaries = processor.process(frames, fps / stride)   # seconds, real time
    t_seg = time.time() - t0 - t_read
    n_analysed = len(frames)
    del frames

    frame_boundaries = []
    if boundaries:
        for start_sec, end_sec in boundaries:
            start_frame = int(round(start_sec * fps))
            end_frame = min(int(round(end_sec * fps)), total_frames - 1)
            if end_frame - start_frame > 1:
                frame_boundaries.append((start_frame, end_frame))
        if frame_boundaries and frame_boundaries[0][0] > 0:
            frame_boundaries.insert(0, (0, frame_boundaries[0][0]))
        last_end = frame_boundaries[-1][1] if frame_boundaries else 0
        if last_end < total_frames - 1:
            frame_boundaries.append((last_end, total_frames - 1))
    else:
        frame_boundaries.append((0, total_frames - 1))

    if write_segments and frame_boundaries:
        selected_codec = None
        for codec_name, fourcc_code in [('mp4v', 'mp4v'), ('avc1', 'avc1'), ('xvid', 'XVID')]:
            test_path = os.path.join(output_dir, f"test_{codec_name}.mp4")
            w = cv2.VideoWriter(test_path, cv2.VideoWriter_fourcc(*fourcc_code), fps, new_size)
            if w.isOpened():
                w.release()
                os.remove(test_path)
                selected_codec = fourcc_code
                break
        selected_codec = selected_codec or 'mp4v'
        # PATCH: one sequential pass over the video, writing each frame to every
        # segment that contains it (segments share their boundary frame), instead
        # of seeking per segment (slow, and frame-inaccurate for some codecs).
        writers = {}
        cap = cv2.VideoCapture(input_path)
        f = 0
        first = 0
        while first < len(frame_boundaries):
            ret, frame = cap.read()
            if not ret:
                break
            if (frame.shape[1], frame.shape[0]) != tuple(new_size):
                frame = cv2.resize(frame, tuple(new_size))
            k = first
            while k < len(frame_boundaries) and frame_boundaries[k][0] <= f:
                s_, e_ = frame_boundaries[k]
                if f <= e_:
                    if k not in writers:
                        writers[k] = cv2.VideoWriter(
                            os.path.join(output_dir, f"segment_{k:04d}.mp4"),
                            cv2.VideoWriter_fourcc(*selected_codec), fps, tuple(new_size))
                    writers[k].write(frame)
                k += 1
            while first < len(frame_boundaries) and frame_boundaries[first][1] <= f:
                if first in writers:
                    writers.pop(first).release()
                first += 1
            f += 1
        for w in writers.values():
            w.release()
        cap.release()

    if info is not None:
        info.update({'fps': fps, 'total_frames': total_frames, 'stride': stride,
                     'frames_analysed': n_analysed, 'read_seconds': round(t_read, 2),
                     'segmentation_seconds': round(t_seg, 2),
                     'num_segments': len(frame_boundaries)})
    return frame_boundaries
