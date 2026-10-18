"""EventVAD's evaluator, patched only so it runs:
  * fixed the syntax error on line 45 of the release ("for line in f:s");
  * the annotation path (hard-coded "/tag.txt") is now --annotation.
The AUC logic is unchanged, so this gives EventVAD's own number for a run.
Our evaluate_auc.py implements the same protocol for both systems."""
import os
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score


def load_relevant_annotations(annotation_path, target_videos):
    annotations = {}
    with open(annotation_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            video_name = parts[0]
            if video_name not in target_videos:
                continue
            intervals = []
            s1, e1 = int(parts[2]), int(parts[3])
            if s1 != -1 and e1 != -1:
                intervals.append((s1, e1))
            s2, e2 = int(parts[4]), int(parts[5])
            if s2 != -1 and e2 != -1:
                intervals.append((s2, e2))
            annotations[video_name] = intervals
    return annotations


def get_target_videos(model_output_path):
    target_videos = set()
    with open(model_output_path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            path = line.strip().split()[0]
            video_dir = os.path.basename(os.path.dirname(path))
            target_videos.add(video_dir.replace("_segments", "") + ".mp4")
    return target_videos


def process_model_output(model_output_path, annotations):
    video_data = {}
    with open(model_output_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            path, s, e, score = parts[0], int(parts[1]), int(parts[2]), float(parts[3])
            video_name = os.path.basename(os.path.dirname(path)).replace("_segments", "") + ".mp4"
            if video_name not in annotations:
                continue
            if video_name not in video_data:
                video_data[video_name] = {'segments': [], 'max_frame': 0}
            video_data[video_name]['segments'].append((s, e, score))
            video_data[video_name]['max_frame'] = max(video_data[video_name]['max_frame'], e)
    all_scores, all_labels = [], []
    for video_name, data in video_data.items():
        scores = np.zeros(data['max_frame'], dtype=np.float32)
        for s, e, score in sorted(data['segments'], key=lambda x: x[0]):
            end = min(e, data['max_frame'])
            if s < end:
                scores[s:end] = score
        labels = np.zeros(data['max_frame'], dtype=int)
        for s_ann, e_ann in annotations[video_name]:
            e_adj = min(e_ann, data['max_frame'] - 1)
            if s_ann <= e_adj:
                labels[s_ann:e_adj + 1] = 1
        all_scores.extend(scores.tolist())
        all_labels.extend(labels.tolist())
    return all_scores, all_labels


def main(model_output_path, auc_output_path, annotation_path):
    target_videos = get_target_videos(model_output_path)
    annotations = load_relevant_annotations(annotation_path, target_videos)
    scores, labels = process_model_output(model_output_path, annotations)
    auc = roc_auc_score(labels, scores) if len(set(labels)) == 2 else 0.0
    with open(auc_output_path, 'w') as f:
        f.write(f"{auc:.4f}")
    print(f"AUC = {auc:.4f} over {len(annotations)} videos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_output", required=True)
    parser.add_argument("--auc_output", required=True)
    parser.add_argument("--annotation", required=True,
                        help="Temporal_Anomaly_Annotation_for_Testing_Videos.txt")
    args = parser.parse_args()
    main(args.model_output, args.auc_output, args.annotation)
