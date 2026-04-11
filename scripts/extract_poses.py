"""
scripts/extract_poses.py
Extracts pose keypoints from videos using MediaPipe Holistic.
Outputs .npy files with shape (T, 543) — full body + hands + face landmarks.

Usage:
    python scripts/extract_poses.py --input data/raw/include --output data/processed/include
    python scripts/extract_poses.py --input data/raw/wlasl   --output data/processed/wlasl
"""

import cv2
import mediapipe as mp
import numpy as np
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import multiprocessing as mul

# ── MediaPipe setup ──────────────────────────────────────────────────────────
mp_holistic = mp.solutions.holistic

# Landmark counts
N_POSE   = 33   # body
N_FACE   = 468  # face mesh
N_HAND   = 21   # per hand
N_TOTAL  = N_POSE + N_FACE + N_HAND * 2  # 543 total keypoints (x,y,z per point)


def extract_landmarks(results):
    """
    Flatten all MediaPipe landmarks into a single (543, 3) array.
    Zero-fills missing detections so shape is always consistent.
    """
    def get_lm(landmark_list, n):
        if landmark_list:
            return np.array([[lm.x, lm.y, lm.z] for lm in landmark_list.landmark])
        return np.zeros((n, 3))

    pose  = get_lm(results.pose_landmarks,       N_POSE)
    face  = get_lm(results.face_landmarks,        N_FACE)
    lhand = get_lm(results.left_hand_landmarks,   N_HAND)
    rhand = get_lm(results.right_hand_landmarks,  N_HAND)

    return np.concatenate([pose, face, lhand, rhand], axis=0)  # (543, 3)


def process_video(video_path: Path, output_path: Path, max_frames: int = 120):
    """
    Extract pose keypoints from a single video.
    Returns numpy array of shape (T, 543, 3), saved as .npy
    """
    if output_path.exists():
        return {"status": "skipped", "path": str(video_path)}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"status": "failed", "path": str(video_path)}

    frames_keypoints = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        frame_count = 0
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            # MediaPipe expects RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)

            keypoints = extract_landmarks(results)
            frames_keypoints.append(keypoints)
            frame_count += 1

    cap.release()

    if not frames_keypoints:
        return {"status": "empty", "path": str(video_path)}

    sequence = np.array(frames_keypoints)  # (T, 543, 3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, sequence)

    return {"status": "ok", "path": str(video_path), "frames": len(frames_keypoints)}


def process_dataset(input_dir: Path, output_dir: Path, dataset_format: str = "auto"):
    """
    Walk input_dir, find all videos, extract poses, save to output_dir
    preserving the folder structure (class/video.mp4 → class/video.npy)
    """
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    videos = [p for p in input_dir.rglob("*") if p.suffix.lower() in video_exts]

    print(f"\n🎬 Found {len(videos)} videos in {input_dir}")
    print(f"📁 Saving keypoints to {output_dir}\n")

    stats = {"ok": 0, "skipped": 0, "failed": 0, "empty": 0}
    label_map = {}

    for video_path in tqdm(videos, desc="Extracting poses", unit="video"):
        # Preserve relative structure
        rel = video_path.relative_to(input_dir)
        output_path = output_dir / rel.with_suffix(".npy")

        # Build label map from folder names
        parts = rel.parts
        if len(parts) >= 2:
            label = parts[0]  # folder name = class label
            label_map[video_path.stem] = label

        result = process_video(video_path, output_path)
        stats[result["status"]] += 1

    # Save label map
    label_map_path = output_dir / "label_map.json"
    with open(label_map_path, "w") as f:
        json.dump(label_map, f, indent=2)

    # Save class index
    classes = sorted(set(label_map.values()))
    class_idx = {cls: i for i, cls in enumerate(classes)}
    class_idx_path = output_dir / "class_index.json"
    with open(class_idx_path, "w") as f:
        json.dump(class_idx, f, indent=2)

    print(f"\n✅ Extraction complete!")
    print(f"   OK      : {stats['ok']}")
    print(f"   Skipped : {stats['skipped']}")
    print(f"   Failed  : {stats['failed']}")
    print(f"   Empty   : {stats['empty']}")
    print(f"   Classes : {len(classes)}")
    print(f"   Label map → {label_map_path}")
    print(f"   Class index → {class_idx_path}")


def visualize_pose(npy_path: Path, frame_idx: int = 0):
    """Debug: visualize one frame of extracted keypoints."""
    import matplotlib.pyplot as plt

    seq = np.load(npy_path)  # (T, 543, 3)
    frame = seq[frame_idx]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    titles = ["Body pose (33)", "Left hand (21)", "Right hand (21)"]
    slices = [slice(0, 33), slice(501, 522), slice(522, 543)]

    for ax, title, sl in zip(axes, titles, slices):
        pts = frame[sl]
        ax.scatter(pts[:, 0], -pts[:, 1], s=20, c='blue')
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_ylim(-1, 0)
        ax.set_aspect('equal')
        ax.axis('off')

    plt.suptitle(f"Frame {frame_idx} — {npy_path.name}")
    plt.tight_layout()
    plt.savefig(npy_path.with_suffix('.png'))
    print(f"Saved visualization → {npy_path.with_suffix('.png')}")


def main():
    parser = argparse.ArgumentParser(description="Synaptix-Kinesis Pose Extractor")
    parser.add_argument("--input",  required=True,  help="Input video folder")
    parser.add_argument("--output", required=True,  help="Output keypoint folder")
    parser.add_argument("--max_frames", type=int, default=120, help="Max frames per video")
    parser.add_argument("--visualize", help="Path to a .npy file to visualize")
    args = parser.parse_args()

    if args.visualize:
        visualize_pose(Path(args.visualize))
        return

    process_dataset(
        input_dir=Path(args.input),
        output_dir=Path(args.output),
    )


if __name__ == "__main__":
    main()
