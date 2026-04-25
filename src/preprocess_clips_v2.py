import argparse
import csv
from pathlib import Path
from typing import Iterable, List, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm
import av

def read_video(path, start_pts=0, end_pts=None, pts_unit='pts'):
    container = av.open(path)
    frames = []
    for frame in container.decode(video=0):
        frames.append(torch.from_numpy(frame.to_rgb().to_ndarray()))
    container.close()
    video = torch.stack(frames)
    return video, None, {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess videos into fixed-length clips for R3D-18 training."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("Balanced Accident Video Dataset"),
        help="Dataset root containing train/val/test folders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("processed_clips"),
        help="Output root for cached clips and CSV manifests.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="train,val,test",
        help="Comma separated split names to preprocess.",
    )
    parser.add_argument(
        "--classes",
        type=str,
        default="major,minor,moderate",
        help="Comma separated class names.",
    )
    parser.add_argument(
        "--clip-len",
        type=int,
        default=16,
        help="Frames per clip.",
    )
    parser.add_argument(
        "--resize",
        type=int,
        default=128,
        help="Spatial resize target (square).",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        default=".mp4,.avi,.mov,.mkv",
        help="Comma separated video extensions.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing cached clips.",
    )
    return parser.parse_args()


def sample_indices(num_frames: int, clip_len: int) -> torch.Tensor:
    if num_frames <= 0:
        raise ValueError("Video has no frames.")
    if num_frames >= clip_len:
        return torch.linspace(0, num_frames - 1, steps=clip_len).long()
    # Pad short videos by repeating nearest frame indices.
    return torch.linspace(0, num_frames - 1, steps=clip_len).round().long()


def list_videos(class_dir: Path, extensions: Iterable[str]) -> List[Path]:
    videos: List[Path] = []
    for ext in extensions:
        videos.extend(class_dir.rglob(f"*{ext}"))
    return sorted(videos)


def process_video(video_path: Path, clip_len: int, resize: int) -> torch.Tensor:
    frames, _, _ = read_video(str(video_path), pts_unit="sec")  # [T, H, W, C]
    if frames.ndim != 4:
        raise ValueError(f"Unexpected frame tensor shape: {tuple(frames.shape)}")

    frame_indices = sample_indices(frames.shape[0], clip_len)
    clip = frames[frame_indices]  # [T, H, W, C], uint8
    clip = clip.permute(0, 3, 1, 2).float() / 255.0  # [T, C, H, W]

    clip = F.interpolate(
        clip,
        size=(resize, resize),
        mode="bilinear",
        align_corners=False,
    )
    clip = (clip.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
    return clip


def main() -> None:
    args = parse_args()

    data_root = args.data_root
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    class_names = [c.strip() for c in args.classes.split(",") if c.strip()]
    extensions = [e.strip().lower() for e in args.extensions.split(",") if e.strip()]

    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")

    for split in splits:
        split_rows: List[Tuple[str, int, str, str]] = []
        print(f"\nProcessing split: {split}")

        for label_idx, class_name in enumerate(class_names):
            class_input_dir = data_root / split / class_name
            if not class_input_dir.exists():
                print(f"Skipping missing class folder: {class_input_dir}")
                continue

            videos = list_videos(class_input_dir, extensions)
            class_output_dir = output_root / split / class_name
            class_output_dir.mkdir(parents=True, exist_ok=True)

            for video_path in tqdm(videos, desc=f"{split}/{class_name}", leave=False):
                rel_name = video_path.stem + ".pt"
                clip_path = class_output_dir / rel_name

                if clip_path.exists() and not args.overwrite:
                    split_rows.append(
                        (
                            str(clip_path.as_posix()),
                            label_idx,
                            class_name,
                            str(video_path.as_posix()),
                        )
                    )
                    continue

                try:
                    clip = process_video(video_path, args.clip_len, args.resize)
                    torch.save(clip, clip_path)
                    split_rows.append(
                        (
                            str(clip_path.as_posix()),
                            label_idx,
                            class_name,
                            str(video_path.as_posix()),
                        )
                    )
                except Exception as exc:
                    print(f"Failed: {video_path} ({exc})")

        manifest_path = output_root / f"manifest_{split}.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["clip_path", "label", "label_name", "source_video"])
            writer.writerows(split_rows)

        print(f"Saved {len(split_rows)} clips for split '{split}' to {manifest_path}")


if __name__ == "__main__":
    main()

