import argparse
from collections import deque
from pathlib import Path
from typing import Deque, List

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models.video import r3d_18

KINETICS_MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32).reshape(1, 1, 3)
KINETICS_STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32).reshape(1, 1, 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time CCTV inference using trained R3D-18.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index (e.g., 0) or video file path.",
    )
    parser.add_argument("--clip-len", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=112)
    parser.add_argument("--stride", type=int, default=4, help="Predict every N frames.")
    return parser.parse_args()


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, List[str]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint["class_names"]

    model = r3d_18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names


def preprocess_frame(frame_bgr: np.ndarray, img_size: int) -> np.ndarray:
    frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_AREA)
    frame = frame.astype(np.float32) / 255.0
    frame = (frame - KINETICS_MEAN) / KINETICS_STD
    return frame


def build_input_clip(frames: Deque[np.ndarray]) -> torch.Tensor:
    clip = np.stack(list(frames), axis=0)  # [T, H, W, C]
    clip = np.transpose(clip, (3, 0, 1, 2))  # [C, T, H, W]
    clip = np.expand_dims(clip, axis=0)  # [1, C, T, H, W]
    return torch.from_numpy(clip).float()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, class_names = load_model(args.checkpoint, device)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    frame_buffer: Deque[np.ndarray] = deque(maxlen=args.clip_len)
    frame_count = 0
    label_text = "Waiting for 16 frames..."

    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            processed = preprocess_frame(frame, args.img_size)
            frame_buffer.append(processed)
            frame_count += 1

            if len(frame_buffer) == args.clip_len and frame_count % args.stride == 0:
                clip = build_input_clip(frame_buffer).to(device)
                logits = model(clip)
                probs = torch.softmax(logits, dim=1)[0]
                pred_idx = int(torch.argmax(probs).item())
                confidence = float(probs[pred_idx].item())
                label_text = f"{class_names[pred_idx]} ({confidence * 100:.1f}%)"

            cv2.putText(
                frame,
                label_text,
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("CCTV Accident Severity", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
