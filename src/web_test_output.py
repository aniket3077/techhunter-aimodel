import argparse
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from torch import nn
from torchvision.models.video import r3d_18

KINETICS_MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32).reshape(1, 1, 3)
KINETICS_STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32).reshape(1, 1, 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Web app for testing accident severity model output.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs_r3d18/best_r3d18.pt"),
        help="Path to trained checkpoint.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--clip-len", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=112)
    return parser.parse_args()


def load_model(checkpoint_path: Path, device: torch.device) -> Tuple[nn.Module, List[str]]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]

    model = r3d_18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(p=0.0),
        nn.Linear(model.fc.in_features, len(class_names)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names


def sample_clip_indices(total_frames: int, clip_len: int) -> np.ndarray:
    if total_frames <= 0:
        raise ValueError("Video has no frames.")
    if total_frames >= clip_len:
        return np.linspace(0, total_frames - 1, num=clip_len).round().astype(np.int64)
    return np.linspace(0, total_frames - 1, num=clip_len).round().astype(np.int64)


def preprocess_frame(frame_bgr: np.ndarray, img_size: int) -> np.ndarray:
    frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_AREA)
    frame = frame.astype(np.float32) / 255.0
    frame = (frame - KINETICS_MEAN) / KINETICS_STD
    return frame


def build_input_tensor(video_path: str, clip_len: int, img_size: int) -> torch.Tensor:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Unable to open uploaded video.")

    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError("Uploaded file contains no readable video frames.")

    indices = sample_clip_indices(len(frames), clip_len)
    clip_frames = [preprocess_frame(frames[i], img_size) for i in indices]

    clip = np.stack(clip_frames, axis=0)  # [T, H, W, C]
    clip = np.transpose(clip, (3, 0, 1, 2))  # [C, T, H, W]
    clip = np.expand_dims(clip, axis=0)  # [1, C, T, H, W]
    return torch.from_numpy(clip).float()


def make_app(args: argparse.Namespace) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent.parent / "web" / "templates"),
        static_folder=str(Path(__file__).parent.parent / "web" / "static"),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model, class_names = load_model(args.checkpoint, device)

    @app.get("/")
    def home() -> str:
        return render_template(
            "test_output.html",
            checkpoint=str(args.checkpoint.as_posix()),
            device=str(device),
            class_names=class_names,
            clip_len=args.clip_len,
            img_size=args.img_size,
        )

    @app.post("/predict")
    def predict() -> Tuple[Dict[str, object], int] | Tuple[object, int]:
        if "video" not in request.files:
            return jsonify({"error": "No video file uploaded."}), 400

        video_file = request.files["video"]
        if video_file.filename == "":
            return jsonify({"error": "Empty file name."}), 400

        suffix = Path(video_file.filename).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
            video_file.save(tmp_path)

        try:
            clip = build_input_tensor(tmp_path, args.clip_len, args.img_size).to(device)
            with torch.inference_mode():
                logits = model(clip)
                probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

            pred_idx = int(np.argmax(probs))
            payload = {
                "predicted_class": class_names[pred_idx],
                "confidence": float(probs[pred_idx]),
                "probabilities": {
                    class_names[i]: float(probs[i]) for i in range(len(class_names))
                },
            }
            return jsonify(payload), 200
        except Exception as exc:  # pragma: no cover
            return jsonify({"error": str(exc)}), 500
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    return app


def main() -> None:
    args = parse_args()
    app = make_app(args)
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
