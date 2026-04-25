import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models.video import R3D_18_Weights, r3d_18

KINETICS_MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1)
KINETICS_STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune R3D-18 for accident severity.")
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=Path("processed_clips"),
        help="Folder with manifest_train.csv, manifest_val.csv, manifest_test.csv and cached clips.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs_r3d18"),
        help="Folder for checkpoints, logs, metrics, and confusion matrix images.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument(
        "--bootstrap-alpha",
        type=float,
        default=0.0,
        help="Blend hard labels with model predictions to reduce label-noise sensitivity.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--crop-size", type=int, default=112)
    parser.add_argument("--target-clip-len", type=int, default=16)
    parser.add_argument(
        "--num-eval-clips",
        type=int,
        default=3,
        help="Number of temporal/spatial views per video for validation/test.",
    )
    parser.add_argument("--temporal-jitter-prob", type=float, default=0.9)
    parser.add_argument("--max-frame-skip", type=int, default=2)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--motion-blur-prob", type=float, default=0.3)
    parser.add_argument("--weather-aug-prob", type=float, default=0.3)
    parser.add_argument("--random-erase-prob", type=float, default=0.2)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument(
        "--freeze-epochs",
        type=int,
        default=3,
        help="Epochs to train with frozen backbone (classifier head only).",
    )
    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        help="Use inverse-frequency class weights in CrossEntropy loss.",
    )
    parser.add_argument(
        "--balanced-sampler",
        action="store_true",
        help="Use WeightedRandomSampler for class balancing.",
    )
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Gradient clipping max norm. Set to 0 to disable.",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=2,
        help="DataLoader prefetch factor per worker.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Use torch.compile for faster training (PyTorch 2.x).",
    )
    parser.add_argument(
        "--amp-dtype",
        type=str,
        default="fp16",
        choices=["fp16", "bf16"],
        help="Autocast dtype used on CUDA.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume training from checkpoint.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=5,
        help="Save periodic checkpoint every N epochs. Set 0 to disable.",
    )
    parser.add_argument(
        "--max-load-retries",
        type=int,
        default=8,
        help="Retries for loading corrupted/missing cached clips.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class VideoClipDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        train: bool,
        crop_size: int = 112,
        target_clip_len: int = 16,
        num_eval_clips: int = 1,
        temporal_jitter_prob: float = 0.9,
        max_frame_skip: int = 2,
        noise_std: float = 0.02,
        motion_blur_prob: float = 0.3,
        weather_aug_prob: float = 0.3,
        random_erase_prob: float = 0.2,
        max_load_retries: int = 8,
    ) -> None:
        self.train = train
        self.crop_size = crop_size
        self.target_clip_len = max(1, target_clip_len)
        self.num_eval_clips = max(1, num_eval_clips)
        self.temporal_jitter_prob = temporal_jitter_prob
        self.max_frame_skip = max(1, max_frame_skip)
        self.noise_std = max(0.0, noise_std)
        self.motion_blur_prob = motion_blur_prob
        self.weather_aug_prob = weather_aug_prob
        self.random_erase_prob = random_erase_prob
        self.max_load_retries = max(1, max_load_retries)

        self.records: List[Tuple[Path, int, str]] = []

        with manifest_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                clip_path = Path(row["clip_path"])
                label = int(row["label"])
                label_name = row["label_name"]
                self.records.append((clip_path, label, label_name))

        if not self.records:
            raise RuntimeError(f"Manifest is empty: {manifest_path}")

        label_to_name = {}
        for _, label, label_name in self.records:
            label_to_name[label] = label_name
        self.class_names = [label_to_name[i] for i in sorted(label_to_name.keys())]
        self.labels = [label for _, label, _ in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def _temporal_resample(
        self,
        clip: torch.Tensor,
        target_len: int,
        start: Optional[int] = None,
        stride: int = 1,
    ) -> torch.Tensor:
        t = clip.shape[0]
        if t <= 0:
            raise ValueError("Clip has no frames.")

        if t >= (target_len * stride):
            if start is None:
                start = random.randint(0, t - target_len * stride)
            idx = start + torch.arange(target_len) * stride
            return clip[idx.long()]

        if start is None:
            start = 0
        end = min(start + target_len * stride - 1, t - 1)
        idx = torch.linspace(start, end, steps=target_len).round().long().clamp(0, t - 1)
        return clip[idx]

    def _temporal_train_aug(self, clip: torch.Tensor) -> torch.Tensor:
        if clip.shape[0] > self.target_clip_len and random.random() < self.temporal_jitter_prob:
            min_window = max(self.target_clip_len, int(clip.shape[0] * 0.6))
            window_len = random.randint(min_window, clip.shape[0])
            window_start = random.randint(0, clip.shape[0] - window_len)
            clip = clip[window_start : window_start + window_len]

        stride = 1
        if random.random() < self.temporal_jitter_prob:
            stride = random.randint(1, self.max_frame_skip)
        return self._temporal_resample(clip, target_len=self.target_clip_len, stride=stride)

    def _spatial_crop(self, clip: torch.Tensor, top: int, left: int) -> torch.Tensor:
        _, _, h, w = clip.shape
        crop_h = min(self.crop_size, h)
        crop_w = min(self.crop_size, w)
        top = max(0, min(top, h - crop_h))
        left = max(0, min(left, w - crop_w))

        clip = clip[:, :, top : top + crop_h, left : left + crop_w]
        if crop_h != self.crop_size or crop_w != self.crop_size:
            clip = F.interpolate(
                clip,
                size=(self.crop_size, self.crop_size),
                mode="bilinear",
                align_corners=False,
            )
        return clip

    def _random_resized_crop(self, clip: torch.Tensor) -> torch.Tensor:
        _, _, h, w = clip.shape

        scale = random.uniform(0.7, 1.0)
        crop_h = max(int(h * scale), self.crop_size)
        crop_w = max(int(w * scale), self.crop_size)

        crop_h = min(crop_h, h)
        crop_w = min(crop_w, w)

        top = random.randint(0, h - crop_h) if h > crop_h else 0
        left = random.randint(0, w - crop_w) if w > crop_w else 0

        clip = clip[:, :, top : top + crop_h, left : left + crop_w]
        clip = F.interpolate(
            clip,
            size=(self.crop_size, self.crop_size),
            mode="bilinear",
            align_corners=False,
        )
        return clip

    def _color_jitter(self, clip: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.8:
            brightness = random.uniform(0.8, 1.2)
            clip = (clip * brightness).clamp(0.0, 1.0)

        if random.random() < 0.8:
            contrast = random.uniform(0.8, 1.2)
            mean = clip.mean(dim=(-2, -1), keepdim=True)
            clip = ((clip - mean) * contrast + mean).clamp(0.0, 1.0)

        return clip

    def _motion_blur(self, clip: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.motion_blur_prob:
            return clip
        t, c, h, w = clip.shape
        blurred = F.avg_pool2d(clip.reshape(t * c, 1, h, w), kernel_size=3, stride=1, padding=1)
        return blurred.reshape(t, c, h, w)

    def _weather_and_lighting_aug(self, clip: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.6:
            gamma = random.uniform(0.8, 1.2)
            clip = clip.clamp(1e-6, 1.0).pow(gamma)

        if random.random() < self.weather_aug_prob:
            fog_strength = random.uniform(0.05, 0.2)
            clip = clip * (1.0 - fog_strength) + fog_strength

            if random.random() < 0.5:
                t, _, h, w = clip.shape
                rain = torch.zeros((t, 1, h, w), dtype=clip.dtype)
                streak_count = max(1, w // 18)
                for _ in range(streak_count):
                    x = random.randint(0, w - 1)
                    rain[:, :, :, x : x + 1] = 1.0
                rain = F.avg_pool2d(rain, kernel_size=(9, 1), stride=1, padding=(4, 0))
                clip = clip + rain * random.uniform(0.03, 0.1)

        if self.noise_std > 0:
            clip = clip + torch.randn_like(clip) * self.noise_std

        return clip.clamp(0.0, 1.0)

    def _random_erase(self, clip: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.random_erase_prob:
            return clip
        _, _, h, w = clip.shape
        erase_h = max(1, int(h * random.uniform(0.1, 0.3)))
        erase_w = max(1, int(w * random.uniform(0.1, 0.3)))
        top = random.randint(0, max(0, h - erase_h))
        left = random.randint(0, max(0, w - erase_w))
        fill = float(clip.mean().item())
        clip[:, :, top : top + erase_h, left : left + erase_w] = fill
        return clip

    def _eval_clip_view(self, clip: torch.Tensor, view_idx: int) -> torch.Tensor:
        t, _, h, w = clip.shape
        target_t = self.target_clip_len
        max_start = max(0, t - target_t)
        if self.num_eval_clips > 1:
            frac = view_idx / max(self.num_eval_clips - 1, 1)
            start = int(round(max_start * frac))
        else:
            start = max_start // 2

        view = self._temporal_resample(clip, target_len=target_t, start=start, stride=1)

        crop_h = min(self.crop_size, h)
        crop_w = min(self.crop_size, w)
        positions = [
            ((h - crop_h) // 2, (w - crop_w) // 2),
            (0, 0),
            (0, max(0, w - crop_w)),
            (max(0, h - crop_h), 0),
            (max(0, h - crop_h), max(0, w - crop_w)),
        ]
        top, left = positions[view_idx % len(positions)]
        view = self._spatial_crop(view, top=top, left=left)

        if view_idx % 2 == 1:
            view = torch.flip(view, dims=[-1])
        return view

    def _load_clip_with_retry(self, idx: int) -> Tuple[torch.Tensor, int]:
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_load_retries):
            sample_idx = idx if attempt == 0 else random.randint(0, len(self.records) - 1)
            clip_path, label, _ = self.records[sample_idx]
            try:
                if not clip_path.exists():
                    raise FileNotFoundError(f"Missing cached clip: {clip_path}")
                clip = torch.load(clip_path, map_location="cpu")
                if not isinstance(clip, torch.Tensor) or clip.ndim != 4:
                    raise ValueError(f"Invalid clip tensor at {clip_path}")
                if clip.dtype != torch.float32:
                    clip = clip.float() / 255.0
                return clip.clamp(0.0, 1.0), label
            except Exception as exc:
                last_exc = exc

        raise RuntimeError(f"Failed to load clip after retries: {last_exc}")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        clip, label = self._load_clip_with_retry(idx)

        if self.train:
            clip = self._temporal_train_aug(clip)
            clip = self._random_resized_crop(clip)
            if random.random() < 0.5:
                clip = torch.flip(clip, dims=[-1])
            clip = self._color_jitter(clip)
            clip = self._motion_blur(clip)
            clip = self._weather_and_lighting_aug(clip)
            clip = self._random_erase(clip)

            clip = (clip - KINETICS_MEAN) / KINETICS_STD
            clip = clip.permute(1, 0, 2, 3).contiguous()  # [C, T, H, W]
            return clip, torch.tensor(label, dtype=torch.long)

        views: List[torch.Tensor] = []
        for view_idx in range(self.num_eval_clips):
            view = self._eval_clip_view(clip, view_idx)
            view = (view - KINETICS_MEAN) / KINETICS_STD
            views.append(view.permute(1, 0, 2, 3).contiguous())

        if self.num_eval_clips == 1:
            return views[0], torch.tensor(label, dtype=torch.long)

        stacked = torch.stack(views, dim=0)  # [N, C, T, H, W]
        return stacked, torch.tensor(label, dtype=torch.long)


def update_confusion_matrix(
    cm: torch.Tensor,
    targets: torch.Tensor,
    preds: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    flat = targets * num_classes + preds
    bins = torch.bincount(flat, minlength=num_classes * num_classes)
    return cm + bins.reshape(num_classes, num_classes).cpu()


def compute_classification_metrics(
    cm: torch.Tensor,
    class_names: Sequence[str],
) -> Dict[str, object]:
    cm_float = cm.float()
    tp = cm_float.diag()
    support = cm_float.sum(dim=1)
    predicted = cm_float.sum(dim=0)

    precision = tp / predicted.clamp(min=1.0)
    recall = tp / support.clamp(min=1.0)
    f1 = 2.0 * precision * recall / (precision + recall).clamp(min=1e-8)
    per_class_acc = recall

    total = cm_float.sum().clamp(min=1.0)
    acc = tp.sum() / total
    macro_precision = precision.mean()
    macro_recall = recall.mean()
    macro_f1 = f1.mean()
    weighted_f1 = (f1 * support).sum() / support.sum().clamp(min=1.0)

    per_class: Dict[str, Dict[str, float]] = {}
    for idx, class_name in enumerate(class_names):
        per_class[class_name] = {
            "support": float(support[idx].item()),
            "precision": float(precision[idx].item()),
            "recall": float(recall[idx].item()),
            "f1": float(f1[idx].item()),
            "accuracy": float(per_class_acc[idx].item()),
        }

    return {
        "accuracy": float(acc.item()),
        "macro_precision": float(macro_precision.item()),
        "macro_recall": float(macro_recall.item()),
        "macro_f1": float(macro_f1.item()),
        "weighted_f1": float(weighted_f1.item()),
        "per_class": per_class,
    }


def print_metrics_report(metrics: Dict[str, object], title: str) -> None:
    print(title)
    print(
        "  "
        f"acc={metrics['accuracy']:.4f} "
        f"macro_precision={metrics['macro_precision']:.4f} "
        f"macro_recall={metrics['macro_recall']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} "
        f"weighted_f1={metrics['weighted_f1']:.4f}"
    )

    per_class = metrics["per_class"]
    assert isinstance(per_class, dict)
    for class_name, stats in per_class.items():
        assert isinstance(stats, dict)
        print(
            f"  {class_name:<12} "
            f"support={int(round(float(stats['support']))):>4d} "
            f"acc={float(stats['accuracy']):.4f} "
            f"precision={float(stats['precision']):.4f} "
            f"recall={float(stats['recall']):.4f} "
            f"f1={float(stats['f1']):.4f}"
        )


def save_confusion_matrix(
    cm: torch.Tensor,
    class_names: Sequence[str],
    out_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm.numpy(), interpolation="nearest", cmap="Blues")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")

    threshold = cm.max().item() / 2.0 if cm.numel() else 0.0
    for i in range(cm.size(0)):
        for j in range(cm.size(1)):
            value = int(cm[i, j].item())
            color = "white" if value > threshold else "black"
            ax.text(j, i, str(value), ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def build_warmup_cosine_scheduler(
    optimizer: AdamW,
    epochs: int,
    warmup_epochs: int,
) -> LambdaLR:
    total_epochs = max(epochs, 1)
    warmup_epochs = max(0, min(warmup_epochs, total_epochs - 1))

    def lr_lambda(epoch_idx: int) -> float:
        epoch = epoch_idx + 1
        if warmup_epochs > 0 and epoch <= warmup_epochs:
            return epoch / warmup_epochs

        progress_denom = max(total_epochs - warmup_epochs, 1)
        progress = (epoch - warmup_epochs) / progress_denom
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(0.05, cosine)

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def set_backbone_frozen(model: nn.Module, frozen: bool) -> None:
    for name, parameter in model.named_parameters():
        if name.startswith("fc"):
            parameter.requires_grad = True
        else:
            parameter.requires_grad = not frozen


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: AdamW,
    scheduler: LambdaLR,
    scaler: GradScaler,
    epoch: int,
    best_val_acc: float,
    history: List[Dict[str, object]],
    class_names: Sequence[str],
    args: argparse.Namespace,
    no_improve_epochs: int,
) -> None:
    safe_args = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
    }

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "class_names": list(class_names),
            "best_val_acc": best_val_acc,
            "history": history,
            "epoch": epoch,
            "args": safe_args,
            "no_improve_epochs": no_improve_epochs,
        },
        path,
    )


def append_jsonl(path: Path, row: Dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[AdamW],
    scaler: Optional[GradScaler],
    device: torch.device,
    num_classes: int,
    train: bool,
    grad_clip: float = 0.0,
    grad_accum_steps: int = 1,
    bootstrap_alpha: float = 0.0,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[float, float, torch.Tensor, float, float]:
    if train:
        model.train()
    else:
        model.eval()

    start_time = time.perf_counter()
    total_loss = 0.0
    total_samples = 0
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    if train:
        if optimizer is None or scaler is None:
            raise RuntimeError("Optimizer and scaler are required in train mode.")
        optimizer.zero_grad(set_to_none=True)

    num_steps = len(loader)

    for step_idx, (clips, labels) in enumerate(loader):
        if clips.ndim == 5:
            clips = clips.to(device, non_blocking=True).contiguous(
                memory_format=torch.channels_last_3d
            )
        else:
            clips = clips.to(device, non_blocking=True).contiguous()
        labels = labels.to(device=device, non_blocking=True)

        grad_ctx = torch.enable_grad() if train else torch.inference_mode()
        with grad_ctx:
            with autocast(enabled=(device.type == "cuda"), dtype=amp_dtype):
                if clips.ndim == 6:
                    batch_size, n_clips, c, t, h, w = clips.shape
                    flat = clips.reshape(batch_size * n_clips, c, t, h, w)
                    flat = flat.contiguous(memory_format=torch.channels_last_3d)
                    logits = model(flat)
                    logits = logits.reshape(batch_size, n_clips, -1).mean(dim=1)
                else:
                    logits = model(clips)

                ce_loss = criterion(logits, labels)
                if train and bootstrap_alpha > 0.0:
                    with torch.no_grad():
                        probs = torch.softmax(logits, dim=1)
                        hard = F.one_hot(labels, num_classes=num_classes).float()
                        soft_targets = (1.0 - bootstrap_alpha) * hard + bootstrap_alpha * probs
                    log_probs = torch.log_softmax(logits, dim=1)
                    loss = -(soft_targets * log_probs).sum(dim=1).mean()
                else:
                    loss = ce_loss

        loss_for_stats = float(loss.item())

        if train:
            loss_for_backward = loss / max(grad_accum_steps, 1)
            scaler.scale(loss_for_backward).backward()
            should_step = ((step_idx + 1) % max(grad_accum_steps, 1) == 0) or (step_idx + 1 == num_steps)
            if should_step:
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        preds = torch.argmax(logits, dim=1)
        cm = update_confusion_matrix(cm, labels, preds, num_classes)

        batch_size = labels.size(0)
        total_loss += loss_for_stats * batch_size
        total_samples += batch_size

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = cm.diag().sum().item() / max(cm.sum().item(), 1)
    elapsed = time.perf_counter() - start_time
    samples_per_sec = total_samples / max(elapsed, 1e-8)
    return avg_loss, accuracy, cm, elapsed, samples_per_sec


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    drop_last: bool,
    prefetch_factor: int,
    sampler: Optional[WeightedRandomSampler] = None,
) -> DataLoader:
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": (shuffle and sampler is None),
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": (num_workers > 0),
        "drop_last": drop_last,
        "sampler": sampler,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor

    return DataLoader(**loader_kwargs)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.grad_accum_steps < 1:
        raise ValueError("--grad-accum-steps must be >= 1")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    processed_root = args.processed_root
    train_manifest = processed_root / "manifest_train.csv"
    val_manifest = processed_root / "manifest_val.csv"
    test_manifest = processed_root / "manifest_test.csv"

    for manifest in [train_manifest, val_manifest, test_manifest]:
        if not manifest.exists():
            raise FileNotFoundError(
                f"Missing manifest: {manifest}. Run preprocess_clips.py first."
            )

    train_ds = VideoClipDataset(
        train_manifest,
        train=True,
        crop_size=args.crop_size,
        target_clip_len=args.target_clip_len,
        temporal_jitter_prob=args.temporal_jitter_prob,
        max_frame_skip=args.max_frame_skip,
        noise_std=args.noise_std,
        motion_blur_prob=args.motion_blur_prob,
        weather_aug_prob=args.weather_aug_prob,
        random_erase_prob=args.random_erase_prob,
        max_load_retries=args.max_load_retries,
    )
    val_ds = VideoClipDataset(
        val_manifest,
        train=False,
        crop_size=args.crop_size,
        target_clip_len=args.target_clip_len,
        num_eval_clips=args.num_eval_clips,
        max_load_retries=args.max_load_retries,
    )
    test_ds = VideoClipDataset(
        test_manifest,
        train=False,
        crop_size=args.crop_size,
        target_clip_len=args.target_clip_len,
        num_eval_clips=args.num_eval_clips,
        max_load_retries=args.max_load_retries,
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"Classes: {class_names}")

    class_counts = torch.bincount(torch.tensor(train_ds.labels), minlength=num_classes).float()
    class_weights_cpu = class_counts.sum() / class_counts.clamp(min=1.0)
    class_weights_cpu = class_weights_cpu / class_weights_cpu.mean().clamp(min=1e-8)
    print(f"Train class counts: {class_counts.tolist()}")
    print(f"Class weights (normalized): {[round(x, 4) for x in class_weights_cpu.tolist()]}")

    train_sampler: Optional[WeightedRandomSampler] = None
    if args.balanced_sampler:
        sample_weights = class_weights_cpu[torch.tensor(train_ds.labels)]
        train_sampler = WeightedRandomSampler(
            weights=sample_weights.double(),
            num_samples=len(sample_weights),
            replacement=True,
        )
        print("Using WeightedRandomSampler for class balancing.")

    pin_memory = device.type == "cuda"
    train_loader = build_dataloader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        prefetch_factor=args.prefetch_factor,
        sampler=train_sampler,
    )
    val_loader = build_dataloader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        prefetch_factor=args.prefetch_factor,
    )
    test_loader = build_dataloader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        prefetch_factor=args.prefetch_factor,
    )

    weights = R3D_18_Weights.KINETICS400_V1
    model = r3d_18(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(p=args.dropout),
        nn.Linear(model.fc.in_features, num_classes),
    )
    model = model.to(device)
    model = model.to(memory_format=torch.channels_last_3d)

    criterion_weight = class_weights_cpu.to(device) if args.use_class_weights else None
    criterion = nn.CrossEntropyLoss(
        weight=criterion_weight,
        label_smoothing=args.label_smoothing,
    )
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
    )
    scaler = GradScaler(enabled=(device.type == "cuda"))

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = -1.0
    start_epoch = 1
    no_improve_epochs = 0
    history: List[Dict[str, object]] = []

    if args.resume is not None:
        if not args.resume.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler_state = ckpt.get("scheduler_state_dict")
        if scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        best_val_acc = float(ckpt.get("best_val_acc", best_val_acc))
        no_improve_epochs = int(ckpt.get("no_improve_epochs", no_improve_epochs))
        history = list(ckpt.get("history", history))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"Resumed from checkpoint: {args.resume}")

    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    best_ckpt_path = output_dir / "best_r3d18.pt"
    last_ckpt_path = output_dir / "last_r3d18.pt"
    log_jsonl = output_dir / "train_log.jsonl"
    if log_jsonl.exists() and args.resume is None:
        log_jsonl.unlink()

    amp_dtype = torch.float16 if args.amp_dtype == "fp16" else torch.bfloat16
    early_stopped = False
    train_start = time.perf_counter()
    backbone_frozen: Optional[bool] = None

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        should_freeze = epoch <= args.freeze_epochs
        if backbone_frozen is None or backbone_frozen != should_freeze:
            backbone_frozen = should_freeze
            set_backbone_frozen(model, frozen=backbone_frozen)
            stage = "frozen-backbone" if backbone_frozen else "full-finetune"
            print(f"Training stage switched to: {stage}")

        train_loss, train_acc, _, train_time, train_sps = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device=device, num_classes=num_classes,
            train=True,
            grad_clip=args.grad_clip,
            grad_accum_steps=args.grad_accum_steps,
            bootstrap_alpha=args.bootstrap_alpha,
            amp_dtype=amp_dtype,
        )

        val_loss, val_acc, val_cm, val_time, val_sps = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer=None,
            scaler=None,
            device=device, num_classes=num_classes,
            train=False,
            grad_accum_steps=1,
            bootstrap_alpha=0.0,
            amp_dtype=amp_dtype,
        )

        scheduler.step()

        epoch_time = time.perf_counter() - epoch_start
        remaining_epochs = max(args.epochs - epoch, 0)
        eta_sec = remaining_epochs * epoch_time
        current_lr = optimizer.param_groups[0]["lr"]
        peak_gpu_mem_gb = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"train_time={train_time:.1f}s val_time={val_time:.1f}s epoch_time={epoch_time:.1f}s | "
            f"train_sps={train_sps:.1f} val_sps={val_sps:.1f} | "
            f"lr={current_lr:.6f} eta={eta_sec/60:.1f}m | "
            f"gpu_peak_mem={peak_gpu_mem_gb:.2f}GB | "
            f"eval_clips={args.num_eval_clips} accum={args.grad_accum_steps}"
        )

        val_report = compute_classification_metrics(val_cm, class_names)
        print_metrics_report(val_report, title="Validation metrics:")

        epoch_record: Dict[str, object] = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": float(val_report["macro_f1"]),
            "val_macro_precision": float(val_report["macro_precision"]),
            "val_macro_recall": float(val_report["macro_recall"]),
            "val_weighted_f1": float(val_report["weighted_f1"]),
            "train_time_sec": train_time,
            "val_time_sec": val_time,
            "epoch_time_sec": epoch_time,
            "train_samples_per_sec": train_sps,
            "val_samples_per_sec": val_sps,
            "learning_rate": current_lr,
            "eta_sec": eta_sec,
            "gpu_peak_mem_gb": peak_gpu_mem_gb,
            "backbone_frozen": bool(backbone_frozen),
            "num_eval_clips": args.num_eval_clips,
            "grad_accum_steps": args.grad_accum_steps,
            "val_per_class": val_report["per_class"],
        }

        history.append(epoch_record)
        append_jsonl(log_jsonl, epoch_record)

        save_checkpoint(
            last_ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_val_acc=best_val_acc,
            history=history,
            class_names=class_names,
            args=args,
            no_improve_epochs=no_improve_epochs,
        )

        if args.save_every > 0 and (epoch % args.save_every == 0):
            periodic_path = output_dir / f"epoch_{epoch:03d}.pt"
            save_checkpoint(
                periodic_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_val_acc=best_val_acc,
                history=history,
                class_names=class_names,
                args=args,
                no_improve_epochs=no_improve_epochs,
            )

        if val_acc > (best_val_acc + args.early_stop_min_delta):
            best_val_acc = val_acc
            no_improve_epochs = 0

            save_checkpoint(
                best_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_val_acc=best_val_acc,
                history=history,
                class_names=class_names,
                args=args,
                no_improve_epochs=no_improve_epochs,
            )
            save_confusion_matrix(
                val_cm,
                class_names,
                output_dir / "best_val_confusion_matrix.png",
                title=f"Validation Confusion Matrix (epoch {epoch})",
            )
            with (output_dir / "best_val_classification_report.json").open(
                "w", encoding="utf-8"
            ) as f:
                json.dump(val_report, f, indent=2)
            print(f"Saved best checkpoint to {best_ckpt_path}")
        else:
            no_improve_epochs += 1

        if args.early_stop_patience > 0 and no_improve_epochs >= args.early_stop_patience:
            early_stopped = True
            print(
                f"Early stopping triggered at epoch {epoch}. "
                f"No validation accuracy improvement for {no_improve_epochs} epoch(s)."
            )
            break

    total_train_time = time.perf_counter() - train_start
    print(f"Total training time: {total_train_time/60:.2f} minutes")

    eval_ckpt_path = best_ckpt_path if best_ckpt_path.exists() else last_ckpt_path
    checkpoint = torch.load(eval_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc, test_cm, test_time, test_sps = run_epoch(
        model,
        test_loader,
        criterion,
        optimizer=None,
        scaler=None,
        device=device,
        num_classes=num_classes,
        train=False,
        grad_accum_steps=1,
        bootstrap_alpha=0.0,
        amp_dtype=amp_dtype,
    )
    total_pipeline_time = time.perf_counter() - train_start

    save_confusion_matrix(
        test_cm,
        class_names,
        output_dir / "test_confusion_matrix.png",
        title="Test Confusion Matrix",
    )

    test_report = compute_classification_metrics(test_cm, class_names)
    print_metrics_report(test_report, title="Test metrics:")

    with (output_dir / "test_classification_report.json").open("w", encoding="utf-8") as f:
        json.dump(test_report, f, indent=2)

    metrics = {
        "best_val_acc": best_val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "test_macro_precision": test_report["macro_precision"],
        "test_macro_recall": test_report["macro_recall"],
        "test_macro_f1": test_report["macro_f1"],
        "test_weighted_f1": test_report["weighted_f1"],
        "test_per_class": test_report["per_class"],
        "total_training_time_sec": total_train_time,
        "total_pipeline_time_sec": total_pipeline_time,
        "test_eval_time_sec": test_time,
        "test_samples_per_sec": test_sps,
        "epochs_ran": len(history),
        "early_stopped": early_stopped,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta": args.early_stop_min_delta,
        "class_names": class_names,
        "history": history,
    }
    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test eval time: {test_time:.2f}s")
    print(f"End-to-end runtime (train + test): {total_pipeline_time/60:.2f} minutes")
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved detailed epoch logs to {log_jsonl}")


if __name__ == "__main__":
    main()



