# CCTV Accident Severity Prediction with R3D-18 (PyTorch + CUDA)

This project trains a 3D CNN (R3D-18 pretrained on Kinetics-400) to classify accident severity into:
- major
- minor
- moderate

Dataset structure expected:

```text
Balanced Accident Video Dataset/
  train/{major,minor,moderate}
  val/{major,minor,moderate}
  test/{major,minor,moderate}
```

## 1) Environment setup (CUDA)

1. Install CUDA-enabled PyTorch matching your GPU driver and CUDA runtime.
2. Install remaining dependencies:

```powershell
pip install -r requirements.txt
```

Quick CUDA check:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 2) Preprocess videos into fixed clips (16 frames)

This script does:
- Uniform temporal sampling to 16 frames per video
- Spatial resize to 128x128
- Saves cached clips as .pt tensors
- Writes split manifests for DataLoader

Run:

```powershell
python src/preprocess_clips.py --data-root "../Balanced Accident Video Dataset" --output-root "processed_clips" --clip-len 16 --resize 128
```

Outputs:
- processed_clips/manifest_train.csv
- processed_clips/manifest_val.csv
- processed_clips/manifest_test.csv
- processed_clips/<split>/<class>/*.pt

## 3) Train and fine-tune pretrained R3D-18 on 3 classes

The trainer script:
- Loads `torchvision.models.video.r3d_18` with pretrained weights
- Replaces final FC layer for 3 classes with configurable dropout
- Supports stage-wise training: freeze backbone first, then full fine-tuning
- Uses mixed precision (AMP), AdamW, and warmup + cosine LR scheduler
- Uses CUDA and channels-last memory format for speed
- Adds gradient clipping, gradient accumulation, and DataLoader prefetch tuning
- Handles class imbalance with weighted loss and/or weighted sampler
- Applies stronger video augmentation: temporal jitter/skip, blur, noise, weather/lighting, random erasing
- Runs multi-clip validation/test inference and averages clip predictions
- Handles corrupted or missing cached clips safely with retry logic
- Supports early stopping using validation accuracy
- Prints per-epoch timing, throughput, ETA, learning rate, and peak GPU memory
- Reports macro precision/recall/F1, weighted F1, and per-class metrics
- Saves versioned checkpoints (`best`, `last`, and periodic `epoch_XXX.pt`) and supports resume

Run:

```powershell
python src/train_r3d18.py --processed-root "processed_clips" --output-dir "outputs_r3d18" --epochs 35 --batch-size 8 --num-workers 4 --lr 3e-4 --warmup-epochs 3 --freeze-epochs 3 --use-class-weights --balanced-sampler --num-eval-clips 3 --grad-accum-steps 2 --bootstrap-alpha 0.1 --prefetch-factor 2 --early-stop-patience 10 --early-stop-min-delta 0.001 --grad-clip 1.0 --save-every 5 --compile
```

Resume training from latest checkpoint:

```powershell
python src/train_r3d18.py --processed-root "processed_clips" --output-dir "outputs_r3d18" --resume "outputs_r3d18/last_r3d18.pt"
```

## 4) CUDA usage details

CUDA is automatically used when available:
- Model is moved to GPU with `.to("cuda")`
- Input tensors are moved to GPU each batch
- `torch.cuda.amp.autocast` + `GradScaler` accelerate training
- DataLoader uses `pin_memory=True` and worker processes

If CUDA is not available, script falls back to CPU.

## 5) Evaluate with richer metrics and confusion analysis

After training, the script automatically:
- Loads best checkpoint
- Evaluates on test split
- Prints test accuracy, macro precision/recall/F1, weighted F1, and per-class metrics
- Prints runtime info: train time per epoch, total training time, test evaluation time, end-to-end runtime
- Saves confusion matrix image and per-class confusion analysis JSON files
- Saves metrics JSON history and JSONL epoch logs for experiment tracking

Outputs in `outputs_r3d18/`:
- `best_r3d18.pt`
- `last_r3d18.pt`
- `epoch_XXX.pt` (periodic checkpoints)
- `best_val_confusion_matrix.png`
- `test_confusion_matrix.png`
- `best_val_classification_report.json`
- `test_classification_report.json`
- `train_log.jsonl`
- `metrics.json`

## 6) Performance optimization strategy

Already included:
- Temporal jitter with variable window start and frame skipping
- Random resized crop + horizontal flip + color jitter + blur + noise + weather + random erasing (train)
- Multi-clip temporal/spatial evaluation for more stable validation/test results
- AMP mixed precision
- Inference-mode validation/test to avoid gradient overhead
- TF32 acceleration on supported NVIDIA GPUs
- channels_last_3d memory format
- AdamW + warmup-cosine schedule
- Stage-wise fine-tuning (frozen backbone then full model)
- Gradient accumulation for effective larger batch size
- Early stopping with patience and minimum improvement threshold

Recommended tuning order:
1. Batch size: try 8, 12, 16 depending on GPU memory
2. Learning rate + warmup: try LR in {1e-4, 3e-4, 1e-3} and warmup 2-5 epochs
3. Imbalance strategy: enable `--use-class-weights` and/or `--balanced-sampler`
4. Multi-clip validation: try `--num-eval-clips` in {3, 5}
5. Noise robustness: tune `--bootstrap-alpha` in {0.0, 0.05, 0.1, 0.2}

## 7) Real-time CCTV inference demo

Use a webcam/CCTV RTSP stream or a video file with rolling 16-frame window:

```powershell
python src/realtime_inference.py --checkpoint outputs_r3d18/best_r3d18.pt --source 0 --clip-len 16 --img-size 112 --stride 4
```

Press `q` to exit.

## Notes for real deployment

- Keep the same preprocessing and normalization used in training.
- For low latency, use stride > 1 (for example 4 or 8) and resize input to 112.
- Exporting to TorchScript or ONNX can help deployment speed.
- For robust CCTV behavior, add night/rain/fog augmentations and camera viewpoint diversity.
