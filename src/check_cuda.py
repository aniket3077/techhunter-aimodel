import argparse
import sys
import time

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check whether CUDA is working correctly.")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index to test.")
    parser.add_argument("--mat-size", type=int, default=2048, help="Matrix size for GEMM test.")
    parser.add_argument("--iters", type=int, default=50, help="Iterations for timing tests.")
    return parser.parse_args()


def run_matmul_test(device: torch.device, n: int, iters: int) -> float:
    a = torch.randn((n, n), device=device)
    b = torch.randn((n, n), device=device)

    # Warmup
    for _ in range(5):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize(device)

    start = time.perf_counter()
    for _ in range(iters):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return elapsed / max(iters, 1)


def run_conv3d_test(device: torch.device, iters: int) -> float:
    x = torch.randn((4, 3, 16, 112, 112), device=device)
    conv = torch.nn.Conv3d(3, 32, kernel_size=3, padding=1).to(device)

    # Warmup
    for _ in range(5):
        _ = conv(x)
    torch.cuda.synchronize(device)

    start = time.perf_counter()
    for _ in range(iters):
        _ = conv(x)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return elapsed / max(iters, 1)


def main() -> int:
    args = parse_args()

    print("=== CUDA Health Check ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Built with CUDA: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("RESULT: FAIL - CUDA is not available to PyTorch.")
        return 1

    count = torch.cuda.device_count()
    print(f"CUDA device count: {count}")

    if args.device < 0 or args.device >= count:
        print(f"RESULT: FAIL - Invalid device index {args.device}. Available: 0..{count-1}")
        return 1

    device = torch.device(f"cuda:{args.device}")
    props = torch.cuda.get_device_properties(device)
    print(f"Using device: {args.device} -> {props.name}")
    print(f"Compute capability: {props.major}.{props.minor}")
    print(f"Total VRAM (GB): {props.total_memory / (1024**3):.2f}")
    print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")

    # Basic allocation test
    try:
        t = torch.randn((1024, 1024), device=device)
        _ = t.mean().item()
    except Exception as exc:
        print(f"RESULT: FAIL - CUDA allocation/compute failed: {exc}")
        return 1

    # Performance sanity tests
    try:
        matmul_time = run_matmul_test(device, n=args.mat_size, iters=args.iters)
        conv3d_time = run_conv3d_test(device, iters=max(10, args.iters // 2))

        print(f"Avg matmul time ({args.mat_size}x{args.mat_size}): {matmul_time * 1000:.2f} ms")
        print(f"Avg Conv3D time (batch=4, T=16, 112x112): {conv3d_time * 1000:.2f} ms")
        print("RESULT: PASS - CUDA core compute is working.")
        return 0
    except Exception as exc:
        print(f"RESULT: FAIL - CUDA kernel execution failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
