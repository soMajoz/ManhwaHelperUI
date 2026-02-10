# -*- coding: utf-8 -*-
"""Сбор информации о железе для выбора зависимостей (CPU/GPU, CUDA). Только stdlib + nvidia-smi."""
import sys
import platform
import os
import subprocess

def main():
    print("=== Python ===")
    print(f"  {sys.executable}")
    print(f"  {sys.version}")
    print()

    print("=== OS ===")
    print(f"  {platform.system()} {platform.release()} {platform.machine()}")
    print()

    print("=== CPU ===")
    try:
        print(f"  {platform.processor() or 'N/A'}")
    except Exception as e:
        print(f"  Error: {e}")
    n = os.cpu_count() or 0
    print(f"  Logical CPUs: {n}")
    print()

    print("=== GPU (nvidia-smi) ===")
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10
        )
        if out.returncode == 0 and out.stdout.strip():
            for line in out.stdout.strip().split("\n"):
                print(f"  {line.strip()}")
        else:
            print("  No NVIDIA GPU or nvidia-smi not found")
    except FileNotFoundError:
        print("  nvidia-smi not found (no NVIDIA driver or not in PATH)")
    except Exception as e:
        print(f"  Error: {e}")
    print()

    print("=== Optional (if already installed) ===")
    try:
        import torch
        print(f"  PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}")
    except ImportError:
        print("  PyTorch: not installed")
    try:
        import paddle
        print(f"  PaddlePaddle: {paddle.__version__}, CUDA: {paddle.device.is_compiled_with_cuda()}")
    except ImportError:
        print("  PaddlePaddle: not installed")
    except Exception as e:
        print(f"  PaddlePaddle: installed but import error: {e}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
