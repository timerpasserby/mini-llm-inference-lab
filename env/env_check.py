import platform
import subprocess
import sys

import torch


def run(cmd: str):
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT)
        return out.decode("utf-8", errors="ignore")
    except Exception as e:
        return f"[ERROR] {e}"


def main():
    print("=== Python ===")
    print(sys.version)

    print("\n=== Platform ===")
    print(platform.platform())

    print("\n=== nvidia-smi ===")
    print(run("nvidia-smi"))

    print("\n=== PyTorch ===")
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        idx = 0
        print("device:", torch.cuda.get_device_name(idx))
        print("capability:", torch.cuda.get_device_capability(idx))
        free, total = torch.cuda.mem_get_info(idx)
        print(f"free memory:  {free / 1024**3:.2f} GB")
        print(f"total memory: {total / 1024**3:.2f} GB")

        x = torch.randn(1024, 1024, device="cuda")
        y = x @ x
        print("cuda matmul ok:", y.shape)
    else:
        print("CUDA 不可用。先检查 Windows NVIDIA 驱动、WSL2、PyTorch CUDA 版本。")


if __name__ == "__main__":
    main()