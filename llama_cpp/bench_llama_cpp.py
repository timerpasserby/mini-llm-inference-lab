import argparse
import csv
import re
import subprocess
import time
from pathlib import Path


def run_cmd(cmd):
    start = time.time()
    # 使用 shell=True 执行 Docker 命令
    proc = subprocess.run(
        cmd,
        shell=True,
        capture_output=True,
        text=True,
        encoding='utf-8' # 确保能够正确捕获中文输出
    )
    elapsed = time.time() - start
    return proc.returncode, proc.stdout, proc.stderr, elapsed


def parse_tokens_per_second(text: str):
    patterns = [
        r"([\d.]+)\s+tokens per second",
        r"([\d.]+)\s+tok/s",
        r"eval time = .* \(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)" # llama.cpp 新版日志格式兼容
    ]

    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            # 如果匹配到新版格式（第三个正则），组2是 tok/s
            if len(m.groups()) == 2:
                return float(m.group(2))
            return float(m.group(1))

    return None


def main():
    parser = argparse.ArgumentParser()
    # 将 --binary 改为 --image，默认使用你拉取的 cuda 完整版镜像
    parser.add_argument("--image", default="ghcr.io/ggml-org/llama.cpp:full-cuda")
    parser.add_argument("--model", required=True, help="宿主机(WSL)上的模型绝对路径")
    parser.add_argument("--out", default="llama_cpp/llama_cpp_results.csv")
    parser.add_argument("--prompt", default="解释一下大模型推理中的 KV cache。")
    parser.add_argument("--n-predict", type=int, default=128)
    parser.add_argument("--ctx-list", default="512,1024,2048,4096")
    parser.add_argument("--gpu-layers-list", default="0,10,20,30,99")
    args = parser.parse_args()

    ctx_list = [int(x) for x in args.ctx_list.split(",")]
    gpu_layers_list = [int(x) for x in args.gpu_layers_list.split(",")]

    # --- Docker 路径映射处理逻辑 ---
    host_model_path = Path(args.model).resolve()
    host_model_dir = host_model_path.parent
    model_filename = host_model_path.name
    # 将宿主机的目录挂载为容器内部的 /models
    container_model_path = f"/models/{model_filename}"

    rows = []

    for ctx in ctx_list:
        for ngl in gpu_layers_list:
            # 构建 Docker 运行命令
            cmd = (
                f'docker run --rm --gpus all '
                f'-v "{host_model_dir}:/models" '
                f'{args.image} '
                f'-m "{container_model_path}" '
                f'-p "{args.prompt}" '
                f'-n {args.n_predict} '
                f'-c {ctx} '
                f'-ngl {ngl}'
            )

            print("\n=== 执行命令 ===")
            print(cmd)
            code, stdout, stderr, elapsed = run_cmd(cmd)
            combined = stdout + "\n" + stderr
            tok_s = parse_tokens_per_second(combined)

            row = {
                "ctx": ctx,
                "n_gpu_layers": ngl,
                "n_predict": args.n_predict,
                "return_code": code,
                "elapsed_s": round(elapsed, 2), # 包含docker启动开销的总时间
                "tokens_per_s": tok_s,
                "success": code == 0,
            }
            print(row)
            rows.append(row)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✅ 测试结果已保存至 {args.out}")


if __name__ == "__main__":
    main()