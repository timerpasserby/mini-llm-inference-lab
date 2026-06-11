# mini-llm-inference-lab — Agent Guide

## Repo type

Script-based research lab. No packaging, no tests, no CI, no linter, no formatter.
Each subdirectory is a standalone experiment. All scripts use `argparse` and run directly:
```bash
python <dir>/<script>.py [args]
```

## Key paths

| Directory | Purpose | Entrypoint |
|-----------|---------|------------|
| `transformers_basic/` | HF Transformers inference | `generate_demo.py` |
| `kv_cache/` | Prefill/decode benchmark | `bench_prefill_decode.py` |
| `llama_cpp/` | llama.cpp Docker server | `bench_llama_cpp.py` + Docker |
| `local_serving/` | Concurrent stress test | `concurrent_benchmark.py` |
| `lora_sft/` | LoRA fine-tuning | `train_lora_toy.py` |
| `env/` | Environment check | `env_check.py` |

## Conventions (non-obvious)

- **HF mirror**: All scripts set `os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"`
- **Documentation**: Each subdirectory has a `context.md` (in Chinese) with usage and fix history
- **Model loading**: `AutoModelForCausalLM` + `AutoTokenizer`, `device_map="auto"`, `torch.float16` if CUDA available
- **Quantization**: BitsAndBytes NF4 used in `demo_gemma_e2b_nf4.py` for 4-bit inference
- **LoRA**: Targets all linear modules (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), saves adapter with `save_pretrained()`

## llama.cpp Docker server

- Image: `ghcr.nju.edu.cn/ggml-org/llama.cpp:full-cuda` (requires NVIDIA driver >= 570 / CUDA >= 12.8)
- Models mount: `/mnt/d/models`
- **Must use `--device nvidia.com/gpu=all`** (CDI) not `--gpus all` (WSL2 `/dev/dxg` quirk)
- **Must use `--entrypoint /app/llama-server`** (binary not in `$PATH`)
- Server name: `qwen-server`, port 8080, OpenAI-compatible `/v1/chat/completions`
- GPU fallback: add `-e CUDA_VISIBLE_DEVICES=""` for CPU-only mode
- CDI setup (one-time): `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml && sudo service docker restart`

## No verification commands exist

No test runner, no typecheck, no lint. Only runtime validation by running scripts and checking output.
