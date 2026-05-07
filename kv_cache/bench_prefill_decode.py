
import torch
import argparse
import csv
import time
from pathlib import Path
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from transformers import AutoModelForCausalLM, AutoTokenizer

def make_prompt(n_words: int) -> str:
    base = "大模型推理包括 prefill、decode、KV cache、attention、显存管理。"
    return (base * ((n_words // len(base)) + 1))[:n_words]


@torch.no_grad()
def bench_one(model, tokenizer, prompt: str, max_new_tokens: int):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Prefill
    t0 = time.time()
    out = model(**inputs, use_cache=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.time()

    past_key_values = out.past_key_values
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    generated = [next_token.item()]

    # Decode one token at a time
    decode_start = time.time()

    for _ in range(max_new_tokens - 1):
        out = model(
            input_ids=next_token,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_token.item())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    decode_end = time.time()

    prefill_time = t1 - t0
    decode_time = decode_end - decode_start
    total_time = decode_end - t0
    tpot = decode_time / max(max_new_tokens - 1, 1)

    peak_mem = None
    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / 1024**3

    return {
        "input_tokens": inputs["input_ids"].shape[-1],
        "max_new_tokens": max_new_tokens,
        "prefill_time_s": prefill_time,
        "decode_time_s": decode_time,
        "total_time_s": total_time,
        "tpot_s": tpot,
        "tokens_per_s": max_new_tokens / max(total_time, 1e-6),
        "peak_gpu_mem_gb": peak_mem,
        "sample_output": tokenizer.decode(generated, skip_special_tokens=True),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--out", default="kv_cache/prefill_decode_results_fixed.csv")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.eval()

    prompt_lengths = [128, 512, 1024, 2048]
    rows = []

    for n in prompt_lengths:
        prompt = make_prompt(n)
        print(f"\n=== prompt chars={n} ===")
        result = bench_one(model, tokenizer, prompt, args.max_new_tokens)
        print(result)
        rows.append(result)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
