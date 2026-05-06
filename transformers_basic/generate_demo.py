import argparse
import time
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]

    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    return prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt", default="解释一下什么是 KV Cache。")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--do-sample", action="store_true")
    args = parser.parse_args()

    cuda = torch.cuda.is_available()
    dtype = torch.float16 if cuda else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.eval()

    text = build_prompt(tokenizer, args.prompt)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    start = time.time()

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
            temperature=args.temperature if args.do_sample else None,
            use_cache=True,
        )

    elapsed = time.time() - start

    input_len = inputs["input_ids"].shape[-1]
    new_tokens = output_ids[0][input_len:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)

    print("=== Answer ===")
    print(answer)

    print("\n=== Metrics ===")
    print("input tokens:", input_len)
    print("new tokens:", len(new_tokens))
    print(f"elapsed: {elapsed:.3f} s")
    print(f"tokens/s: {len(new_tokens) / max(elapsed, 1e-6):.2f}")

    if cuda:
        peak = torch.cuda.max_memory_allocated() / 1024**3
        print(f"peak gpu memory: {peak:.2f} GB")


if __name__ == "__main__":
    main()