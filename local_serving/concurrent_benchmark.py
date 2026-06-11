import argparse
import concurrent.futures
import json
import statistics
import time

import requests


def call_ollama(url, model, prompt, max_tokens):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": max_tokens,
        },
    }
    start = time.time()
    r = requests.post(f"{url}/api/generate", json=payload, timeout=300)
    elapsed = time.time() - start
    r.raise_for_status()
    data = r.json()
    text = data.get("response", "")
    return {
        "ok": True,
        "latency_s": elapsed,
        "chars": len(text),
        "text": text[:80],
    }


def call_openai_compatible(url, model, prompt, max_tokens):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    start = time.time()
    r = requests.post(f"{url}/v1/chat/completions", json=payload, timeout=300)
    elapsed = time.time() - start
    r.raise_for_status()
    data = r.json()
    text = data["choices"][0]["message"]["content"]
    return {
        "ok": True,
        "latency_s": elapsed,
        "chars": len(text),
        "text": text[:80],
    }


def one_request(args):
    prompt = "用三句话解释大模型推理中的 prefill 和 decode。"

    try:
        if args.backend == "ollama":
            return call_ollama(args.url, args.model, prompt, args.max_tokens)
        elif args.backend == "llama.cpp":
            return call_openai_compatible(args.url, args.model, prompt, args.max_tokens)
        else:
            return call_openai_compatible(args.url, args.model, prompt, args.max_tokens)
    except Exception as e:
        return {
            "ok": False,
            "latency_s": None,
            "error": repr(e),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["ollama", "openai", "llama.cpp"], default="llama.cpp")
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--model", default="default")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--total", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    start = time.time()

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(one_request, args) for _ in range(args.total)]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    wall = time.time() - start

    oks = [r for r in results if r["ok"]]
    fails = [r for r in results if not r["ok"]]

    latencies = [r["latency_s"] for r in oks]

    print("=== Summary ===")
    print("backend:", args.backend)
    print("model:", args.model)
    print("concurrency:", args.concurrency)
    print("total:", args.total)
    print("success:", len(oks))
    print("fail:", len(fails))
    print(f"wall time: {wall:.3f} s")
    print(f"RPS: {len(oks) / max(wall, 1e-6):.2f}")

    if latencies:
        print(f"avg latency: {statistics.mean(latencies):.3f} s")
        print(f"p50 latency: {statistics.median(latencies):.3f} s")
        print(f"p95 latency: {sorted(latencies)[int(0.95 * (len(latencies)-1))]:.3f} s")

    if fails:
        print("\n=== Failures ===")
        for f in fails[:5]:
            print(f)


if __name__ == "__main__":
    main()