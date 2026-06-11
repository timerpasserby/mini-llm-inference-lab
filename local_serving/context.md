# Local Serving Benchmark

## concurrent_benchmark.py

并发压力测试脚本，支持多个推理后端。

### Backend

| backend     | API 风格              | 默认 URL               |
|-------------|-----------------------|------------------------|
| `llama.cpp` | OpenAI-compatible     | http://localhost:8080  |
| `openai`    | OpenAI-compatible     | http://localhost:8080  |
| `ollama`    | Ollama Generate API   | http://localhost:11434 |

### 默认配置

- backend: `llama.cpp`
- url: `http://localhost:8080`
- model: `default`（llama.cpp server 忽略此字段）
- concurrency: 4
- total: 16
- max-tokens: 128

### 使用

```bash
# 默认（llama.cpp backend）
python local_serving/concurrent_benchmark.py

# 指定并发和请求数
python local_serving/concurrent_benchmark.py --concurrency 8 --total 32

# 使用 Ollama
python local_serving/concurrent_benchmark.py --backend ollama --model qwen3:0.6b

# 使用 OpenAI 兼容 API
python local_serving/concurrent_benchmark.py --backend openai --url http://localhost:8080 --model default
```
