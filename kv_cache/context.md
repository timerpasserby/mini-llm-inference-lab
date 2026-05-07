说明：修复基准测量时间不稳定的问题

- 问题：在 GPU 上，PyTorch 的模型推理调用是异步执行的，直接使用 `time.time()` 在调用前后计时只能测量到 kernel 启动时间，不能保证 kernel 已经执行完成，导致 `prefill` 和 `decode` 的耗时测量出现不随 token 长度单调增加且波动较大的现象。
- 修改：在 `prefill` 的模型调用以及 `decode` 循环结束后，分别添加 `torch.cuda.synchronize()`，以确保 GPU 上的所有操作完成后再读取时间，从而得到准确的耗时统计。修改文件：[kv_cache/bench_prefill_decode.py](kv_cache/bench_prefill_decode.py)
- 影响：修复后，`prefill_time` 应随输入长度增加而总体上增长（注意 attention 的复杂度），`decode_time` 也会更准确地反映随 KV cache 大小变化的性能影响。
- 建议：在运行基准时确保 GPU 可用并重新运行脚本，示例命令：

```
python kv_cache/bench_prefill_decode.py --model Qwen/Qwen2.5-0.5B-Instruct --max-new-tokens 64
```

如需我代为运行并收集新的结果，我可以帮你执行并将输出追加或替换到 [kv_cache/prefill_decode_results.csv](kv_cache/prefill_decode_results.csv)。

