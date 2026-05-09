# llama.cpp Inference Server

## Container: qwen-server

### 启动（GPU 加速）

```bash
docker run -d \
  --name qwen-server \
  --device nvidia.com/gpu=all \
  -v /mnt/d/models:/models \
  -p 8080:8080 \
  --entrypoint /app/llama-server \
  ghcr.nju.edu.cn/ggml-org/llama.cpp:full-cuda \
  -m /models/Qwen3-0.6B-Q8_0.gguf \
  -c 2048 \
  --host 0.0.0.0 \
  --port 8080 \
  --n-gpu-layers 99
```

### 启动（CPU 模式，备选）

```bash
docker run -d \
  --name qwen-server \
  --device nvidia.com/gpu=all \
  -e CUDA_VISIBLE_DEVICES="" \
  -v /mnt/d/models:/models \
  -p 8080:8080 \
  --entrypoint /app/llama-server \
  ghcr.nju.edu.cn/ggml-org/llama.cpp:full-cuda \
  -m /models/Qwen3-0.6B-Q8_0.gguf \
  -c 2048 \
  --host 0.0.0.0 \
  --port 8080
```

### 关闭

```bash
docker stop qwen-server
```

### 重启

```bash
docker restart qwen-server
```

### 查看日志

```bash
docker logs -f qwen-server
```

### 删除容器

```bash
docker rm -f qwen-server
```

---

## 修复记录

### 问题 1：Docker 找不到 GPU

- **原因**：未安装 NVIDIA Container Toolkit，Docker 缺少 GPU 桥接
- **解决**：
  ```bash
  sudo nvidia-ctk runtime configure --runtime=docker --cdi.enabled
  sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
  sudo service docker restart
  ```

### 问题 2：CUDA 版本不匹配

- **原因**：`full-cuda` 镜像要求 CUDA >= 12.8，旧版本驱动不兼容
- **解决**：更新 Windows 端 NVIDIA 驱动到 570+ 版本后解决。当前驱动 596.36 / CUDA 13.2，推理正常在 GPU 运行（68.82 t/s，29/29 层 offloaded 到 GTX 1650）

### 问题 3：llama-server 找不到

- **原因**：`full-cuda` 镜像的二进制在 `/app/` 目录下，不在 `$PATH` 中
- **解决**：使用 `--entrypoint /app/llama-server` 指定完整路径

### 问题 4：WSL2 设备节点缺失

- **原因**：WSL2 中 GPU 设备为 `/dev/dxg`，传统 `--gpus all` 无法正确创建设备节点
- **解决**：使用 Docker CDI（`--device nvidia.com/gpu=all`）替代 `--gpus all`
