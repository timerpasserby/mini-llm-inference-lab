这个错误非常经典！报错信息 `could not select device driver "" with capabilities: [[gpu]]` 意思是：**Docker 找不到你的显卡驱动。**

尽管你的 WSL 系统里有 CUDA 环境，但是 **Docker 内部还需要一个专门的插件（NVIDIA Container Toolkit）** 才能把物理显卡桥接到容器里。

此外，你的命令里还有一个**小陷阱**：你使用的是 `full-cuda` 镜像，它的默认启动程序是命令行对话（`llama-cli`），而不是提供 API 服务的 `llama-server`。

别担心，按照下面的 **两个步骤**，我们一次性完美解决：

### 第一步：在 WSL 中安装 NVIDIA 容器工具包
打开你的 WSL 终端，依次复制并运行以下命令（这是一个完整的安装脚本，直接全部复制回车即可）：

```bash
# 1. 添加 NVIDIA 的官方密钥和软件源
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
  && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# 2. 更新软件源并安装 toolkit
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# 3. 配置 Docker 使用这个插件
sudo nvidia-ctk runtime configure --runtime=docker

# 4. 重启 Docker 服务让配置生效
sudo service docker restart
```
*(注意：如果你用的是 Windows 上的 Docker Desktop 软件，并且开启了 WSL 模式，通常不需要执行上面这步，只需要在 Docker Desktop 的设置里勾选开启 GPU 即可。但如果你是在 WSL 里原生安装的 Docker，则必须执行上面这步。)*

---

### 第二步：清理失败的容器，并使用正确的命令重新启动

因为刚才启动失败了，系统里残留了一个叫 `qwen-server` 的废弃容器，我们需要先删掉它：
```bash
docker rm -f qwen-server
```

接着，运行修正后的部署命令。因为你下载的是 `full-cuda` 镜像，我为你加上了 `--entrypoint llama-server` 参数，强制它以服务器模式启动：

```bash
docker run -d \
  --name qwen-server \
  --gpus all \
  -v /mnt/d/models:/models \
  -p 8080:8080 \
  --entrypoint llama-server \
  ghcr.nju.edu.cn/ggml-org/llama.cpp:full-cuda \
  -m /models/Qwen3-0.6B-Q8_0.gguf \
  -c 2048 \
  --host 0.0.0.0 \
  --port 8080 \
  --n-gpu-layers 99
```

### 🎉 见证奇迹的时刻
现在再运行，应该就不会报错了！
你可以运行 `docker logs -f qwen-server` 看看启动日志。
然后打开 Windows 浏览器的 `http://127.0.0.1:8080`，你的 Qwen 大模型 API 服务就成功跑在显卡上了！