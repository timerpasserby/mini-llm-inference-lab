=== Python ===
3.9.5 (default, Nov 23 2021, 15:27:38) 
[GCC 9.3.0]

=== Platform ===
Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.31

=== nvidia-smi ===
Wed May  6 12:07:06 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 560.31.01              Driver Version: 560.81         CUDA Version: 12.6     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce GTX 1650        On  |   00000000:01:00.0  On |                  N/A |
| N/A   52C    P8              5W /   50W |     763MiB /   4096MiB |      9%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
                                                                                         
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A        28      G   /Xwayland                                   N/A      |
+-----------------------------------------------------------------------------------------+


=== PyTorch ===
torch: 2.5.1+cu121
cuda available: True
device: NVIDIA GeForce GTX 1650
capability: (7, 5)
free memory:  3.22 GB
total memory: 4.00 GB
cuda matmul ok: torch.Size([1024, 1024])