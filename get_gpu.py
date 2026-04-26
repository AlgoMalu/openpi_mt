import torch
import time
import os
import random

# =========================
# 0. 使用 0-3 卡
# =========================
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"

devices = [torch.device(f"cuda:{i}") for i in range(4)]

print("Using devices:")
for i in range(4):
    print(i, torch.cuda.get_device_name(i))


# =========================
# 1. 常驻显存（基础占用 ~30GB）
# =========================
# float32: 4 bytes
# 30GB ≈ 30 * 1024^3 / 4 ≈ 8e9 elements
BASE_SIZE = (2048, 2048, 1024)  # ~16GB
BASE_REPEAT = 2                 # → ~32GB

base_tensors = []
for d in devices:
    chunks = [torch.randn(BASE_SIZE, device=d) for _ in range(BASE_REPEAT)]
    base_tensors.append(chunks)

print("Base memory allocated (~30GB per GPU)")


# =========================
# 2. 动态缓存（变化部分）
# =========================
dynamic_tensors = [[] for _ in range(4)]


def adjust_memory(device_id):
    """
    动态调整显存占用（模拟请求波动）
    """
    d = devices[device_id]
    tensors = dynamic_tensors[device_id]

    action = random.choice(["alloc", "free", "keep"])

    if action == "alloc":
        size = random.choice([
            (512, 1024, 1024),   # ~2GB
            (256, 1024, 1024),   # ~1GB
        ])
        try:
            tensors.append(torch.randn(size, device=d))
        except RuntimeError:
            pass  # OOM就跳过

    elif action == "free" and len(tensors) > 0:
        tensors.pop()

    # 控制最大不超过 ~50GB
    # 粗略控制：最多保留 ~10 个动态块
    if len(tensors) > 10:
        tensors.pop(0)


# =========================
# 3. 动态计算负载
# =========================
@torch.no_grad()
def compute_step(device):
    # batch size 波动
    bsz = random.choice([1, 2, 4, 8])

    hidden = random.choice([1024, 2048, 4096])

    x = torch.randn((bsz, hidden), device=device)
    w = torch.randn((hidden, hidden), device=device)

    y = x @ w

    # 再叠几层（增加波动）
    for _ in range(random.randint(1, 3)):
        y = y @ w

    return y


# =========================
# 4. 背景低负载（防止掉到0%）
# =========================
def background_spin(device):
    x = torch.randn((128, 128), device=device)
    w = torch.randn((128, 128), device=device)
    return x @ w


# =========================
# 5. 主循环
# =========================
while True:
    for i, d in enumerate(devices):
        # 动态显存变化
        adjust_memory(i)

        # 主计算（波动）
        compute_step(d)

        # 保底负载
        background_spin(d)

    # 同步确保 nvidia-smi 能看到 utilization
    for d in devices:
        torch.cuda.synchronize(d)

    # sleep 也做波动（更真实）
    time.sleep(random.uniform(0.05, 0.3))