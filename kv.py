import torch
import torch.nn as nn

# 配置
B = 2           # batch size
L = 5           # prompt length
D = 16          # 隐藏维度
H = 4           # 注意力头数
d_h = D // H

# 输入 token embedding
x = torch.randn(B, L, D)  # [B, L, D]

# 线性投影矩阵
W_Q = nn.Linear(D, D)
W_K = nn.Linear(D, D)
W_V = nn.Linear(D, D)

# KV cache 预分配
L_max = 10  # 假设最大生成长度
kv_cache = {
    "key": torch.zeros(1, B, H, L_max, d_h),   # [num_layers, B, H, L_max, d_h]
    "value": torch.zeros(1, B, H, L_max, d_h)
}

# -----------------------------
# Prefill 阶段：处理完整 prompt
# -----------------------------
Q = W_Q(x)  # [B, L, D]
K = W_K(x)
V = W_V(x)

# reshape 为多头
Q = Q.view(B, L, H, d_h).transpose(1, 2)  # [B, H, L, d_h]
K = K.view(B, L, H, d_h).transpose(1, 2)
V = V.view(B, L, H, d_h).transpose(1, 2)

# 存入 KV cache
kv_cache["key"][0, :, :, :L, :] = K
kv_cache["value"][0, :, :, :L, :] = V

print("KV cache after prefill:")
print("Key shape:", kv_cache["key"].shape)   # [1, B, H, L_max, d_h]
print("Value shape:", kv_cache["value"].shape)

# -----------------------------
# Decode 阶段：生成新 token
# -----------------------------
new_x = torch.randn(B, 1, D)  # 新生成的 token

# 计算新 token 的 Q/K/V
Q_new = W_Q(new_x).view(B, 1, H, d_h).transpose(1, 2)  # [B, H, 1, d_h]
K_new = W_K(new_x).view(B, 1, H, d_h).transpose(1, 2)
V_new = W_V(new_x).view(B, 1, H, d_h).transpose(1, 2)

# append 到 KV cache
kv_cache["key"][0, :, :, L:L+1, :] = K_new
kv_cache["value"][0, :, :, L:L+1, :] = V_new

print("KV cache after decoding 1 token:")
print("Key shape:", kv_cache["key"].shape)