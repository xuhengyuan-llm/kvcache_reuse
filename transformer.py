import torch
import torch.nn as nn
import math

# =====================================================================
# 1. 位置编码 (Positional Encoding)
# =====================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        # 创建一个 [max_len, d_model] 的位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # 奇数和偶数维度分别用 sin 和 cos 填充
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 增加 Batch 维度，变成 [1, max_len, d_model]，方便后续广播相加
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x, start_idx=0):
        # x 形状: [B, L, D]
        # 根据当前输入的长度和起始位置，切片出对应的位置编码
        seq_len = x.size(1)
        return x + self.pe[:, start_idx:start_idx + seq_len, :]

# =====================================================================
# 2. 多头自注意力机制 (Multi-Head Attention with KV Cache)
# =====================================================================
class HandcraftedMultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        
        # 经典的 W_Q, W_K, W_V 线性投影层
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_out = nn.Linear(d_model, d_model)

    def forward(self, x, kv_cache=None, step_idx=None):
        B, L, D = x.shape
        H, d_h = self.n_heads, self.d_head
        
        # 投影并切分为多头排布 -> [B, H, L, d_h]
        Q = self.w_q(x).view(B, L, H, d_h).transpose(1, 2)
        K = self.w_k(x).view(B, L, H, d_h).transpose(1, 2)
        V = self.w_v(x).view(B, L, H, d_h).transpose(1, 2)
        
        # KV Cache 逻辑
        if kv_cache is not None and step_idx is not None:
            # 将当前步的 K, V 写入全局 Cache 的指定位置
            kv_cache["key"][:, :, step_idx, :] = K
            kv_cache["value"][:, :, step_idx, :] = V
            
            # 读取从 0 到当前步的所有历史记忆
            K = kv_cache["key"][:, :, :max(step_idx)+1, :]
            V = kv_cache["value"][:, :, :max(step_idx)+1, :]
        
        # 计算注意力分数 Q * K^T
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_h)
        
        # 如果是 Prefill 阶段（L > 1 且无 Cache），加入下三角因果掩码，防止偷看未来
        if L > 1 and kv_cache is None:
            mask = torch.triu(torch.ones(L, L), diagonal=1).bool().to(x.device)
            scores = scores.masked_fill(mask, float('-inf'))
            
        # Softmax 归一化并与 V 相乘
        attn_probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn_probs, V)
        
        # 恢复多头拼接形状 -> [B, L, D]
        context = context.transpose(1, 2).contiguous().view(B, L, D)
        return self.w_out(context)

# =====================================================================
# 3. Transformer 解码器单层 Block
# =====================================================================
class TransformerDecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attn = HandcraftedMultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        
    def forward(self, x, kv_cache=None, step_idx=None):
        # 残差连接 1 + LayerNorm
        x = self.norm1(x + self.attn(x, kv_cache, step_idx))
        # 残差连接 2 + LayerNorm
        x = self.norm2(x + self.ffn(x))
        return x

# =====================================================================
# 4. 完整的手搓 GPT 迷你模型
# =====================================================================
class HandcraftedGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers):
        super().__init__()
        # 词嵌入层：将 Token ID 变成 D 维稠密向量
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        # 位置嵌入层
        self.pos_encoding = PositionalEncoding(d_model)
        
        # 堆叠多个 Transformer Block 层
        self.layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)
        ])
        
        # 最终输出层：把 D 维向量映射回词表大小，用来预测下一个词
        self.lm_head = nn.Linear(d_model, vocab_size)
        
    def forward(self, token_ids, kv_caches=None, step_idx=None):
        # 1. 词向量嵌入 [B, L] -> [B, L, D]
        x = self.token_embedding(token_ids)
        
        # 2. 加入位置编码
        start_pos = step_idx[0] if step_idx is not None else 0
        x = self.pos_encoding(x, start_idx=start_pos)
        
        # 3. 逐层通过 Transformer Block
        for i, layer in enumerate(self.layers):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            x = layer(x, layer_cache, step_idx)
            
        # 4. 映射到词表大小 -> [B, L, vocab_size]
        logits = self.lm_head(x)
        return logits
# ---------------------------------------------------------------------
# 参数配置
# ---------------------------------------------------------------------
vocab_size = 1000  # 假设词表大小为 1000 个单词
d_model = 16       # 隐藏层维度 D
n_heads = 4        # 注意力头数
d_ff = 64          # 前馈网络中间层维度
n_layers = 2       # 堆叠 2 层 Transformer
L_max = 20         # 允许最大生成的序列长度

# 实例化模型
model = model = HandcraftedGPT(vocab_size, d_model, n_heads, d_ff, n_layers)

# 模拟 2 个句子（Batch Size = 2），每个句子有 5 个 Prompt Token
B = 2
prompt_tokens = torch.randint(0, vocab_size, (B, 5)) # 形状 [2, 5]

# ---------------------------------------------------------------------
# 阶段一：Prefill 阶段（处理用户输入的 Prompt）
# ---------------------------------------------------------------------
print("=== 阶段一：Prefill 阶段 ===")
print(f"输入 Prompt Token ID 形状: {prompt_tokens.shape}")

# 为每层独立预分配专属的 KV Cache 空间
# 每一层的形状都是: [B, H, L_max, d_head]
d_head = d_model // n_heads
kv_caches = [
    {
        "key": torch.zeros(B, n_heads, L_max, d_head),
        "value": torch.zeros(B, n_heads, L_max, d_head)
    }
    for _ in range(n_layers)
]

# Prompt 一共有 5 个词，它们将写入 Cache 的前 5 个位置 (0, 1, 2, 3, 4)
step_idx = list(range(5))

# 前向传播
logits = model(prompt_tokens, kv_caches=kv_caches, step_idx=step_idx)
print(f"Prefill 输出 Logits 形状: {logits.shape}") # [2, 5, vocab_size]

# 模拟大模型取最后一个 Token 的预测结果作为新生成的词
next_token = torch.argmax(logits[:, -1, :], dim=-1).unsqueeze(1) 
print(f"Prefill 预测出的第 1 个新 Token ID: {next_token.tolist()}\n")


# ---------------------------------------------------------------------
# 阶段二：Decode 阶段（利用 KV Cache 逐字生成下一个词）
# ---------------------------------------------------------------------
print("=== 阶段二：Decode 阶段 ===")

# 循环生成后续的 3 个 Token
for i in range(3):
    # 此时计算当前步的索引位置（接在 Prompt 的长度 5 后面）
    current_step = [5 + i]
    print(f"--- 正在生成第 {i+2} 个 Token (写入 Cache 索引位置: {current_step}) ---")
    print(f"当前输入新 Token 形状: {next_token.shape}") # [2, 1]
    
    # 前向传播：注意此时模型内部只会对这 1 个新 Token 算 Q，但会和 Cache 里所有的历史 K,V 算自注意力
    logits = model(next_token, kv_caches=kv_caches, step_idx=current_step)
    
    # 预测出下一个词
    next_token = torch.argmax(logits[:, -1, :], dim=-1).unsqueeze(1)
    print(f"该步预测出的新 Token ID: {next_token.tolist()}")