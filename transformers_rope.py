import torch
import torch.nn as nn
import math

# =====================================================================
# 1. 手搓旋转位置编码 (Rotary Position Embedding - RoPE)
# =====================================================================
class HandcraftedRoPE(nn.Module):
    def __init__(self, d_head, max_len=100):
        super().__init__()
        # 1. 计算每个维度组的旋转基数 theta (注意这里是 d_head 的一半)
        # 基数公式: 10000^(-2i/d_head)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_head, 2).float() / d_head))
        self.register_buffer("inv_freq", inv_freq)
        
        # 2. 生成绝对位置标尺 [max_len]
        t = torch.arange(max_len, dtype=torch.float)
        
        # 3. 外积相乘，得到每个位置在各个维度上的角度 [max_len, d_head // 2]
        freqs = torch.outer(t, self.inv_freq) # [max_len, d_head//2]
        
        # 4. 把每一项复制两份，拼成完整的 d_head 长度
        # 变成: [theta_0, theta_0, theta_1, theta_1, ...]
        emb = torch.cat((freqs, freqs), dim=-1) # [max_len, d_head]
        
        # 5. 提前算好 cos 和 sin，并保存
        self.register_buffer("cos_cached", emb.cos()) # [max_len, d_head]
        self.register_buffer("sin_cached", emb.sin()) # [max_len, d_head]

    def _rotate_half(self, x):
        # 核心黑客技巧：把 [x1, x2, x3, x4] 翻转切半变成 [-x3, -x4, x1, x2] (Llama 标准实现)
        x1 = x[..., :x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rope(self, x, step_idx):
        # x 形状: [B, H, L, d_h]
        # 根据当前的步索引，动态切片并升维成 [1, 1, L, d_h] 以便广播
        cos = self.cos_cached[step_idx, :].unsqueeze(0).unsqueeze(1)
        sin = self.sin_cached[step_idx, :].unsqueeze(0).unsqueeze(1)
        
        # 旋转公式: x * cos + rotate_half(x) * sin
        return (x * cos) + (self._rotate_half(x) * sin)

# =====================================================================
# 2. 多头自注意力机制 (内部集成 RoPE 与 KV Cache)
# =====================================================================
class HandcraftedMultiHeadAttentionWithRoPE(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_out = nn.Linear(d_model, d_model)
        
        # 实例化 RoPE 模块
        self.rope = HandcraftedRoPE(d_head=self.d_head, max_len=100)

    def forward(self, x, kv_cache=None, step_idx=None):
        B, L, D = x.shape
        H, d_h = self.n_heads, self.d_head
        
        # 1. 投影并切分为多头排布 -> [B, H, L, d_h]
        Q = self.w_q(x).view(B, L, H, d_h).transpose(1, 2)
        K = self.w_k(x).view(B, L, H, d_h).transpose(1, 2)
        V = self.w_v(x).view(B, L, H, d_h).transpose(1, 2)
        
        # 2. 核心：在计算 Attention 前，使用 RoPE 旋转 Q 和 K
        current_steps = step_idx if step_idx is not None else list(range(L))
        Q = self.rope.apply_rope(Q, current_steps)
        K = self.rope.apply_rope(K, current_steps)
        # 注意：V 绝不能旋转，它不携带位置信息
        
        # 3. 存入与读取 KV Cache
        if kv_cache is not None and step_idx is not None:
            kv_cache["key"][:, :, step_idx, :] = K
            kv_cache["value"][:, :, step_idx, :] = V
            
            K = kv_cache["key"][:, :, :max(step_idx)+1, :]
            V = kv_cache["value"][:, :, :max(step_idx)+1, :]
        
        # 4. 计算注意力分数 Q * K^T
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_h)
        
        # Prefill 阶段加入下三角因果掩码，防止偷看未来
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
        self.attn = HandcraftedMultiHeadAttentionWithRoPE(d_model, n_heads)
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
# 4. 完整的手搓 GPT 迷你模型 (集成 RoPE 架构)
# =====================================================================
class HandcraftedGPTWithRoPE(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers):
        super().__init__()
        # 词嵌入层
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # 堆叠多个包含 RoPE 的 Transformer Block
        self.layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)
        ])
        
        # 最终输出层
        self.lm_head = nn.Linear(d_model, vocab_size)
        
    def forward(self, token_ids, kv_caches=None, step_idx=None):
        # 1. 词向量嵌入 [B, L] -> [B, L, D]
        # 注意：这里我们完全没有加传统的绝对位置编码！
        x = self.token_embedding(token_ids)
        
        # 2. 逐层通过 Transformer Block (位置信息在 Attention 内部被注入)
        for i, layer in enumerate(self.layers):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            x = layer(x, layer_cache, step_idx)
            
        # 3. 映射到词表大小 -> [B, L, vocab_size]
        logits = self.lm_head(x)
        return logits