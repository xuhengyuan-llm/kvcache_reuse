# coding=utf-8
# Adapted from
# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/qwen2/modeling_qwen2.py
# Copyright 2024 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only Qwen2 model compatible with HuggingFace weights."""
from typing import Iterable, List, Optional, Tuple

import torch
from torch import nn
from transformers import Qwen2Config

from vllm.attention import Attention, AttentionMetadata
from vllm.config import LoRAConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (LinearMethodBase,
                                               MergedColumnParallelLinear,
                                               QKVParallelLinear,
                                               RowParallelLinear)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.sampler import Sampler
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead, VocabParallelEmbedding)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.sampling_metadata import SamplingMetadata
from vllm.sequence import SamplerOutput


class Qwen2MLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        linear_method: Optional[LinearMethodBase] = None,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size, [intermediate_size] * 2,
            bias=False,
            linear_method=linear_method)
        self.down_proj = RowParallelLinear(intermediate_size,
                                           hidden_size,
                                           bias=False,
                                           linear_method=linear_method)
        if hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {hidden_act}. "
                             "Only silu is supported for now.")
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class Qwen2Attention(nn.Module):

    def __init__(self,
                 hidden_size: int,
                 num_heads: int,
                 num_kv_heads: int,
                 max_position: int = 4096 * 32,
                 rope_theta: float = 10000,
                 use_sliding_window: bool = False,
                 linear_method: Optional[LinearMethodBase] = None,
                 sliding_window: Optional[int] = None) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.sliding_window = sliding_window if use_sliding_window else None
        # xuhengyuan: L114 - L114，CacheBlend attention backend 需要传入 KV scale 参数。
        self.kv_scale = 1.0

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=True,
            linear_method=linear_method,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            linear_method=linear_method,
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=self.rope_theta,
        )
        self.attn = Attention(self.num_heads,
                              self.head_dim,
                              self.scaling,
                              num_kv_heads=self.num_kv_heads,
                              sliding_window=self.sliding_window)
        # xuhengyuan: L143 - L143，在 collect 模式下暂存每层 chunk 的 KV。
        self.hack_kv = []

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: AttentionMetadata,
        # xuhengyuan: L152 - L154，将 CacheBlend 状态从模型层传入 attention。
        status,
        cache_fuse_metadata,
        old_kv,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # xuhengyuan: L159 - L164，在 check_layer merge 或非 check_layer 直接复用 old_kv 前，用原始位置对 old K 做 RoPE 旋转。
        # TODO: MVP阶段实现为 status=1/3 均在当前 worker 内对 large_old_kv 做 RoPE 对齐；并行加速时 old_kv 仍不跨模型传递，调用关系保持 large_worker -> qwen2_attention。
        if status in [1, 2, 3]:
            if cache_fuse_metadata["fake_q"] is None:
                cache_fuse_metadata["fake_q"] = torch.rand_like(q)
            _, old_kv[0] = self.rotary_emb(cache_fuse_metadata["org_pos"],
                                           cache_fuse_metadata["fake_q"],
                                           old_kv[0])
        # xuhengyuan: L166 - L167，收集独立 chunk prefill 得到的 KV，用于构造 old_kvs。
        if cache_fuse_metadata["collect"]:
            self.hack_kv = [k.clone(), v.clone()]
        q, k = self.rotary_emb(positions, q, k)
        # xuhengyuan: L170 - L171，将 CacheBlend 控制状态继续传入 attention backend。
        attn_output = self.attn(q, k, v, kv_cache, attn_metadata, status,
                                cache_fuse_metadata, old_kv, self.kv_scale)
        output, _ = self.o_proj(attn_output)
        return output


class Qwen2DecoderLayer(nn.Module):

    def __init__(
        self,
        config: Qwen2Config,
        layer_idx: int,
        linear_method: Optional[LinearMethodBase] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        # Requires transformers > 4.32.0
        rope_theta = getattr(config, "rope_theta", 1000000)
        use_sliding_window = (config.use_sliding_window
                              and layer_idx < config.max_window_layers)
        self.self_attn = Qwen2Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            max_position=config.max_position_embeddings,
            num_kv_heads=config.num_key_value_heads,
            rope_theta=rope_theta,
            use_sliding_window=use_sliding_window,
            linear_method=linear_method,
            sliding_window=config.sliding_window)
        self.mlp = Qwen2MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            linear_method=linear_method,
        )
        self.input_layernorm = RMSNorm(config.hidden_size,
                                       eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: AttentionMetadata,
        residual: Optional[torch.Tensor],
        # xuhengyuan: L218 - L220，接收 Qwen2Model 传下来的 CacheBlend 状态。
        status: int,
        cache_fuse_metadata: dict,
        old_kv,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata,
            # xuhengyuan: L235 - L237，将 CacheBlend 状态继续传入 Qwen2Attention。
            status=status,
            cache_fuse_metadata=cache_fuse_metadata,
            old_kv=old_kv,
        )

        # xuhengyuan: L241 - L241，cacheclip MVP 不裁剪 residual，保证每层 hidden/residual 都保持 full sequence。
        # TODO: MVP阶段实现为 check_layer 和非 check_layer 都不做 token 裁剪；若后续恢复 CacheBlend partial recompute，需要由 LayerReusePolicy 决定是否裁剪 residual。

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen2Model(nn.Module):

    def __init__(
        self,
        config: Qwen2Config,
        linear_method: Optional[LinearMethodBase] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
        )
        self.layers = nn.ModuleList([
            Qwen2DecoderLayer(config, layer_idx, linear_method)
            for layer_idx in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # xuhengyuan: L273 - L299，CacheBlend/cacheclip 控制流程使用的运行时标志和缓存字段。
        self.cache_fuse_metadata = {
            # xuhengyuan: L274 - L276，MVP 阶段只在 check_layers 指定的层执行 proxy/diff 识别和 KV merge，非 check_layer 直接复用该层 old_kv。
            # TODO: MVP阶段实现为固定 check_layer + 非 check_layer old_kv direct reuse；后续若实验决定逐层或全层策略，此处需要改为 layer policy（如 CacheClipLayerPolicy object），调用关系变为 controller -> layer_policy -> small_worker/large_worker。
            "check_layers": [1],
            "check": False,
            "recomp_ratios": [0.16],
            "recomp_ratio": 0.16,
            "original_slot_mapping": None,
            "our_slot_mapping": None,
            "kv_cache_dtype": None,
            "attn_bias": None,
            "imp_indices": None,
            "org_seq_len": None,
            "collect": False,
            # xuhengyuan: L287 - L287，cacheclip_mode 区分小模型离线 proxy 与大模型 reuse 两种运行语义。
            # TODO: MVP阶段实现为离线脚本写入 "proxy"/"reuse"，并行加速时此处需要改为 controller 下发的 request mode；调用关系会变为 controller -> small_worker/large_worker，需要新增 CacheClipRequest object。
            "cacheclip_mode": None,
            # xuhengyuan: L290 - L292，use_proxy_indices 控制大模型是否直接读取离线 proxy_indices 作为 check_layer 重算 KV 下标。
            # TODO: MVP阶段实现为大模型脚本从 proxy 文件读取后写入，并行加速时此处需要改为 large_worker 接收 ProxyResult.recompute_indices。
            "use_proxy_indices": False,
            # xuhengyuan: L293 - L295，proxy_indices 保存小模型或量化模型导出的重算 token 位置，不保存任何小模型 KV 张量。
            # TODO: MVP阶段实现为 CPU 文件加载后写入 metadata；并行加速时此处需要改为 ProxyResult.recompute_indices 字段。
            "proxy_indices": None,
            # xuhengyuan: L296 - L296，proxy_scores 可选保存小模型 value_new - value_old 差值分数，便于后续实验分析。
            # TODO: MVP阶段实现为调试与结果保存字段，并行加速时此处需要改为可选的 ProxyResult.proxy_scores。
            "proxy_scores": None,
        }
        # xuhengyuan: L299 - L299，由独立 chunk prefill 构造出的逐层 old KV。
        self.old_kvs = [[None, None]] * len(self.layers)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: List[torch.Tensor],
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        # xuhengyuan: L310 - L322，根据 prefill 或 decode 初始化 CacheBlend 状态。
        if attn_metadata.prefill_metadata:
            temp_status = 0
            if self.cache_fuse_metadata["check"]:
                self.cache_fuse_metadata["org_seq_len"] = input_ids.shape[0]
                check_layer_idx = 0
                self.cache_fuse_metadata["fake_q"] = None
                self.cache_fuse_metadata["attn_bias"] = None
                self.cache_fuse_metadata["imp_indices"] = None
                self.cache_fuse_metadata["original_slot_mapping"] = None
                self.cache_fuse_metadata["our_slot_mapping"] = None
                self.cache_fuse_metadata["org_pos"] = positions[:]
        else:
            temp_status = -1
        residual = None
        for i in range(len(self.layers)):
            # xuhengyuan: L326 - L335，cacheclip MVP 将 check_layer 设为 status=1，其他层设为 status=3 直接复用 old_kv。
            # TODO: MVP阶段实现为只有 check_layer 做 proxy/diff 与 KV merge；若后续恢复 CacheBlend 后续层 partial recompute，需要由 LayerReusePolicy 将部分层改回 status=2。
            if self.cache_fuse_metadata["check"]:
                if i in self.cache_fuse_metadata["check_layers"]:
                    temp_status = 1
                    self.cache_fuse_metadata["check_layer"] = (
                        self.cache_fuse_metadata["check_layers"]
                        [check_layer_idx])
                    check_layer_idx += 1
                else:
                    temp_status = 3

            # xuhengyuan: L337 - L337，取出当前层用于 CacheBlend 融合的 old KV。
            old_kv = self.old_kvs[i]
            layer = self.layers[i]
            hidden_states, residual = layer(
                positions,
                hidden_states,
                kv_caches[i],
                attn_metadata,
                residual,
                # xuhengyuan: L346 - L348，通过 decoder layer 继续传递 status、metadata 和 old_kv。
                status=temp_status,
                cache_fuse_metadata=self.cache_fuse_metadata,
                old_kv=old_kv,
            )
            # xuhengyuan: L352 - L352，cacheclip MVP 不裁剪 positions，所有层保持 full sequence token 位置。
            # TODO: MVP阶段实现为 proxy_indices 只控制 KV merge，不控制 positions 裁剪；若后续恢复 partial recompute，需要由 LayerReusePolicy 决定是否裁剪 positions。
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen2ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    # LoRA specific attributes
    supported_lora_modules = [
        "qkv_proj",
        "o_proj",
        "gate_up_proj",
        "down_proj",
    ]
    embedding_modules = {}
    embedding_padding_modules = []

    def __init__(
        self,
        config: Qwen2Config,
        linear_method: Optional[LinearMethodBase] = None,
        lora_config: Optional[LoRAConfig] = None,
    ) -> None:
        del lora_config
        super().__init__()
        self.config = config
        self.linear_method = linear_method
        self.model = Qwen2Model(config, linear_method)

        if config.tie_word_embeddings:
            self.lm_head_weight = self.model.embed_tokens.weight
        else:
            self.lm_head = ParallelLMHead(config.vocab_size,
                                          config.hidden_size)
            self.lm_head_weight = self.lm_head.weight

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.sampler = Sampler()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: List[torch.Tensor],
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        hidden_states = self.model(input_ids, positions, kv_caches,
                                   attn_metadata)
        return hidden_states

    def compute_logits(self, hidden_states: torch.Tensor,
                       sampling_metadata: SamplingMetadata) -> torch.Tensor:
        logits = self.logits_processor(self.lm_head_weight, hidden_states,
                                       sampling_metadata)
        return logits

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> Optional[SamplerOutput]:
        next_tokens = self.sampler(logits, sampling_metadata)
        return next_tokens

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if self.config.tie_word_embeddings and "lm_head.weight" in name:
                continue
            for (param_name, weight_name, shard_id) in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader",
                                        default_weight_loader)
                weight_loader(param, loaded_weight)
