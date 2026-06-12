"""Attention layer with xFormers and PagedAttention."""
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Type

import torch
from xformers import ops as xops
from xformers.ops.fmha.attn_bias import (AttentionBias,
                                         BlockDiagonalCausalMask,
                                         LowerTriangularMaskWithTensorBias,
                                         LowerTriangularFromBottomRightMask)

from vllm.attention.backends.abstract import (AttentionBackend, AttentionImpl,
                                              AttentionMetadata,
                                              AttentionMetadataPerStage)
from vllm.attention.ops.paged_attn import (PagedAttention,
                                           PagedAttentionMetadata)
from vllm.logger import init_logger

logger = init_logger(__name__)
CACHECLIP_DEBUG = os.environ.get("CACHECLIP_DEBUG") == "1"


class XFormersBackend(AttentionBackend):

    @staticmethod
    def get_impl_cls() -> Type["XFormersImpl"]:
        return XFormersImpl

    @staticmethod
    def make_metadata(*args, **kwargs) -> "XFormersMetadata":
        return XFormersMetadata(*args, **kwargs)

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
    ) -> Tuple[int, ...]:
        return PagedAttention.get_kv_cache_shape(num_blocks, block_size,
                                                 num_kv_heads, head_size)

    @staticmethod
    def swap_blocks(
        src_kv_cache: torch.Tensor,
        dst_kv_cache: torch.Tensor,
        src_to_dst: Dict[int, int],
    ) -> None:
        PagedAttention.swap_blocks(src_kv_cache, dst_kv_cache, src_to_dst)

    @staticmethod
    def copy_blocks(
        kv_caches: List[torch.Tensor],
        src_to_dists: Dict[int, List[int]],
    ) -> None:
        PagedAttention.copy_blocks(kv_caches, src_to_dists)


@dataclass
class XFormersMetadata(AttentionMetadataPerStage, PagedAttentionMetadata):
    """Metadata for XFormersbackend.

    NOTE: Any python object stored here is not updated when it is
    cuda-graph replayed. If you have values that need to be changed
    dynamically, it should be stored in tensor. The tensor has to be
    updated from `CUDAGraphRunner.forward` API.
    """
    # Currently, input sequences can only contain all prompts
    # or all decoding. True if all sequences are prompts.
    is_prompt: bool
    # (batch_size,). The prompt length per sequence. None if it is a decoding.
    prompt_lens: Optional[List[int]]
    # prompt_lens stored as a tensor.
    prompt_lens_tensor: Optional[torch.Tensor]

    # NOTE(sang): Definition of context_len, subquery_len, and seqlen.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seqlen ----------------------|
    #                                   |- subquery_len -|

    # WARNING(sang): context_len has different definition depending on if it is
    # prefill vs decoding. When it is prefill, it doesn't include new tokens.
    # When it is for decoding, it includes a new token.

    # Maximum subquery length in the batch.
    max_subquery_len: Optional[int]
    # FIXME: It is for flash attn.
    # Maximum prompt length in the batch.
    max_prompt_len: Optional[int]
    # (batch_size + 1,). The cumulative subquery lengths of the sequences in
    # the batch, used to index into subquery. E.g., if the subquery length
    # is [4, 6], it is [0, 4, 10].
    subquery_start_loc: Optional[torch.Tensor]
    # FIXME: It is for flash attn.
    # (batch_size + 1,). The cumulative sequence lengths of the sequences in
    # the batch, used to index into sequence. E.g., if the sequence length is
    # [4, 6], it is [0, 4, 10].
    seq_start_loc: Optional[torch.Tensor]

    # Whether or not if cuda graph is enabled.
    # Cuda-graph is currently enabled for decoding only.
    # TODO(woosuk): Move `use_cuda_graph` out since it's unrelated to attention.
    use_cuda_graph: bool

    def __post_init__(self):
        # Set during the execution of the first attention op.
        # It is a list because it is needed to set per prompt
        # when alibi slopes is used. It is because of the limitation
        # from xformer API.
        # will not appear in the __repr__ and __init__
        self.attn_bias: Optional[List[AttentionBias]] = None


class XFormersImpl(AttentionImpl):
    """
    If the input tensors contain prompt tokens, the layout is as follows:
    |<--------------- num_prefill_tokens ----------------->|	
    |<--prefill_0-->|<--prefill_1-->|...|<--prefill_N-1--->|

    Otherwise, the layout is as follows:	
    |<----------------- num_decode_tokens ------------------>|	
    |<--decode_0-->|..........|<--decode_M-1-->|<--padding-->|

    Generation tokens can contain padding when cuda-graph is used.
    Currently, prompt tokens don't contain any padding.

    The prompts might have different lengths, while the generation tokens
    always have length 1.

    If chunked prefill is enabled, prefill tokens and decode tokens can be
    batched together in a flattened 1D query.

    |<----- num_prefill_tokens ---->|<------- num_decode_tokens --------->|
    |<-prefill_0->|...|<-prefill_N-1->|<--decode_0-->|...|<--decode_M-1-->|

    Currently, cuda graph is disabled for chunked prefill, meaning there's no
    padding between prefill and decode tokens.
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: Optional[int] = None,
        alibi_slopes: Optional[List[float]] = None,
        sliding_window: Optional[int] = None,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.sliding_window = sliding_window
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes

        assert self.num_heads % self.num_kv_heads == 0
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        suppored_head_sizes = PagedAttention.get_supported_head_sizes()
        if head_size not in suppored_head_sizes:
            raise ValueError(
                f"Head size {head_size} is not supported by PagedAttention. "
                f"Supported head sizes are: {suppored_head_sizes}.")

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: Optional[torch.Tensor],
        attn_metadata: AttentionMetadata[XFormersMetadata],
        kv_scale: float,
        
        status: int,
        cache_fuse_metadata: dict,
        old_kv,
    ) -> torch.Tensor:
        """Forward pass with xFormers and PagedAttention.

        Args:
            query: shape = [num_tokens, num_heads * head_size]
            key: shape = [num_tokens, num_kv_heads * head_size]
            value: shape = [num_tokens, num_kv_heads * head_size]
            kv_cache = [2, num_blocks, block_size * num_kv_heads * head_size]
            attn_metadata: Metadata for attention.
        Returns:
            shape = [num_tokens, num_heads * head_size]
        """
        num_tokens, hidden_size = query.shape
        query = query.view(-1, self.num_heads, self.head_size)
        key = key.view(-1, self.num_kv_heads, self.head_size)
        value = value.view(-1, self.num_kv_heads, self.head_size)

        # Jiayi modified start
        # TODO(Jiayi): The following `view`s can be saved
        # xuhengyuan: L200 - L202，cacheclip reuse/check/direct-old-kv 路径都需要读取当前层独立 chunk prefill 得到的 old KV。
        # TODO: MVP阶段实现为 status=1 在 check_layer 做 KV merge、status=3 在非 check_layer 直接使用 old_kv；并行加速时 old_kv 仍由 large_worker 本地持有，不新增跨模型 KV object。
        if status in [1, 2, 3]:
            key_old = old_kv[0].view(-1, self.num_kv_heads, self.head_size)
            value_old = old_kv[1].view(-1, self.num_kv_heads, self.head_size)
        
        if status in [1]:
            last_len = cache_fuse_metadata['suffix_len']
            total_len = value.shape[0]
            last_indices = torch.arange(total_len - last_len,
                                        total_len,
                                        device=query.device,
                                        dtype=torch.long)

            # xuhengyuan: L214 - L253，cacheclip 在 check_layer 进入 status=1 时生成或读取需要重算 KV 的 token 下标。
            # TODO: MVP阶段实现为小模型离线生成 proxy_indices、大模型 check_layer 读取后做 KV merge；并行加速时此处需要接收 ProxyResult.recompute_indices，调用关系变为 controller -> large_worker -> xformers，不需要传递小模型 KV，需要新增 ProxyResult object。
            cacheclip_mode = cache_fuse_metadata.get("cacheclip_mode")
            if (cacheclip_mode == "reuse"
                    and cache_fuse_metadata.get("use_proxy_indices")):
                # xuhengyuan: L219 - L224，reuse 模式直接读取离线 proxy_indices，语义是 check_layer 需要重算新 KV 的 token 下标。
                # TODO: MVP阶段实现为从文件加载后写入 metadata；并行加速时此处需要修改为从 ProxyResult.recompute_indices 写入 metadata。
                top_indices = torch.as_tensor(
                    cache_fuse_metadata["proxy_indices"],
                    device=query.device,
                    dtype=torch.long)
                if CACHECLIP_DEBUG:
                    logger.info("cacheclip reuse selector: total_len=%d "
                                "suffix_len=%d recompute_tokens=%d",
                                total_len, last_len, top_indices.numel())
            elif cacheclip_mode == "proxy":
                # xuhengyuan: L225 - L234，proxy 模式显式使用小模型自己的 value_new - value_old 差值算法生成重算 token 分数。
                # TODO: MVP阶段实现为小模型脚本从 metadata 读取并保存；并行加速时此处需要修改为 small_worker 返回 ProxyResult.proxy_scores。
                topk_num = int((total_len - last_len) *
                               cache_fuse_metadata["recomp_ratio"])
                temp_diff = torch.sum(
                    (value[:-last_len, :, :] - value_old[:-last_len, :, :])**2,
                    dim=[1, 2])
                top_indices = torch.topk(temp_diff, k=topk_num).indices
                cache_fuse_metadata["proxy_scores"] = temp_diff.detach().cpu()
                if CACHECLIP_DEBUG:
                    logger.info("cacheclip proxy selector: total_len=%d "
                                "suffix_len=%d prefix_len=%d topk_num=%d",
                                total_len, last_len, total_len - last_len,
                                topk_num)
            else:
                # xuhengyuan: L235 - L243，fallback 保留旧 selector 逻辑，仅用于调试或对照，不作为 cacheclip 主流程。
                # TODO: MVP阶段实现为兼容旧路径；并行加速时 cacheclip online path 不应进入该分支。
                topk_num = int((total_len - last_len) *
                               cache_fuse_metadata["recomp_ratio"])
                temp_diff = torch.sum(
                    (value[:-last_len, :, :] - value_old[:-last_len, :, :])**2,
                    dim=[1, 2])
                top_indices = torch.topk(temp_diff, k=topk_num).indices

            # xuhengyuan: L245 - L249，统一排序、去重并强制保留 suffix/query token 为需要重算 KV 的 token。
            # TODO: MVP阶段实现为每次 status=1 都在 backend 内补 suffix；并行加速时可改为 ProxyResult 在 controller 侧预先规范化，backend 仅做 device 转换。
            top_indices = torch.unique(torch.cat([top_indices, last_indices]),
                                       sorted=True)
            cache_fuse_metadata["imp_indices"] = top_indices
            if cacheclip_mode == "proxy":
                # xuhengyuan: L250 - L253，proxy 模式把最终重算 token 下标写回 metadata，离线入口脚本负责保存到文件。
                # TODO: MVP阶段实现为 metadata 字段传出；并行加速时此处需要改为 small_worker 构造 ProxyResult.recompute_indices。
                cache_fuse_metadata["proxy_indices"] = top_indices.detach().cpu()
            
        #if status in [0] and cache_fuse_metadata["original_slot_mapping"]==None and cache_fuse_metadata['check']:
        #    cache_fuse_metadata["original_slot_mapping"] = attn_metadata.slot_mapping#.clone()
        #    cache_fuse_metadata["key_shape"] = key.shape
        #    cache_fuse_metadata["value_shape"] = value.shape
        #    cache_fuse_metadata["kv_cache_string_dtype"] = "auto"
        cache_fuse_metadata["kv_cache_dtype"] = value.dtype
        
        # Jiayi: whether partial update or full update at check layer
        if status in [1]:
            imp_indices = cache_fuse_metadata["imp_indices"]
            # xuhengyuan: L263 - L270，check_layer 对 proxy/diff 选出的 token 使用新 KV，其余 token 复用 old_kv；query 不裁剪，输出仍保持 full sequence。
            # TODO: MVP阶段实现为先算 full K/V 再做 merge 验证语义；并行加速时此处需要改为只对 recompute_indices 做 K/V projection，调用关系变为 large_worker -> selective_qkv_projector -> xformers，需要新增 SelectiveKVProjector object。
            key_old[imp_indices] = key[imp_indices]
            value_old[imp_indices] = value[imp_indices]
            key = key_old
            value = value_old
            if CACHECLIP_DEBUG:
                logger.info("cacheclip check_layer kv_merge: full_tokens=%d "
                            "recompute_tokens=%d query_tokens=%d",
                            key.shape[0], imp_indices.numel(),
                            query.shape[0])
            
        
        if status in [2]:
            imp_indices = cache_fuse_metadata["imp_indices"]
            key_old[imp_indices] = key 
            value_old[imp_indices] = value
            key = key_old
            value = value_old

        if status in [3]:
            # xuhengyuan: L280 - L284，非 check_layer 在当前 MVP 中不做 diff/top-k，直接使用该层 old_kv 作为 attention K/V。
            # TODO: MVP阶段实现为大模型非 check_layer 直接复用 large_old_kv；并行加速时若要恢复 CacheBlend 后续层 partial recompute，此处需要改为接收 LayerReusePolicy object。
            key = key_old
            value = value_old
            if CACHECLIP_DEBUG:
                logger.info("cacheclip non_check_layer old_kv_direct: "
                            "full_tokens=%d query_tokens=%d", key.shape[0],
                            query.shape[0])
        
        if kv_cache is not None:
            key_cache, value_cache = PagedAttention.split_kv_cache(
                kv_cache, self.num_kv_heads, self.head_size)
            

            #if status in [2]:
                # TODO(Jiayi): This is full update/ Do we need partial update? 
            #    PagedAttention.write_to_paged_cache(key, value, key_cache,
            #                                        value_cache,
            #                                        cache_fuse_metadata["our_slot_mapping"],
            #                                        attn_metadata.kv_cache_dtype,
            #                                        kv_scale)
            #else:
            # Reshape the input keys and values and store them in the cache.
            # If kv_cache is not provided, the new key and value tensors are
            # not cached. This happens during the initial memory profiling run.
            #    PagedAttention.write_to_paged_cache(key, value, key_cache,
            #                                        value_cache,
            #                                        attn_metadata.slot_mapping,
            #                                        attn_metadata.kv_cache_dtype,
            #                                        kv_scale)
            PagedAttention.write_to_paged_cache(key, value, key_cache,
                                                value_cache,
                                                attn_metadata.slot_mapping,
                                                attn_metadata.kv_cache_dtype,
                                                kv_scale)
        
        
        # TODO(Jiayi): need to change num prefill tokens accordingly
        # xuhengyuan: L315 - L328，只有旧 CacheBlend status=2 保留 partial sequence 形状；cacheclip status=1/3 都保持 full query/full output。
        # TODO: MVP阶段实现为 status=1 check_layer 和 status=3 非 check_layer 均不裁剪 query；若后续恢复逐层 partial recompute，需要由 LayerReusePolicy 决定是否进入 status=2。
        if status in [2]:
            num_prefill_tokens = attn_metadata.num_prefill_tokens
            num_decode_tokens = attn_metadata.num_decode_tokens
            output = torch.empty_like(query)
            decode_query = None
            query = query
            key = key[:num_prefill_tokens]
            value = value[:num_prefill_tokens]
            
            assert query.shape[0] == len(cache_fuse_metadata["imp_indices"])
            #assert decode_query.shape[0] == num_decode_tokens
        else:
            num_prefill_tokens = attn_metadata.num_prefill_tokens
            num_decode_tokens = attn_metadata.num_decode_tokens
            assert key.shape[0] == num_prefill_tokens + num_decode_tokens
            assert value.shape[0] == num_prefill_tokens + num_decode_tokens

            output = torch.empty_like(query)
            # Query for decode. KV is not needed because it is already cached.
            decode_query = query[num_prefill_tokens:]
            # QKV for prefill.
            query = query[:num_prefill_tokens]
            key = key[:num_prefill_tokens]
            value = value[:num_prefill_tokens]

            assert query.shape[0] == num_prefill_tokens
            assert decode_query.shape[0] == num_decode_tokens

        if prefill_meta := attn_metadata.prefill_metadata:
            # Prompt run.
            if kv_cache is None or prefill_meta.block_tables.numel() == 0:
                # normal attention.
                # block tables are empty if the prompt does not have a cached
                # prefix.
                
                out = self._run_memory_efficient_xformers_forward(
                    query, key, value, prefill_meta, status, cache_fuse_metadata)
                
                #assert out.shape == output[:num_prefill_tokens].shape
                #output[:num_prefill_tokens] = out
                output = out
            else:
                # prefix-enabled attention
                # TODO(Hai) this triton kernel has regression issue (broke) to
                # deal with different data types between KV and FP8 KV cache,
                # to be addressed separately.
                out = PagedAttention.forward_prefix(
                    query,
                    key,
                    value,
                    key_cache,
                    value_cache,
                    prefill_meta.block_tables,
                    prefill_meta.subquery_start_loc,
                    prefill_meta.prompt_lens_tensor,
                    prefill_meta.context_lens,
                    prefill_meta.max_subquery_len,
                    self.alibi_slopes,
                )
                assert output[:num_prefill_tokens].shape == out.shape
                output[:num_prefill_tokens] = out

        if decode_meta := attn_metadata.decode_metadata:
            output[num_prefill_tokens:] = PagedAttention.forward_decode(
                decode_query,
                key_cache,
                value_cache,
                decode_meta.block_tables,
                decode_meta.context_lens,
                decode_meta.max_context_len,
                attn_metadata.kv_cache_dtype,
                self.num_kv_heads,
                self.scale,
                self.alibi_slopes,
                kv_scale,
            )

        # Reshape the output tensor.
        return output.view(-1, self.num_heads * self.head_size)

    def _run_memory_efficient_xformers_forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: XFormersMetadata,
        status,
        cache_fuse_metadata,
    ) -> torch.Tensor:
        """Attention for 1D query of multiple prompts. Multiple prompt
        tokens are flattened in to `query` input.

        See https://facebookresearch.github.io/xformers/components/ops.html
        for API spec.

        Args:
            output: shape = [num_prefill_tokens, num_heads, head_size]
            query: shape = [num_prefill_tokens, num_heads, head_size]
            key: shape = [num_prefill_tokens, num_kv_heads, head_size]
            value: shape = [num_prefill_tokens, num_kv_heads, head_size]
            attn_metadata: Metadata for attention.
        """
        assert attn_metadata.prompt_lens is not None
        original_query = query
        if self.num_kv_heads != self.num_heads:
            # GQA/MQA requires the shape [B, M, G, H, K].
            # Note that the output also has the same shape (which is different
            # from a spec from the doc).
            query = query.view(query.shape[0], self.num_kv_heads,
                               self.num_queries_per_kv, query.shape[-1])
            key = key[:, :,
                      None, :].expand(key.shape[0], self.num_kv_heads,
                                      self.num_queries_per_kv, key.shape[-1])
            value = value[:, :,
                          None, :].expand(value.shape[0], self.num_kv_heads,
                                          self.num_queries_per_kv,
                                          value.shape[-1])
        # Set attention bias if not provided. This typically happens at
        # the very attention layer of every iteration.
        # FIXME(woosuk): This is a hack.
        if attn_metadata.attn_bias is None:
            if self.alibi_slopes is None:
                # TODO(Jiayi): please pre-allocate mask for faster inference
                #if cache_fuse_metadata["check"]:
                #    attn_metadata.attn_bias = _fetch_maetrailized_mask_gqa(query.shape[0], self.num_kv_heads, self.num_queries_per_kv, query.device,query.dtype)
                #else:
                attn_metadata.attn_bias = BlockDiagonalCausalMask.from_seqlens(
                                                attn_metadata.prompt_lens)
                '''
                attn_bias = BlockDiagonalCausalMask.from_seqlens(
                    attn_metadata.prompt_lens)
                if self.sliding_window is not None:
                    attn_bias = attn_bias.make_local_attention(
                        self.sliding_window)
                attn_metadata.attn_bias = [attn_bias]
                '''
            else:
                attn_metadata.attn_bias = _make_alibi_bias(
                    self.alibi_slopes, self.num_kv_heads, query.dtype,
                    attn_metadata.prompt_lens)

        # No alibi slopes.
        # TODO(woosuk): Too many view operations. Let's try to reduce
        # them in the future for code readability.
        if self.alibi_slopes is None:
            # Add the batch dimension.
            query = query.unsqueeze(0)
            key = key.unsqueeze(0)
            value = value.unsqueeze(0)
            
            # xuhengyuan: L467 - L478，只有旧 partial status=2 使用专用 partial bias；cacheclip status=1/3 保持 full sequence attention bias。
            # TODO: MVP阶段实现为 check_layer merge 和非 check_layer old_kv 复用都走普通 full causal mask；若恢复 CacheBlend 后续 partial recompute，此处继续仅让 status=2 使用 partial bias。
            if status in [2]:
                #import pdb
                #pdb.set_trace()
                out = xops.memory_efficient_attention_forward(
                        query,
                        key,
                        value,
                        attn_bias=cache_fuse_metadata["attn_bias"],
                        p=0.0,
                        scale=self.scale,
                    )
            else:
                out = xops.memory_efficient_attention_forward(
                query,
                key,
                value,
                attn_bias=attn_metadata.attn_bias,
                p=0.0,
                scale=self.scale)
            '''
            out = xops.memory_efficient_attention_forward(
                query,
                key,
                value,
                attn_bias=attn_metadata.attn_bias[0],
                p=0.0,
                scale=self.scale)
            '''
            
            return out.view_as(original_query)

        # Attention with alibi slopes.
        # FIXME(woosuk): Because xformers does not support dynamic sequence
        # lengths with custom attention bias, we process each prompt one by
        # one. This is inefficient, especially when we have many short prompts.
        output = torch.empty_like(original_query)
        start = 0
        for i, prompt_len in enumerate(attn_metadata.prompt_lens):
            end = start + prompt_len
            out = xops.memory_efficient_attention_forward(
                query[None, start:end],
                key[None, start:end],
                value[None, start:end],
                attn_bias=attn_metadata.attn_bias[i],
                p=0.0,
                scale=self.scale)
            # TODO(woosuk): Unnecessary copy. Optimize.
            output[start:end].copy_(out.view_as(original_query[start:end]))
            start += prompt_len
        return output


def _make_alibi_bias(
    alibi_slopes: torch.Tensor,
    num_kv_heads: int,
    dtype: torch.dtype,
    prompt_lens: List[int],
) -> LowerTriangularMaskWithTensorBias:
    attn_biases = []
    for prompt_len in prompt_lens:
        bias = torch.arange(prompt_len, dtype=dtype)
        # NOTE(zhuohan): HF uses
        #     `bias = bias[None, :].repeat(prompt_len, 1)`
        # here. We find that both biases give the same results, but
        # the bias below more accurately follows the original ALiBi
        # paper.
        # Calculate a matrix where each element represents ith element- jth
        # element.
        bias = bias[None, :] - bias[:, None]

        padded_len = (prompt_len + 7) // 8 * 8
        num_heads = alibi_slopes.shape[0]
        bias = torch.empty(
            1,  # batch size
            num_heads,
            prompt_len,
            padded_len,
            device=alibi_slopes.device,
            dtype=dtype,
        )[:, :, :, :prompt_len].copy_(bias)
        bias.mul_(alibi_slopes[:, None, None])
        if num_heads != num_kv_heads:
            bias = bias.unflatten(1, (num_kv_heads, num_heads // num_kv_heads))
        attn_biases.append(LowerTriangularMaskWithTensorBias(bias))

    return attn_biases

def _make_partial_bias_gqa(cache_fuse_metadata, 
                       device,
                       num_kv_heads,
                       num_queries_per_kv,):
    seq_len = cache_fuse_metadata['org_seq_len']
    padded_len = (seq_len + 7) // 8 * 8
    dtype = cache_fuse_metadata['kv_cache_dtype']
    imp_indices = cache_fuse_metadata['imp_indices']
    attn_mask = torch.triu(torch.ones(padded_len,
                                      padded_len,
                                      dtype=dtype,
                                      device=device),
                           diagonal=1)
    #FIXME(Jiayi): The first 1 (bsz) is a hack
    attn_mask = (attn_mask * torch.finfo(dtype).min).view(1, 
                                                          1, 1, padded_len, padded_len) #FIXME(Jiayi): Now only focus on bsz=1
    attn_mask = attn_mask[:,:,:,imp_indices]
    attn_mask = attn_mask.expand(1,
                                 num_kv_heads,num_queries_per_kv,-1,-1)
    #import pdb
    #pdb.set_trace()
    attn_mask_padded = torch.empty(
        1,
        num_kv_heads,
        num_queries_per_kv,
        len(imp_indices),
        padded_len,
        device=device,
        dtype=dtype,
    ).copy_(attn_mask)[:, :, :, :, :seq_len]
    #attn_mask_padded = LowerTriangularMaskWithTensorBias(attn_mask_padded)
    return attn_mask_padded

def _fetch_maetrailized_mask_gqa(q_len,num_kv_heads,num_queries_per_kv,device,dtype):
    seq_len = q_len
    padded_len = (seq_len + 7) // 8 * 8
    attn_mask = torch.triu(torch.ones(seq_len,
                                      padded_len,
                                      dtype=dtype,
                                      device=device),
                           diagonal=1)
    #FIXME(Jiayi): The first 1 (bsz) is a hack
    attn_mask = (attn_mask * torch.finfo(dtype).min).view(#1,
                                                          1, 1, seq_len, padded_len) #FIXME(Jiayi): Now only focus on bsz=1
    attn_mask = attn_mask.expand(#1,
                                 num_kv_heads, num_queries_per_kv,-1,-1)
    
    attn_mask_padded = torch.empty(
        #1,
        num_kv_heads,
        num_queries_per_kv,
        seq_len,
        padded_len,
        device=device,
        dtype=dtype,
    ).copy_(attn_mask)[#:, 
                       :, :, :, :seq_len]
    #attn_mask_padded = LowerTriangularMaskWithTensorBias(attn_mask_padded)
    return attn_mask_padded