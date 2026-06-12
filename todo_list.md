0. 已完成：代码底座阅读与 Qwen2 接入
目标：
  理清现有 vLLM fork 中的 KV reuse 执行链路，并把 Qwen2/Qwen2.5 接入这套执行底座。
已完成范围：
    cache_blend/example/blend.py
    cache_blend/vllm_blend/vllm/model_executor/models/llama.py
    cache_blend/vllm_blend/vllm/model_executor/models/qwen2.py
    cache_blend/vllm_blend/vllm/attention/backends/xformers.py
已完成内容：
    确认 collect/check/status/old_kvs/imp_indices 的代码含义。
    确认旧代码的可复用部分是 KV 收集、状态传递、局部 token 计算和 KV 写回机制。
    已在 qwen2.py 中加入 cache_fuse_metadata、old_kvs、hack_kv、status 传递和 positions/residual 裁剪。
    已完成 Qwen2.5-0.5B smoke test。
通过标准：
    普通 llm.generate() 输出正常。
    collect=True 时每层能拿到 self_attn.hack_kv。
    check=True 时能进入 status=1/2，不报 shape/device 错。
状态：
    Done

1. 离线小模型 proxy 产物生成
目标：
  用小模型或量化模型离线计算 cacheclip 的 proxy 结果，生成可供大模型 reuse 读取的 proxy_indices。
核心原则：
    小模型的 old_kvs 只在小模型内部使用。
    小模型 full prompt KV 只用于计算小模型自己的 sensitivity。
    不把小模型 KV 张量和大模型 KV 张量直接相减。
    输出结果必须是 token/chunk 位置级别的 proxy_indices 或 proxy_scores。
需要实现：
    选择小模型，例如 Qwen2.5-0.5B。
    使用同一 tokenizer 构造 chunks 与 full prompt token 序列。
    小模型逐 chunk prefill，收集 small_old_kvs。
    小模型 full prompt prefill，得到 full prompt 路径上的 KV/value。
    在小模型内部计算 sensitivity score。
    支持 chunk-level score，并能展开为 token-level proxy_indices。
    强制保留 query/suffix token。
    保存 proxy 产物到离线文件。
建议输出格式：
    proxy_outputs/
      config.json
      samples.jsonl
      proxy_indices.pt 或 proxy_indices.jsonl
      proxy_scores.pt 或 proxy_scores.jsonl
      run.log
通过标准：
    每个样本都有可加载的 proxy_indices。
    proxy_indices 对应 full prompt token 下标。
    proxy_indices 排序、去重、device 转换逻辑明确。
    chunk span 与 token span 可追踪。
    不依赖大模型运行即可生成 proxy 产物。
预计时间：
    1 天

2. 大模型 Qwen2/Qwen2.5 reuse 入口脚本
目标：
  在现有 example 脚本基础上做 cacheclip 入口，让大模型读取离线 proxy_indices 并执行自己的 KV reuse。
建议文件：
    cache_blend/example/blend_qwen_cacheclip.py
需要实现：
    替换模型路径为大模型 Qwen2.5-7B。
    去掉 Mistral special token 硬编码。
    自动获取层数，替代 num_layer = 32。
    使用与离线 proxy 阶段一致的 tokenizer/chunk 构造。
    大模型逐 chunk prefill，收集 large_old_kvs。
    拼接得到大模型自己的 old_kvs。
    加载离线 proxy_indices。
    写入 cache_fuse_metadata：
      use_proxy_indices=True
      proxy_indices=...
      suffix_len=...
      recomp_ratio=...
    设置 check=True 执行大模型 reuse。
通过标准：
    num_samples=1 跑通。
    大模型 old_kvs 每层 shape 与 full prompt token 长度对齐。
    proxy_indices 能正确传入大模型运行时 metadata。
    cached generation 成功。
    normal generation 成功。
    不出现 device mismatch / shape mismatch。
预计时间：
    1 天

3. 修改 xformers.py 的 cacheclip selector 分支
目标：
  不使用旧代码中的 value_new - value_old selector，改为读取离线 proxy_indices 作为大模型 imp_indices 来源。
需要实现：
    在 status=1 分支中新增 use_proxy_indices 判断。
    use_proxy_indices=True 时：
      从 cache_fuse_metadata["proxy_indices"] 读取下标。
      转到当前 device。
      转为 long dtype。
      去重并排序。
      强制拼接 suffix/query token 下标。
      写入 cache_fuse_metadata["imp_indices"]。
      query = query[imp_indices]。
    use_proxy_indices=False 时：
      可以保留旧 selector 作为调试 fallback，但 cacheclip 主流程不使用。
    status=2 继续使用现有 KV 写回机制：
      key_old[imp_indices] = key
      value_old[imp_indices] = value
      key = key_old
      value = value_old
通过标准：
    use_proxy_indices=True 时完全由离线 proxy_indices 决定 imp_indices。
    不读取小模型 KV。
    不把小模型 value_old 与大模型 value_new 相减。
    suffix/query token 一定被保留。
    status=2 能正常完成大模型 KV 更新与复用。
预计时间：
    0.5-1 天

4. 离线 proxy + 大模型 reuse 联调 smoke test
目标：
  验证第一版顺序离线流程可用。
实验设置：
    1 条输入
    短上下文，例如 512/1024
    chunk_size=32
    recomp_ratio=0.15/0.2
    小模型先离线生成 proxy_indices
    大模型再加载 proxy_indices 执行 reuse
通过标准：
    小模型 proxy 产物生成成功。
    大模型 old_kvs 构造成功。
    proxy_indices 加载成功。
    大模型 cached generation 成功。
    大模型 normal generation 成功。
    不出现 device mismatch / shape mismatch。
    输出 TTFT、生成文本、proxy token 数量、recompute ratio。
预计时间：
    0.5 天

5. 小规模对比实验
目标：
  验证 cacheclip proxy selector 是否在质量接近时减少大模型计算成本。
对比组：
    Full prefill。
    大模型旧 selector fallback，仅作为工程 baseline。
    cacheclip：小模型/量化模型离线 proxy_indices。
    Random 同比例重算。
指标：
    TTFT。
    输出质量，QA 用 F1/EM，摘要用 Rouge-L。
    recompute ratio。
    proxy token 数量。
    成功率。
    显存占用。
实验规模：
    先做 5-10 个样本 smoke。
    再做 50 个样本小规模评估。
通过标准：
    结果保存为 JSON/CSV。
    能比较不同 selector 的 TTFT 与质量。
    能确认 cacheclip 是否值得继续做在线并行优化。
预计时间：
    1-2 天

6. 在线并行结构设计
目标：
  在离线顺序版跑通后，设计在线并行结构，降低端到端等待时间。
依赖：
    必须先完成离线 proxy + 大模型 reuse 联调。
设计方向：
    small_worker：计算 proxy_indices。
    large_worker：构造大模型 old_kvs。
    controller：等待 proxy_indices 和 large_old_kvs 都 ready 后触发大模型 reuse。
关键点：
    小模型和大模型使用独立 GPU 或独立进程。
    不在第一版强行让两个 vLLM engine 共享同一进程。
    明确传输内容只包括 proxy_indices、chunk spans、suffix_len、metadata，不传小模型 KV 给大模型。
通过标准：
    形成设计文档。
    明确进程/GPU 分配。
    明确中间数据格式。
    明确失败恢复与日志记录。
预计时间：
    0.5-1 天

7. 代码整理与文档更新
目标：
  让 cacheclip 实验可复现，且代码结构不混乱。
需要整理：
    离线 proxy 生成脚本。
    大模型 reuse 入口脚本。
    统一参数：
      small_model_path
      large_model_path
      dataset_path
      chunk_size
      recomp_ratio
      max_length
      output_dir
    统一输出：
      config.json
      proxy_outputs/
      metrics.json
      per_sample.jsonl
      run.log
    更新 README。
    更新实验说明。
通过标准：
    一条命令生成 proxy。
    一条命令跑大模型 reuse。
    输出目录可复现实验配置和结果。
    本地模型、数据、实验输出、编译产物不污染 git。
预计时间：
    0.5-1 天
