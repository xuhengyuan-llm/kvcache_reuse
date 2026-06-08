from modelscope.hub.snapshot_download import snapshot_download

# 指定模型 ID (ModelScope 上的标准路径)
model_id = 'Qwen/Qwen2.5-0.5B-Instruct'

# 指定你想保存模型的本地目录 (可自定义)
# 如果不填 cache_dir，默认会下载到 ~/.cache/modelscope/hub/ 目录下
local_save_dir = 'qwen2.5_0.5b'

print(f"开始从 ModelScope 下载模型: {model_id}")

# 执行下载
model_dir = snapshot_download(
    model_id=model_id,
    cache_dir=local_save_dir,
    revision='master' # 可选：如果需要特定版本，可以在这里指定
)

print(f"🎉 模型下载完成！模型文件已保存在: {model_dir}")