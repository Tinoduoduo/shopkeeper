from modelscope.hub.snapshot_download import snapshot_download

local_dir = r"D:\myapps\shopkeeper_brain\models\rerank"

snapshot_download(
    model_id="BAAI/bge-reranker-large",
    cache_dir=local_dir,
)

print("下载完成，模型目录：", local_dir)