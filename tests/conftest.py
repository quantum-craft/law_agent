import os

# 測試不依賴任何模型或金鑰: embedding 用字元雜湊, 索引放在暫存目錄.
os.environ["EMBEDDING_PROVIDER"] = "hash"
os.environ.setdefault("LLM_PROVIDER", "ollama")
os.environ.setdefault("OLLAMA_MODEL", "test-model")
