"""Embedding 模型的選擇, 由環境變數 EMBEDDING_PROVIDER 決定.

- ollama (預設): 本機 Ollama 的 embedding 模型, 不需要 API key. 模型由 OLLAMA_EMBEDDING_MODEL 指定.
- openai: OPENAI_EMBEDDING_MODEL, 使用 OPENAI_API_KEY.
- azure: AZURE_EMBEDDING_DEPLOYMENT 指向的部署.
- hash: 不用任何模型的字元 n-gram 雜湊向量. 只比對字面, 沒有語意,
  用途是讓測試和沒有模型的環境也能把整條流程跑過一次, 不是拿來比較檢索品質的.
"""

import hashlib
import math
import os

from langchain_core.embeddings import Embeddings

SUPPORTED_EMBEDDING_PROVIDERS = ("ollama", "openai", "azure", "hash")
DEFAULT_OLLAMA_EMBEDDING_MODEL = "bge-m3"
DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"


class HashEmbeddings(Embeddings):
    """字元 unigram + bigram 雜湊到固定維度, 再做 L2 正規化."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        chars = [c for c in text if not c.isspace()]
        grams = chars + [a + b for a, b in zip(chars, chars[1:])]
        for g in grams:
            h = int.from_bytes(hashlib.md5(g.encode("utf-8")).digest()[:8], "big")
            vec[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embedding_provider() -> str:
    provider = (os.getenv("EMBEDDING_PROVIDER") or "ollama").strip().lower()
    if provider not in SUPPORTED_EMBEDDING_PROVIDERS:
        raise ValueError(
            f"環境變數 EMBEDDING_PROVIDER 的值 {provider!r} 不支援, "
            f"可用的值: {', '.join(SUPPORTED_EMBEDDING_PROVIDERS)}"
        )
    return provider


def embedding_id() -> str:
    """供應商加模型名稱. 索引建立時記下來, 換了模型就會重建."""

    provider = get_embedding_provider()
    if provider == "ollama":
        return f"ollama:{os.getenv('OLLAMA_EMBEDDING_MODEL') or DEFAULT_OLLAMA_EMBEDDING_MODEL}"
    if provider == "openai":
        return f"openai:{os.getenv('OPENAI_EMBEDDING_MODEL') or DEFAULT_OPENAI_EMBEDDING_MODEL}"
    if provider == "azure":
        return f"azure:{os.getenv('AZURE_EMBEDDING_DEPLOYMENT') or ''}"
    return "hash:1024"


def get_embeddings() -> Embeddings:
    provider = get_embedding_provider()

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=os.getenv("OLLAMA_EMBEDDING_MODEL") or DEFAULT_OLLAMA_EMBEDDING_MODEL,
            base_url=os.getenv("OLLAMA_BASE_URL") or None,
        )

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL") or DEFAULT_OPENAI_EMBEDDING_MODEL)

    if provider == "azure":
        from langchain_openai import AzureOpenAIEmbeddings

        deployment = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
        if not deployment:
            raise ValueError("EMBEDDING_PROVIDER=azure 時, 環境變數 AZURE_EMBEDDING_DEPLOYMENT 未設定或為空值")
        return AzureOpenAIEmbeddings(azure_deployment=deployment)

    return HashEmbeddings()
