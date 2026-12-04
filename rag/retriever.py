"""檢索: 把查詢結果整理成可以直接交給模型的內容."""

import os
from dataclasses import dataclass
from functools import lru_cache

from langchain_chroma import Chroma

from rag.forest import load_forest, tree_article_ids, tree_text
from rag.index import MODES, ensure_store
from rag.laws import load_laws
from rag.references import extract_edges

DEFAULT_K = {"forest": 2, "articles": 5}


@dataclass(frozen=True)
class Hit:
    id: str  # 樹的 id 或條文 id
    title: str
    distance: float  # cosine distance, 越小越接近
    article_ids: frozenset[str]  # 這筆結果裡模型看得到的條文
    text: str  # 交給模型的內容


def get_retrieval_mode() -> str:
    mode = (os.getenv("RETRIEVAL_MODE") or "forest").strip().lower()
    if mode not in MODES:
        raise ValueError(f"環境變數 RETRIEVAL_MODE 的值 {mode!r} 不支援, 可用的值: {', '.join(MODES)}")
    return mode


def get_retrieval_k(mode: str) -> int:
    return int(os.getenv("RETRIEVAL_K") or DEFAULT_K[mode])


class LawRetriever:
    def __init__(self, mode: str, store: Chroma, k: int | None = None):
        if mode not in MODES:
            raise ValueError(f"mode 必須是 {MODES} 其中之一, 收到 {mode!r}")
        self.mode = mode
        self.store = store
        self.k = k or DEFAULT_K[mode]
        self.articles = load_laws()
        self.edges = extract_edges(self.articles)
        self.trees = load_forest().by_id()

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        results = self.store.similarity_search_with_score(query, k=k or self.k)
        return [self._hit(doc.metadata["id"], distance) for doc, distance in results]

    def _hit(self, doc_id: str, distance: float) -> Hit:
        if self.mode == "forest":
            tree = self.trees[doc_id]
            return Hit(
                id=doc_id,
                title=tree.title,
                distance=distance,
                article_ids=frozenset(tree_article_ids(tree, self.articles, self.edges)),
                text=tree_text(tree, self.articles, self.edges),
            )
        article = self.articles[doc_id]
        return Hit(
            id=doc_id,
            title=article.citation,
            distance=distance,
            article_ids=frozenset({doc_id}),
            text=f"{article.citation}\n{article.text}",
        )


@lru_cache(maxsize=2)
def get_retriever(mode: str | None = None) -> LawRetriever:
    """Agent 用的檢索器. 第一次呼叫時索引不存在會自動建立."""

    mode = mode or get_retrieval_mode()
    return LawRetriever(mode, ensure_store(mode), get_retrieval_k(mode))
