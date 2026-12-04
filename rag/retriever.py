"""檢索: 把查詢結果整理成可以直接交給模型的內容."""

import os
from dataclasses import dataclass
from functools import lru_cache

from langchain_chroma import Chroma

from rag.embeddings import embedding_id
from rag.forest import load_forest, tree_article_ids, tree_text
from rag.index import MODES, ensure_store
from rag.laws import load_laws
from rag.references import extract_edges

DEFAULT_K = {"forest": 2, "articles": 5}
# 第二棵樹和問題的距離比第一棵遠太多時, 它多半不相關, 帶回去只是讓模型多讀一千多字.
# 門檻和 embedding 模型的距離分布有關, 所以只對量過的模型設預設值; 其他模型預設不篩選.
# bge-m3: 評測的 50 題裡, 需要第二棵樹的 6 題距離差都在 0.018 以內, 其餘 44 題的中位數是 0.08.
# 取 0.05, 約為前者的三倍, 留一些餘裕. 數字來源: evaluation/run_eval.py 的門檻掃描.
DEFAULT_MAX_GAP: dict[tuple[str, str], float] = {("forest", "ollama:bge-m3"): 0.05}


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


def get_retrieval_max_gap(mode: str) -> float | None:
    """第二筆以後的結果, 和第一筆的距離差超過這個值就略過. RETRIEVAL_MAX_GAP=off 表示全部保留."""

    value = (os.getenv("RETRIEVAL_MAX_GAP") or "").strip().lower()
    if value == "off":
        return None
    return float(value) if value else DEFAULT_MAX_GAP.get((mode, embedding_id()))


def within_gap(distances: list[float], max_gap: float | None) -> int:
    """依距離由近到遠排好的結果裡, 要保留前幾筆. 第一筆一定保留."""

    if max_gap is None or not distances:
        return len(distances)
    return sum(d - distances[0] <= max_gap for d in distances)


class LawRetriever:
    def __init__(self, mode: str, store: Chroma, k: int | None = None, max_gap: float | None = None):
        if mode not in MODES:
            raise ValueError(f"mode 必須是 {MODES} 其中之一, 收到 {mode!r}")
        self.mode = mode
        self.store = store
        self.k = k or DEFAULT_K[mode]
        self.max_gap = max_gap
        self.articles = load_laws()
        self.edges = extract_edges(self.articles)
        self.trees = load_forest().by_id()

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        results = sorted(self.store.similarity_search_with_score(query, k=k or self.k), key=lambda r: r[1])
        keep = within_gap([distance for _, distance in results], self.max_gap)
        return [self._hit(doc.metadata["id"], distance) for doc, distance in results[:keep]]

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
    return LawRetriever(mode, ensure_store(mode), get_retrieval_k(mode), get_retrieval_max_gap(mode))
