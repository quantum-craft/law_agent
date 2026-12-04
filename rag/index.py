"""把兩種切法寫進 Chroma.

- articles: 一條一段. 每條條文一筆, 向量化的是條號, 章名和條文全文. 這是對照組.
- forest:   一棵樹一段. 向量化的是樹的標題, 應用情境和典型問法; 命中後回傳整棵樹的條文.
            FOREST_EMBED=full 時, 條文全文也一起向量化.

索引放在 data/chroma/ (不進版控). 條文, 森林或 embedding 模型有變動時會自動重建.
"""

import hashlib
import json
import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.embeddings import embedding_id, get_embeddings
from rag.forest import FOREST_PATH, Forest, load_forest, tree_text
from rag.laws import DATA_DIR, Article, in_force, load_laws
from rag.references import extract_edges

MODES = ("forest", "articles")
DEFAULT_PERSIST_DIR = DATA_DIR / "chroma"


def persist_dir() -> Path:
    return Path(os.getenv("CHROMA_DIR") or DEFAULT_PERSIST_DIR)


def article_documents(articles: dict[str, Article]) -> list[Document]:
    return [
        Document(
            page_content=f"{a.citation}（{a.chapter}）\n{a.text}",
            metadata={"id": a.id, "law": a.law, "chapter": a.chapter},
        )
        for a in in_force(articles).values()
    ]


def forest_documents(forest: Forest, include_questions: bool = True, include_text: bool = False) -> list[Document]:
    """每棵樹一筆. 向量化的內容預設是標題, 應用情境和典型問法.

    include_text=True 時再接上整棵樹的條文全文 (含罰則), 也就是把「說明」和「條文」一起向量化.
    """

    articles = load_laws()
    edges = extract_edges(articles) if include_text else []
    docs = []
    for t in forest.trees:
        content = t.embed_text if include_questions else f"{t.title}\n{t.scenario}"
        if include_text:
            content += "\n\n" + tree_text(t, articles, edges)
        docs.append(Document(page_content=content, metadata={"id": t.id, "title": t.title}))
    return docs


def forest_embeds_text() -> bool:
    """環境變數 FOREST_EMBED: scenario (預設, 只向量化情境) 或 full (情境加條文全文)."""

    value = (os.getenv("FOREST_EMBED") or "scenario").strip().lower()
    if value not in ("scenario", "full"):
        raise ValueError(f"環境變數 FOREST_EMBED 的值 {value!r} 不支援, 可用的值: scenario, full")
    return value == "full"


def documents(mode: str) -> list[Document]:
    if mode == "articles":
        return article_documents(load_laws())
    if mode == "forest":
        return forest_documents(load_forest(), include_text=forest_embeds_text())
    raise ValueError(f"mode 必須是 {MODES} 其中之一, 收到 {mode!r}")


def build_store(docs: list[Document], embeddings: Embeddings, name: str, directory: Path | None = None) -> Chroma:
    """建立一個新的 collection. directory 為 None 時只放在記憶體 (評測用)."""

    store = Chroma(
        collection_name=name,
        embedding_function=embeddings,
        persist_directory=str(directory) if directory else None,
        collection_metadata={"hnsw:space": "cosine"},
    )
    store.add_documents(docs, ids=[d.metadata["id"] for d in docs])
    return store


def _fingerprint(docs: list[Document]) -> str:
    h = hashlib.sha256(embedding_id().encode("utf-8"))
    for d in docs:
        h.update(d.metadata["id"].encode("utf-8"))
        h.update(d.page_content.encode("utf-8"))
    return h.hexdigest()


def ensure_store(mode: str, rebuild: bool = False) -> Chroma:
    """開啟 mode 對應的索引; 不存在或內容過期就重建."""

    docs = documents(mode)
    directory = persist_dir()
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / f"{mode}.fingerprint.json"
    fingerprint = _fingerprint(docs)
    embeddings = get_embeddings()
    name = f"law_{mode}"

    current = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
    if not rebuild and current.get("fingerprint") == fingerprint:
        return Chroma(collection_name=name, embedding_function=embeddings, persist_directory=str(directory))

    Chroma(collection_name=name, embedding_function=embeddings, persist_directory=str(directory)).delete_collection()
    store = build_store(docs, embeddings, name, directory)
    marker.write_text(
        json.dumps({"fingerprint": fingerprint, "embedding": embedding_id(), "documents": len(docs)}, ensure_ascii=False),
        encoding="utf-8",
    )
    return store


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    for m in MODES:
        s = ensure_store(m, rebuild=True)
        print(f"{m}: {len(documents(m))} 筆, embedding = {embedding_id()}, 位置 = {persist_dir()}")
    print(f"森林檔: {FOREST_PATH}")
