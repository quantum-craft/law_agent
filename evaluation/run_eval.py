"""比較兩種切法的檢索結果: 一條一段 (articles) 對 dependency forest (forest).

每一題標了「完整回答必須看到的條文」(gold). 對每種設定計算:
- 完整率: gold 的條文全部出現在取回的內容裡的題數比例. 這是主要指標,
  因為少一條 (例如只拿到母法, 沒拿到施行細則的計算方式) 回答就不完整.
- 平均召回: 每題 gold 條文被取回的比例, 取平均.
- 命中率: 至少取回一條 gold 的題數比例.
- 平均字數: 取回內容的平均字數, 也就是交給模型的 context 成本.

用法:
    uv run python -m evaluation.run_eval                 # 使用 .env 設定的 embedding
    uv run python -m evaluation.run_eval --show-misses   # 列出沒有完整取回的題目
    uv run python -m evaluation.run_eval --json evaluation/results/bge-m3.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

from rag.embeddings import embedding_id, get_embeddings
from rag.forest import load_forest
from rag.index import article_documents, build_store, forest_documents
from rag.laws import load_laws
from rag.retriever import LawRetriever, within_gap

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"
# 掃描「第二棵樹和第一棵的距離差超過多少就略過」的門檻 (cosine distance)
GAPS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15, 0.20]
KIND_LABELS = {
    "single": "單一條文",
    "cross_article": "跨條文",
    "cross_law": "母法加細則",
    "penalty": "含罰則",
}
# (名稱, 切法, 取回筆數, 用哪一個索引)
SETTINGS = [
    ("一條一段 k=5", "articles", 5, "articles"),
    ("一條一段 k=10", "articles", 10, "articles"),
    ("forest k=1", "forest", 1, "forest"),
    ("forest k=2", "forest", 2, "forest"),
    ("forest k=3", "forest", 3, "forest"),
    ("forest k=2, 不含典型問法", "forest", 2, "forest_no_questions"),
    ("forest k=2, 情境加條文全文", "forest", 2, "forest_with_text"),
]


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["questions"]


def evaluate(retriever: LawRetriever, k: int, questions: list[dict]) -> dict:
    rows = []
    for q in questions:
        hits = retriever.search(q["question"], k=k)
        seen = set().union(*(h.article_ids for h in hits)) if hits else set()
        gold = set(q["gold"])
        rows.append(
            {
                "id": q["id"],
                "kind": q["kind"],
                "question": q["question"],
                "retrieved": [h.id for h in hits],
                "missing": sorted(gold - seen),
                "recall": len(gold & seen) / len(gold),
                "chars": sum(len(h.text) for h in hits),
            }
        )

    n = len(rows)
    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(not r["missing"])
    return {
        "complete": sum(not r["missing"] for r in rows) / n,
        "recall": sum(r["recall"] for r in rows) / n,
        "hit": sum(r["recall"] > 0 for r in rows) / n,
        "chars": sum(r["chars"] for r in rows) / n,
        "complete_by_kind": {k: sum(v) / len(v) for k, v in by_kind.items()},
        "rows": rows,
    }


def sweep_gap(retriever: LawRetriever, questions: list[dict], gaps: list[float] = GAPS) -> dict:
    """forest 取 2 棵樹時, 掃描略過第二棵樹的門檻: 每個門檻下的完整率, 平均字數, 以及只帶回一棵樹的題數.

    每題只查一次, 記下兩棵樹各自的距離與內容, 再對每個門檻計算, 所以各門檻比的是同一批檢索結果.
    """

    per_question = []
    for q in questions:
        hits = retriever.search(q["question"], k=2)
        per_question.append(
            {
                "id": q["id"],
                "gold": set(q["gold"]),
                "distances": [h.distance for h in hits],
                "articles": [set(h.article_ids) for h in hits],
                "chars": [len(h.text) for h in hits],
                "trees": [h.id for h in hits],
            }
        )

    rows = []
    for gap in gaps:
        complete = chars = single = 0
        lost = []
        for p in per_question:
            keep = within_gap(p["distances"], gap)
            seen = set().union(*p["articles"][:keep])
            ok = p["gold"] <= seen
            complete += ok
            chars += sum(p["chars"][:keep])
            single += keep == 1
            if not ok and p["gold"] <= set().union(*p["articles"]):
                lost.append(p["id"])  # 兩棵都帶回時是完整的, 略過第二棵才變得不完整
        n = len(per_question)
        rows.append({"gap": gap, "complete": complete / n, "chars": chars / n, "single_tree": single, "lost": lost})

    detail = [
        {"id": p["id"], "trees": p["trees"], "distances": [round(d, 4) for d in p["distances"]]} for p in per_question
    ]
    return {"rows": rows, "questions": detail}


def sweep_to_markdown(sweep: dict, n: int) -> str:
    lines = ["| 距離差門檻 | 完整率 | 平均字數 | 只帶回一棵樹的題數 | 因此變得不完整的題目 |", "|---|---|---|---|---|"]
    for r in sweep["rows"]:
        lines.append(
            f"| {r['gap']:.2f} | {r['complete']:.0%} | {r['chars']:.0f} | {r['single_tree']}/{n} | {', '.join(r['lost']) or '無'} |"
        )
    return "\n".join(lines)


def run(questions: list[dict] | None = None, embeddings=None) -> dict:
    """建立記憶體內的索引並跑完所有設定. 不會動到 data/chroma/."""

    questions = questions or load_questions()
    embeddings = embeddings or get_embeddings()
    articles, forest = load_laws(), load_forest()
    stores = {
        "articles": build_store(article_documents(articles), embeddings, "eval_articles"),
        "forest": build_store(forest_documents(forest), embeddings, "eval_forest"),
        "forest_no_questions": build_store(
            forest_documents(forest, include_questions=False), embeddings, "eval_forest_no_questions"
        ),
        "forest_with_text": build_store(
            forest_documents(forest, include_text=True), embeddings, "eval_forest_with_text"
        ),
    }
    results = {}
    for name, mode, k, store in SETTINGS:
        results[name] = evaluate(LawRetriever(mode, stores[store], k), k, questions)
    results["_gap_sweep"] = sweep_gap(LawRetriever("forest", stores["forest"], 2), questions)
    for store in stores.values():
        store.delete_collection()
    return results


def to_markdown(results: dict, questions: list[dict]) -> str:
    kinds = [k for k in KIND_LABELS if any(q["kind"] == k for q in questions)]
    counts = {k: sum(q["kind"] == k for q in questions) for k in kinds}
    head = ["設定", "完整率", "平均召回", "命中率", "平均字數"] + [f"{KIND_LABELS[k]} ({counts[k]} 題)" for k in kinds]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, r in results.items():
        cells = [name, f"{r['complete']:.0%}", f"{r['recall']:.0%}", f"{r['hit']:.0%}", f"{r['chars']:.0f}"]
        cells += [f"{r['complete_by_kind'][k]:.0%}" for k in kinds]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show-misses", action="store_true", help="列出沒有完整取回的題目")
    parser.add_argument("--json", type=Path, help="把完整結果寫到這個檔案")
    args = parser.parse_args()

    questions = load_questions()
    results = run(questions)
    sweep = results.pop("_gap_sweep")
    print(f"embedding: {embedding_id()} | 題數: {len(questions)}\n")
    print(to_markdown(results, questions))
    print("\nforest 取 2 棵樹, 第二棵樹和第一棵的距離差超過門檻就略過:\n")
    print(sweep_to_markdown(sweep, len(questions)))

    if args.show_misses:
        for name in ("一條一段 k=5", "forest k=2"):
            print(f"\n[{name}] 沒有完整取回的題目:")
            for r in results[name]["rows"]:
                if r["missing"]:
                    print(f"  {r['id']} 缺 {r['missing']} | 取回 {r['retrieved']} | {r['question']}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"embedding": embedding_id(), "questions": len(questions), "results": results, "gap_sweep": sweep}
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n已寫入 {args.json}")


if __name__ == "__main__":
    main()
