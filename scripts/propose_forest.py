"""請 LLM 依條文與引用圖提出 dependency forest 的初稿.

一章一章處理: 把這一章的母法條文, 引用到這些條文的施行細則, 以及彼此的引用關係交給模型,
請它把要一起讀的條文分成樹, 並為每棵樹寫應用情境與典型問法. 結果寫到 data/forest.proposed.json,
不會覆蓋審閱過的 data/forest.json; 兩者的差異由人來決定要不要採用.

用法: uv run python scripts/propose_forest.py   # 使用 .env 設定的 LLM
"""

import json
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from rag.forest import Forest, Tree, derive_parents, validate
from rag.laws import DATA_DIR, in_force, load_laws
from rag.references import PENALTY_CHAPTER, extract_edges

OUT = DATA_DIR / "forest.proposed.json"

PROMPT = """你是熟悉台灣勞動法規的法務人員. 下面是《勞動基準法》「{chapter}」一章的條文,
以及與這些條文有關的《勞動基準法施行細則》條文, 還有條文之間的明文引用關係.

請把「回答同一類問題時要一起讀」的條文分成幾棵樹:
- 每棵樹有一個主題. root 是主要條文, members 是這棵樹的全部條文 (含 root).
- 母法的規定和補充它的施行細則條文要放在同一棵樹.
- 同一條可以出現在不只一棵樹. 下面列出的每一條都至少要出現在一棵樹.
- 不要放罰則條文, 罰則會由程式自動附加.
- scenario 用兩三句白話說明什麼情況或問題會用到這棵樹.
- questions 寫三到五個一般人會問的問法.
- 條文一律用下面的代號, 例如 法38, 細則24-1.

條文:
{articles}

引用關係 (A → B 表示 A 的條文裡提到 B):
{edges}
"""


class ProposedTree(BaseModel):
    title: str
    scenario: str
    questions: list[str] = Field(default_factory=list)
    root: list[str]
    members: list[str]


class ProposedTrees(BaseModel):
    trees: list[ProposedTree]


def chapter_groups(articles, edges) -> dict[str, list[str]]:
    """每一章要交給模型的條文: 母法該章的條文, 加上引用它們或被它們引用的施行細則條文."""

    live = in_force(articles)
    groups: dict[str, list[str]] = {}
    for a in live.values():
        if a.short == "法" and a.chapter != PENALTY_CHAPTER:
            groups.setdefault(a.chapter, []).append(a.id)

    placed = set()
    for chapter, ids in groups.items():
        act_ids = set(ids)
        related = {e.src for e in edges if e.dst in act_ids and e.src.startswith("細則")}
        ids.extend(sorted(related, key=list(articles).index))
        placed |= related

    # 沒有引用任何母法條文的施行細則, 放到同名的章
    for a in live.values():
        if a.short == "細則" and a.id not in placed:
            chapter = a.chapter if a.chapter in groups else a.chapter.replace("及", "與")
            groups.setdefault(chapter, []).append(a.id)
    return groups


def propose(model, articles, edges) -> Forest:
    structured = model.with_structured_output(ProposedTrees)
    trees: list[Tree] = []
    for chapter, ids in chapter_groups(articles, edges).items():
        wanted = set(ids)
        prompt = PROMPT.format(
            chapter=chapter,
            articles="\n\n".join(f"[{i}] {articles[i].citation}\n{articles[i].text}" for i in ids),
            edges="\n".join(f"{e.src} → {e.dst}" for e in edges if e.src in wanted and e.dst in wanted) or "(無)",
        )
        result = structured.invoke(prompt)
        for n, t in enumerate(result.trees, start=1):
            members = [m for m in dict.fromkeys(t.members + t.root) if m in articles and not articles[m].deleted]
            if not members:
                continue
            trees.append(
                Tree(
                    id=f"{chapter}-{n}",
                    title=t.title,
                    scenario=t.scenario,
                    questions=t.questions,
                    root=[r for r in t.root if r in members] or members[:1],
                    members=members,
                )
            )
        print(f"{chapter}: {len(ids)} 條 → {len(result.trees)} 棵樹")

    # 罰則章不交給模型分組: 各棵樹的罰則由程式依引用圖附加, 這裡另外放一棵總覽, 涵蓋通則性的罰則條文
    penalty_ids = [a.id for a in in_force(articles).values() if a.short == "法" and a.chapter == PENALTY_CHAPTER]
    trees.append(
        Tree(
            id=f"{PENALTY_CHAPTER}-總覽",
            title="罰則總覽",
            scenario="想了解違反勞動基準法一般會有什麼後果: 刑罰與罰鍰的級距, 加重, 公布名稱與強制執行.",
            root=penalty_ids[:1],
            members=penalty_ids,
        )
    )
    for tree in trees:
        tree.parents = derive_parents(tree, articles, edges)
    return Forest(meta={"status": "LLM 提出的初稿, 未經審閱"}, trees=trees)


def main() -> None:
    load_dotenv()
    from agent.utils import get_model

    articles = load_laws()
    edges = extract_edges(articles)
    forest = propose(get_model("gpt-4.1"), articles, edges)
    report = validate(forest, articles, edges)
    Path(OUT).write_text(json.dumps(forest.model_dump(), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已寫入 {OUT}: {report['trees']} 棵樹, 涵蓋 {report['covered']} / {report['articles_in_force']} 條")
    for err in report["errors"]:
        print("需要處理:", err)


if __name__ == "__main__":
    main()
