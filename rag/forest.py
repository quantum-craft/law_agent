"""Dependency forest: 把互相引用、要一起讀才完整的條文組成一棵樹, 一棵樹就是一個檢索單位.

一條一段的切法有個問題: 法條會前後互相引用, 母法的規定常常要搭配施行細則才知道怎麼算,
違反的後果又寫在罰則章. 只取回其中一條, 回答就不完整.

這裡的做法:
- 每棵樹有一個主題, 一段「應用情境」(什麼樣的問題會用到這棵樹) 和一組條文.
- 向量化的是標題加應用情境, 檢索命中後回傳整棵樹的條文全文.
- 同一條可以出現在多棵樹 (例如第 39 條同時屬於例假、國定假日和特別休假).
- 罰則不放進 members: 由程式依引用圖, 把罰則條文中提到這棵樹條文的那幾項自動附在後面.
"""

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from rag.laws import DATA_DIR, Article, in_force
from rag.references import PENALTY_CHAPTER, Edge, zh_to_int

FOREST_PATH = DATA_DIR / "forest.json"


class Tree(BaseModel):
    id: str
    title: str
    scenario: str = Field(description="應用情境: 什麼樣的情況或問題會用到這棵樹")
    questions: list[str] = Field(default_factory=list, description="典型問法")
    root: list[str] = Field(description="主要條文")
    members: list[str] = Field(description="這棵樹的全部條文, 含 root")
    reviewed: bool = Field(default=False, description="是否經人工審閱")
    notes: str = ""

    @property
    def embed_text(self) -> str:
        """拿去向量化的文字: 標題, 應用情境和典型問法."""

        return "\n".join([self.title, self.scenario, *self.questions])


class Forest(BaseModel):
    meta: dict = Field(default_factory=dict)
    trees: list[Tree]

    def by_id(self) -> dict[str, Tree]:
        return {t.id: t for t in self.trees}


def load_forest(path: Path = FOREST_PATH) -> Forest:
    with open(path, encoding="utf-8") as f:
        return Forest.model_validate(json.load(f))


def is_penalty(article: Article) -> bool:
    return article.short == "法" and article.chapter == PENALTY_CHAPTER


_NUM = r"[〇零一二三四五六七八九十百\d]+"
_REF = re.compile(rf"第({_NUM})條(?:之({_NUM}))?")
_RANGE = re.compile(rf"第({_NUM})條(?:之({_NUM}))?至第({_NUM})條(?:之({_NUM}))?")
_FOLLOWS_PREVIOUS = re.compile(r"前[一二三四五]?項")


def _mentions(text: str, wanted: set[tuple[int, int]]) -> bool:
    """這段文字有沒有提到 wanted 裡的任何一條 (含「第二十二條至第二十五條」這種範圍)."""

    def no(main, sub):
        return zh_to_int(main), zh_to_int(sub) if sub else 0

    for m in _RANGE.finditer(text):
        lo, hi = no(m.group(1), m.group(2)), no(m.group(3), m.group(4))
        if any(lo <= w <= hi for w in wanted):
            return True
    return any(no(m.group(1), m.group(2)) in wanted for m in _REF.finditer(text))


def penalty_excerpts(tree: Tree, articles: dict[str, Article], edges: list[Edge]) -> list[str]:
    """罰則條文中與這棵樹有關的部分. 一項裡分款列舉時, 只留提到本樹條文的款."""

    members = set(tree.members)
    wanted = set()
    for m in members:
        if m.startswith("法"):
            main, _, sub = m[1:].partition("-")
            wanted.add((int(main), int(sub or 0)))

    sources = sorted(
        {e.src for e in edges if e.kind == "penalty" and e.dst in members and e.src not in members},
        key=lambda i: list(articles).index(i),
    )
    out = []
    for src in sources:
        art = articles[src]
        lines = []
        for i, p in enumerate(art.paragraphs, start=1):
            direct = _mentions(p["text"], wanted)
            items = [c["text"] for c in p["items"] if _mentions(c["text"], wanted)]
            # 「有前三項規定行為之一者…加重其罰鍰」這類接續前面幾項的規定, 前面有被選入就一併保留
            follows = bool(lines) and _FOLLOWS_PREVIOUS.search(p["text"]) is not None
            if not (direct or items or follows):
                continue
            lines.append(f"第{i}項：{p['text']}")
            lines.extend("　" + text for text in (items or [c["text"] for c in p["items"]]))
        if lines:
            out.append(f"{art.citation}（罰則）\n" + "\n".join(lines))
    return out


def tree_text(tree: Tree, articles: dict[str, Article], edges: list[Edge]) -> str:
    """檢索命中後交給模型的內容: 整棵樹的條文全文, 母法在前, 施行細則在後, 最後是相關罰則."""

    order = list(articles)
    members = sorted(tree.members, key=order.index)
    parts = [f"【{tree.title}】", f"適用情境：{tree.scenario}"]
    for m in members:
        a = articles[m]
        parts.append(f"{a.citation}\n{a.text}")
    parts.extend(penalty_excerpts(tree, articles, edges))
    return "\n\n".join(parts)


def tree_article_ids(tree: Tree, articles: dict[str, Article], edges: list[Edge]) -> set[str]:
    """這棵樹被取回時, 模型實際看得到哪些條文 (含自動附上的罰則)."""

    members = set(tree.members)
    penalties = {e.src for e in edges if e.kind == "penalty" and e.dst in members}
    return members | penalties


def validate(forest: Forest, articles: dict[str, Article], edges: list[Edge]) -> dict:
    """檢查森林是否完整. errors 必須為空; warnings 是給審閱的人看的線索."""

    live = in_force(articles)
    errors, warnings = [], []
    seen_ids = set()
    covered: set[str] = set()

    for t in forest.trees:
        if t.id in seen_ids:
            errors.append(f"樹的 id 重複: {t.id}")
        seen_ids.add(t.id)
        if not t.members:
            errors.append(f"{t.id}: 沒有條文")
        for m in t.members:
            if m not in articles:
                errors.append(f"{t.id}: 條文不存在 {m}")
            elif articles[m].deleted:
                errors.append(f"{t.id}: 條文已刪除 {m}")
        for r in t.root:
            if r not in t.members:
                errors.append(f"{t.id}: root {r} 不在 members 裡")
        if len(set(t.members)) != len(t.members):
            errors.append(f"{t.id}: members 有重複")
        covered |= tree_article_ids(t, articles, edges) & set(live)

    missing = sorted(set(live) - covered, key=list(articles).index)
    if missing:
        errors.append(f"沒有被任何一棵樹涵蓋的條文: {missing}")

    # 樹裡的條文引用了樹外的條文: 不一定是錯, 但值得審閱時看一眼
    for t in forest.trees:
        inside = tree_article_ids(t, articles, edges)
        dangling = sorted({e.dst for e in edges if e.src in t.members and e.dst not in inside and e.kind != "penalty"})
        if dangling:
            warnings.append(f"{t.id}: 引用了樹外的 {dangling}")

    return {
        "errors": errors,
        "warnings": warnings,
        "trees": len(forest.trees),
        "articles_in_force": len(live),
        "covered": len(covered),
        "unreviewed": [t.id for t in forest.trees if not t.reviewed],
    }
