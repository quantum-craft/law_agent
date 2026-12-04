"""從條文文字抽出明文引用, 建立條文之間的引用圖.

只處理寫得出條號的引用:「第三十條」「第八十四條之一」「第二十二條至第二十五條」「前條」「前二條」,
以及施行細則裡的「本法第二十四條」. 「前項」「第一項」這類條文內部的引用不產生邊.
沒有寫出條號的實質關聯 (例如兩條講同一件事) 由森林的人工審閱補上.
"""

import re
from dataclasses import dataclass

from rag.laws import Article

_DIGITS = {c: i for i, c in enumerate("〇一二三四五六七八九")}
_DIGITS["零"] = 0
_NUM = r"[〇零一二三四五六七八九十百\d]+"
_REF = re.compile(rf"第({_NUM})條(?:之({_NUM}))?")
_RANGE = re.compile(rf"第({_NUM})條(?:之({_NUM}))?至第({_NUM})條(?:之({_NUM}))?")
_PREV = re.compile(r"前(二|三)?條")
_FOREIGN_LAW = re.compile(r"(條例|規則|辦法|[^本]法)$")

PENALTY_CHAPTER = "罰則"


@dataclass(frozen=True)
class Edge:
    src: str  # 引用別人的條文 id
    dst: str  # 被引用的條文 id
    kind: str  # "cite" | "range" | "prev" | "rule_to_act" | "penalty"


def zh_to_int(s: str) -> int:
    """中文數字或阿拉伯數字轉整數, 範圍 0–999."""

    if s.isdigit():
        return int(s)
    total = 0
    if "百" in s:
        head, s = s.split("百")
        total += _DIGITS.get(head, 1) * 100
    if "十" in s:
        head, tail = s.split("十")
        total += _DIGITS.get(head, 1) * 10 if head else 10
        s = tail
    for ch in s:
        total += _DIGITS.get(ch, 0)
    return total


def _no(main: str, sub: str | None) -> tuple[int, int]:
    return zh_to_int(main), zh_to_int(sub) if sub else 0


def _key(no: str) -> tuple[int, int]:
    main, _, sub = no.partition("-")
    return int(main), int(sub or 0)


def _target_law(article: Article, text: str, pos: int) -> str | None:
    """判斷 pos 位置的條號指的是哪部法. 回傳 "法", "細則", 或 None (其他法規, 不建立邊).

    - 條號前面緊接著別部法規的名稱 (例如「勞工退休金條例第十一條」): 不是這兩部法, 略過.
    - 母法條文裡的條號都指母法.
    - 施行細則裡, 「本法」的效力只到同一個分句 (以 ，；：。和換行分隔):
      「本法第三十七條所定休假及第三十八條所定特別休假」兩個都是母法;
      「本法第七十條所定雇主僱用勞工人數，依第二十二條之一第一項規定計算」後者是細則自己的條文.
    """

    if _FOREIGN_LAW.search(text[max(0, pos - 12) : pos]):
        return None
    if article.short == "法":
        return "法"
    clause_start = max(text.rfind(ch, 0, pos) for ch in "，；：。\n") + 1
    clause = text[clause_start:pos]
    return "法" if clause.rfind("本法") > clause.rfind("本細則") else "細則"


def extract_edges(articles: dict[str, Article]) -> list[Edge]:
    """回傳所有明文引用的邊, 已去除重複與自我引用. 指向已刪除或不存在條文的引用略過."""

    by_law: dict[str, list[tuple[int, int]]] = {}
    for a in articles.values():
        if not a.deleted:
            by_law.setdefault(a.short, []).append(_key(a.no))
    for keys in by_law.values():
        keys.sort()

    def to_id(short: str, key: tuple[int, int]) -> str:
        return f"{short}{key[0]}" + (f"-{key[1]}" if key[1] else "")

    edges: dict[tuple[str, str], Edge] = {}

    def add(src: Article, short: str, key: tuple[int, int], kind: str) -> None:
        dst = to_id(short, key)
        if dst == src.id or key not in by_law.get(short, ()):
            return
        if src.chapter == PENALTY_CHAPTER and src.short == "法":
            kind = "penalty"
        elif src.short == "細則" and short == "法":
            kind = "rule_to_act"
        edges.setdefault((src.id, dst), Edge(src.id, dst, kind))

    for a in articles.values():
        if a.deleted:
            continue
        text = a.text
        own = by_law[a.short]
        idx = own.index(_key(a.no))

        for m in _PREV.finditer(text):
            count = {"二": 2, "三": 3}.get(m.group(1), 1)
            for back in range(1, count + 1):
                if idx - back >= 0:
                    add(a, a.short, own[idx - back], "prev")

        for m in _RANGE.finditer(text):
            short = _target_law(a, text, m.start())
            if short is None:
                continue
            lo, hi = _no(m.group(1), m.group(2)), _no(m.group(3), m.group(4))
            for key in by_law.get(short, ()):
                if lo <= key <= hi:
                    add(a, short, key, "range")

        for m in _REF.finditer(text):
            short = _target_law(a, text, m.start())
            if short is not None:
                add(a, short, _no(m.group(1), m.group(2)), "cite")

    return sorted(edges.values(), key=lambda e: (e.src, e.dst))


def neighbours(edges: list[Edge]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """回傳 (引用了誰, 被誰引用)."""

    out: dict[str, set[str]] = {}
    inn: dict[str, set[str]] = {}
    for e in edges:
        out.setdefault(e.src, set()).add(e.dst)
        inn.setdefault(e.dst, set()).add(e.src)
    return out, inn
