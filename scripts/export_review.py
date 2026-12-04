"""把森林整理成一份給人審閱的清單: docs/forest_review.md.

每棵樹列出標題, 應用情境, 典型問法, 條文 (附第一句), 程式自動附上的罰則,
以及樹裡的條文引用到、但沒有放進這棵樹的條文, 方便判斷要不要補進來.

用法: uv run python scripts/export_review.py
"""

from pathlib import Path

from rag.forest import load_forest, tree_article_ids, validate
from rag.laws import load_laws
from rag.references import extract_edges

OUT = Path(__file__).resolve().parent.parent / "docs" / "forest_review.md"


def first_sentence(text: str, limit: int = 48) -> str:
    flat = text.replace("\n", " ").lstrip("1 ")
    return flat[:limit] + ("…" if len(flat) > limit else "")


def main() -> None:
    articles, forest = load_laws(), load_forest()
    edges = extract_edges(articles)
    report = validate(forest, articles, edges)
    order = list(articles)

    lines = [
        "# Dependency forest 審閱清單",
        "",
        f"共 {report['trees']} 棵樹, 涵蓋現行條文 {report['covered']} / {report['articles_in_force']} 條. "
        f"尚未審閱: {len(report['unreviewed'])} 棵.",
        "",
        "審閱時看三件事: (1) 這組條文是不是真的要一起讀; (2) 應用情境的描述對不對、有沒有漏掉常見問法; "
        "(3) 「引用到但不在樹裡」的條文要不要補進來. 審完把 `data/forest.json` 裡該棵樹的 `reviewed` 改成 `true`.",
        "",
        "每棵樹分三塊. 預設設定 (`FOREST_EMBED=scenario`) 下, 只有第一塊的文字會向量化; "
        "條文和罰則是命中之後才帶回給模型的. 罰則不寫在 `forest.json` 裡, 是查詢時由程式依引用圖算出來的. "
        "設定 `FOREST_EMBED=full` 時, 第二塊也會一起向量化.",
        "",
    ]
    for n, t in enumerate(forest.trees, start=1):
        members = sorted(t.members, key=order.index)
        inside = tree_article_ids(t, articles, edges)
        penalties = sorted(inside - set(t.members), key=order.index)
        outside = sorted(
            {e.dst for e in edges if e.src in t.members and e.dst not in inside and e.kind != "penalty"},
            key=order.index,
        )
        lines += [
            f"## {n}. {t.title}",
            "",
            f"`{t.id}` · {'已審閱' if t.reviewed else '待審閱'}",
            "",
            "### 進入向量比對的文字（預設設定）",
            "",
            f"**標題**：{t.title}",
            "",
            f"**應用情境**：{t.scenario}",
            "",
            "**典型問法**：" + " / ".join(t.questions),
            "",
            "### 命中後才帶回給模型的內容",
            "",
            "**條文**（完整全文）：",
            "",
        ]
        lines += [f"- {'★ ' if m in t.root else ''}{articles[m].citation}：{first_sentence(articles[m].text)}" for m in members]
        lines += ["", "**自動附上的罰則**（只節錄相關的項款）：" + ("、".join(articles[p].citation for p in penalties) or "無")]
        lines += ["", "### 審閱線索（不進索引，也不給模型）", ""]
        lines += ["**引用到但不在樹裡**：" + ("、".join(articles[o].citation for o in outside) or "無"), ""]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"已寫入 {OUT}（{report['trees']} 棵樹）")


if __name__ == "__main__":
    main()
