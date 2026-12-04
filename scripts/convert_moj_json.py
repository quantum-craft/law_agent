"""把全國法規資料庫的法規 JSON（mojLawSplitJSON 整理的格式）轉成本專案使用的精簡格式.

用法:
    python scripts/convert_moj_json.py N0030001.json data/laws/labor_standards_act.json 法
    python scripts/convert_moj_json.py N0030002.json data/laws/enforcement_rules.json 細則
"""

import json
import sys


def article_no(number: int) -> str:
    """3001 -> '30-1', 2400 -> '24'."""
    main, sub = divmod(number, 100)
    return f"{main}-{sub}" if sub else str(main)


def node(n: dict) -> dict:
    """項 -> 款 -> 目, 巢狀保留."""
    return {"text": n["text"], "items": [node(c) for c in n.get("children", [])]}


def convert(src: dict, short: str) -> dict:
    chapters = [
        {
            "title": d["title"],
            "from": article_no(d["start"]),
            "to": article_no(d["end"]),
            "_start": d["start"],
            "_end": d["end"],
        }
        for d in src["divisions"]
        if d["type"] == "章"
    ]

    def chapter_of(number: int) -> str:
        for c in chapters:
            if c["_start"] <= number <= c["_end"]:
                return c["title"]
        return ""

    articles = []
    for a in src["articles"]:
        paragraphs = [node(p) for p in a["content"]]
        deleted = len(paragraphs) == 1 and paragraphs[0]["text"].strip("（）() ") == "刪除"
        articles.append(
            {
                "no": article_no(a["number"]),
                "chapter": chapter_of(a["number"]),
                "deleted": deleted,
                "paragraphs": paragraphs,
            }
        )

    modified = src["LawModifiedDate"]
    return {
        "name": src["name"],
        "short": short,
        "pcode": src["pcode"],
        "modified": f"{modified[:4]}-{modified[4:6]}-{modified[6:]}",
        "source": f"全國法規資料庫 https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode={src['pcode']}",
        "chapters": [{k: v for k, v in c.items() if not k.startswith("_")} for c in chapters],
        "articles": articles,
    }


if __name__ == "__main__":
    src_path, out_path, short = sys.argv[1:4]
    with open(src_path, encoding="utf-8") as f:
        out = convert(json.load(f), short)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    live = sum(not a["deleted"] for a in out["articles"])
    print(f"{out['name']}: {len(out['articles'])} 條（現行 {live} 條），修正日期 {out['modified']}")
