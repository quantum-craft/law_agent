"""依引用圖補上每棵樹的形狀 (forest.json 的 parents 欄位).

已經寫在 parents 裡的設定會保留, 只補上還沒有位置的條文; 加了新條文之後跑一次就好.
加上 --rederive 會丟掉現有的 parents 全部重算.

用法: uv run python scripts/fill_structure.py [--rederive]
"""

import json
import sys

from rag.forest import FOREST_PATH, derive_parents, load_forest, validate
from rag.laws import load_laws
from rag.references import extract_edges


def main() -> None:
    articles = load_laws()
    edges = extract_edges(articles)
    forest = load_forest()
    order = list(articles).index

    for tree in forest.trees:
        if "--rederive" in sys.argv:
            tree.parents = {}
        parents = derive_parents(tree, articles, edges)
        tree.parents = {c: parents[c] for c in sorted(parents, key=order)}

    report = validate(forest, articles, edges)
    if report["errors"]:
        raise SystemExit("\n".join(report["errors"]))
    FOREST_PATH.write_text(json.dumps(forest.model_dump(), ensure_ascii=False, indent=1), encoding="utf-8")

    for tree in forest.trees:
        loose = [m for m in tree.members if m not in tree.parents and m not in tree.root]
        print(f"{tree.id}: {len(tree.members)} 條, 掛在別條下面 {len(tree.parents)} 條" + (f", 最上層無引用關係: {loose}" if loose else ""))


if __name__ == "__main__":
    main()
