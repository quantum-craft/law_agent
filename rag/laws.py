"""條文資料模型與載入."""

import json
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LAW_FILES = ("labor_standards_act.json", "enforcement_rules.json")


@dataclass(frozen=True)
class Article:
    law: str  # 法規全名, 例如 "勞動基準法"
    short: str  # 條號前綴, "法" 或 "細則"
    no: str  # 條號, 例如 "30-1"
    chapter: str
    paragraphs: tuple = field(repr=False)  # 項 -> 款 -> 目 的巢狀結構
    deleted: bool = False

    @property
    def id(self) -> str:
        return f"{self.short}{self.no}"

    @property
    def citation(self) -> str:
        main, _, sub = self.no.partition("-")
        return f"《{self.law}》第{main}條" + (f"之{sub}" if sub else "")

    @property
    def short_citation(self) -> str:
        """標示關係時用的簡稱, 例如「勞基法第38條」「施行細則第24條之1」."""

        main, _, sub = self.no.partition("-")
        return ("勞基法" if self.short == "法" else "施行細則") + f"第{main}條" + (f"之{sub}" if sub else "")

    @property
    def text(self) -> str:
        """條文全文. 多項時以 1 2 3 標示項次, 款與目縮排."""

        def render(nodes, depth):
            lines = []
            for n in nodes:
                lines.append("　" * depth + n["text"])
                lines.extend(render(n["items"], depth + 1))
            return lines

        numbered = len(self.paragraphs) > 1
        lines = []
        for i, p in enumerate(self.paragraphs, start=1):
            lines.append((f"{i} " if numbered else "") + p["text"])
            lines.extend(render(p["items"], 1))
        return "\n".join(lines)


def load_laws(data_dir: Path = DATA_DIR) -> dict[str, Article]:
    """回傳 {條文 id: Article}, 依法規與條號順序排列, 含已刪除的條文."""

    articles: dict[str, Article] = {}
    for name in LAW_FILES:
        with open(data_dir / "laws" / name, encoding="utf-8") as f:
            law = json.load(f)
        for a in law["articles"]:
            art = Article(
                law=law["name"],
                short=law["short"],
                no=a["no"],
                chapter=a["chapter"],
                paragraphs=tuple(a["paragraphs"]),
                deleted=a["deleted"],
            )
            articles[art.id] = art
    return articles


def in_force(articles: dict[str, Article]) -> dict[str, Article]:
    return {k: v for k, v in articles.items() if not v.deleted}
