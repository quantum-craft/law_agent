"""Law agent 的工具: 檢索條文, 以及依條號取得單一條文."""

import re
from typing import Literal

from langchain_core.tools import tool

from rag.laws import load_laws
from rag.references import zh_to_int
from rag.retriever import get_retriever

_LAW_SHORT = {"勞動基準法": "法", "勞動基準法施行細則": "細則"}
_ARTICLE_NO = re.compile(r"第?\s*([〇零一二三四五六七八九十百\d]+)\s*條?(?:\s*(?:之|-)\s*([〇零一二三四五六七八九十百\d]+))?")


@tool
def search_labor_law(query: str) -> str:
    """查詢《勞動基準法》與《勞動基準法施行細則》中與問題相關的條文.

    回傳的每一筆是一組要一起讀的條文: 母法的規定, 施行細則的補充, 以及違反時的罰則.

    Args:
        query: 用一句話描述使用者的情境或問題, 例如「特別休假沒休完, 年底要不要折算工資, 怎麼算」.
    """

    hits = get_retriever().search(query)
    if not hits:
        return "查無相關條文."

    blocks = [f"[查詢結果 {i}]\n{hit.text}" for i, hit in enumerate(hits, start=1)]
    return "\n\n---\n\n".join(blocks)


@tool
def get_article(law: Literal["勞動基準法", "勞動基準法施行細則"], article: str) -> str:
    """依條號取得單一條文的全文.

    Args:
        law: 法規名稱.
        article: 條號, 例如 "38", "30-1", "第八十四條之一".
    """

    m = _ARTICLE_NO.fullmatch(article.strip())
    if not m:
        return f"無法辨識條號: {article}"

    main = zh_to_int(m.group(1))
    no = f"{main}-{zh_to_int(m.group(2))}" if m.group(2) else str(main)
    found = load_laws().get(f"{_LAW_SHORT[law]}{no}")
    if found is None:
        return f"《{law}》沒有第 {no} 條."
    if found.deleted:
        return f"{found.citation} 已刪除."

    return f"{found.citation}（{found.chapter}）\n{found.text}"


law_tool_list = [search_labor_law, get_article]
