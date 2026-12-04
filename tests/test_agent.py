from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent.implementation as impl
from agent.law_tools import get_article, law_tool_list


class ScriptedModel:
    """照劇本回覆的假模型: 先呼叫檢索工具, 拿到條文後回答."""

    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        if not any(isinstance(m, ToolMessage) for m in messages):
            call = {"name": "search_labor_law", "args": {"query": "特別休假沒休完要不要折算工資"}, "id": "call_1"}
            return AIMessage(content="", tool_calls=[call])
        return AIMessage(content="要。未休完的特別休假應發給工資（《勞動基準法》第38條第4項）。")


def test_graph_loops_agent_tools_agent(monkeypatch, tmp_path):
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path))
    model = ScriptedModel()
    monkeypatch.setattr(impl, "get_model_with_law_tools", lambda name: model)

    result = impl.compiled_agent.invoke({"messages": [HumanMessage(content="特休沒休完可以換錢嗎？")]})
    messages = result["messages"]

    assert [m.type for m in messages] == ["human", "ai", "tool", "ai"]
    assert "《勞動基準法》第38條" in messages[2].content and "（罰則）" in messages[2].content
    assert messages[0].content == "特休沒休完可以換錢嗎？"
    assert model.calls[0][0].type == "system"  # 系統提示放在最前面
    assert messages[-1].content.startswith("要。")


def test_tools_exposed_to_the_model():
    assert [t.name for t in law_tool_list] == ["search_labor_law", "get_article"]


def test_get_article_accepts_chinese_and_arabic_numbers():
    assert get_article.invoke({"law": "勞動基準法", "article": "第八十四條之一"}).startswith("《勞動基準法》第84條之1")
    assert get_article.invoke({"law": "勞動基準法", "article": "30-1"}).startswith("《勞動基準法》第30條之1")
    assert "已刪除" in get_article.invoke({"law": "勞動基準法施行細則", "article": "23"})
    assert "沒有第 999 條" in get_article.invoke({"law": "勞動基準法", "article": "999"})
