"""在終端機直接問一題, 不用啟動 LangGraph server. 會印出每一步: 模型查了什麼, 取回哪些內容, 最後的回答.

用法: uv run python scripts/ask.py "特休沒休完，年底可以換成錢嗎？"
"""

import sys
import time

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from agent.implementation import compiled_agent  # noqa: E402
from agent.utils import get_llm_provider  # noqa: E402
from rag.embeddings import embedding_id  # noqa: E402
from rag.retriever import get_retrieval_mode  # noqa: E402


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        raise SystemExit(__doc__)

    print(f"LLM: {get_llm_provider()} | embedding: {embedding_id()} | 切段: {get_retrieval_mode()}\n")
    start = time.perf_counter()
    result = compiled_agent.invoke({"messages": [HumanMessage(content=question)]})

    for m in result["messages"]:
        if isinstance(m, AIMessage) and m.tool_calls:
            for call in m.tool_calls:
                print(f"→ 呼叫 {call['name']}: {call['args']}")
        elif isinstance(m, ToolMessage):
            titles = [line for line in m.content.splitlines() if line.startswith("【")]
            print(f"← {m.name} 回傳 {len(m.content)} 字: {' '.join(titles) or m.content[:40]}")

    print(f"\n{result['messages'][-1].content}\n")
    print(f"({time.perf_counter() - start:.1f} 秒)")


if __name__ == "__main__":
    main()
