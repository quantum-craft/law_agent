"""在終端機直接問一題, 不用啟動 LangGraph server.

會印出每一步: 模型查了什麼, 取回哪些內容, 最後的回答, 以及每一步花的時間.
模型由 Ollama 提供時, 另外列出每次呼叫的輸入與輸出 token 數和各自花的時間.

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


def model_timing(message: AIMessage) -> str:
    """Ollama 回報的時間 (奈秒) 與 token 數; 其他供應商只有 token 數."""

    meta, usage = message.response_metadata or {}, message.usage_metadata or {}
    parts = []
    if usage:
        parts.append(f"輸入 {usage.get('input_tokens', 0)} tokens, 輸出 {usage.get('output_tokens', 0)} tokens")
    for key, label in (("load_duration", "載入模型"), ("prompt_eval_duration", "讀輸入"), ("eval_duration", "產生輸出")):
        if meta.get(key):
            parts.append(f"{label} {meta[key] / 1e9:.1f} 秒")
    return " | ".join(parts)


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        raise SystemExit(__doc__)

    print(f"LLM: {get_llm_provider()} | embedding: {embedding_id()} | 切段: {get_retrieval_mode()}\n")
    start = last = time.perf_counter()
    answer = ""

    for update in compiled_agent.stream({"messages": [HumanMessage(content=question)]}, stream_mode="updates"):
        now = time.perf_counter()
        elapsed, last = now - last, now
        for node, output in update.items():
            messages = output["messages"]
            for m in messages if isinstance(messages, list) else [messages]:
                if isinstance(m, AIMessage):
                    for call in m.tool_calls:
                        print(f"→ 呼叫 {call['name']}: {call['args']}")
                    if not m.tool_calls:
                        answer = m.content
                    print(f"  [{node} {elapsed:.1f} 秒] {model_timing(m)}")
                elif isinstance(m, ToolMessage):
                    titles = [line for line in m.content.splitlines() if line.startswith("【")]
                    print(f"← {m.name} 回傳 {len(m.content)} 字: {' '.join(titles) or m.content[:40]}")
                    print(f"  [{node} {elapsed:.1f} 秒]")

    print(f"\n{answer}\n")
    print(f"(共 {time.perf_counter() - start:.1f} 秒, 回答 {len(answer)} 字)")


if __name__ == "__main__":
    main()
