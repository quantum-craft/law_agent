import os
from functools import lru_cache

from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI, ChatOpenAI

from agent.law_tools import law_tool_list

SUPPORTED_LLM_PROVIDERS = ("ollama", "openai", "anthropic", "azure")


@lru_cache(maxsize=16)
def get_model_with_law_tools(model_name: str):
    return get_model(model_name).bind_tools(law_tool_list)


def get_llm_provider() -> str:
    """LLM 供應商由環境變數 LLM_PROVIDER 決定: ollama(預設), openai, anthropic, azure."""

    provider = (os.getenv("LLM_PROVIDER") or "ollama").strip().lower()
    if provider not in SUPPORTED_LLM_PROVIDERS:
        raise ValueError(
            f"環境變數 LLM_PROVIDER 的值 {provider!r} 不支援, "
            f"可用的值: {', '.join(SUPPORTED_LLM_PROVIDERS)}"
        )

    return provider


@lru_cache(maxsize=16)
def get_model(model_name: str):
    """Ref: https://python.langchain.com/docs/integrations/chat"""

    provider = get_llm_provider()

    if provider == "openai":
        # 使用 OPENAI_API_KEY; model_name 即 OpenAI 的模型名稱 (gpt-4.1, gpt-4o, ...)
        return ChatOpenAI(model=model_name)

    if provider == "anthropic":
        # 使用 ANTHROPIC_API_KEY; AgentConfig 的模型選項是 GPT 系列的名稱,
        # 所以 Claude 的模型改由環境變數 ANTHROPIC_MODEL 指定.
        anthropic_model = os.getenv("ANTHROPIC_MODEL")
        if not anthropic_model:
            raise ValueError("LLM_PROVIDER=anthropic 時, 環境變數 ANTHROPIC_MODEL 未設定或為空值")

        return ChatAnthropic(model=anthropic_model)

    if provider == "azure":
        # 實際使用的模型由 AZURE_DEPLOYMENT 指向的部署決定
        return AzureChatOpenAI(model=model_name, azure_deployment=os.getenv("AZURE_DEPLOYMENT"))

    # ollama: 地端開源模型, 由本機的 Ollama 服務提供, 不需要 API key.
    # 模型必須支援 tool calling, 由環境變數 OLLAMA_MODEL 指定.
    ollama_model = os.getenv("OLLAMA_MODEL")
    if not ollama_model:
        raise ValueError("LLM_PROVIDER=ollama 時, 環境變數 OLLAMA_MODEL 未設定或為空值")

    # OLLAMA_REASONING: 不設定時用模型自己的預設; false 關掉思考模式 (回答較快), true 強制開啟.
    reasoning = (os.getenv("OLLAMA_REASONING") or "").strip().lower()
    if reasoning not in ("", "true", "false"):
        raise ValueError(f"環境變數 OLLAMA_REASONING 的值 {reasoning!r} 不支援, 可用的值: true, false")

    return ChatOllama(
        model=ollama_model,
        base_url=os.getenv("OLLAMA_BASE_URL") or None,
        # Ollama 預設的 context 長度放不下系統提示加上查回來的整組條文
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX") or 16384),
        reasoning={"true": True, "false": False}.get(reasoning),
        # 模型在兩次問答之間留在記憶體裡, 不必每次重新載入
        keep_alive=os.getenv("OLLAMA_KEEP_ALIVE") or "30m",
    )
