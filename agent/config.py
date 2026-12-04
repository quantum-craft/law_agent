from __future__ import annotations

from typing import Literal, Optional, Type, TypeVar

from langchain_core.runnables.config import RunnableConfig, ensure_config
from pydantic import BaseModel, Field

from agent import prompts


class AgentConfig(BaseModel):
    """模型名稱只在 LLM_PROVIDER 為 openai 或 azure 時使用.

    anthropic 與 ollama 的模型由環境變數 ANTHROPIC_MODEL, OLLAMA_MODEL 指定.
    """

    law_agent_model: Literal[
        "gpt-4o",
        "gpt-4.1",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
    ] = Field(
        default="gpt-4.1",
        json_schema_extra={"langgraph_nodes": ["law_agent"]},
    )

    law_agent_system_prompt: Optional[str] = Field(
        default=prompts.LAW_AGENT_SYSTEM_PROMPT,
        json_schema_extra={"langgraph_nodes": ["law_agent"]},
    )

    @classmethod
    def from_runnable_config(cls: Type[T], config: Optional[RunnableConfig] = None) -> T:
        config = ensure_config(config)
        configurable = config.get("configurable") or {}
        fields_set = set(cls.model_fields.keys())
        return cls(**{k: v for k, v in configurable.items() if k in fields_set})


T = TypeVar("T", bound=AgentConfig)
