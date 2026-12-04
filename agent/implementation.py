"""Law agent 的圖: law_agent (模型) 與 law_tools (檢索) 兩個節點來回, 直到模型不再呼叫工具.

圖的結構由 langgraph-gen 從 agent/spec.yml 產生 (agent/stub.py), 這裡只放節點與條件邊的實作.
"""

from langchain_core.messages import SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langgraph.graph import END
from langgraph.prebuilt import ToolNode

from agent.config import AgentConfig
from agent.law_tools import law_tool_list
from agent.state import AgentState
from agent.stub import CustomAgent
from agent.utils import get_model_with_law_tools


# Nodes
def node_law_agent(state: AgentState, config: RunnableConfig) -> dict:
    agent_config = AgentConfig.from_runnable_config(config)

    model = get_model_with_law_tools(agent_config.law_agent_model)

    messages = state.messages
    if agent_config.law_agent_system_prompt:
        messages = [SystemMessage(content=agent_config.law_agent_system_prompt)] + messages

    response = model.invoke(messages)

    return {"messages": response}


node_law_tools = ToolNode(law_tool_list)


# Edges
def edge_law_tools(state: AgentState) -> str:
    last_message = state.messages[-1]

    if last_message.tool_calls:
        return "law_tools"

    return END


agent = CustomAgent(
    state_schema=AgentState,
    config_schema=AgentConfig,
    impl=[
        ("law_agent", node_law_agent),
        ("law_tools", node_law_tools),
        ("edge_law_tools", edge_law_tools),
    ],
)


compiled_agent = agent.compile()
