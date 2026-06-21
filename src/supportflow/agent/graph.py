from typing import Literal

from langgraph.graph import END, START, StateGraph

from supportflow.agent.nodes import SupportNodes
from supportflow.agent.state import AgentState


def route_after_prepare(
    state: AgentState,
) -> Literal["queue_tool_approval", "queue_approval", "ready"]:
    if state.get("pending_tool_call"):
        return "queue_tool_approval"
    return "queue_approval" if state.get("requires_human_review") else "ready"


def route_after_input_security(state: AgentState) -> Literal["load_context", "end"]:
    return "end" if state.get("status") == "security_blocked" else "load_context"


def route_after_tool_approval(state: AgentState) -> Literal["execute_tool", "end"]:
    return "execute_tool" if state.get("pending_tool_call") else "end"


def build_support_graph(nodes: SupportNodes, checkpointer):
    workflow = StateGraph(AgentState)
    workflow.add_node("inspect_input", nodes.inspect_input)
    workflow.add_node("load_context", nodes.load_context)
    workflow.add_node("classify", nodes.classify)
    workflow.add_node("recall_memory", nodes.recall_memory)
    workflow.add_node("web_search", nodes.web_search)
    workflow.add_node("retrieve", nodes.retrieve)
    workflow.add_node("assess_risk", nodes.risk)
    workflow.add_node("draft", nodes.draft)
    workflow.add_node("guard_output", nodes.guard_output)
    workflow.add_node("prepare_tool", nodes.prepare_tool_call)
    workflow.add_node("ready", nodes.ready)
    workflow.add_node("queue_approval", nodes.queue_approval)
    workflow.add_node("human_approval", nodes.human_approval)
    workflow.add_node("queue_tool_approval", nodes.queue_tool_approval)
    workflow.add_node("tool_approval", nodes.tool_approval)
    workflow.add_node("execute_tool", nodes.execute_tool)

    workflow.add_edge(START, "inspect_input")
    workflow.add_conditional_edges(
        "inspect_input",
        route_after_input_security,
        {"load_context": "load_context", "end": END},
    )
    workflow.add_edge("load_context", "classify")
    workflow.add_edge("classify", "recall_memory")
    workflow.add_edge("recall_memory", "web_search")
    workflow.add_edge("web_search", "retrieve")
    workflow.add_edge("retrieve", "assess_risk")
    workflow.add_edge("assess_risk", "draft")
    workflow.add_edge("draft", "guard_output")
    workflow.add_edge("guard_output", "prepare_tool")
    workflow.add_conditional_edges("prepare_tool", route_after_prepare)
    workflow.add_edge("ready", END)
    workflow.add_edge("queue_approval", "human_approval")
    workflow.add_edge("human_approval", END)
    workflow.add_edge("queue_tool_approval", "tool_approval")
    workflow.add_conditional_edges(
        "tool_approval",
        route_after_tool_approval,
        {"execute_tool": "execute_tool", "end": END},
    )
    workflow.add_edge("execute_tool", END)
    return workflow.compile(checkpointer=checkpointer)
