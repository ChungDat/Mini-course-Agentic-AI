"""LangGraph Helpdesk Agent with step budget and loop detection."""

from __future__ import annotations

import json
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.helpdesk.schemas import IntentClassification, classify_intent
from src.helpdesk.tools import HELPDESK_TOOLS

_TOOLS_BY_NAME = {t.name: t for t in HELPDESK_TOOLS}

_AGENT_SYSTEM_PROMPT = """Bạn là trợ lý CSKH thông minh của cửa hàng công nghệ TechGear VN.
Nhiệm vụ của bạn:
- Trả lời lịch sự, ngắn gọn, chính xác bằng tiếng Việt.
- Sử dụng tool `lookup_order` khi cần tra cứu đơn hàng (theo `order_id` hoặc `phone`).
- Sử dụng tool `check_inventory` khi cần kiểm tra tồn kho, giá bán, phiên bản sản phẩm.
- Chỉ trả lời dựa trên dữ liệu thực tế từ tool hoặc chính sách chung; không bịa đặt mã đơn hay số lượng tồn kho.
- Nếu khách hỏi bảo hành/đổi trả hoặc hủy/sửa đơn, hãy tra cứu đơn hàng trước (nếu có thông tin) rồi hướng dẫn quy trình tiếp nhận CSKH."""


class HelpdeskState(TypedDict):
    """State carried across LangGraph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    classification: IntentClassification | None
    step_count: int
    max_steps: int
    tool_call_history: list[str]
    stop_reason: str | None
    trace_logs: list[str]


def _tool_signature(name: str, args: dict[str, Any]) -> str:
    """Create a canonical signature for a tool call to detect repeated loops."""
    normalized_args = json.dumps(args or {}, sort_keys=True, ensure_ascii=False)
    return f"{name}({normalized_args})"


def build_helpdesk_graph(llm: ChatOpenAI, max_steps: int = 6):
    """Compile the LangGraph helpdesk workflow with step budget and loop detector."""
    llm_with_tools = llm.bind_tools(HELPDESK_TOOLS)

    def classify_node(state: HelpdeskState) -> dict[str, Any]:
        query = state["user_query"]
        classification = classify_intent(llm, query)
        log_line = (
            f"[Classify] intent={classification.intent}, "
            f"order_id={classification.order_id}, phone={classification.phone}"
        )
        context_note = (
            f"\n[Thông tin phân loại sơ bộ] intent={classification.intent}, "
            f"order_id={classification.order_id}, phone={classification.phone}"
        )
        return {
            "classification": classification,
            "messages": [
                SystemMessage(content=_AGENT_SYSTEM_PROMPT + context_note),
                HumanMessage(content=query),
            ],
            "trace_logs": [*state.get("trace_logs", []), log_line],
        }

    def agent_node(state: HelpdeskState) -> dict[str, Any]:
        step = state.get("step_count", 0)
        budget = state.get("max_steps", max_steps)
        logs = list(state.get("trace_logs", []))

        if step >= budget:
            logs.append(f"[Budget Guard] Đã đạt giới hạn {budget} bước. Dừng vòng lặp.")
            fallback = AIMessage(
                content=(
                    f"Xin lỗi, hệ thống đã đạt ngân sách tối đa ({budget} bước xử lý) "
                    "nên tạm dừng. Vui lòng cung cấp thêm thông tin cụ thể hoặc liên hệ CSKH TechGear VN."
                )
            )
            return {
                "messages": [fallback],
                "stop_reason": "budget_exceeded",
                "trace_logs": logs,
            }

        next_step = step + 1
        response = llm_with_tools.invoke(state["messages"])
        if getattr(response, "tool_calls", None):
            calls_desc = ", ".join(
                _tool_signature(tc["name"], tc.get("args", {})) for tc in response.tool_calls
            )
            logs.append(f"[Step {next_step}/{budget}] Agent gọi tool: {calls_desc}")
        else:
            logs.append(f"[Step {next_step}/{budget}] Agent trả lời trực tiếp (hoàn tất).")

        return {
            "messages": [response],
            "step_count": next_step,
            "stop_reason": None if getattr(response, "tool_calls", None) else "completed",
            "trace_logs": logs,
        }

    def tools_node(state: HelpdeskState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", []) or []
        history = list(state.get("tool_call_history", []))
        logs = list(state.get("trace_logs", []))
        tool_messages: list[AnyMessage] = []

        for tc in tool_calls:
            name = tc["name"]
            args = tc.get("args", {})
            sig = _tool_signature(name, args)

            if sig in history:
                logs.append(f"[Loop Detector] Phát hiện lặp tool call: {sig}. Dừng vòng lặp.")
                tool_messages.append(
                    ToolMessage(
                        content=json.dumps(
                            {"error": "Loop detected: repeated identical tool call."},
                            ensure_ascii=False,
                        ),
                        tool_call_id=tc["id"],
                        name=name,
                    )
                )
                stop_msg = AIMessage(
                    content=(
                        "Hệ thống phát hiện vòng lặp gọi công cụ giống hệt nhau nên đã tự động dừng. "
                        "Vui lòng kiểm tra lại yêu cầu hoặc cung cấp thêm chi tiết."
                    )
                )
                return {
                    "messages": [*tool_messages, stop_msg],
                    "tool_call_history": history,
                    "stop_reason": "loop_detected",
                    "trace_logs": logs,
                }

            history.append(sig)
            tool_fn = _TOOLS_BY_NAME.get(name)
            if tool_fn is None:
                result = json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False)
            else:
                result = tool_fn.invoke(args)

            logs.append(f"[Tool Result] {name} -> {result}")
            tool_messages.append(
                ToolMessage(content=str(result), tool_call_id=tc["id"], name=name)
            )

        return {
            "messages": tool_messages,
            "tool_call_history": history,
            "trace_logs": logs,
        }

    def route_after_agent(state: HelpdeskState) -> str:
        if state.get("stop_reason") in ("budget_exceeded", "completed"):
            return END
        last_msg = state["messages"][-1]
        if getattr(last_msg, "tool_calls", None):
            return "tools"
        return END

    def route_after_tools(state: HelpdeskState) -> str:
        if state.get("stop_reason") == "loop_detected":
            return END
        return "agent"

    graph = StateGraph(HelpdeskState)
    graph.add_node("classify", classify_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)

    graph.add_edge(START, "classify")
    graph.add_edge("classify", "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    graph.add_conditional_edges("tools", route_after_tools, {"agent": "agent", END: END})

    return graph.compile()


def run_helpdesk_query(
    graph,
    user_query: str,
    max_steps: int = 6,
) -> dict[str, Any]:
    """Run a single customer query through the compiled helpdesk graph."""
    initial_state: HelpdeskState = {
        "messages": [],
        "user_query": user_query,
        "classification": None,
        "step_count": 0,
        "max_steps": max_steps,
        "tool_call_history": [],
        "stop_reason": None,
        "trace_logs": [],
    }
    final_state = graph.invoke(initial_state)
    final_message = final_state["messages"][-1]
    answer = (
        final_message.content
        if isinstance(final_message.content, str)
        else str(final_message.content)
    )
    return {
        "query": user_query,
        "classification": final_state.get("classification"),
        "steps_used": final_state.get("step_count", 0),
        "max_steps": max_steps,
        "stop_reason": final_state.get("stop_reason"),
        "trace_logs": final_state.get("trace_logs", []),
        "answer": answer,
    }
