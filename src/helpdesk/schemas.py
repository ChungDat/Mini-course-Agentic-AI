"""Pydantic schema and helper for customer intent classification (Feature 1)."""

from __future__ import annotations

import json
import re
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

IntentType = Literal[
    "order_tracking",
    "inventory_check",
    "warranty_return",
    "order_modification",
    "general_inquiry",
]


class IntentClassification(BaseModel):
    """Structured output schema for classifying customer helpdesk requests."""

    intent: IntentType = Field(
        ...,
        description=(
            "Phân loại ý định khách hàng: "
            "order_tracking (tra cứu đơn hàng), "
            "inventory_check (kiểm tra tồn kho/sản phẩm), "
            "warranty_return (bảo hành/đổi trả), "
            "order_modification (hủy/sửa đơn hàng), "
            "general_inquiry (hỏi đáp/tư vấn chung)."
        ),
    )
    order_id: str | None = Field(
        default=None,
        description="Mã đơn hàng nếu khách có nhắc đến (ví dụ: ORD-1001), ngược lại là null.",
    )
    phone: str | None = Field(
        default=None,
        description="Số điện thoại khách hàng nếu có trong tin nhắn (ví dụ: 0901234567), ngược lại là null.",
    )


_CLASSIFIER_SYSTEM_PROMPT = """Bạn là bộ phân loại ý định (intent classifier) cho bộ phận CSKH của cửa hàng công nghệ TechGear VN.
Hãy phân tích tin nhắn khách hàng và trích xuất chính xác 3 trường JSON:
- "intent": một trong 5 giá trị ["order_tracking", "inventory_check", "warranty_return", "order_modification", "general_inquiry"]
- "order_id": mã đơn hàng nếu có (vd "ORD-1001"), không có thì null
- "phone": số điện thoại nếu có (vd "0901234567"), không có thì null

Chỉ trả về JSON hợp lệ, không giải thích thêm."""


def _parse_json_fallback(raw_text: str) -> IntentClassification:
    """Extract and validate IntentClassification from raw model text."""
    cleaned = raw_text.strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return IntentClassification(intent="general_inquiry", order_id=None, phone=None)
    try:
        payload = json.loads(match.group(0))
        return IntentClassification.model_validate(payload)
    except Exception:
        return IntentClassification(intent="general_inquiry", order_id=None, phone=None)


def classify_intent(llm: ChatOpenAI, user_message: str) -> IntentClassification:
    """Classify customer intent and extract order_id / phone using structured output."""
    messages = [
        SystemMessage(content=_CLASSIFIER_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]
    try:
        structured_llm = llm.with_structured_output(IntentClassification)
        result = structured_llm.invoke(messages)
        if isinstance(result, IntentClassification):
            return result
        return IntentClassification.model_validate(result)
    except Exception:
        raw_response = llm.invoke(messages)
        content = raw_response.content if isinstance(raw_response.content, str) else str(raw_response.content)
        return _parse_json_fallback(content)
