"""Tools for reading mock order and inventory JSON data (Feature 2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _load_json(filename: str) -> list[dict[str, Any]]:
    path = _DATA_DIR / filename
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_phone(phone: str) -> str:
    return "".join(ch for ch in phone if ch.isdigit())


@tool
def lookup_order(order_id: str | None = None, phone: str | None = None) -> str:
    """Tra cứu thông tin đơn hàng từ dữ liệu JSON theo mã đơn hàng (order_id) hoặc số điện thoại (phone)."""
    if not order_id and not phone:
        return json.dumps(
            {"found": False, "error": "Cần cung cấp ít nhất order_id hoặc phone để tra cứu."},
            ensure_ascii=False,
        )

    orders = _load_json("orders.json")
    matches: list[dict[str, Any]] = []

    target_id = order_id.strip().upper() if order_id else None
    target_phone = _normalize_phone(phone) if phone else None

    for order in orders:
        id_match = target_id and order.get("order_id", "").upper() == target_id
        phone_match = target_phone and _normalize_phone(order.get("phone", "")) == target_phone
        if id_match or phone_match:
            matches.append(order)

    if not matches:
        return json.dumps(
            {
                "found": False,
                "message": "Không tìm thấy đơn hàng khớp với thông tin đã cung cấp.",
                "order_id": order_id,
                "phone": phone,
            },
            ensure_ascii=False,
        )

    return json.dumps({"found": True, "orders": matches}, ensure_ascii=False)


@tool
def check_inventory(query: str) -> str:
    """Tra cứu tồn kho sản phẩm từ dữ liệu JSON theo tên sản phẩm, mã SKU hoặc danh mục."""
    cleaned_query = query.strip().lower()
    if not cleaned_query:
        return json.dumps(
            {"found": False, "error": "Từ khóa tìm kiếm sản phẩm không được để trống."},
            ensure_ascii=False,
        )

    inventory = _load_json("inventory.json")
    tokens = [tok for tok in cleaned_query.split() if tok]

    matches: list[dict[str, Any]] = []
    for item in inventory:
        searchable = " ".join(
            [
                str(item.get("sku", "")),
                str(item.get("name", "")),
                str(item.get("category", "")),
            ]
        ).lower()
        if cleaned_query in searchable or all(tok in searchable for tok in tokens):
            matches.append(item)

    if not matches:
        return json.dumps(
            {
                "found": False,
                "query": query,
                "message": "Không tìm thấy sản phẩm phù hợp trong kho.",
            },
            ensure_ascii=False,
        )

    return json.dumps({"found": True, "products": matches}, ensure_ascii=False)


HELPDESK_TOOLS = [lookup_order, check_inventory]
