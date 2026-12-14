"""CLI entrypoint for TechGear VN Helpdesk AI Agent."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.helpdesk.agent import build_helpdesk_graph, run_helpdesk_query
from src.helpdesk.config import create_chat_model

SAMPLE_QUERIES = [
    "Kiểm tra giúp mình đơn hàng ORD-1001 khi nào giao tới vậy?",
    "Shop còn bàn phím cơ Keychron K2 Pro không và giá bao nhiêu?",
    "Mình muốn tra đơn theo số điện thoại 0987654321 và hỏi tai nghe Sony WH-1000XM5 còn hàng không?",
]


def _format_result(index: int, result: dict) -> str:
    cls = result["classification"]
    cls_text = cls.model_dump_json() if cls else "None"
    lines = [
        f"=== CÂU HỎI {index} ===",
        f"User: {result['query']}",
        f"Classification: {cls_text}",
        f"Steps: {result['steps_used']}/{result['max_steps']} | Stop reason: {result['stop_reason']}",
        "--- Trace ---",
        *result["trace_logs"],
        "--- Final Answer ---",
        result["answer"],
        "",
    ]
    return "\n".join(lines)


def run_demo(max_steps: int = 6, output_path: Path = Path("runs/buoi1.txt")) -> None:
    """Run the 3 sample queries and save full output to runs/buoi1.txt."""
    llm = create_chat_model()
    graph = build_helpdesk_graph(llm=llm, max_steps=max_steps)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sections: list[str] = []

    for idx, query in enumerate(SAMPLE_QUERIES, start=1):
        result = run_helpdesk_query(graph, query, max_steps=max_steps)
        formatted = _format_result(idx, result)
        print(formatted)
        sections.append(formatted)

    output_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"Đã lưu kết quả 3 câu hỏi mẫu vào {output_path}")


def run_interactive(max_steps: int = 6) -> None:
    """Run interactive CLI chat loop."""
    llm = create_chat_model()
    graph = build_helpdesk_graph(llm=llm, max_steps=max_steps)

    print("TechGear VN Helpdesk AI (gõ 'exit' hoặc 'quit' để thoát)")
    while True:
        try:
            user_query = input("\nKhách hàng: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break

        if not user_query:
            continue
        if user_query.lower() in {"exit", "quit", "q"}:
            print("Tạm biệt!")
            break

        result = run_helpdesk_query(graph, user_query, max_steps=max_steps)
        cls = result["classification"]
        if cls:
            print(
                f"[Intent: {cls.intent} | order_id={cls.order_id} | phone={cls.phone} | "
                f"steps={result['steps_used']}/{result['max_steps']}]"
            )
        print(f"Helpdesk AI: {result['answer']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TechGear VN Helpdesk AI Agent")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Chạy 3 câu hỏi mẫu và lưu kết quả vào runs/buoi1.txt",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=6,
        help="Ngân sách bước tối đa cho mỗi lượt hỏi (mặc định: 6)",
    )
    args = parser.parse_args()

    if args.demo:
        run_demo(max_steps=args.max_steps)
    else:
        run_interactive(max_steps=args.max_steps)


if __name__ == "__main__":
    main()
