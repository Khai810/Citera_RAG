from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import settings
from ingestion_pipeline import run_ingestion_pipeline
from retrieval_pipeline import ask_question, retrieve_documents, stream_answer


def _print_sources(sources: list) -> None:
    if not sources:
        print("\n[Nguồn tham khảo]: Không tìm thấy đoạn tài liệu nào trong ChromaDB.")
        return

    print("\n[Nguồn tham khảo]:")
    for idx, doc in enumerate(sources, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        dist = doc.metadata.get("vector_distance")
        score_str = f" | distance={dist:.4f}" if isinstance(dist, float) else ""
        snippet = " ".join(doc.page_content.split())[:140]
        print(f"  {idx}. [{source} - Trang {page}{score_str}] {snippet}...")


def _handle_ingest(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir) if args.data_dir else settings.train_data_path
    if args.reset:
        print("Đang xóa collection cũ trong ChromaDB (--reset)...")
    print(f"Đang nạp tài liệu từ: {data_dir} (EMBED_PROVIDER={settings.embed_provider})...")
    try:
        stats = run_ingestion_pipeline(data_dir=data_dir, reset=args.reset)
    except Exception as exc:
        if "dimension" in str(exc).lower():
            print(
                f"\n[Lỗi lệch số chiều vector]: {exc}\n"
                "-> Bạn vừa đổi sang model embedding khác số chiều so với dữ liệu cũ.\n"
                "-> Hãy chạy lại với cờ --reset:\n"
                "   .venv/bin/python cli.py ingest --reset",
                file=sys.stderr,
            )
            return 1
        raise
    print(
        f"Hoàn tất! Tổng file: {stats['files']} "
        f"(mới: {stats['added_files']}, sửa: {stats['modified_files']}, "
        f"bỏ qua không đổi: {stats['skipped_files']}, xóa: {stats['deleted_files']})\n"
        f"-> Đã nạp {stats['pages']} trang -> {stats['chunks']} chunks mới vào ChromaDB "
        f"| Tổng BM25 index trên đĩa: {stats['bm25_chunks']} chunks."
    )
    return 0


def _handle_ask(args: argparse.Namespace) -> int:
    provider = args.provider or settings.llm_provider
    print(f"Đang truy vấn với LLM_PROVIDER={provider}...")
    response = ask_question(
        question=args.question,
        top_k=args.top_k,
        provider=provider,
        model=args.model,
    )
    print(f"\n[Trả lời]:\n{response.answer}")
    _print_sources(response.sources)
    return 0


def _handle_chat(args: argparse.Namespace) -> int:
    provider = args.provider or settings.llm_provider
    print(
        f"Citera MVP CLI Chat (LLM_PROVIDER={provider}). "
        "Nhập câu hỏi hoặc gõ 'exit' để thoát.\n"
    )
    while True:
        try:
            question = input("Bạn > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            return 0

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Tạm biệt!")
            return 0

        sources = retrieve_documents(query=question, top_k=args.top_k)
        print("\nCitera > ", end="", flush=True)
        for token in stream_answer(
            question=question,
            context_docs=sources,
            provider=provider,
            model=args.model,
        ):
            print(token, end="", flush=True)
        print()
        _print_sources(sources)
        print("-" * 60)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Citera RAG — Phase 1 MVP CLI (Ingest & Document Q&A)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest", help="Đọc tài liệu trong TrainData/, chia chunk và lưu vào ChromaDB"
    )
    ingest_parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Đường dẫn thư mục tài liệu (mặc định đọc từ TRAIN_DATA_PATH)",
    )
    ingest_parser.add_argument(
        "--reset",
        action="store_true",
        help="Xóa collection ChromaDB cũ trước khi nạp lại (cần dùng khi đổi model embedding)",
    )

    ask_parser = subparsers.add_parser(
        "ask", help="Hỏi 1 câu đơn lẻ từ tài liệu đã index"
    )
    ask_parser.add_argument("question", type=str, help="Câu hỏi cần tra cứu")
    ask_parser.add_argument(
        "--provider",
        choices=["gemini", "ollama"],
        default=None,
        help="Ghi đè LLM_PROVIDER trong .env",
    )
    ask_parser.add_argument("--model", type=str, default=None, help="Tên model cụ thể")
    ask_parser.add_argument(
        "--top-k", type=int, default=None, help="Số lượng chunk lấy ra từ ChromaDB"
    )

    chat_parser = subparsers.add_parser(
        "chat", help="Chế độ hỏi đáp tương tác nhiều lượt trên terminal (có streaming)"
    )
    chat_parser.add_argument(
        "--provider",
        choices=["gemini", "ollama"],
        default=None,
        help="Ghi đè LLM_PROVIDER trong .env",
    )
    chat_parser.add_argument("--model", type=str, default=None, help="Tên model cụ thể")
    chat_parser.add_argument(
        "--top-k", type=int, default=None, help="Số lượng chunk lấy ra từ ChromaDB"
    )

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "ingest":
        return _handle_ingest(args)
    if args.command == "ask":
        return _handle_ask(args)
    if args.command == "chat":
        return _handle_chat(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
