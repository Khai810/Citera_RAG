from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from config import settings
from ingestion_pipeline import run_ingestion_pipeline
from retrieval_pipeline import (
    ConversationMemory,
    RetrievalDiagnostics,
    ask_question,
    log_query_event,
    retrieve_with_diagnostics,
    rewrite_query,
    stream_answer,
)


def _print_sources(
    sources: list,
    diag: RetrievalDiagnostics | None = None,
) -> None:
    if diag is not None:
        print(
            f"\n[Chẩn đoán Truy xuất]: mode={diag.mode} | reranker={diag.reranker_used} "
            f"| threshold={diag.threshold:.2f} | BM25={diag.bm25_hits}, "
            f"Vector={diag.vector_hits} -> RRF gộp={diag.merged_unique} "
            f"-> Đạt ngưỡng={diag.passed_threshold} "
            f"({diag.latency_ms.get('retrieval_total', 0.0):.1f} ms)"
        )

    if not sources:
        print(
            "[Nguồn tham khảo]: Không có đoạn nào đạt ngưỡng tin cậy "
            "-> Đã dừng sớm, không gọi LLM suy diễn."
        )
        return

    print("[Nguồn tham khảo]:")
    for idx, doc in enumerate(sources, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        score = doc.metadata.get("rerank_score")
        b_rank = doc.metadata.get("bm25_rank", "-")
        v_rank = doc.metadata.get("vector_rank", "-")
        score_str = f" | score={score:.3f}" if isinstance(score, float) else ""
        rank_str = f" (BM25#{b_rank}, Vec#{v_rank})"
        first_line = " ".join(
            ln
            for ln in doc.page_content.splitlines()
            if not ln.startswith("[Tài liệu:")
        )[:130]
        snippet = first_line or " ".join(doc.page_content.split())[:130]
        print(f"  {idx}. [{source} - Trang {page}{score_str}{rank_str}] {snippet}...")


def _handle_ingest(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir) if args.data_dir else settings.train_data_path
    if args.reset:
        print("Đang xóa collection cũ trong ChromaDB & BM25 (--reset)...")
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
        threshold=args.threshold,
        mode=args.mode,
        rerank_provider=args.reranker,
        provider=provider,
        model=args.model,
    )
    print(f"\n[Trả lời]:\n{response.answer}")
    _print_sources(response.sources, response.diagnostics)
    return 0


def _handle_chat(args: argparse.Namespace) -> int:
    provider = args.provider or settings.llm_provider
    memory = ConversationMemory(max_messages=settings.memory_window)
    print(
        f"Citera Conversational RAG Chat (LLM_PROVIDER={provider}, "
        f"memory={settings.memory_window} msgs).\n"
        "Nhập câu hỏi, gõ '/clear' để xóa bộ nhớ hội thoại, hoặc 'exit' để thoát.\n"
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
        if question.lower() in {"/clear", "clear"}:
            memory.clear()
            print("[Đã xóa bộ nhớ hội thoại — bắt đầu phiên hỏi mới]\n")
            continue

        history = memory.recent_messages()
        rewrite_res = rewrite_query(
            question=question,
            chat_history=history,
            provider=provider,
            model=args.model,
        )
        if rewrite_res.was_rewritten:
            print(
                f"[Query Rewrite ({rewrite_res.latency_ms:.0f} ms)]: "
                f"{rewrite_res.standalone_query}"
            )

        diag = retrieve_with_diagnostics(
            query=rewrite_res.standalone_query,
            original_query=question,
            top_k=args.top_k,
            threshold=args.threshold,
            mode=args.mode,
            rerank_provider=args.reranker,
        )
        sources = diag.final_documents
        refused = len(sources) == 0

        t_gen = time.perf_counter()
        print("\nCitera > ", end="", flush=True)
        chunks_out: list[str] = []
        for token in stream_answer(
            question=question,
            context_docs=sources,
            provider=provider,
            model=args.model,
            chat_history=history,
        ):
            print(token, end="", flush=True)
            chunks_out.append(token)
        gen_ms = (time.perf_counter() - t_gen) * 1000.0
        print()

        full_answer = "".join(chunks_out).strip()
        if not refused and full_answer:
            memory.add_turn(question=question, answer=full_answer)

        try:
            log_query_event(
                diagnostics=diag,
                llm_provider=provider,
                embed_provider=settings.embed_provider,
                refused=refused,
                was_rewritten=rewrite_res.was_rewritten,
                rewrite_ms=rewrite_res.latency_ms,
                generation_ms=gen_ms,
            )
        except OSError:
            pass

        _print_sources(sources, diag)
        print("-" * 60)


def _add_retrieval_flags(sub: argparse.ArgumentParser) -> None:
    sub.add_argument(
        "--provider",
        choices=["gemini", "ollama"],
        default=None,
        help="Ghi đè LLM_PROVIDER trong .env",
    )
    sub.add_argument("--model", type=str, default=None, help="Tên model LLM cụ thể")
    sub.add_argument(
        "--top-k", type=int, default=None, help="Số lượng chunk giữ lại cuối cùng"
    )
    sub.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Ngưỡng điểm tin cậy tối thiểu (mặc định đọc từ RERANK_THRESHOLD)",
    )
    sub.add_argument(
        "--mode",
        choices=["hybrid", "vector"],
        default=None,
        help="Chế độ tìm kiếm: hybrid (BM25 + Vector + RRF) hoặc vector",
    )
    sub.add_argument(
        "--reranker",
        choices=["cohere", "local", "rrf"],
        default=None,
        help="Bộ chấm điểm lại (mặc định đọc từ RERANK_PROVIDER, có fallback tự động)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Citera RAG — Conversational Hybrid Search & Grounded Q&A CLI"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest", help="Đọc tài liệu trong TrainData/, chia chunk và lưu ChromaDB + BM25"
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
        help="Xóa collection ChromaDB & BM25 cũ trước khi nạp lại",
    )

    ask_parser = subparsers.add_parser(
        "ask", help="Hỏi 1 câu đơn lẻ với Hybrid Search + Reranker + Threshold"
    )
    ask_parser.add_argument("question", type=str, help="Câu hỏi cần tra cứu")
    _add_retrieval_flags(ask_parser)

    chat_parser = subparsers.add_parser(
        "chat",
        help="Hội thoại nhiều lượt có bộ nhớ 10 tin nhắn + Query Rewriting + Streaming",
    )
    _add_retrieval_flags(chat_parser)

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
