from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from ingestion_pipeline import run_ingestion_pipeline
from retrieval_pipeline import ConversationMemory, ask_question, rewrite_query
from retrieval_pipeline.generator import NO_CONTEXT_MESSAGE
from tests.test_mvp_pipeline import KeywordHashEmbeddings


class SmartStubRewriterAndGenerator(BaseChatModel):
    """Offline chat model stub supporting both Query Rewriting and Grounded Generation."""

    rewrite_calls: int = 0
    gen_calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "smart-stub-phase4"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        sys_text = str(messages[0].content) if messages else ""
        user_text = str(messages[-1].content) if messages else ""

        if "Query Rewriter" in sys_text:
            object.__setattr__(self, "rewrite_calls", self.rewrite_calls + 1)
            new_q = user_text.split("CÂU HỎI MỚI:", 1)[-1].splitlines()[0].strip()
            if "CNNTransformerModel" in user_text and "accuracy does it" in new_q:
                out = 'Câu hỏi độc lập: "What accuracy does CNNTransformerModel achieve?"'
            else:
                out = new_q
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=out))])

        object.__setattr__(self, "gen_calls", self.gen_calls + 1)
        reply = "CNNTransformerModel achieves 96.8 percent accuracy [cnn.md - Trang 1]"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


class FailingRewriterLLM(BaseChatModel):
    """Stub raising runtime error to test graceful fallback to original query."""

    @property
    def _llm_type(self) -> str:
        return "failing-rewriter"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise RuntimeError("Simulated LLM connection timeout")


def test_first_turn_skips_query_rewriter_with_zero_llm_calls() -> None:
    stub = SmartStubRewriterAndGenerator()
    res = rewrite_query("What is CNNTransformerModel?", chat_history=[], llm=stub)

    assert res.was_rewritten is False
    assert res.standalone_query == "What is CNNTransformerModel?"
    assert res.latency_ms == 0.0
    assert stub.rewrite_calls == 0


def test_conversation_memory_sliding_window_caps_at_max_messages() -> None:
    mem = ConversationMemory(max_messages=10)
    assert mem.is_empty is True

    for turn_idx in range(1, 8):  # 7 turns = 14 messages
        mem.add_turn(f"Question {turn_idx}", f"Answer {turn_idx}")

    assert len(mem) == 10
    recent = mem.recent_messages()
    assert len(recent) == 10
    assert recent[0] == {"role": "user", "content": "Question 3"}
    assert recent[-1] == {"role": "assistant", "content": "Answer 7"}

    mem.clear()
    assert mem.is_empty is True


def test_rewriter_strips_llm_noise_prefixes_and_falls_back_on_error() -> None:
    stub = SmartStubRewriterAndGenerator()
    history = [
        {"role": "user", "content": "Tell me about CNNTransformerModel."},
        {"role": "assistant", "content": "It combines CNN and Transformer blocks."},
    ]

    res = rewrite_query("What accuracy does it achieve?", chat_history=history, llm=stub)
    assert res.was_rewritten is True
    assert res.standalone_query == "What accuracy does CNNTransformerModel achieve?"
    assert stub.rewrite_calls == 1

    # On LLM error, rewriter must fall back safely without crashing
    fb = rewrite_query(
        "What accuracy does it achieve?",
        chat_history=history,
        llm=FailingRewriterLLM(),
    )
    assert fb.was_rewritten is False
    assert fb.standalone_query == "What accuracy does it achieve?"


def test_multi_turn_follow_up_pronoun_resolution_and_refusal_isolation(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "TrainData"
    db_dir = tmp_path / "chroma_db"
    logs_file = tmp_path / "logs" / "queries.jsonl"
    data_dir.mkdir()

    (data_dir / "cnn.md").write_text(
        "# Proposed Model\nCNNTransformerModel recognizes sign language gestures "
        "and achieves 96.8 percent test accuracy.",
        encoding="utf-8",
    )
    (data_dir / "svm.md").write_text(
        "# Baseline\nSVMBaselineModel classifies hand features "
        "and achieves 81.2 percent legacy accuracy.",
        encoding="utf-8",
    )

    embeddings = KeywordHashEmbeddings()
    run_ingestion_pipeline(
        data_dir=data_dir,
        persist_directory=db_dir,
        collection_name="phase4_mem",
        embeddings=embeddings,
        batch_delay=0.0,
        parser_backend="fast",
    )

    llm = SmartStubRewriterAndGenerator()
    memory = ConversationMemory(max_messages=10)

    # Turn 1: Standalone question -> skips rewriter (rewrite_calls == 0)
    turn1 = ask_question(
        question="How does CNNTransformerModel recognize sign language gestures?",
        top_k=1,
        threshold=0.35,
        rerank_provider="rrf",
        memory=memory,
        embeddings=embeddings,
        llm=llm,
        persist_directory=db_dir,
        collection_name="phase4_mem",
        logs_path=logs_file,
    )
    assert turn1.was_rewritten is False
    assert turn1.refused is False
    assert turn1.sources[0].metadata["source"] == "cnn.md"
    assert llm.rewrite_calls == 0
    assert len(memory) == 2

    # Turn 2: Ambiguous pronoun follow-up ("it") -> rewritten to target CNNTransformerModel!
    turn2 = ask_question(
        question="What accuracy does it achieve?",
        top_k=1,
        threshold=0.35,
        rerank_provider="rrf",
        memory=memory,
        embeddings=embeddings,
        llm=llm,
        persist_directory=db_dir,
        collection_name="phase4_mem",
        logs_path=logs_file,
    )
    assert turn2.was_rewritten is True
    assert "CNNTransformerModel" in turn2.rewritten_query
    assert turn2.refused is False
    assert turn2.sources[0].metadata["source"] == "cnn.md"
    assert len(memory) == 4

    # Turn 3: Out-of-scope follow-up -> refused early & does NOT pollute ConversationMemory
    turn3 = ask_question(
        question="How to bake French chocolate croissants with butter?",
        top_k=1,
        threshold=0.35,
        rerank_provider="rrf",
        memory=memory,
        embeddings=embeddings,
        llm=llm,
        persist_directory=db_dir,
        collection_name="phase4_mem",
        logs_path=logs_file,
    )
    assert turn3.refused is True
    assert turn3.answer == NO_CONTEXT_MESSAGE
    assert len(memory) == 4

    log_records = [
        json.loads(line)
        for line in logs_file.read_text(encoding="utf-8").strip().splitlines()
    ]
    assert len(log_records) == 3
    assert log_records[0]["was_rewritten"] is False
    assert log_records[1]["was_rewritten"] is True
    assert "rewrite" in log_records[1]["latency_ms"]
