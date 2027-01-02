# Citera RAG

**Citera RAG** là hệ thống **Document-Grounded Q&A Chatbot** cho tài liệu học tập và nghiên cứu (`PDF`, `DOCX`), được thiết kế theo kiến trúc **Advanced Retrieval-Augmented Generation (RAG)** nhằm tối ưu độ chính xác truy xuất, hạn chế ảo giác (hallucination), minh bạch trích dẫn nguồn và linh hoạt chuyển đổi giữa **Ollama (Local LLM)** và **Google Gemini (Cloud API)**.

---

## Tính năng nổi bật

- **Advanced Document Ingestion (`Docling`)**: Phân tích cấu trúc tài liệu giàu ngữ cảnh (giữ nguyên bảng biểu, danh sách, tiêu đề) thay vì chỉ trích xuất văn bản thô.
- **Incremental Indexing (`SHA-256`)**: Tự động nhận diện file mới, file chỉnh sửa hoặc đã xóa để tránh embed trùng lặp và tiết kiệm quota API.
- **Semantic Chunking & Table Preservation**: Chia đoạn theo ngữ nghĩa, gắn tiền tố ngữ cảnh (`Contextual Prefix`) và bảo toàn cấu trúc bảng Markdown.
- **Hybrid Search + RRF + Cross-Encoder Reranking**:
  - Kết hợp **BM25** (khớp từ khóa chính xác, hỗ trợ tách từ tiếng Việt, lưu cache chỉ mục ra đĩa) và **ChromaDB Dense Vector** (khớp ngữ nghĩa).
  - Hợp nhất thứ hạng bằng **Reciprocal Rank Fusion (RRF)** và chấm điểm lại bằng **Cross-Encoder Reranker** (`Cohere` kèm cơ chế fallback local).
  - Lọc theo ngưỡng tin cậy (`RERANK_THRESHOLD`) — tự động từ chối trả lời khi tài liệu không có đủ thông tin thay vì suy diễn.
- **Conversational Query Rewriting**: Viết lại câu hỏi nối tiếp dựa trên cửa sổ hội thoại gần nhất (`MEMORY_WINDOW`), tự động bỏ qua ở lượt hỏi đầu tiên để giảm độ trễ.
- **Flexible LLM Engine (`Ollama` ↔ `Gemini`)**: Chuyển đổi tức thời giữa mô hình chạy local và cloud thông qua `config.py` / `.env` hoặc giao diện Streamlit.
- **Transparent Citations & Observability**: Hiển thị trích dẫn nguồn (tên file, trang, điểm rerank, đoạn văn gốc) ngay trên UI kèm ghi log truy xuất dạng `JSONL` và bộ đánh giá định lượng (`eval/`).

---

## Kiến trúc hệ thống

```mermaid
flowchart TD
    subgraph Ingest["1. Ingestion Pipeline"]
        A["Tài liệu (PDF / DOCX)"] --> H{"Kiểm tra SHA-256"}
        H -- "Không đổi" --> S["Bỏ qua"]
        H -- "Mới / Đã sửa" --> B["Docling Parser"]
        B --> C["Semantic Chunking + Contextual Prefix"]
        C --> D["Batch Embedding + Throttling"]
        D --> E["ChromaDB (Vector Store)"]
        C --> F["BM25 Index (Disk Cache)"]
    end

    subgraph Retrieval["2. Retrieval & Generation Pipeline"]
        U["Câu hỏi người dùng"] --> G{"Có lịch sử hội thoại?"}
        G -- "Có" --> RW["Query Rewriter (Ollama / Gemini)"]
        G -- "Không" --> I["Giữ nguyên câu hỏi"]
        RW --> J["Hybrid Search"]
        I --> J
        J --> K["BM25 Top-K"]
        J --> L["Vector Top-K"]
        K --> RRF["RRF Merge & Deduplicate"]
        L --> RRF
        RRF --> N["Cross-Encoder Reranker"]
        N --> O{"Score >= Threshold?"}
        O -- "Không" --> P["Từ chối trả lời (Out of Scope)"]
        O -- "Có" --> Q["Grounded Generator (Streaming)"]
        Q --> R["Câu trả lời + Trích dẫn nguồn"]
    end
```

---

## Tech Stack

| Thành phần | Công nghệ |
|---|---|
| **Ngôn ngữ** | Python 3.11 – 3.13 |
| **Giao diện** | Streamlit (Streaming Chat + Upload + Expandable Citations) |
| **Orchestration** | LangChain (`langchain-core`, `langchain-community`, `langchain-experimental`) |
| **LLM Providers** | Ollama (`llama3.2`, `qwen2.5`, ...) & Google Gemini (`gemini-2.5-flash`) |
| **Embeddings & Rerank** | Cohere (`embed-multilingual-v3.0`, `rerank-multilingual-v3.0`) + Local Fallback (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`) |
| **Vector & Sparse Search** | ChromaDB (SQLite persistent) + `rank-bm25` (`underthesea` tokenizer) |
| **Document Parser** | Docling & PyPDF |

---

## Cấu trúc thư mục

```text
Citera_RAG/
├── .github/
│   ├── CODEOWNERS                 # Quy định người review bắt buộc khi mở PR
│   ├── pull_request_template.md   # Mẫu checklist khi tạo Pull Request
│   └── workflows/
│       └── ci.yml                 # Kiểm tra tự động trên mỗi PR
├── eval/
│   └── eval_set.json              # Bộ câu hỏi đánh giá chất lượng RAG
├── ingestion_pipeline/            # Tracker (SHA-256), Docling/DOCX Loader, Semantic Chunker, Chroma & BM25
├── retrieval_pipeline/            # Query Rewriter (Memory), Hybrid RRF, Reranker, Threshold & JSONL Logger
├── tests/
│   ├── test_mvp_pipeline.py       # Kiểm thử tự động end-to-end luồng MVP
│   ├── test_phase2_ingestion.py   # Kiểm thử SHA-256 sync, bảng biểu, Semantic Chunking & BM25
│   ├── test_phase3_retrieval.py   # Kiểm thử Hybrid RRF, Reranker fallback, Threshold & JSONL log
│   └── test_phase4_memory.py      # Kiểm thử ConversationMemory 10 tin nhắn & Query Rewriting
├── TrainData/                     # Thư mục chứa tài liệu đầu vào (git-ignored)
├── bm25_index/                    # Cache chỉ mục BM25 trên đĩa (git-ignored)
├── chroma_db/                     # Cơ sở dữ liệu vector Chroma (git-ignored)
├── logs/                          # Nhật ký truy xuất JSONL (git-ignored)
├── .env.example                   # Mẫu cấu hình biến môi trường (an toàn để commit)
├── .gitignore                     # Chặn file nhạy cảm (.env*, dữ liệu, cache, kế hoạch nội bộ)
├── CONTRIBUTING.md                # Quy ước phân nhánh, commit, code style & PR review
├── README.md                      # Tài liệu dự án
├── cli.py                         # Công cụ CLI chạy ingest & hỏi đáp trên terminal
├── config.py                      # Quản lý cấu hình tập trung từ biến môi trường
├── llm_factory.py                 # Khởi tạo linh hoạt client Ollama hoặc Gemini
└── requirements.txt               # Danh sách thư viện Python
```

---

## Cài đặt & Khởi chạy

### 1. Clone dự án & tạo môi trường ảo

```bash
git clone https://github.com/Khai810/Citera_RAG.git
cd Citera_RAG

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Cấu hình biến môi trường

Sao chép file mẫu `.env.example` sang `.env` (file `.env` đã được chặn trong `.gitignore`, **tuyệt đối không commit key thật**):

```bash
cp .env.example .env
```

Chỉnh sửa `.env` theo chế độ bạn muốn chạy:

- **Dùng Google Gemini (Cloud - nhẹ máy):**
  ```env
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=your_gemini_api_key
  GEMINI_MODEL=gemini-2.5-flash
  ```
- **Dùng Ollama (Local - tiết kiệm chi phí token):**
  ```bash
  ollama pull llama3.2
  ```
  ```env
  LLM_PROVIDER=ollama
  OLLAMA_MODEL=llama3.2
  OLLAMA_BASE_URL=http://localhost:11434
  ```
- **Cấu hình Embedding & Reranker:**
  - Điền `COHERE_API_KEY` nếu dùng `EMBED_PROVIDER=cohere` / `RERANK_PROVIDER=cohere`, hoặc chuyển sang `local` để dùng mô hình HuggingFace tại máy.

### 3. Chạy qua CLI (Hybrid Search + Reranking + Threshold)

Đặt tài liệu học tập (`PDF`, `DOCX`, `TXT`, `MD`) vào `TrainData/`, sau đó nạp vào ChromaDB + BM25 và hỏi đáp ngay trên terminal:

```bash
# 1. Đọc tài liệu trong TrainData/ (tự động bỏ qua file không đổi qua SHA-256)
python cli.py ingest

# 2. Hỏi 1 câu với Hybrid Search (BM25 + Vector + RRF + Rerank + Threshold)
python cli.py ask "Nội dung chính của chương 1 là gì?"
python cli.py ask "Độ chính xác mô hình CNN-Transformer là bao nhiêu?" --threshold 0.35 --mode hybrid

# 3. Chế độ hội thoại tương tác nhiều lượt trên terminal (hỗ trợ streaming + ghi log logs/queries.jsonl)
python cli.py chat
```

Chạy bộ kiểm thử tự động:

```bash
pytest -q
```

---

## Quy ước phát triển dự án (Project Conventions)

Dự án áp dụng quy trình làm việc **theo nhánh (Branch-based Workflow)** và **bắt buộc review qua Pull Request trước khi merge vào `main`**. Xem chi tiết đầy đủ trong [CONTRIBUTING.md](./CONTRIBUTING.md).

### Tóm tắt nhanh
1. **Không commit/push trực tiếp lên `main`** sau bước khởi tạo repo.
2. **Mỗi tính năng / giai đoạn làm trên một nhánh riêng** tách từ `main`:
   - `feat/<ten-nhanh>` — Tính năng mới (ví dụ: `feat/ingestion-docling`, `feat/hybrid-retriever`)
   - `fix/<ten-nhanh>` — Sửa lỗi (ví dụ: `fix/rerank-threshold-empty`)
   - `refactor/<ten-nhanh>` — Tối ưu cấu trúc code
   - `docs/<ten-nhanh>` — Cập nhật tài liệu
   - `test/<ten-nhanh>` — Bổ sung kiểm thử & đánh giá RAG
   - `chore/<ten-nhanh>` — Cấu hình, dependencies, CI/CD
3. **Chuẩn Conventional Commits**:
   - `feat(ingestion): add docling parser with table preservation`
   - `fix(retriever): handle cohere rate limit fallback`
4. **Pull Request & Review**:
   - Mở PR về `main`, điền đầy đủ checklist trong template, đảm bảo CI xanh và được review/approve trước khi merge.
5. **Bảo mật**:
   - Mọi file `.env`, `.env.*`, API keys, dữ liệu cá nhân trong `TrainData/` không bao giờ được đưa lên Git.
