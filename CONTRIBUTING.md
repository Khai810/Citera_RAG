# Quy ước phát triển dự án (Project Conventions)

Tài liệu này quy định quy trình phân nhánh, chuẩn commit, tiêu chuẩn mã nguồn và quy trình review Pull Request cho **Citera RAG**.

---

## 1. Chiến lược phân nhánh (Branching Strategy)

- **`main`**: Nhánh ổn định duy nhất. Sau commit khởi tạo dự án, **không làm việc hoặc push trực tiếp lên `main`**. Mọi thay đổi phải đi qua **Pull Request (PR)** và được review trước khi merge.
- **Nhánh làm việc**: Mỗi task, tính năng hoặc giai đoạn phải tách nhánh mới từ `main` mới nhất.

### Quy tắc đặt tên nhánh

Sử dụng chữ thường, nối bằng dấu gạch ngang (`kebab-case`) theo định dạng `<type>/<short-description>`:

| Tiền tố | Mục đích | Ví dụ |
|---|---|---|
| `feat/` | Thêm tính năng hoặc module mới | `feat/mvp-pipeline`, `feat/hybrid-rrf-retriever` |
| `fix/` | Sửa lỗi logic, runtime, UI | `fix/bm25-empty-corpus`, `fix/gemini-stream-error` |
| `refactor/` | Cải tổ code không đổi hành vi bên ngoài | `refactor/chunker-table-splitter` |
| `docs/` | Cập nhật `README.md`, docstring, hướng dẫn | `docs/update-setup-guide` |
| `test/` | Thêm unit test hoặc bộ đánh giá `eval/` | `test/add-rag-eval-runner` |
| `chore/` | Cập nhật thư viện, `.gitignore`, GitHub Actions | `chore/setup-ci-workflow` |

### Luồng thao tác Git chuẩn cho mỗi task

```bash
# 1. Cập nhật main mới nhất
git checkout main
git pull origin main

# 2. Tạo nhánh mới cho task đang làm
git checkout -b feat/ten-tinh-nang

# 3. Code, kiểm tra git status/diff (đảm bảo không dính .env hay dữ liệu nhạy cảm)
git status
git add <files>
git commit -m "feat(scope): mô tả ngắn gọn thay đổi"

# 4. Đẩy nhánh lên GitHub và mở Pull Request về main
git push -u origin feat/ten-tinh-nang
```

---

## 2. Quy ước Commit (Conventional Commits)

Mỗi commit nên nhỏ gọn, giải quyết đúng một mục đích rõ ràng theo cấu trúc:

```text
<type>(<scope>): <subject>
```

- **`type`**: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`.
- **`scope`** *(khuyến khích)*: `config`, `llm`, `ingestion`, `retrieval`, `ui`, `eval`, `ci`.
- **`subject`**: Ngắn gọn (<= 72 ký tự), viết ở thể mệnh lệnh tiếng Anh hoặc tiếng Việt thống nhất, không chấm cuối câu.

**Ví dụ tốt:**
- `feat(ingestion): implement sha256 file tracker to skip unchanged pdfs`
- `feat(retrieval): add rrf fusion and cohere cross-encoder reranking`
- `fix(llm): validate gemini api key before client initialization`
- `chore(repo): ignore private env files and internal roadmap`

---

## 3. Quy trình Pull Request & Code Review

1. **Phạm vi PR gọn**: Mỗi PR chỉ nên gắn với 1 nhánh tính năng/giai đoạn cụ thể để dễ đọc diff và dễ rollback nếu lỗi.
2. **Điền đầy đủ PR Template**: Nêu rõ mục tiêu thay đổi, cách đã tự test ở local và đánh dấu checklist.
3. **CI Checks**: Toàn bộ bước kiểm tra tự động trong GitHub Actions (`.github/workflows/ci.yml`) phải pass.
4. **Review trước khi Merge**:
   - Mọi PR vào `main` cần được kiểm tra lại diff (code review / `CODEOWNERS` review), giải quyết hết toàn bộ conversation/comment trước khi bấm **Squash and merge** hoặc **Merge pull request**.
   - Xóa nhánh feature sau khi đã merge xong để giữ repo sạch sẽ.

---

## 4. Quy ước Code Python & Bảo mật

- **Cấu hình tập trung**: Không hardcode đường dẫn, tên model, ngưỡng `threshold` hay `top_k` rải rác trong hàm — luôn đọc từ `config.py` (`settings`).
- **Bảo mật tuyệt đối**:
  - Không bao giờ commit `.env`, `.env.*`, API keys, token hay tài liệu riêng tư.
  - Khi thêm biến môi trường mới, bắt buộc cập nhật đồng thời vào `.env.example` (với giá trị giả lập) và `config.py`.
- **Chất lượng code**:
  - Khai báo **type hints** đầy đủ cho tham số và giá trị trả về của hàm/class.
  - Tách biệt rõ `ingestion_pipeline/`, `retrieval_pipeline/` và tầng hiển thị `app.py` (UI không chứa logic truy xuất thô).
  - Bắt lỗi rõ ràng khi gọi dịch vụ bên ngoài (Ollama chưa bật, thiếu API key, hết quota `429`).
