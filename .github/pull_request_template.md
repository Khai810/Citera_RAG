## Mục đích Pull Request
<!-- Mô tả ngắn gọn thay đổi trong nhánh này giải quyết bài toán / tính năng gì -->

## Loại thay đổi
- [ ] `feat`: Tính năng mới
- [ ] `fix`: Sửa lỗi
- [ ] `refactor`: Tối ưu cấu trúc code
- [ ] `docs`: Cập nhật tài liệu
- [ ] `test` / `eval`: Kiểm thử & đánh giá RAG
- [ ] `chore`: Cấu hình / Dependencies / CI

## Đã kiểm tra tại Local
<!-- Nêu rõ các bước bạn đã chạy thử trước khi mở PR -->
- [ ] Chạy không lỗi cú pháp & import (`python3 -m compileall .`)
- [ ] Đã test luồng thay đổi thực tế (ghi rõ lệnh hoặc kịch bản đã test bên dưới)

## Checklist tuân thủ Convention & Bảo mật
- [ ] Nhánh được tách từ `main` và đặt tên đúng chuẩn (`feat/...`, `fix/...`, ...)
- [ ] Commit tuân thủ Conventional Commits
- [ ] **Không** chứa `.env`, API keys, dữ liệu riêng tư hay `ROADMAP.md`
- [ ] Nếu thêm biến môi trường mới, đã cập nhật `.env.example` và `config.py`
