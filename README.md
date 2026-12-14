# TechGear VN — Helpdesk AI Agent (Lab Buổi 1)

## 1. Giới thiệu doanh nghiệp hư cấu

**TechGear VN** là cửa hàng bán lẻ trực tuyến chuyên cung cấp thiết bị công nghệ và phụ kiện máy tính chính hãng tại Việt Nam (bàn phím cơ, chuột không dây, tai nghe, sạc nhanh GaN, hub USB-C, giá đỡ laptop...).

Ứng dụng **Helpdesk AI Agent** hỗ trợ phân loại tự động ý định khách hàng và tra cứu thông tin đơn hàng / tồn kho từ dữ liệu nội bộ bằng mô hình ngôn ngữ cục bộ (Qwen 27B qua OpenAI-compatible API) kết hợp LangGraph.

## 2. 5 loại yêu cầu khách hàng hay gửi

1. **Tra cứu đơn hàng (`order_tracking`)**: Khách hỏi tình trạng xử lý, vận chuyển hoặc thời gian dự kiến nhận hàng (thường cung cấp mã đơn hàng như `ORD-1001` hoặc số điện thoại đặt hàng).
2. **Kiểm tra tồn kho (`inventory_check`)**: Khách hỏi sản phẩm còn hàng hay hết hàng, số lượng còn lại tại kho, giá bán hoặc các phiên bản hiện có.
3. **Bảo hành & Đổi trả (`warranty_return`)**: Khách báo lỗi kỹ thuật, yêu cầu hướng dẫn bảo hành hoặc đổi trả sản phẩm đã mua.
4. **Thay đổi / Hủy đơn hàng (`order_modification`)**: Khách muốn hủy đơn, đổi địa chỉ nhận hàng hoặc cập nhật số điện thoại trước khi đơn được giao.
5. **Tư vấn & Hỏi đáp chung (`general_inquiry`)**: Khách hỏi về chính sách giao hàng, phương thức thanh toán, chương trình khuyến mãi hoặc nhờ tư vấn chọn phụ kiện phù hợp.

## 3. Cài đặt & Cấu hình

```bash
# Cài đặt dependencies bằng uv
uv sync

# Tạo file .env từ mẫu và điền thông tin LLM local (Qwen 27B)
cp .env.example .env
```

Các biến môi trường trong `.env`:
- `LLM_BASE_URL`: URL endpoint OpenAI-compatible (ví dụ `http://localhost:8000/v1`)
- `LLM_API_KEY`: API key tương ứng
- `LLM_MODEL`: Tên model (ví dụ `qwen-27b`)

## 4. Cách chạy

```bash
# Chạy chế độ chat tương tác (CLI)
uv run python main.py

# Chạy 3 câu hỏi mẫu và lưu output vào runs/buoi1.txt
uv run python main.py --demo
```
