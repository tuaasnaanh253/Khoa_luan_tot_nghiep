# Week 12 — Web Demo so sánh BLIP gốc và mô hình đề xuất

## Chuẩn bị

Demo mặc định đọc dự án tại `C:\Image_Captioning` và cần:

- `Data/week9_prompt_ablation/full/week9_ablation_summary.json`
- best adapter được ghi trong summary Tuần 9
- `Data/week10_decoding_search/full/best_decoding_config.json`
- model BLIP gốc trong Hugging Face cache hoặc có kết nối mạng lần đầu

## Chạy

```powershell
cd C:\Image_Captioning\WebDemo_Comparison
..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Mở `http://127.0.0.1:7860`.

Nếu PaddleOCR GPU không tương thích với CUDA hiện tại, thay `paddlepaddle-gpu` bằng bản PaddlePaddle phù hợp hoặc dùng CPU. Model BLIP vẫn có thể chạy CUDA độc lập.

## Kết quả hiển thị

Giao diện được bố trí theo ba tầng: ảnh đầu vào chiếm toàn bộ hàng trên, hai
nhánh kết quả nằm song song ở giữa và nút **Sinh caption** trải ngang ở hàng
dưới cùng. Hai nhánh gồm:

- **Bên trái — BLIP gốc:** caption cuối, OCR tham chiếu và năm caption ứng viên
  theo Beam score. OCR chỉ được hiển thị để đối chiếu, không được truyền vào
  BLIP và adapter LoRA được vô hiệu hóa trong lúc sinh.
- **Bên phải — mô hình đề xuất:** caption cuối, OCR đã chọn, Structured Spatial
  Prompt và tập caption ứng viên gồm năm caption từ lượt sinh 8 beam cộng
  caption từ cấu hình 3 beam nếu chưa trùng. Caption cuối được chọn bằng
  Grounded Candidate Reranking sử dụng `openai/clip-vit-base-patch32`, OCR
  support, bốn khoản phạt và bộ trọng số `decoder_preserving`.

PaddleOCR chỉ chạy một lần cho mỗi ảnh; kết quả được dùng chung ở hai cột để
giảm thời gian xử lý. Cột thời gian của mỗi nhánh gồm thời gian OCR dùng chung
và thời gian suy luận riêng của nhánh đó.

## Cấu hình CLIP

CLIP mặc định chạy trên CPU để tránh tràn VRAM khi BLIP-large đang dùng GPU.
Nếu GPU có đủ bộ nhớ, có thể chuyển CLIP sang CUDA trước khi chạy:

```powershell
$env:CLIP_DEVICE="cuda"
python app.py
```

Web Demo không khôi phục hoặc sửa chính tả caption sau khi sinh. Cách xử lý này
giữ pipeline suy luận thống nhất với thí nghiệm reranking cuối.

