# Tìm ảnh mới cho Hình 1.1 (phần đặt vấn đề) từ tập kiểm định TextCaps.
# Chạy trong môi trường notebook của nhóm (đã có BLIP-large, PaddleOCR và dữ liệu TextCaps).
# Kết quả: ung-vien-hinh-1-1.json và ung-vien-hinh-1-1.jpg (lưới ảnh có mã ảnh).
# Gửi hai tệp này lại để vẽ Hình 1.1 từ số liệu thật.

import json, random, re, os
from PIL import Image, ImageDraw
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from paddleocr import PaddleOCR

# ---- SỬA CÁC ĐƯỜNG DẪN NÀY CHO KHỚP MÁY CỦA NHÓM ----
VAL_JSON = "C:\\Image_Captioning\\Datasets\\TextCaps\\annotations\\TextCaps_0.1_val.json"      # tệp chú thích tập kiểm định
IMG_DIR  = "C:\\Image_Captioning\\Datasets\\TextCaps\\images\\train_images"               # thư mục chứa ảnh (ảnh val của TextCaps nằm trong train_images)
N_SAMPLE = 400                          # số ảnh lấy ngẫu nhiên để quét
SEED     = 42
CONF_MIN = 0.80                         # giống ngưỡng lọc của hệ thống
# Dùng đúng cấu hình giải mã của BLIP gốc trong báo cáo (sửa nếu khác)
GEN_KW   = dict(num_beams=3, max_new_tokens=40)
# -------------------------------------------------------

data = json.load(open(VAL_JSON, encoding="utf-8"))["data"]
by_img = {}
for d in data:
    by_img.setdefault(d["image_id"], d)
ids = sorted(by_img)
random.Random(SEED).shuffle(ids)
ids = ids[:N_SAMPLE]

try:  # PaddleOCR 3.x
    ocr = PaddleOCR(use_textline_orientation=True, lang="en")
    OCR3 = True
except (TypeError, ValueError):  # PaddleOCR 2.x
    ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    OCR3 = False

def run_ocr(path):
    """Trả về danh sách (box, text, conf) cho cả PaddleOCR 2.x và 3.x."""
    if OCR3:
        r = ocr.predict(path)[0]
        polys = r["rec_polys"] if "rec_polys" in r else r["dt_polys"]
        return [([[float(x), float(y)] for x, y in b], t, float(c))
                for b, t, c in zip(polys, r["rec_texts"], r["rec_scores"])]
    res = ocr.ocr(path, cls=True)
    return [(box, txt, float(c)) for box, (txt, c) in (res[0] or [])]
dev = "cuda" if torch.cuda.is_available() else "cpu"
proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
blip = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large").to(dev).eval()

def words(s):
    return set(w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) >= 3)

def img_path(d):
    p = d.get("image_path") or (d["image_id"] + ".jpg")
    return os.path.join(IMG_DIR, os.path.basename(p))

cands = []
for k, iid in enumerate(ids):
    d = by_img[iid]
    path = img_path(d)
    if not os.path.exists(path):
        continue
    lines = run_ocr(path)
    kept = [l for l in lines if l[2] >= CONF_MIN and len(l[1].strip()) >= 2]
    if not (2 <= len(kept) <= 6):
        continue
    refs = d["reference_strs"]
    # dòng chữ "quan trọng": có từ xuất hiện trong ít nhất 3/5 chú thích tham chiếu
    key, noise = [], []
    for box, txt, c in kept:
        n_ref = sum(1 for r in refs if words(txt) & words(r))
        (key if n_ref >= 3 else noise).append(dict(text=txt, conf=round(c, 3), n_ref=n_ref, box=box))
    if not key or not noise:
        continue
    im = Image.open(path).convert("RGB")
    with torch.no_grad():
        out = blip.generate(**proc(images=im, return_tensors="pt").to(dev), **GEN_KW)
    cap = proc.decode(out[0], skip_special_tokens=True)
    if any(words(x["text"]) & words(cap) for x in key):
        continue  # BLIP đã nhắc chữ quan trọng -> không minh họa được vấn đề
    cands.append(dict(image_id=iid, path=path, size=im.size, blip_caption=cap,
                      ocr_all=[dict(text=t, conf=round(c, 3), box=b) for b, t, c in lines],
                      key=key, noise=noise, references=refs,
                      score=max(x["n_ref"] for x in key)))
    print(f"[{k+1}/{len(ids)}] ứng viên {iid}: {cap}")

cands.sort(key=lambda x: (-x["score"], len(x["ocr_all"])))
cands = cands[:12]
json.dump(cands, open("ung-vien-hinh-1-1.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

# lưới ảnh để chọn bằng mắt
W, H = 360, 270
sheet = Image.new("RGB", (W * 4, (H + 30) * 3), "white")
dr = ImageDraw.Draw(sheet)
for i, c in enumerate(cands):
    im = Image.open(c["path"]).convert("RGB"); im.thumbnail((W, H))
    x, y = (i % 4) * W, (i // 4) * (H + 30)
    sheet.paste(im, (x, y))
    dr.text((x + 4, y + H + 6), f"{i+1}. {c['image_id']}", fill="black")
sheet.save("ung-vien-hinh-1-1.jpg", quality=90)
print("Xong:", len(cands), "ứng viên")
