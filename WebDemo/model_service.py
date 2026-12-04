from pathlib import Path
import json
import os
import re
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
from paddleocr import PaddleOCR
from peft import PeftModel
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    CLIPModel,
    CLIPProcessor,
)

from prompt_builder import build_prompt, spatial_position


# ============================================================
# 1. Cấu hình dự án
# ============================================================

PROJECT_ROOT = Path(r"C:\Image_Captioning")
DATA_DIR = PROJECT_ROOT / "Data"
MODEL_NAME = "Salesforce/blip-image-captioning-large"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

WEEK9_ROOT = DATA_DIR / "week9_prompt_ablation" / "full"
WEEK10_ROOT = DATA_DIR / "week10_decoding_search" / "full"

NUM_CANDIDATES = 5
CANDIDATE_NUM_BEAMS = 8
MAX_PROMPT_TOKENS = 80

# Cấu hình của BLIP gốc trong Web Demo. Nhánh này không nhận OCR/prompt và
# adapter LoRA được vô hiệu hóa tạm thời trong lúc sinh caption.
BASELINE_DECODING = {
    "num_beams": NUM_CANDIDATES,
    "max_new_tokens": 40,
    "repetition_penalty": 1.2,
    "early_stopping": True,
}

# Chỉ giữ 1-3 vùng OCR quan trọng để tránh prompt nhiễu.
OCR_CONFIDENCE = 0.80
MAX_OCR_REGIONS = 3
MAX_OCR_WORDS = 12

# OCR được chạy ở độ phân giải lớn hơn để hỗ trợ chữ nhỏ.
OCR_TARGET_LONG_SIDE = 1600
OCR_MAX_UPSCALE = 3.0

# Bộ trọng số decoder_preserving đã dùng trong thí nghiệm reranking cuối.
RERANK_WEIGHTS = {
    "decoder": 0.50,
    "clip": 0.35,
    "ocr_support": 0.10,
    "unsupported_number": 0.20,
    "repetition": 0.05,
    "excessive_copy": 0.10,
    "invalid": 1.00,
}

# Mặc định chạy CLIP trên CPU để tránh tràn VRAM khi BLIP-large đang ở GPU.
# Có thể đặt CLIP_DEVICE=cuda nếu GPU đủ bộ nhớ.
CLIP_DEVICE_NAME = os.environ.get("CLIP_DEVICE", "cpu")

# Các nhãn thống kê chung thường không quan trọng bằng tên riêng,
# thương hiệu hoặc tiêu đề chính.
SECONDARY_OCR_TERMS = {
    "game",
    "games",
    "goal",
    "goals",
    "assist",
    "assists",
}

OCR_STOPWORDS = {
    "a", "an", "and", "at", "by", "for", "from", "in", "is",
    "of", "on", "or", "the", "to", "with",
}


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# 2. Nạp cấu hình tốt nhất và mô hình
# ============================================================

week9 = load_json(WEEK9_ROOT / "week9_ablation_summary.json")
week10 = load_json(WEEK10_ROOT / "best_decoding_config.json")

BEST_VARIANT = week9["best_variant"]
best_result = next(
    result
    for result in week9["results"]
    if result["variant"] == BEST_VARIANT
)

ADAPTER_DIR = Path(best_result["adapter_dir"])
BEST_DECODING = week10["best"]["generation_config"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device.type == "cuda" else torch.float32

processor = BlipProcessor.from_pretrained(
    MODEL_NAME,
    use_fast=False,
)

tokenizer = processor.tokenizer
tokenizer.padding_side = "left"

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token or tokenizer.sep_token

model = BlipForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    dtype=dtype,
).to(device)

model.text_decoder = PeftModel.from_pretrained(
    model.text_decoder,
    str(ADAPTER_DIR),
    is_trainable=False,
)

model.generation_config.pad_token_id = tokenizer.pad_token_id
model.eval()

print(
    "BLIP device:",
    device,
    "| prompt variant:",
    BEST_VARIANT,
    "| adapter:",
    ADAPTER_DIR,
)

# CLIP cung cấp bằng chứng ảnh-văn bản độc lập với BLIP captioner.
clip_device = torch.device(CLIP_DEVICE_NAME)
clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(clip_device)
clip_model.eval()
clip_dtype = next(clip_model.parameters()).dtype

print("CLIP device:", clip_device, "| model:", CLIP_MODEL_NAME)


# ============================================================
# 3. PaddleOCR
# ============================================================

ocr_engine = PaddleOCR(
    lang="en",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    text_det_limit_side_len=OCR_TARGET_LONG_SIDE,
    text_det_limit_type="max",
    text_det_thresh=0.25,
    text_det_box_thresh=0.45,
    text_det_unclip_ratio=1.5,
)


def _xyxy(poly):
    points = np.asarray(poly, dtype=float).reshape(-1, 2)
    return [
        float(points[:, 0].min()),
        float(points[:, 1].min()),
        float(points[:, 0].max()),
        float(points[:, 1].max()),
    ]


def _parse_v3_result(result):
    data = result.json if hasattr(result, "json") else result

    if callable(data):
        data = data()

    if isinstance(data, dict) and "res" in data:
        data = data["res"]

    if not isinstance(data, dict):
        return []

    texts = data.get("rec_texts", [])
    scores = data.get("rec_scores", [])
    polys = data.get("rec_polys", data.get("dt_polys", []))

    return [
        {
            "text": str(text),
            "confidence": float(score),
            "box": _xyxy(poly),
        }
        for text, score, poly in zip(texts, scores, polys)
    ]


def run_ocr(image):
    """Chạy PaddleOCR ở độ phân giải lớn và trả box về ảnh gốc."""
    original = image.convert("RGB")
    width, height = original.size

    scale = min(
        OCR_MAX_UPSCALE,
        max(1.0, OCR_TARGET_LONG_SIDE / max(width, height)),
    )

    if scale > 1.0:
        ocr_image = original.resize(
            (
                round(width * scale),
                round(height * scale),
            ),
            Image.Resampling.LANCZOS,
        )
    else:
        ocr_image = original

    array = np.asarray(ocr_image)

    if hasattr(ocr_engine, "predict"):
        results = ocr_engine.predict(array)
        rows = []

        for result in results:
            rows.extend(_parse_v3_result(result))
    else:
        results = ocr_engine.ocr(array, cls=False)
        lines = (
            results[0]
            if results and isinstance(results[0], list)
            else results
        )

        rows = [
            {
                "text": str(item[1][0]),
                "confidence": float(item[1][1]),
                "box": _xyxy(item[0]),
            }
            for item in (lines or [])
        ]

    if scale > 1.0:
        for row in rows:
            row["box"] = [
                coordinate / scale
                for coordinate in row["box"]
            ]

    return rows


# ============================================================
# 4. Chọn tối đa 3 OCR quan trọng
# ============================================================

def _normalized_ocr_text(text):
    return re.sub(r"[^a-z0-9 ]", "", str(text).lower()).strip()


def select_ocr_items(items, image_size):
    """
    Xếp hạng OCR theo confidence, diện tích, độ dài và vị trí.
    Sau khi chọn top-K mới sắp xếp theo thứ tự đọc.
    """
    width, height = image_size
    image_area = max(1.0, float(width * height))
    candidates = []

    for row in items:
        text = re.sub(
            r"\s+",
            " ",
            str(row.get("text", "")),
        ).strip(" ,;|_")

        confidence = float(row.get("confidence", 0))
        box = row.get("box")

        if not text or confidence < OCR_CONFIDENCE or not box:
            continue

        x1, y1, x2, y2 = map(float, box)

        if x2 <= x1 or y2 <= y1:
            continue

        word_count = len(text.split())

        if word_count > MAX_OCR_WORDS:
            continue

        box_width = x2 - x1
        box_height = y2 - y1
        area_ratio = (box_width * box_height) / image_area

        normalized_text = _normalized_ocr_text(text)
        area_score = min(area_ratio / 0.015, 1.0)
        length_score = min(len(normalized_text) / 15.0, 1.0)

        center_x = (x1 + x2) / (2.0 * width)
        center_y = (y1 + y2) / (2.0 * height)
        center_distance = min(
            1.0,
            ((center_x - 0.5) ** 2 + (center_y - 0.5) ** 2) ** 0.5 / 0.7071,
        )
        center_score = 1.0 - center_distance

        importance_score = (
            0.45 * confidence
            + 0.25 * area_score
            + 0.20 * length_score
            + 0.10 * center_score
        )

        if normalized_text in SECONDARY_OCR_TERMS:
            importance_score -= 0.25

        candidates.append(
            {
                "text": text,
                "confidence": confidence,
                "box": [x1, y1, x2, y2],
                "box_norm": [
                    x1 / width,
                    y1 / height,
                    x2 / width,
                    y2 / height,
                ],
                "importance_score": importance_score,
            }
        )

    candidates.sort(
        key=lambda row: row["importance_score"],
        reverse=True,
    )

    selected = []
    selected_words = 0

    for row in candidates:
        word_count = len(row["text"].split())

        if selected_words + word_count > MAX_OCR_WORDS:
            continue

        selected.append(row)
        selected_words += word_count

        if len(selected) >= MAX_OCR_REGIONS:
            break

    selected.sort(
        key=lambda row: (
            (row["box_norm"][1] + row["box_norm"][3]) / 2,
            (row["box_norm"][0] + row["box_norm"][2]) / 2,
        )
    )

    for index, row in enumerate(selected, start=1):
        row["order"] = index

    return selected


# ============================================================
# 5. Sinh caption ứng viên
# ============================================================

def clean_caption(text):
    text = re.sub(r"\s+", " ", str(text)).strip()
    text = re.sub(
        r"^(?:(?:0+(?:[.,]0+)*[.,:;!?-]+)\s*)+",
        "",
        text,
    )
    text = re.sub(
        r"^(?:caption|describe the (?:whole )?image(?: in one complete sentence)?)\s*[:;.-]*\s*",
        "",
        text,
        flags=re.I,
    )
    return text.strip(" ,;:.!?-")


def _decode_generation_output(output):
    """Giải mã phần token mới sinh và lấy sequence score."""
    generated_token_count = len(output.scores)
    generated_ids = (
        output.sequences[:, -generated_token_count:]
        if generated_token_count
        else output.sequences
    )

    captions = [
        clean_caption(caption)
        for caption in processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )
    ]

    if output.sequences_scores is not None:
        beam_scores = (
            output.sequences_scores
            .detach()
            .float()
            .cpu()
            .numpy()
        )
    else:
        beam_scores = np.zeros(len(captions), dtype=float)

    return captions, beam_scores


@torch.inference_mode()
def generate_baseline_candidates(image):
    """
    Sinh năm ứng viên bằng BLIP gốc.

    OCR chỉ được hiển thị ở giao diện để đối chiếu, không được truyền vào
    nhánh này. disable_adapter() giúp dùng chung trọng số BLIP đã nạp mà không
    phải giữ thêm một bản sao BLIP-large trong VRAM.
    """
    pixels = processor(
        images=image,
        return_tensors="pt",
    )["pixel_values"].to(
        device=device,
        dtype=dtype,
    )

    generation_kwargs = dict(BASELINE_DECODING)
    generation_kwargs.update(
        num_return_sequences=NUM_CANDIDATES,
        return_dict_in_generate=True,
        output_scores=True,
    )

    with model.text_decoder.disable_adapter():
        output = model.generate(
            pixel_values=pixels,
            **generation_kwargs,
        )

    captions, beam_scores = _decode_generation_output(output)
    return sorted(
        zip(captions, beam_scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )


@torch.inference_mode()
def _generate_with_prompt(image, prompt, generation_kwargs):
    pixels = processor(
        images=image,
        return_tensors="pt",
    )["pixel_values"].to(
        device=device,
        dtype=dtype,
    )

    text_inputs = tokenizer(
        [prompt],
        padding=True,
        truncation=True,
        max_length=MAX_PROMPT_TOKENS,
        return_tensors="pt",
    ).to(device)

    generation_kwargs = dict(generation_kwargs)
    generation_kwargs.update(
        return_dict_in_generate=True,
        output_scores=True,
    )

    output = model.generate(
        pixel_values=pixels,
        input_ids=text_inputs["input_ids"],
        attention_mask=text_inputs["attention_mask"],
        **generation_kwargs,
    )

    return _decode_generation_output(output)


@torch.inference_mode()
def generate_proposed_candidates(image, prompt):
    """Sinh 5 ứng viên từ 8 beam và bổ sung caption cấu hình 3 beam."""
    multi_beam_config = dict(BEST_DECODING)
    multi_beam_config.update(
        num_beams=max(CANDIDATE_NUM_BEAMS, NUM_CANDIDATES),
        num_return_sequences=NUM_CANDIDATES,
        do_sample=False,
    )
    captions_8, scores_8 = _generate_with_prompt(
        image,
        prompt,
        multi_beam_config,
    )

    locked_config = dict(BEST_DECODING)
    locked_config.update(
        num_return_sequences=1,
        do_sample=False,
    )
    captions_3, _ = _generate_with_prompt(image, prompt, locked_config)

    seen = set()
    candidates = []
    for caption, decoder_score in zip(captions_8, scores_8):
        key = re.sub(r"\s+", " ", caption.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        candidates.append({
            "caption": caption,
            "decoder_score": float(decoder_score),
            "source": "8-beam",
        })

    caption_3 = captions_3[0] if captions_3 else ""
    key_3 = re.sub(r"\s+", " ", caption_3.lower()).strip()
    if key_3 and key_3 not in seen:
        candidates.append({
            "caption": caption_3,
            # Notebook đánh giá bổ sung caption hiện tại mà không có decoder score.
            "decoder_score": None,
            "source": "3-beam",
        })

    if not candidates:
        raise RuntimeError("Không sinh được caption ứng viên hợp lệ.")
    return candidates


# ============================================================
# 6. Grounded Candidate Reranking: decoder + CLIP + OCR - penalties
# ============================================================

def lexical_tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", str(text).lower())


def number_tokens(text):
    return re.findall(r"\b\d+(?:[.:]\d+)?\b", str(text).lower())


def invalid_caption_reason(text):
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", str(text))
    if not str(text).strip():
        return "empty"
    if len(words) < 3:
        return "too_short"
    alpha_ratio = sum(character.isalpha() for character in str(text)) / max(
        1,
        len(str(text)),
    )
    if alpha_ratio < 0.5:
        return "mostly_non_alpha"
    return None


def repetition_penalty_value(caption):
    tokens = lexical_tokens(caption)
    if not tokens:
        return 1.0
    repeated = len(tokens) - len(set(tokens))
    bigrams = list(zip(tokens, tokens[1:]))
    repeated_bigrams = len(bigrams) - len(set(bigrams))
    return min(
        1.0,
        (repeated + 2 * repeated_bigrams) / max(1, len(tokens)),
    )


def candidate_features(caption, ocr_texts):
    caption_tokens = lexical_tokens(caption)
    ocr_tokens = lexical_tokens(" ".join(ocr_texts))
    caption_set, ocr_set = set(caption_tokens), set(ocr_tokens)

    meaningful_ocr = {token for token in ocr_set if len(token) >= 2}
    matches = caption_set & meaningful_ocr
    ocr_support = len(matches) / max(1, len(meaningful_ocr))
    caption_ocr_ratio = sum(
        token in meaningful_ocr for token in caption_tokens
    ) / max(1, len(caption_tokens))

    caption_numbers = set(number_tokens(caption))
    ocr_numbers = set(number_tokens(" ".join(ocr_texts)))
    unsupported_numbers = caption_numbers - ocr_numbers
    unsupported_number_penalty = len(unsupported_numbers) / max(
        1,
        len(caption_numbers),
    )

    excessive_copy_penalty = max(0.0, caption_ocr_ratio - 0.60) / 0.40
    invalid_penalty = 1.0 if invalid_caption_reason(caption) else 0.0

    return {
        "ocr_support": float(ocr_support),
        "caption_ocr_ratio": float(caption_ocr_ratio),
        "unsupported_number_penalty": float(unsupported_number_penalty),
        "unsupported_numbers": sorted(unsupported_numbers),
        "repetition_penalty": float(repetition_penalty_value(caption)),
        "excessive_copy_penalty": float(min(1.0, excessive_copy_penalty)),
        "invalid_penalty": float(invalid_penalty),
    }


def minmax(values):
    finite = [
        float(value)
        for value in values
        if value is not None and np.isfinite(value)
    ]
    fill = float(np.median(finite)) if finite else 0.0
    clean = [
        fill if value is None or not np.isfinite(value) else float(value)
        for value in values
    ]
    low, high = min(clean), max(clean)
    if abs(high - low) < 1e-12:
        return [0.5] * len(clean)
    return [(value - low) / (high - low) for value in clean]


@torch.inference_mode()
def compute_clip_scores(image, captions):
    if not captions:
        return []
    inputs = clip_processor(
        text=captions,
        images=image,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    moved = {}
    for key, value in inputs.items():
        if value.is_floating_point():
            moved[key] = value.to(device=clip_device, dtype=clip_dtype)
        else:
            moved[key] = value.to(clip_device)
    outputs = clip_model(**moved)
    return outputs.logits_per_image[0].detach().float().cpu().tolist()


def rerank_candidates(candidates, clip_scores, ocr_texts):
    decoder_norm = minmax([
        item.get("decoder_score") for item in candidates
    ])
    clip_norm = minmax(clip_scores)

    ranked = []
    for item, clip_score, decoder_value, clip_value in zip(
        candidates,
        clip_scores,
        decoder_norm,
        clip_norm,
    ):
        enriched = dict(item)
        enriched["clip_score"] = float(clip_score)
        enriched["decoder_norm"] = float(decoder_value)
        enriched["clip_norm"] = float(clip_value)
        enriched.update(candidate_features(enriched["caption"], ocr_texts))
        enriched["rerank_score"] = float(
            RERANK_WEIGHTS["decoder"] * enriched["decoder_norm"]
            + RERANK_WEIGHTS["clip"] * enriched["clip_norm"]
            + RERANK_WEIGHTS["ocr_support"] * enriched["ocr_support"]
            - RERANK_WEIGHTS["unsupported_number"]
            * enriched["unsupported_number_penalty"]
            - RERANK_WEIGHTS["repetition"]
            * enriched["repetition_penalty"]
            - RERANK_WEIGHTS["excessive_copy"]
            * enriched["excessive_copy_penalty"]
            - RERANK_WEIGHTS["invalid"] * enriched["invalid_penalty"]
        )
        ranked.append(enriched)

    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked


# ============================================================
# 7. Hàm dự đoán dùng cho Gradio
# ============================================================

def _draw_selected_ocr(image, selected):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)

    for row in selected:
        draw.rectangle(
            row["box"],
            outline="#00BFFF",
            width=max(2, image.width // 300),
        )
        draw.text(
            (
                row["box"][0] + 3,
                max(0, row["box"][1] - 14),
            ),
            str(row["order"]),
            fill="#FF3030",
        )

    return canvas


def _format_ocr_table(selected):
    return [
        [
            row["order"],
            row["text"],
            round(row["confidence"], 4),
            spatial_position(row["box_norm"]),
        ]
        for row in selected
    ]


def predict_comparison(image):
    if image is None:
        raise ValueError("Hãy tải một ảnh.")

    request_started = time.perf_counter()
    image = image.convert("RGB")

    # OCR chỉ chạy một lần. Kết quả được hiển thị ở cả hai cột, nhưng chỉ nhánh
    # mô hình đề xuất sử dụng OCR để tạo prompt và chấm điểm ứng viên.
    ocr_started = time.perf_counter()
    raw_ocr = run_ocr(image)
    selected = select_ocr_items(raw_ocr, image.size)
    ocr_elapsed = time.perf_counter() - ocr_started

    print("\n========== RAW OCR ==========")
    for index, row in enumerate(raw_ocr, start=1):
        print(
            index,
            "| text:",
            repr(row["text"]),
            "| confidence:",
            round(float(row["confidence"]), 4),
            "| box:",
            [round(value, 1) for value in row["box"]],
        )

    print("\n========== SELECTED OCR ==========")
    for row in selected:
        print(
            row["order"],
            "| text:",
            repr(row["text"]),
            "| confidence:",
            round(float(row["confidence"]), 4),
            "| importance:",
            round(float(row["importance_score"]), 4),
        )

    # Nhánh trái: BLIP gốc, không nhận OCR và không dùng LoRA.
    baseline_started = time.perf_counter()
    baseline_rows = generate_baseline_candidates(image)
    baseline_elapsed = time.perf_counter() - baseline_started
    baseline_table = [
        [index, caption, round(float(beam_score), 4)]
        for index, (caption, beam_score) in enumerate(baseline_rows, start=1)
    ]

    # Nhánh phải: Structured Spatial Prompt + LoRA + CLIP reranking.
    proposed_started = time.perf_counter()
    prompt = build_prompt(selected, BEST_VARIANT)
    proposed_candidates = generate_proposed_candidates(
        image,
        prompt,
    )
    captions = [row["caption"] for row in proposed_candidates]
    clip_scores = compute_clip_scores(image, captions)
    candidates = rerank_candidates(
        proposed_candidates,
        clip_scores,
        [row["text"] for row in selected],
    )
    proposed_elapsed = time.perf_counter() - proposed_started

    canvas = _draw_selected_ocr(image, selected)
    ocr_table = _format_ocr_table(selected)
    proposed_candidate_table = [
        [
            index,
            row["caption"],
            row["source"],
            (
                None
                if row["decoder_score"] is None
                else round(row["decoder_score"], 4)
            ),
            round(row["decoder_norm"], 4),
            round(row["clip_score"], 4),
            round(row["clip_norm"], 4),
            round(row["ocr_support"], 4),
            round(row["unsupported_number_penalty"], 4),
            round(row["repetition_penalty"], 4),
            round(row["excessive_copy_penalty"], 4),
            round(row["invalid_penalty"], 4),
            round(row["rerank_score"], 4),
        ]
        for index, row in enumerate(candidates, start=1)
    ]

    request_elapsed = time.perf_counter() - request_started
    baseline_total = ocr_elapsed + baseline_elapsed
    proposed_total = ocr_elapsed + proposed_elapsed

    return (
        # Cột trái: BLIP gốc. OCR chỉ để đối chiếu.
        canvas.copy(),
        baseline_rows[0][0],
        ocr_table,
        baseline_table,
        f"{baseline_total:.2f} giây (OCR {ocr_elapsed:.2f}s)",

        # Cột phải: mô hình đề xuất.
        canvas,
        candidates[0]["caption"],
        prompt,
        ocr_table,
        proposed_candidate_table,
        f"{proposed_total:.2f} giây (OCR {ocr_elapsed:.2f}s)",

        f"Hoàn tất hai mô hình trong {request_elapsed:.2f} giây.",
    )


# Giữ tên cũ để mã bên ngoài không lỗi import. Chữ ký trả về hiện là kết quả
# so sánh hai cột, giống predict_comparison().
predict = predict_comparison
