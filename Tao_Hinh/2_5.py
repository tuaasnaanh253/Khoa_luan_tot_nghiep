"""So sánh định tính EasyOCR và PaddleOCR trên cùng một ảnh TextCaps.

Script tạo ba tệp:
    Hinh_2_5_So_Sanh_EasyOCR_PaddleOCR.png
    Ket_qua_so_sanh_OCR.json
    Ket_qua_so_sanh_OCR.csv

Các đại lượng được đo:
    - số vùng chữ phát hiện;
    - confidence trung bình;
    - thời gian suy luận trung vị, không tính thời gian tải mô hình;
    - CER, WER và token F1 nếu có GROUND_TRUTH_TEXT.

Cài đặt:
    pip install easyocr paddleocr==3.3.2 paddlepaddle==3.2.0 \
        matplotlib pillow numpy

Đặt ảnh ``00eb06ce368a9b9b.jpg`` cùng thư mục với script rồi chạy:
    python Tao_Hinh_2_5_So_Sanh_EasyOCR_PaddleOCR.py
"""

from __future__ import annotations

import csv
import json
import re
import statistics
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from PIL import Image


# -----------------------------------------------------------------------------
# CẤU HÌNH
# -----------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
IMAGE_PATH = SCRIPT_DIR / "00eb06ce368a9b9b.jpg"

FIGURE_PATH = SCRIPT_DIR / "Hinh_2_5_So_Sanh_EasyOCR_PaddleOCR.png"
JSON_PATH = SCRIPT_DIR / "Ket_qua_so_sanh_OCR.json"
CSV_PATH = SCRIPT_DIR / "Ket_qua_so_sanh_OCR.csv"

USE_GPU = False
PADDLE_LANGUAGE = "en"
EASYOCR_LANGUAGES = ["en"]
REPEATS = 3
MIN_CONFIDENCE_TO_SHOW = 0.0
MAX_REGIONS_TO_SHOW = 10

# Nhập toàn bộ văn bản đúng của ảnh theo thứ tự đọc để tính CER, WER, token F1.
# Để trống nếu chỉ cần so sánh định tính.
# Ví dụ: GROUND_TRUTH_TEXT = "PEPSI ..."
GROUND_TRUTH_TEXT = ""


def normalize_text(text: str) -> str:
    """Chuẩn hóa văn bản trước khi tính chỉ số."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Khoảng cách Levenshtein cho chuỗi ký tự hoặc chuỗi từ."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            substitution = previous[j - 1] + (ref_item != hyp_item)
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            current.append(min(substitution, insertion, deletion))
        previous = current
    return previous[-1]


def calculate_text_metrics(reference: str, hypothesis: str) -> dict[str, float | None]:
    """Tính CER, WER và token precision/recall/F1."""
    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)
    if not reference:
        return {"cer": None, "wer": None, "token_precision": None,
                "token_recall": None, "token_f1": None}

    ref_chars = list(reference.replace(" ", ""))
    hyp_chars = list(hypothesis.replace(" ", ""))
    ref_words = reference.split()
    hyp_words = hypothesis.split()

    cer = edit_distance(ref_chars, hyp_chars) / max(1, len(ref_chars))
    wer = edit_distance(ref_words, hyp_words) / max(1, len(ref_words))

    ref_counter = Counter(ref_words)
    hyp_counter = Counter(hyp_words)
    overlap = sum((ref_counter & hyp_counter).values())
    precision = overlap / len(hyp_words) if hyp_words else 0.0
    recall = overlap / len(ref_words) if ref_words else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "cer": cer,
        "wer": wer,
        "token_precision": precision,
        "token_recall": recall,
        "token_f1": f1,
    }


def normalize_polygon(box: Any) -> np.ndarray:
    """Chuẩn hóa polygon hoặc box xyxy thành bốn đỉnh."""
    array = np.asarray(box, dtype=float)
    if array.ndim == 1 and array.size == 4:
        x1, y1, x2, y2 = array.tolist()
        array = np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    array = array.reshape(-1, 2)
    if len(array) < 4:
        raise ValueError(f"Hộp bao không hợp lệ: {box}")
    return array[:4]


def polygon_to_xyxy(polygon: np.ndarray) -> list[int]:
    return [
        int(np.floor(polygon[:, 0].min())),
        int(np.floor(polygon[:, 1].min())),
        int(np.ceil(polygon[:, 0].max())),
        int(np.ceil(polygon[:, 1].max())),
    ]


def reading_order_key(region: dict[str, Any]) -> tuple[float, float]:
    polygon = region["polygon"]
    return float(np.mean(polygon[:, 1])), float(np.mean(polygon[:, 0]))


def initialize_easyocr():
    import easyocr

    return easyocr.Reader(EASYOCR_LANGUAGES, gpu=USE_GPU)


def run_easyocr(reader: Any, image_array: np.ndarray) -> list[dict[str, Any]]:
    results = reader.readtext(image_array, detail=1, paragraph=False)
    regions = []
    for polygon, text, confidence in results:
        regions.append({
            "text": str(text),
            "confidence": float(confidence),
            "polygon": normalize_polygon(polygon),
        })
    return sorted(regions, key=reading_order_key)


def initialize_paddleocr():
    from paddleocr import PaddleOCR

    kwargs = {
        "lang": PADDLE_LANGUAGE,
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": True,
    }
    if not USE_GPU:
        kwargs["device"] = "cpu"
    try:
        return PaddleOCR(**kwargs)
    except (TypeError, ValueError):
        return PaddleOCR(
            lang=PADDLE_LANGUAGE,
            use_angle_cls=True,
            use_gpu=USE_GPU,
        )


def result_to_dict(value: Any) -> dict[str, Any] | None:
    candidates = [value]
    for attribute in ("json", "res", "data"):
        if hasattr(value, attribute):
            candidate = getattr(value, attribute)
            candidate = candidate() if callable(candidate) else candidate
            candidates.append(candidate)

    for candidate in candidates:
        if isinstance(candidate, str):
            try:
                candidate = json.loads(candidate)
            except json.JSONDecodeError:
                continue
        if isinstance(candidate, dict):
            return candidate.get("res", candidate)
    return None


def first_available(data: dict[str, Any], names: tuple[str, ...]) -> Any:
    for name in names:
        value = data.get(name)
        if value is not None:
            return value
    return []


def parse_paddle_v3(raw_results: Any) -> list[dict[str, Any]]:
    regions: list[dict[str, Any]] = []
    items = raw_results if isinstance(raw_results, (list, tuple)) else [raw_results]
    for item in items:
        data = result_to_dict(item)
        if not data:
            continue
        texts = first_available(data, ("rec_texts", "texts"))
        scores = first_available(data, ("rec_scores", "scores"))
        polygons = first_available(data, ("rec_polys", "dt_polys", "rec_boxes", "boxes"))
        for text, confidence, polygon in zip(texts, scores, polygons):
            regions.append({
                "text": str(text),
                "confidence": float(confidence),
                "polygon": normalize_polygon(polygon),
            })
    return sorted(regions, key=reading_order_key)


def parse_paddle_v2(raw_results: Any) -> list[dict[str, Any]]:
    if not raw_results:
        return []
    lines = raw_results
    if len(lines) == 1 and isinstance(lines[0], list):
        lines = lines[0]
    regions = []
    for line in lines:
        if not isinstance(line, (list, tuple)) or len(line) < 2:
            continue
        recognition = line[1]
        if not isinstance(recognition, (list, tuple)) or len(recognition) < 2:
            continue
        regions.append({
            "text": str(recognition[0]),
            "confidence": float(recognition[1]),
            "polygon": normalize_polygon(line[0]),
        })
    return sorted(regions, key=reading_order_key)


def run_paddleocr(ocr: Any, image_path: Path) -> list[dict[str, Any]]:
    if hasattr(ocr, "predict"):
        try:
            regions = parse_paddle_v3(list(ocr.predict(str(image_path))))
            if regions:
                return regions
        except Exception as error:
            print(f"predict() không đọc được kết quả ({error}); chuyển sang ocr().")
    try:
        raw_results = ocr.ocr(str(image_path), cls=True)
    except TypeError:
        raw_results = ocr.ocr(str(image_path))
    return parse_paddle_v2(raw_results)


def benchmark(function: Callable[[], list[dict[str, Any]]], repeats: int) -> tuple[list[dict[str, Any]], float, list[float]]:
    """Warm-up một lần, sau đó lấy thời gian trung vị của nhiều lượt."""
    function()
    times: list[float] = []
    result: list[dict[str, Any]] = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return result, statistics.median(times), times


def summarize(name: str, regions: list[dict[str, Any]], median_time: float, times: list[float]) -> dict[str, Any]:
    prediction = " ".join(region["text"] for region in regions)
    confidences = [region["confidence"] for region in regions]
    summary = {
        "model": name,
        "regions": len(regions),
        "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "median_inference_seconds": median_time,
        "all_inference_seconds": times,
        "prediction": prediction,
    }
    summary.update(calculate_text_metrics(GROUND_TRUTH_TEXT, prediction))
    return summary


def draw_detection(ax: Any, image: Image.Image, regions: list[dict[str, Any]], title: str, color: str) -> None:
    ax.imshow(image)
    visible = [r for r in regions if r["confidence"] >= MIN_CONFIDENCE_TO_SHOW]
    for index, region in enumerate(visible[:MAX_REGIONS_TO_SHOW], start=1):
        polygon = region["polygon"]
        ax.add_patch(Polygon(polygon, closed=True, fill=False, edgecolor=color, linewidth=3))
        x, y = polygon[0]
        ax.text(
            x,
            max(0, y - 8),
            str(index),
            color="white",
            fontsize=10,
            fontweight="bold",
            bbox={"facecolor": color, "edgecolor": "none", "pad": 2.5},
        )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")


def add_result_table(ax: Any, regions: list[dict[str, Any]], title: str, header_color: str) -> None:
    ax.axis("off")
    visible = [r for r in regions if r["confidence"] >= MIN_CONFIDENCE_TO_SHOW]
    rows = []
    for index, region in enumerate(visible[:MAX_REGIONS_TO_SHOW], start=1):
        rows.append([
            index,
            region["text"],
            f"{region['confidence']:.3f}",
            str(tuple(polygon_to_xyxy(region["polygon"]))),
        ])
    table = ax.table(
        cellText=rows or [["–", "Không phát hiện", "–", "–"]],
        colLabels=["STT", "Text", "Confidence", "Box (xyxy)"],
        colWidths=[0.10, 0.32, 0.20, 0.38],
        cellLoc="left",
        colLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.45)
    for (row, _column), cell in table.get_celld().items():
        cell.set_edgecolor(header_color)
        if row == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color="white", weight="bold", ha="center")
        elif row % 2 == 0:
            cell.set_facecolor("#f2f4f4")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)


def display_value(value: float | None, percent: bool = False) -> str:
    if value is None:
        return "–"
    return f"{value * 100:.2f}%" if percent else f"{value:.3f}"


def make_figure(
    image: Image.Image,
    easy_regions: list[dict[str, Any]],
    paddle_regions: list[dict[str, Any]],
    easy_summary: dict[str, Any],
    paddle_summary: dict[str, Any],
) -> None:
    figure = plt.figure(figsize=(18, 10), constrained_layout=True)
    grid = figure.add_gridspec(2, 3, height_ratios=[1.05, 0.95])

    ax_original = figure.add_subplot(grid[0, 0])
    ax_original.imshow(image)
    ax_original.set_title("(a) Ảnh đầu vào", fontsize=14, fontweight="bold")
    ax_original.axis("off")

    draw_detection(
        figure.add_subplot(grid[0, 1]), image, easy_regions,
        "(b) EasyOCR", "#d35400",
    )
    draw_detection(
        figure.add_subplot(grid[0, 2]), image, paddle_regions,
        "(c) PaddleOCR", "#2471a3",
    )

    ax_summary = figure.add_subplot(grid[1, 0])
    ax_summary.axis("off")
    metric_rows = [
        ["Số vùng", easy_summary["regions"], paddle_summary["regions"]],
        ["Confidence TB", f"{easy_summary['mean_confidence']:.3f}", f"{paddle_summary['mean_confidence']:.3f}"],
        ["Thời gian trung vị (s)", f"{easy_summary['median_inference_seconds']:.3f}", f"{paddle_summary['median_inference_seconds']:.3f}"],
        ["CER", display_value(easy_summary["cer"], True), display_value(paddle_summary["cer"], True)],
        ["WER", display_value(easy_summary["wer"], True), display_value(paddle_summary["wer"], True)],
        ["Token F1", display_value(easy_summary["token_f1"], True), display_value(paddle_summary["token_f1"], True)],
    ]
    summary_table = ax_summary.table(
        cellText=metric_rows,
        colLabels=["Chỉ số", "EasyOCR", "PaddleOCR"],
        colWidths=[0.46, 0.27, 0.27],
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    summary_table.auto_set_font_size(False)
    summary_table.set_fontsize(9.5)
    summary_table.scale(1, 1.65)
    for (row, _column), cell in summary_table.get_celld().items():
        cell.set_edgecolor("#34495e")
        if row == 0:
            cell.set_facecolor("#34495e")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#ecf0f1")
    ax_summary.set_title("(d) Thống kê so sánh", fontsize=13, fontweight="bold", pad=10)

    add_result_table(
        figure.add_subplot(grid[1, 1]), easy_regions,
        "Kết quả EasyOCR", "#d35400",
    )
    add_result_table(
        figure.add_subplot(grid[1, 2]), paddle_regions,
        "Kết quả PaddleOCR", "#2471a3",
    )

    figure.suptitle(
        "So sánh định tính kết quả EasyOCR và PaddleOCR",
        fontsize=18,
        fontweight="bold",
    )
    figure.savefig(FIGURE_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def serializable_regions(regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "text": region["text"],
            "confidence": region["confidence"],
            "polygon": region["polygon"].tolist(),
            "box_xyxy": polygon_to_xyxy(region["polygon"]),
        }
        for region in regions
    ]


def save_results(
    easy_regions: list[dict[str, Any]],
    paddle_regions: list[dict[str, Any]],
    easy_summary: dict[str, Any],
    paddle_summary: dict[str, Any],
) -> None:
    payload = {
        "image": IMAGE_PATH.name,
        "ground_truth_text": GROUND_TRUTH_TEXT or None,
        "note": "Confidence của hai công cụ không nhất thiết được hiệu chỉnh trên cùng thang đo.",
        "EasyOCR": {"summary": easy_summary, "regions": serializable_regions(easy_regions)},
        "PaddleOCR": {"summary": paddle_summary, "regions": serializable_regions(paddle_regions)},
    }
    JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = ["model", "regions", "mean_confidence", "median_inference_seconds",
              "cer", "wer", "token_precision", "token_recall", "token_f1", "prediction"]
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerow({key: easy_summary.get(key) for key in fields})
        writer.writerow({key: paddle_summary.get(key) for key in fields})


def main() -> None:
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy ảnh: {IMAGE_PATH}\n"
            "Hãy đặt ảnh cùng thư mục với script hoặc sửa IMAGE_PATH."
        )
    if REPEATS < 1:
        raise ValueError("REPEATS phải lớn hơn hoặc bằng 1.")

    image = Image.open(IMAGE_PATH).convert("RGB")
    image_array = np.asarray(image)

    print("Đang tải EasyOCR...")
    easy_reader = initialize_easyocr()
    print("Đang tải PaddleOCR...")
    paddle_reader = initialize_paddleocr()

    print(f"Đang đo mỗi công cụ {REPEATS} lần sau một lượt warm-up...")
    easy_regions, easy_time, easy_times = benchmark(
        lambda: run_easyocr(easy_reader, image_array), REPEATS
    )
    paddle_regions, paddle_time, paddle_times = benchmark(
        lambda: run_paddleocr(paddle_reader, IMAGE_PATH), REPEATS
    )

    easy_summary = summarize("EasyOCR", easy_regions, easy_time, easy_times)
    paddle_summary = summarize("PaddleOCR", paddle_regions, paddle_time, paddle_times)

    save_results(easy_regions, paddle_regions, easy_summary, paddle_summary)
    make_figure(image, easy_regions, paddle_regions, easy_summary, paddle_summary)

    print("\nKẾT QUẢ")
    for summary in (easy_summary, paddle_summary):
        print(
            f"{summary['model']}: regions={summary['regions']} | "
            f"confidence={summary['mean_confidence']:.3f} | "
            f"time={summary['median_inference_seconds']:.3f}s"
        )
        print(f"  text: {summary['prediction']}")
    if not GROUND_TRUTH_TEXT.strip():
        print("\nCER, WER và token F1 chưa được tính vì GROUND_TRUTH_TEXT đang để trống.")

    print(f"\nĐã lưu hình: {FIGURE_PATH}")
    print(f"Đã lưu JSON: {JSON_PATH}")
    print(f"Đã lưu CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()
