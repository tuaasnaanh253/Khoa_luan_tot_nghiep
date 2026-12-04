"""Tạo Hình 2.4: pipeline OCR gồm detection và recognition.

Đầu ra gồm bốn phần:
1) ảnh TextCaps gốc;
2) các vùng chữ được PaddleOCR phát hiện;
3) ảnh cắt của từng vùng chữ;
4) bảng text, confidence và box.

Cài đặt gợi ý:
    pip install paddleocr==3.3.2 paddlepaddle==3.2.0 matplotlib pillow numpy

Đặt file ảnh ``00eb06ce368a9b9b.jpg`` cùng thư mục với script,
sau đó chạy:
    python Tao_Hinh_2_4_Pipeline_OCR.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from PIL import Image


# -----------------------------------------------------------------------------
# CẤU HÌNH
# -----------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
IMAGE_PATH = SCRIPT_DIR / "00eb06ce368a9b9b.jpg"
OUTPUT_PATH = SCRIPT_DIR / "Hinh_2_4_Pipeline_OCR.png"

OCR_LANGUAGE = "en"
USE_CPU = True
MAX_REGIONS_TO_SHOW = 8
MIN_CONFIDENCE_TO_DRAW = 0.0  # Đặt 0.70 nếu muốn minh họa bước lọc.


def create_paddleocr():
    """Khởi tạo PaddleOCR, tương thích cả API 3.x và 2.x."""
    from paddleocr import PaddleOCR

    v3_kwargs = {
        "lang": OCR_LANGUAGE,
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": True,
    }
    if USE_CPU:
        v3_kwargs["device"] = "cpu"

    try:
        return PaddleOCR(**v3_kwargs)
    except (TypeError, ValueError):
        # PaddleOCR 2.x không có các tham số pipeline mới của phiên bản 3.x.
        return PaddleOCR(lang=OCR_LANGUAGE, use_angle_cls=True, use_gpu=not USE_CPU)


def _to_plain_dict(value: Any) -> dict[str, Any] | None:
    """Chuyển đối tượng kết quả PaddleOCR 3.x thành dictionary."""
    candidates = [value]
    for attr in ("json", "res", "data"):
        if hasattr(value, attr):
            candidate = getattr(value, attr)
            candidate = candidate() if callable(candidate) else candidate
            candidates.append(candidate)

    for candidate in candidates:
        if isinstance(candidate, str):
            try:
                candidate = json.loads(candidate)
            except json.JSONDecodeError:
                continue
        if isinstance(candidate, dict):
            if isinstance(candidate.get("res"), dict):
                return candidate["res"]
            return candidate
    return None


def parse_v3_results(raw_results: Any) -> list[dict[str, Any]]:
    """Đọc rec_texts, rec_scores và rec_polys từ PaddleOCR 3.x."""
    regions: list[dict[str, Any]] = []
    if raw_results is None:
        return regions

    items = raw_results if isinstance(raw_results, (list, tuple)) else [raw_results]
    for item in items:
        data = _to_plain_dict(item)
        if not data:
            continue

        texts = data.get("rec_texts") or data.get("texts") or []
        scores = data.get("rec_scores") or data.get("scores") or []
        polygons = (
            data.get("rec_polys")
            or data.get("dt_polys")
            or data.get("rec_boxes")
            or data.get("boxes")
            or []
        )

        for text, score, polygon in zip(texts, scores, polygons):
            regions.append(
                {
                    "text": str(text),
                    "confidence": float(score),
                    "polygon": normalize_polygon(polygon),
                }
            )
    return regions


def parse_v2_results(raw_results: Any) -> list[dict[str, Any]]:
    """Đọc cấu trúc [[box, (text, score)], ...] của PaddleOCR 2.x."""
    regions: list[dict[str, Any]] = []
    if not raw_results:
        return regions

    lines = raw_results
    if len(lines) == 1 and isinstance(lines[0], list):
        lines = lines[0]

    for line in lines:
        if not isinstance(line, (list, tuple)) or len(line) < 2:
            continue
        polygon, recognition = line[0], line[1]
        if not isinstance(recognition, (list, tuple)) or len(recognition) < 2:
            continue
        regions.append(
            {
                "text": str(recognition[0]),
                "confidence": float(recognition[1]),
                "polygon": normalize_polygon(polygon),
            }
        )
    return regions


def normalize_polygon(box: Any) -> np.ndarray:
    """Chuẩn hóa polygon hoặc box xyxy thành mảng bốn đỉnh (4, 2)."""
    arr = np.asarray(box, dtype=float)
    if arr.ndim == 1 and arr.size == 4:
        x1, y1, x2, y2 = arr.tolist()
        arr = np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    arr = arr.reshape(-1, 2)
    if len(arr) < 4:
        raise ValueError(f"Hộp bao không hợp lệ: {box}")
    return arr[:4]


def run_ocr(image_path: Path) -> list[dict[str, Any]]:
    """Chạy PaddleOCR và trả về danh sách vùng chữ đã chuẩn hóa."""
    ocr = create_paddleocr()

    # Ưu tiên API predict của PaddleOCR 3.x.
    if hasattr(ocr, "predict"):
        try:
            regions = parse_v3_results(list(ocr.predict(str(image_path))))
            if regions:
                return regions
        except Exception as exc:
            print(f"API predict() không đọc được kết quả ({exc}); thử API ocr().")

    # Fallback cho PaddleOCR 2.x hoặc bản 3.x còn hỗ trợ API cũ.
    try:
        raw_results = ocr.ocr(str(image_path), cls=True)
    except TypeError:
        raw_results = ocr.ocr(str(image_path))
    return parse_v2_results(raw_results)


def polygon_to_xyxy(polygon: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """Đổi đa giác thành box chữ nhật và giới hạn trong kích thước ảnh."""
    x1 = max(0, int(np.floor(polygon[:, 0].min())))
    y1 = max(0, int(np.floor(polygon[:, 1].min())))
    x2 = min(width, int(np.ceil(polygon[:, 0].max())))
    y2 = min(height, int(np.ceil(polygon[:, 1].max())))
    return x1, y1, x2, y2


def format_box(box: tuple[int, int, int, int]) -> str:
    return f"({box[0]}, {box[1]}, {box[2]}, {box[3]})"


def make_figure(image_path: Path, regions: list[dict[str, Any]], output_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    regions = [r for r in regions if r["confidence"] >= MIN_CONFIDENCE_TO_DRAW]
    regions.sort(key=lambda r: (float(np.mean(r["polygon"][:, 1])), float(np.mean(r["polygon"][:, 0]))))
    regions = regions[:MAX_REGIONS_TO_SHOW]

    if not regions:
        raise RuntimeError(
            "PaddleOCR không trả về vùng chữ nào. Hãy kiểm tra model ngôn ngữ "
            "hoặc giảm MIN_CONFIDENCE_TO_DRAW."
        )

    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(regions))))
    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.08, 0.92])

    # (a) Ảnh đầu vào
    ax_original = fig.add_subplot(grid[0, 0])
    ax_original.imshow(image)
    ax_original.set_title("(a) Ảnh đầu vào", fontsize=15, fontweight="bold")
    ax_original.axis("off")

    # (b) Text detection
    ax_detect = fig.add_subplot(grid[0, 1])
    ax_detect.imshow(image)
    for index, (region, color) in enumerate(zip(regions, colors), start=1):
        polygon = region["polygon"]
        ax_detect.add_patch(Polygon(polygon, closed=True, fill=False, edgecolor=color, linewidth=3))
        x, y = polygon[0]
        ax_detect.text(
            x,
            max(0, y - 8),
            str(index),
            color="white",
            fontsize=11,
            fontweight="bold",
            bbox={"facecolor": color, "edgecolor": "none", "pad": 2.5},
        )
    ax_detect.set_title("(b) Phát hiện vùng chữ", fontsize=15, fontweight="bold")
    ax_detect.axis("off")

    # (c) Các vùng chữ được cắt
    crop_grid = grid[1, 0].subgridspec(max(1, len(regions)), 1, hspace=0.30)
    for row, (region, color) in enumerate(zip(regions, colors)):
        ax_crop = fig.add_subplot(crop_grid[row, 0])
        box = polygon_to_xyxy(region["polygon"], width, height)
        crop = image.crop(box)
        ax_crop.imshow(crop)
        ax_crop.set_ylabel(str(row + 1), rotation=0, labelpad=15, fontsize=11, fontweight="bold", color=color)
        ax_crop.set_xticks([])
        ax_crop.set_yticks([])
        for spine in ax_crop.spines.values():
            spine.set_color(color)
            spine.set_linewidth(2)
        if row == 0:
            ax_crop.set_title("(c) Các vùng chữ được cắt", fontsize=15, fontweight="bold")

    # (d) Text recognition
    ax_table = fig.add_subplot(grid[1, 1])
    ax_table.axis("off")
    table_rows = []
    for index, region in enumerate(regions, start=1):
        box = polygon_to_xyxy(region["polygon"], width, height)
        table_rows.append(
            [
                str(index),
                region["text"],
                f"{region['confidence']:.3f}",
                format_box(box),
            ]
        )

    table = ax_table.table(
        cellText=table_rows,
        colLabels=["STT", "Text", "Confidence", "Box (xyxy)"],
        colWidths=[0.09, 0.35, 0.18, 0.38],
        cellLoc="left",
        colLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.65)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#315a7d")
        if row == 0:
            cell.set_facecolor("#315a7d")
            cell.set_text_props(color="white", weight="bold", ha="center")
        elif row % 2 == 0:
            cell.set_facecolor("#eaf2f8")
    ax_table.set_title("(d) Kết quả nhận dạng", fontsize=15, fontweight="bold", pad=12)

    fig.suptitle(
        "Quy trình OCR gồm phát hiện và nhận dạng văn bản",
        fontsize=18,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy ảnh: {IMAGE_PATH}\n"
            "Hãy đặt ảnh cùng thư mục với script hoặc sửa biến IMAGE_PATH."
        )

    print(f"Đang chạy PaddleOCR trên: {IMAGE_PATH.name}")
    regions = run_ocr(IMAGE_PATH)
    print(f"Số vùng chữ nhận được: {len(regions)}")
    for index, region in enumerate(regions, start=1):
        print(f"{index}. {region['text']!r} | confidence={region['confidence']:.4f}")

    make_figure(IMAGE_PATH, regions, OUTPUT_PATH)
    print(f"Đã lưu hình: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()