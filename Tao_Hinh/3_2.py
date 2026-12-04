"""Tạo hình minh họa chọn vùng OCR và sắp xếp thứ tự đọc.

Ví dụ:
    python xu_ly_chon_vung_va_thu_tu_doc.py --image CS.jpg

Đầu ra:
    Hinh_chon_vung_va_thu_tu_doc.png
    Ket_qua_chon_vung_va_thu_tu_doc.json

Script hỗ trợ cả API PaddleOCR 2.x và 3.x. Cấu hình mặc định tương ứng
với cấu hình cuối của đề tài: confidence >= 0.80, tối đa 3 vùng và 12 từ.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from PIL import Image


URL_RE = re.compile(
    r"(?:https?://|www\.|\b[a-z0-9-]+\.(?:com|net|org|vn|io|co)\b)",
    re.IGNORECASE,
)
WATERMARK_RE = re.compile(
    r"\b(?:watermark|shutterstock|gettyimages?|dreamstime|alamy|istock|stockphoto)\b",
    re.IGNORECASE,
)


@dataclass
class OCRRegion:
    text: str
    confidence: float
    polygon: list[list[float]]
    x1: float
    y1: float
    x2: float
    y2: float
    selected: bool = False
    reading_order: int | None = None
    position: str | None = None

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def polygon_to_region(text: str, score: float, polygon: Any) -> OCRRegion:
    points = [[float(p[0]), float(p[1])] for p in polygon]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return OCRRegion(
        text=str(text).strip(),
        confidence=float(score),
        polygon=points,
        x1=min(xs),
        y1=min(ys),
        x2=max(xs),
        y2=max(ys),
    )


def _as_dict(result: Any) -> dict[str, Any]:
    """Chuyển kết quả PaddleOCR 3.x thành dict khi có thể."""
    value = getattr(result, "json", result)
    if callable(value):
        value = value()
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, dict) and isinstance(value.get("res"), dict):
        value = value["res"]
    return value if isinstance(value, dict) else {}


def _parse_v3(results: Iterable[Any]) -> list[OCRRegion]:
    regions: list[OCRRegion] = []
    for result in results:
        data = _as_dict(result)
        texts = data.get("rec_texts")
        scores = data.get("rec_scores")
        polygons = data.get("rec_polys")
        if texts is None:
            texts = []
        if scores is None:
            scores = []
        if polygons is None:
            polygons = data.get("dt_polys")
        if polygons is None:
            polygons = []
        for text, score, polygon in zip(texts, scores, polygons):
            if str(text).strip():
                regions.append(polygon_to_region(text, score, polygon))
    return regions


def _parse_v2(result: Any) -> list[OCRRegion]:
    regions: list[OCRRegion] = []
    pages = result if isinstance(result, list) else [result]
    for page in pages:
        if not isinstance(page, list):
            continue
        for item in page:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            polygon, recognition = item[0], item[1]
            if not isinstance(recognition, (list, tuple)) or len(recognition) < 2:
                continue
            text, score = recognition[0], recognition[1]
            if str(text).strip():
                regions.append(polygon_to_region(text, score, polygon))
    return regions


def run_paddleocr(image_path: Path) -> list[OCRRegion]:
    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:
        raise SystemExit(
            "Chưa cài PaddleOCR. Hãy chạy:\n"
            "  pip install paddlepaddle==3.2.0 paddleocr==3.3.2\n"
            "Sau đó chạy lại script."
        ) from exc

    # PaddleOCR 3.x
    try:
        ocr = PaddleOCR(
            lang="en",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
        )
        regions = _parse_v3(ocr.predict(input=str(image_path)))
        if regions:
            return regions
    except (TypeError, AttributeError):
        pass

    # PaddleOCR 2.x
    ocr = PaddleOCR(lang="en", use_angle_cls=True, show_log=False)
    return _parse_v2(ocr.ocr(str(image_path), cls=True))


def is_valid_region(region: OCRRegion, confidence_threshold: float) -> bool:
    text = region.text.strip()
    if region.confidence < confidence_threshold:
        return False
    if len(text) < 2 or not re.search(r"[A-Za-z]", text):
        return False
    if URL_RE.search(text) or WATERMARK_RE.search(text):
        return False
    return True


def select_regions(
    regions: list[OCRRegion],
    confidence_threshold: float,
    max_regions: int,
    max_words: int,
) -> tuple[list[OCRRegion], list[OCRRegion]]:
    valid = [r for r in regions if is_valid_region(r, confidence_threshold)]
    ranked = sorted(valid, key=lambda r: (-r.confidence, r.cy, r.x1))

    selected: list[OCRRegion] = []
    used_words = 0
    for region in ranked:
        if len(selected) >= max_regions:
            break
        if used_words + region.word_count > max_words:
            continue
        region.selected = True
        selected.append(region)
        used_words += region.word_count
    return valid, selected


def sort_reading_order(
    selected: list[OCRRegion], same_line_ratio: float = 0.5
) -> list[OCRRegion]:
    """Nhóm dòng trên–dưới, rồi xếp trái–phải trong từng dòng.

    Hai vùng được coi là cùng dòng nếu khoảng cách tâm dọc không vượt quá
    same_line_ratio * max(chiều cao vùng, chiều cao trung bình của dòng).
    """
    lines: list[dict[str, Any]] = []

    for region in sorted(selected, key=lambda r: (r.cy, r.x1)):
        best_line = None
        best_distance = math.inf
        for line in lines:
            distance = abs(region.cy - line["mean_cy"])
            threshold = same_line_ratio * max(region.height, line["mean_height"])
            if distance <= threshold and distance < best_distance:
                best_line = line
                best_distance = distance

        if best_line is None:
            lines.append(
                {
                    "regions": [region],
                    "mean_cy": region.cy,
                    "mean_height": region.height,
                }
            )
        else:
            best_line["regions"].append(region)
            items = best_line["regions"]
            best_line["mean_cy"] = sum(r.cy for r in items) / len(items)
            best_line["mean_height"] = sum(r.height for r in items) / len(items)

    ordered: list[OCRRegion] = []
    for line in sorted(lines, key=lambda x: x["mean_cy"]):
        ordered.extend(sorted(line["regions"], key=lambda r: r.x1))

    for index, region in enumerate(ordered, start=1):
        region.reading_order = index
    return ordered


def position_label(region: OCRRegion, width: int, height: int) -> str:
    x = region.cx / width
    y = region.cy / height
    horizontal = "left" if x < 1 / 3 else "right" if x > 2 / 3 else "center"
    vertical = "top" if y < 1 / 3 else "bottom" if y > 2 / 3 else "center"
    return "center" if vertical == horizontal == "center" else f"{vertical}-{horizontal}"


def confidence_label(score: float) -> str:
    return "high" if score >= 0.90 else "medium" if score >= 0.80 else "low"


def build_prompt(ordered: list[OCRRegion], width: int, height: int) -> str:
    parts = []
    for region in ordered:
        region.position = position_label(region, width, height)
        safe_text = region.text.replace('"', "'")
        parts.append(
            f'[{region.reading_order}] text="{safe_text}", '
            f"position={region.position}, confidence={confidence_label(region.confidence)}"
        )
    body = "; ".join(parts) if parts else "no reliable text"
    return f"OCR in reading order: {body}. Caption:"


def draw_polygon(ax: Any, region: OCRRegion, color: str, label: str, linewidth: float = 2.0) -> None:
    ax.add_patch(
        MplPolygon(region.polygon, closed=True, fill=False, edgecolor=color, linewidth=linewidth)
    )
    ax.text(
        region.x1,
        max(2, region.y1 - 4),
        label,
        fontsize=7,
        color="white",
        bbox={"facecolor": color, "edgecolor": "none", "alpha": 0.88, "pad": 1.5},
    )


def create_figure(
    image: Image.Image,
    all_regions: list[OCRRegion],
    valid_regions: list[OCRRegion],
    ordered: list[OCRRegion],
    prompt: str,
    output_path: Path,
    threshold: float,
    max_regions: int,
    max_words: int,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 13), constrained_layout=True)
    panels = axes.ravel()

    for ax in panels:
        ax.imshow(image)
        ax.axis("off")

    panels[0].set_title("(a) Ảnh đầu vào", fontsize=12, fontweight="bold")

    panels[1].set_title(f"(b) Kết quả OCR thô: {len(all_regions)} vùng", fontsize=12, fontweight="bold")
    for region in all_regions:
        draw_polygon(
            panels[1],
            region,
            "#2878B5",
            f"{region.text} ({region.confidence:.2f})",
            linewidth=1.3,
        )

    panels[2].set_title(
        f"(c) Lọc ≥ {threshold:.2f}; chọn ≤ {max_regions} vùng, ≤ {max_words} từ",
        fontsize=12,
        fontweight="bold",
    )
    selected_ids = {id(r) for r in ordered}
    for region in valid_regions:
        if id(region) in selected_ids:
            draw_polygon(
                panels[2], region, "#1B9E77", f"GIỮ: {region.text} ({region.confidence:.2f})", 2.4
            )
        else:
            draw_polygon(
                panels[2], region, "#D95F02", f"KHÔNG CHỌN: {region.text}", 1.2
            )

    panels[3].set_title("(d) Sắp xếp theo thứ tự đọc", fontsize=12, fontweight="bold")
    for region in ordered:
        draw_polygon(
            panels[3],
            region,
            "#7B3294",
            f"{region.reading_order}. {region.text}",
            linewidth=2.6,
        )

    for first, second in zip(ordered, ordered[1:]):
        panels[3].annotate(
            "",
            xy=(second.cx, second.cy),
            xytext=(first.cx, first.cy),
            arrowprops={"arrowstyle": "->", "color": "#FFD92F", "lw": 2.0},
        )

    wrapped_prompt = "\n".join(textwrap.wrap(prompt, width=105))
    fig.suptitle(
        "Minh họa quá trình chọn vùng chữ và sắp xếp thứ tự đọc",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.005,
        wrapped_prompt,
        ha="center",
        va="bottom",
        fontsize=8.5,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#F3F7FB", "edgecolor": "#2878B5"},
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chạy OCR, chọn vùng chữ và sắp xếp thứ tự đọc."
    )
    parser.add_argument("--image", type=Path, required=True, help="Đường dẫn ảnh đầu vào")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Hinh_chon_vung_va_thu_tu_doc.png"),
        help="Đường dẫn ảnh kết quả",
    )
    parser.add_argument("--json-output", type=Path, default=Path("Ket_qua_chon_vung_va_thu_tu_doc.json"))
    parser.add_argument("--confidence", type=float, default=0.80)
    parser.add_argument("--max-regions", type=int, default=3)
    parser.add_argument("--max-words", type=int, default=12)
    parser.add_argument("--same-line-ratio", type=float, default=0.50)
    args = parser.parse_args()

    if not args.image.exists():
        raise SystemExit(f"Không tìm thấy ảnh: {args.image}")

    image = Image.open(args.image).convert("RGB")
    all_regions = run_paddleocr(args.image)
    if not all_regions:
        raise SystemExit("PaddleOCR không phát hiện được vùng chữ nào trong ảnh.")

    valid_regions, selected = select_regions(
        all_regions,
        confidence_threshold=args.confidence,
        max_regions=args.max_regions,
        max_words=args.max_words,
    )
    ordered = sort_reading_order(selected, same_line_ratio=args.same_line_ratio)
    prompt = build_prompt(ordered, image.width, image.height)

    create_figure(
        image=image,
        all_regions=all_regions,
        valid_regions=valid_regions,
        ordered=ordered,
        prompt=prompt,
        output_path=args.output,
        threshold=args.confidence,
        max_regions=args.max_regions,
        max_words=args.max_words,
    )

    payload = {
        "image": str(args.image),
        "configuration": {
            "confidence_threshold": args.confidence,
            "max_regions": args.max_regions,
            "max_words": args.max_words,
            "same_line_ratio": args.same_line_ratio,
        },
        "all_regions": [asdict(r) for r in all_regions],
        "selected_in_reading_order": [asdict(r) for r in ordered],
        "prompt": prompt,
    }
    args.json_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Đã tạo hình: {args.output.resolve()}")
    print(f"Đã lưu JSON: {args.json_output.resolve()}")
    print(f"Prompt: {prompt}")


if __name__ == "__main__":
    main()
