import re

OCR_CONFIDENCE = 0.80
MAX_OCR_REGIONS = 3
MAX_OCR_WORDS = 12

PROMPT_VARIANTS = {
    "P1_text": {"confidence": False, "spatial": False},
    "P2_text_conf": {"confidence": True, "spatial": False},
    "P3_text_spatial": {"confidence": False, "spatial": True},
    "P4_text_spatial_conf": {"confidence": True, "spatial": True},
}


def confidence_bucket(value):
    if value >= 0.90:
        return "high"
    if value >= 0.75:
        return "medium"
    return "low"


def spatial_position(box_norm):
    x1, y1, x2, y2 = box_norm
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    horizontal = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "center"
    vertical = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle"
    if horizontal == "center" and vertical == "middle":
        return "center"
    return f"{vertical}-{horizontal}"


def select_ocr_items(items, image_size):
    width, height = image_size
    selected, words = [], 0
    rows = sorted(items, key=lambda x: float(x.get("confidence", 0)), reverse=True)
    for row in rows:
        text = re.sub(r"\s+", " ", str(row.get("text", ""))).strip(" ,;|_")
        confidence = float(row.get("confidence", 0))
        box = row.get("box")
        if not text or confidence < OCR_CONFIDENCE or not box:
            continue
        x1, y1, x2, y2 = map(float, box)
        count = len(text.split())
        if words + count > MAX_OCR_WORDS:
            continue
        selected.append({"text": text, "confidence": confidence, "box": [x1, y1, x2, y2],
                         "box_norm": [x1 / width, y1 / height, x2 / width, y2 / height]})
        words += count
        if len(selected) >= MAX_OCR_REGIONS:
            break
    selected.sort(key=lambda x: ((x["box_norm"][1] + x["box_norm"][3]) / 2,
                                 (x["box_norm"][0] + x["box_norm"][2]) / 2))
    for index, row in enumerate(selected, 1):
        row["order"] = index
    return selected


def build_prompt(items, variant):
    if not items:
        return "Caption:"
    cfg = PROMPT_VARIANTS[variant]
    regions = []
    for row in items:
        fields = [f'[{row["order"]}] text="{row["text"]}"']
        if cfg["spatial"]:
            fields.append(f'position={spatial_position(row["box_norm"])}')
        if cfg["confidence"]:
            fields.append(f'confidence={confidence_bucket(row["confidence"])}')
        regions.append(", ".join(fields))
    return "OCR in reading order: " + "; ".join(regions) + ". Caption:"

