from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageFile

try:
    from tqdm.auto import tqdm
except ImportError:  # Cho phép xem --help trước khi cài tqdm.
    tqdm = None

try:
    import torch
except ImportError:  # Cho phép xem --help trước khi cài PyTorch.
    torch = None

try:
    from transformers import BlipForConditionalGeneration, BlipProcessor
except ImportError:  # Cho phép xem --help trước khi cài Transformers.
    BlipForConditionalGeneration = None
    BlipProcessor = None

ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Đo BLIP-large baseline không OCR trên TextCaps Validation."
    )
    parser.add_argument("--val-json", type=Path, required=True,
                        help="Tệp val_samples.json chứa ảnh và caption tham chiếu.")
    parser.add_argument("--image-dir", type=Path, required=True,
                        help="Thư mục chứa ảnh TextCaps Validation.")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("baseline_blip_no_ocr_results"))
    parser.add_argument("--model-name", type=str,
                        default="Salesforce/blip-image-captioning-large")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="RTX 3050 4GB nên giữ batch size bằng 1.")
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--limit", type=int, default=None,
                        help="Chỉ chạy N ảnh để kiểm tra; bỏ trống để chạy toàn bộ.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0,
                        help="Giữ bằng 0 trên Windows để tránh lỗi multiprocessing.")
    parser.add_argument("--no-fp16", action="store_true",
                        help="Tắt FP16 ngay cả khi có CUDA.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_caption(text: str) -> str:
    """Tiền xử lý nội bộ: lowercase và chuẩn hóa khoảng trắng, không PTB."""
    return re.sub(r"\s+", " ", str(text).strip().lower())


def first_present(mapping: dict[str, Any], names: Iterable[str]) -> Any:
    for name in names:
        if name in mapping and mapping[name] not in (None, ""):
            return mapping[name]
    return None


def unwrap_samples(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("samples", "data", "annotations", "items", "images"):
            value = raw.get(key)
            if isinstance(value, list):
                return value
        # Một số cache dùng image_id làm khóa.
        if all(isinstance(v, dict) for v in raw.values()):
            rows = []
            for key, value in raw.items():
                row = dict(value)
                row.setdefault("image_id", key)
                rows.append(row)
            return rows
    raise ValueError("Không nhận diện được cấu trúc val_samples.json.")


def extract_references(sample: dict[str, Any]) -> list[str]:
    refs = first_present(
        sample,
        ("captions", "references", "reference_captions", "refs", "sentences"),
    )
    if refs is None and isinstance(sample.get("caption"), list):
        refs = sample["caption"]
    if isinstance(refs, str):
        refs = [refs]
    if not isinstance(refs, list):
        return []

    output: list[str] = []
    for item in refs:
        if isinstance(item, str):
            text = item
        elif isinstance(item, dict):
            text = first_present(item, ("caption", "text", "raw", "sentence"))
        else:
            text = None
        if text is not None and str(text).strip():
            output.append(str(text).strip())
    return output


def resolve_image_path(sample: dict[str, Any], image_dir: Path) -> Path:
    value = first_present(
        sample,
        ("image_path", "file_path", "file_name", "filename", "image", "image_name"),
    )
    candidates: list[Path] = []
    if value is not None:
        supplied = Path(str(value))
        candidates.append(supplied)
        candidates.append(image_dir / supplied)
        candidates.append(image_dir / supplied.name)

    image_id = first_present(sample, ("image_id", "img_id", "id"))
    if image_id is not None:
        stem = str(image_id)
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            candidates.append(image_dir / f"{stem}{ext}")

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    tried = "\n  - ".join(str(p) for p in candidates[:10])
    raise FileNotFoundError(f"Không tìm thấy ảnh. Đã thử:\n  - {tried}")


def prepare_samples(val_json: Path, image_dir: Path) -> list[dict[str, Any]]:
    with val_json.open("r", encoding="utf-8") as file:
        raw = json.load(file)
    rows = unwrap_samples(raw)

    prepared: list[dict[str, Any]] = []
    missing_images: list[str] = []
    missing_refs = 0

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        image_id = first_present(row, ("image_id", "img_id", "id"))
        if image_id is None:
            image_id = index
        refs = extract_references(row)
        if not refs:
            missing_refs += 1
            continue
        try:
            image_path = resolve_image_path(row, image_dir)
        except FileNotFoundError:
            missing_images.append(str(image_id))
            continue
        prepared.append({
            "image_id": str(image_id),
            "image_path": str(image_path),
            "references": refs,
        })

    if missing_images:
        print(f"CẢNH BÁO: bỏ qua {len(missing_images)} ảnh không tìm thấy.")
        print("Ví dụ image_id bị thiếu:", missing_images[:10])
    if missing_refs:
        print(f"CẢNH BÁO: bỏ qua {missing_refs} mẫu không có caption tham chiếu.")
    if not prepared:
        raise RuntimeError("Không có mẫu Validation hợp lệ để đánh giá.")
    return prepared


def load_completed(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not jsonl_path.exists():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                completed[str(item["image_id"])] = item
            except Exception as exc:
                print(f"Bỏ qua dòng JSONL lỗi {line_number}: {exc}")
    return completed


def chunks(items: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def generate_predictions(
    samples: list[dict[str, Any]],
    processor: BlipProcessor,
    model: BlipForConditionalGeneration,
    device: torch.device,
    use_fp16: bool,
    predictions_path: Path,
    batch_size: int,
    generation_config: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    completed = load_completed(predictions_path)
    pending = [s for s in samples if s["image_id"] not in completed]

    print(f"Tổng số mẫu: {len(samples)}")
    print(f"Đã có dự đoán: {len(completed)}")
    print(f"Còn lại: {len(pending)}")

    if not pending:
        return completed

    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    total_batches = (len(pending) + batch_size - 1) // batch_size
    with predictions_path.open("a", encoding="utf-8", buffering=1) as output_file:
        progress = tqdm(chunks(pending, batch_size), total=total_batches,
                        desc="Sinh caption", unit="batch")
        for batch in progress:
            images: list[Image.Image] = []
            for sample in batch:
                with Image.open(sample["image_path"]) as image:
                    images.append(image.convert("RGB"))

            inputs = processor(images=images, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device, non_blocking=True)
            if use_fp16:
                pixel_values = pixel_values.half()

            started = time.perf_counter()
            autocast_context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if use_fp16 else nullcontext()
            )
            with torch.inference_mode(), autocast_context:
                output_ids = model.generate(pixel_values=pixel_values, **generation_config)
            elapsed = time.perf_counter() - started

            captions = processor.batch_decode(output_ids, skip_special_tokens=True)
            for sample, caption in zip(batch, captions):
                item = {
                    "image_id": sample["image_id"],
                    "image_path": sample["image_path"],
                    "prediction": str(caption).strip(),
                    "references": sample["references"],
                }
                output_file.write(json.dumps(item, ensure_ascii=False) + "\n")
                completed[sample["image_id"]] = item

            progress.set_postfix(seconds=f"{elapsed:.2f}")

    return completed


def compute_metrics(
    samples: list[dict[str, Any]],
    completed: dict[str, dict[str, Any]],
) -> tuple[dict[str, float], dict[str, list[float]]]:
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.cider.cider import Cider
    except ImportError as exc:
        raise SystemExit("Thiếu pycocoevalcap. Chạy: pip install pycocoevalcap") from exc

    gts: dict[str, list[str]] = {}
    res: dict[str, list[str]] = {}
    ordered_ids: list[str] = []

    for sample in samples:
        image_id = sample["image_id"]
        item = completed.get(image_id)
        if item is None:
            continue
        references = [normalize_caption(x) for x in sample["references"] if str(x).strip()]
        prediction = normalize_caption(item["prediction"])
        if not references:
            continue
        # Không PTBTokenizer: đưa chuỗi lowercase/whitespace trực tiếp vào scorer.
        gts[image_id] = references
        res[image_id] = [prediction]
        ordered_ids.append(image_id)

    if not res:
        raise RuntimeError("Không có dự đoán hợp lệ để tính chỉ số.")

    bleu_score, bleu_per_image = Bleu(4).compute_score(gts, res)
    cider_score, cider_per_image = Cider().compute_score(gts, res)

    metrics = {
        "BLEU-1": float(bleu_score[0]),
        "BLEU-2": float(bleu_score[1]),
        "BLEU-3": float(bleu_score[2]),
        "BLEU-4": float(bleu_score[3]),
        "CIDEr": float(cider_score),
    }
    per_image = {
        image_id: [
            float(bleu_per_image[0][i]),
            float(bleu_per_image[1][i]),
            float(bleu_per_image[2][i]),
            float(bleu_per_image[3][i]),
            float(cider_per_image[i]),
        ]
        for i, image_id in enumerate(ordered_ids)
    }
    return metrics, per_image


def save_final_outputs(
    output_dir: Path,
    samples: list[dict[str, Any]],
    completed: dict[str, dict[str, Any]],
    metrics: dict[str, float],
    per_image: dict[str, list[float]],
    protocol: dict[str, Any],
) -> None:
    ordered_predictions = []
    for sample in samples:
        item = completed.get(sample["image_id"])
        if item is None:
            continue
        values = per_image.get(sample["image_id"])
        enriched = dict(item)
        if values is not None:
            enriched["per_image_metrics"] = {
                "BLEU-1": values[0],
                "BLEU-2": values[1],
                "BLEU-3": values[2],
                "BLEU-4": values[3],
                "CIDEr": values[4],
            }
        ordered_predictions.append(enriched)

    with (output_dir / "baseline_predictions.json").open("w", encoding="utf-8") as file:
        json.dump(ordered_predictions, file, ensure_ascii=False, indent=2)

    payload = {
        "protocol": protocol,
        "number_of_images": len(ordered_predictions),
        "metrics_0_to_1": metrics,
        "metrics_0_to_100": {key: value * 100 for key, value in metrics.items()},
    }
    with (output_dir / "baseline_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)

    print("\nKẾT QUẢ BASELINE – KHÔNG PTBTokenizer")
    print("-" * 48)
    for name, value in metrics.items():
        print(f"{name:8s}: {value:.6f}  |  {value * 100:.2f}")
    print("-" * 48)
    print("Đã lưu:", output_dir / "baseline_metrics.json")
    print("Đã lưu:", output_dir / "baseline_predictions.json")


def main() -> None:
    args = parse_args()
    if torch is None:
        raise SystemExit(
            "Thiếu PyTorch. Hãy cài phiên bản phù hợp với CUDA/CPU trước khi chạy."
        )
    if BlipProcessor is None or BlipForConditionalGeneration is None:
        raise SystemExit("Thiếu Transformers. Chạy: pip install transformers==4.57.6")
    if tqdm is None:
        raise SystemExit("Thiếu tqdm. Chạy: pip install tqdm")
    set_seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_jsonl = args.output_dir / "baseline_predictions_progress.jsonl"

    samples = prepare_samples(args.val_json.resolve(), args.image_dir.resolve())
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit phải lớn hơn 0.")
        samples = samples[:args.limit]

    print(f"Đọc được {len(samples)} mẫu Validation hợp lệ.")
    if args.limit is None and len(samples) != 3166:
        print(
            f"CẢNH BÁO: dự kiến 3.166 ảnh nhưng hiện có {len(samples)} ảnh. "
            "Hãy kiểm tra val_samples.json và --image-dir."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda" and not args.no_fp16
    print("Thiết bị:", device)
    print("FP16:", use_fp16)

    processor = BlipProcessor.from_pretrained(args.model_name)
    model_kwargs: dict[str, Any] = {}
    if use_fp16:
        model_kwargs["torch_dtype"] = torch.float16
    model = BlipForConditionalGeneration.from_pretrained(args.model_name, **model_kwargs)
    model.to(device)
    model.eval()

    generation_config = {
        "num_beams": args.num_beams,
        "max_new_tokens": args.max_new_tokens,
        "repetition_penalty": args.repetition_penalty,
        "early_stopping": True,
        "do_sample": False,
        "num_return_sequences": 1,
    }
    protocol = {
        "model": args.model_name,
        "dataset": "TextCaps Validation",
        "expected_number_of_images": 3166,
        "uses_ocr": False,
        "fine_tuned": False,
        "generation": generation_config,
        "evaluation": {
            "library": "pycocoevalcap",
            "metrics": ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "CIDEr"],
            "ptb_tokenizer": False,
            "preprocessing": "lowercase + whitespace normalization",
        },
        "seed": args.seed,
    }

    with (args.output_dir / "baseline_protocol.json").open("w", encoding="utf-8") as file:
        json.dump(protocol, file, ensure_ascii=False, indent=2)

    completed = generate_predictions(
        samples=samples,
        processor=processor,
        model=model,
        device=device,
        use_fp16=use_fp16,
        predictions_path=predictions_jsonl,
        batch_size=args.batch_size,
        generation_config=generation_config,
    )
    metrics, per_image = compute_metrics(samples, completed)
    save_final_outputs(
        output_dir=args.output_dir,
        samples=samples,
        completed=completed,
        metrics=metrics,
        per_image=per_image,
        protocol=protocol,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nĐã dừng theo yêu cầu. Dự đoán đã hoàn thành vẫn nằm trong file JSONL.")
        sys.exit(130)
