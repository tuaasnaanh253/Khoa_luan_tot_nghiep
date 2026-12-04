import html
import inspect
import re
from pathlib import Path

import gradio as gr

from model_service import BEST_VARIANT, predict_comparison


# ============================================================
# Web Demo: so sánh BLIP gốc và mô hình đề xuất
# Chỉ thay đổi phần giao diện. Toàn bộ suy luận vẫn nằm trong
# model_service.predict_comparison().
# ============================================================

NAVY = "#143697"
ORANGE = "#f97316"

CUSTOM_CSS = """
:root { --navy: #143697; --navy-2: #1e4bd1; --orange: #f97316; --ink: #0f172a;
        --muted: #64748b; --line: #e2e8f0; --card: #ffffff; --bg: #f4f6fb; }
body, .gradio-container { background: var(--bg) !important; }
.gradio-container { max-width: 1360px !important; margin: 0 auto !important; padding: 0 20px 28px !important; }
footer { display: none !important; }

/* ---------- Thanh tiêu đề ---------- */
#topbar {
    margin: 18px 0 18px; padding: 18px 28px; border-radius: 18px; color: #fff;
    background: radial-gradient(120% 140% at 100% 0%, #2d5be3 0%, var(--navy) 55%, #0c2470 100%);
    box-shadow: 0 10px 30px rgba(20, 54, 151, .25);
    display: flex; justify-content: space-between; align-items: center; gap: 24px; flex-wrap: wrap;
}
#topbar, #topbar * { color: #fff !important; }
#topbar .eyebrow { font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; opacity: .75; font-weight: 600; }
#topbar h1 { margin: 0; font-size: 1.6rem; line-height: 1.25; font-weight: 800; color: #fff; }
#topbar p { margin: 0; opacity: .85; max-width: 760px; font-size: .95rem; }
#topbar .tags { display: flex; gap: 8px; flex-wrap: wrap; }
#topbar .tag { padding: 6px 12px; border-radius: 999px; font-size: .8rem; font-weight: 600;
               background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); white-space: nowrap; }

/* ---------- Thẻ chung ---------- */
.card { background: var(--card) !important; border: 1px solid var(--line) !important;
        border-radius: 18px !important; padding: 18px !important;
        box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px rgba(15,23,42,.05) !important; }
.sec-title { display: flex; align-items: center; gap: 10px; margin: 0 0 12px; }
.sec-title .num { width: 26px; height: 26px; border-radius: 50%; background: var(--navy); color: #fff;
                  display: inline-flex; align-items: center; justify-content: center; font-size: .8rem; font-weight: 700; }
.sec-title .txt { font-weight: 700; color: var(--ink); font-size: 1.02rem; }
.sec-title .hint { margin-left: auto; color: var(--muted); font-size: .8rem; }

.upload-box { border-radius: 14px !important; overflow: hidden; border: 1.5px dashed #cbd5e1 !important; background: #f8fafc !important; }
.run-btn { background: linear-gradient(135deg, var(--navy-2), var(--navy)) !important; color: #fff !important;
           border: none !important; min-height: 50px !important; font-size: 1rem !important; font-weight: 700 !important;
           border-radius: 12px !important; box-shadow: 0 6px 16px rgba(20,54,151,.28) !important; }
.run-btn:hover { filter: brightness(1.08); }
.ghost-btn { border-radius: 12px !important; min-height: 50px !important; font-weight: 600 !important; }
.status-line textarea, .status-line input { background: transparent !important; border: none !important;
           box-shadow: none !important; color: var(--muted) !important; font-size: .85rem !important; padding: 0 !important; }

/* ---------- Thẻ chú thích ---------- */
.result-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
@media (max-width: 820px) { .result-grid { grid-template-columns: 1fr; } }
.cap { border-radius: 16px; padding: 18px 20px; display: flex; flex-direction: column; gap: 12px; min-height: 190px; }
.cap.base { background: #f8fafc; border: 1px solid var(--line); }
.cap.prop { background: linear-gradient(180deg, #fff7ed 0%, #ffffff 70%); border: 1.5px solid #fdba74;
            box-shadow: 0 8px 22px rgba(249,115,22,.12); }
.cap-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.cap-name { font-weight: 800; color: var(--ink); font-size: 1rem; }
.pill { font-size: .72rem; font-weight: 700; padding: 4px 10px; border-radius: 999px; white-space: nowrap; }
.pill.grey { background: #e2e8f0; color: #475569; }
.pill.orange { background: #ffedd5; color: #c2410c; }
.cap-text { font-size: 1.22rem; line-height: 1.5; color: var(--ink); font-weight: 500; }
.cap-text.empty { color: #94a3b8; font-size: .95rem; font-weight: 400; }
.cap-foot { margin-top: auto; display: flex; gap: 14px; color: var(--muted); font-size: .82rem; flex-wrap: wrap; }

.ocr-img { border-radius: 12px !important; overflow: hidden; }
.tbl table { font-size: .88rem !important; }
.details { border-radius: 18px !important; border: 1px solid var(--line) !important; background: var(--card) !important; }
"""


# ------------------------------------------------------------
# HTML cho thẻ chú thích và lời nhắc
# ------------------------------------------------------------

def caption_card(kind, caption=None, elapsed=None):
    if kind == "base":
        name, pill = "BLIP gốc", '<span class="pill grey">Không dùng OCR</span>'
    else:
        name, pill = "Mô hình đề xuất", '<span class="pill orange">Dùng OCR</span>'

    if caption:
        body = f'<div class="cap-text">{html.escape(caption)}</div>'
        foot = []
        if elapsed:
            foot.append(f"⏱ {html.escape(str(elapsed))}")
        foot_html = '<div class="cap-foot">' + "".join(f"<span>{f}</span>" for f in foot) + "</div>"
    else:
        body = '<div class="cap-text empty">Kết quả sẽ hiện ở đây sau khi bấm “Sinh chú thích”.</div>'
        foot_html = ""

    return (f'<div class="cap {kind}"><div class="cap-head"><span class="cap-name">{name}</span>{pill}</div>'
            f"{body}{foot_html}</div>")


def results_html(base_card, prop_card):
    return f'<div class="result-grid">{base_card}{prop_card}</div>'


EMPTY_RESULTS = results_html(caption_card("base"), caption_card("prop"))


def section(num, title, hint=""):
    hint_html = f'<span class="hint">{hint}</span>' if hint else ""
    return f'<div class="sec-title"><span class="num">{num}</span><span class="txt">{title}</span>{hint_html}</div>'


# ------------------------------------------------------------
# Xử lý sự kiện
# ------------------------------------------------------------

def run_demo(image):
    if image is None:
        raise gr.Error("Hãy tải một ảnh trước khi sinh chú thích.")

    (_b_img, b_cap, ocr_table, b_cands, b_time,
     p_img, p_cap, prompt, _p_ocr, p_cands, p_time, status) = predict_comparison(image)

    return (
        results_html(caption_card("base", b_cap, b_time),
                     caption_card("prop", p_cap, p_time)),
        p_img,
        ocr_table,
        b_cands,
        p_cands,
        status,
    )


def reset_outputs():
    return None, EMPTY_RESULTS, None, None, None, None, ""


# ------------------------------------------------------------
# Giao diện
# ------------------------------------------------------------

THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Be Vietnam Pro"), "Inter", "Segoe UI", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
).set(
    body_background_fill="#f4f6fb",
    block_border_width="0px",
    block_shadow="none",
    block_label_background_fill="#eef2ff",
    block_label_text_color=NAVY,
)

# Giao diện được thiết kế cho nền sáng nên luôn mở ở chế độ sáng.
FORCE_LIGHT = """
<script>
(() => {
  // Gradio tự bật chế độ tối theo cài đặt của hệ điều hành.
  // Giao diện này thiết kế cho nền sáng nên luôn gỡ lớp "dark".
  const strip = () => {
    for (const el of [document.documentElement, document.body]) {
      if (el && el.classList.contains("dark")) el.classList.remove("dark");
    }
  };
  strip();
  document.addEventListener("DOMContentLoaded", strip);
  new MutationObserver(strip).observe(document.documentElement,
    { attributes: true, subtree: true, attributeFilter: ["class"] });
})();
</script>
"""

_blocks_kwargs = {"title": "Chú thích ảnh có chữ"}
_launch_kwargs = {}
_style = dict(css=CUSTOM_CSS, theme=THEME, head=FORCE_LIGHT)
if "css" in inspect.signature(gr.Blocks.__init__).parameters:
    _blocks_kwargs.update(_style)          # Gradio 5
else:
    _launch_kwargs.update(_style)          # Gradio 6

EXAMPLE_DIR = Path(__file__).parent / "examples"
EXAMPLES = sorted(
    str(p) for p in EXAMPLE_DIR.glob("*")
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
) if EXAMPLE_DIR.exists() else []


with gr.Blocks(**_blocks_kwargs) as demo:
    gr.HTML(
        '<div id="topbar"><h1>Chú thích ảnh có chữ trong cảnh</h1></div>'
    )

    with gr.Row(equal_height=False):
        # ---- Cột trái: ảnh đầu vào ----
        with gr.Column(scale=4, min_width=340, elem_classes=["card"]):
            gr.HTML(section(1, "Chọn ảnh", "JPG, PNG"))
            input_image = gr.Image(type="pil", show_label=False, height=380,
                                   elem_classes=["upload-box"])
            with gr.Row():
                run = gr.Button("Sinh chú thích", scale=3, elem_classes=["run-btn"])
                clear = gr.Button("Làm mới", scale=1, variant="secondary", elem_classes=["ghost-btn"])
            status = gr.Textbox(show_label=False, interactive=False, container=False,
                                placeholder="Sẵn sàng.", elem_classes=["status-line"])
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=input_image, label="Ảnh mẫu")

        # ---- Cột phải: kết quả ----
        with gr.Column(scale=7, min_width=480):
            with gr.Column(elem_classes=["card"]):
                gr.HTML(section(2, "Kết quả chú thích"))
                results = gr.HTML(EMPTY_RESULTS)

            with gr.Column(elem_classes=["card"]):
                gr.HTML(section(3, "Chữ OCR đưa vào mô hình đề xuất", "Tối đa 3 vùng, 12 từ"))
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=260):
                        ocr_image = gr.Image(type="pil", show_label=False, height=260,
                                             interactive=False, elem_classes=["ocr-img"])
                    with gr.Column(scale=6, min_width=300):
                        ocr_table = gr.Dataframe(
                            headers=["#", "Chữ OCR", "Độ tin cậy", "Vị trí"],
                            datatype=["number", "str", "number", "str"],
                            show_label=False, interactive=False, wrap=True,
                            column_widths=["8%", "38%", "22%", "32%"],
                            elem_classes=["tbl"],
                        )

    with gr.Accordion("Chi tiết ứng viên và điểm chấm (dành cho câu hỏi của Hội đồng)",
                      open=False, elem_classes=["details"]):
        with gr.Tabs():
            with gr.Tab("Mô hình đề xuất"):
                proposed_candidates = gr.Dataframe(
                    headers=["Hạng", "Chú thích", "Nguồn", "Decoder", "Decoder (chuẩn hóa)",
                             "CLIP", "CLIP (chuẩn hóa)", "Hỗ trợ OCR", "Phạt số", "Phạt lặp",
                             "Phạt chép", "Phạt không hợp lệ", "Điểm cuối"],
                    datatype=["number", "str", "str"] + ["number"] * 10,
                    label="5 câu từ 8 beam + 1 câu từ 3 beam, xếp theo điểm cuối",
                    interactive=False, wrap=True, elem_classes=["tbl"],
                )
            with gr.Tab("BLIP gốc"):
                baseline_candidates = gr.Dataframe(
                    headers=["Hạng", "Chú thích", "Log beam score"],
                    datatype=["number", "str", "number"],
                    label="5 ứng viên của BLIP gốc",
                    interactive=False, wrap=True, elem_classes=["tbl"],
                )

    run.click(
        run_demo,
        inputs=input_image,
        outputs=[results, ocr_image, ocr_table,
                 baseline_candidates, proposed_candidates, status],
    )
    clear.click(
        reset_outputs,
        outputs=[input_image, results, ocr_image, ocr_table,
                 baseline_candidates, proposed_candidates, status],
    )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        **_launch_kwargs,
    )
