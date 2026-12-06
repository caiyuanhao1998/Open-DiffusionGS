"""Shared presentation for the Object and Scene Gradio demos."""
from base64 import b64encode
from pathlib import Path

import gradio as gr


STYLESHEET = Path(__file__).parent / "extra_files" / "demo.css"
TITLE = "DiffusionGS · ICCV 2025"
RESOURCES = (
    ("GitHub", "github", "https://github.com/caiyuanhao1998/Open-DiffusionGS"),
    ("Zhihu", "zhihu", "https://zhuanlan.zhihu.com/p/1962623398749372601"),
    ("arXiv", "arxiv", "https://arxiv.org/abs/2411.14384"),
    ("Project page", "project", "https://caiyuanhao1998.github.io/project/DiffusionGS/"),
    ("Dataset", "hub", "https://huggingface.co/datasets/CaiYuanhao/DiffusionGS"),
    ("Model", "hub", "https://huggingface.co/CaiYuanhao/DiffusionGS"),
)


def demo_theme():
    return gr.themes.Base(primary_hue="indigo", neutral_hue="slate",
                          font=("Inter", "system-ui", "sans-serif")).set(
        body_background_fill="#f5f7fb", border_color_primary="#d6deea",
        body_text_color_subdued="#475870", body_text_color_subdued_dark="*neutral_300",
        button_primary_background_fill="#3659a1", button_primary_background_fill_hover="#294783",
        button_primary_text_color="white", button_primary_text_color_dark="white",
        button_primary_background_fill_dark="#425fa6",
        block_shadow="none", layout_gap="9px",
    )


def svg_image(path):
    data = b64encode(path.read_bytes()).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{data}" alt="">'


def demo_header(usage=None):
    badges = []
    for label, kind, url in RESOURCES:
        if kind == "hub":
            logo = svg_image(STYLESHEET.with_name("huggingface.svg"))
            badge = (f'<span class="hub-brand">{logo}<span>Hugging Face</span></span>'
                     f'<span class="hub-resource">{label}</span>')
        else:
            badge = svg_image(STYLESHEET.parent / "badges" / f"{kind}.svg")
        badges.append(f'<a class="resource-{kind}" href="{url}" aria-label="{label}" title="{label}" '
                      f'target="_blank" rel="noopener noreferrer">{badge}</a>')
    with gr.Row(elem_classes="dgs-header"):
        gr.HTML(
            f'<header><h1>{TITLE}</h1><nav aria-label="Project resources">{"".join(badges)}</nav></header>',
            elem_classes="dgs-title",
        )
        if usage is not None:
            usage.render_header()
