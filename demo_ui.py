"""Shared presentation for the Object and Scene Gradio demos."""
from base64 import b64encode
from pathlib import Path

import gradio as gr


STYLESHEET = Path(__file__).parent / "extra_files" / "demo.css"
RESOURCES = (
    ("GitHub", "code", "https://github.com/caiyuanhao1998/Open-DiffusionGS"),
    ("arXiv", "paper", "https://arxiv.org/abs/2411.14384"),
    ("Project page", "project", "https://caiyuanhao1998.github.io/project/DiffusionGS/"),
    ("Model", "hub", "https://huggingface.co/CaiYuanhao/DiffusionGS"),
    ("Dataset", "hub", "https://huggingface.co/datasets/CaiYuanhao/DiffusionGS"),
    ("Zhihu", "zhihu", "https://zhuanlan.zhihu.com/p/1962623398749372601"),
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


def demo_header(task, description, usage):
    logo = b64encode(STYLESHEET.with_name("huggingface.svg").read_bytes()).decode("ascii")
    hub_icon = f'<img src="data:image/svg+xml;base64,{logo}" width="15" height="14" alt="">'
    badges = "".join(
        f'<a class="dgs-badge-{kind}" href="{url}" target="_blank" rel="noopener noreferrer">'
        f'{hub_icon if kind == "hub" else ""}{label}</a>'
        for label, kind, url in RESOURCES
    )
    with gr.Row(elem_classes="dgs-header"):
        gr.HTML(
            f'<header><h1>DiffusionGS · {task} <small>ICCV 2025</small></h1>'
            f'<p>{description}</p><nav aria-label="Project resources">{badges}</nav></header>',
            elem_classes="dgs-title",
        )
        if usage is not None:
            usage.render_header(None)
