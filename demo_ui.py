"""Shared presentation and local launch options for the Gradio demos."""
import argparse
from base64 import b64encode
from contextlib import contextmanager
from html import escape
from pathlib import Path
from urllib.parse import quote

import gradio as gr
from gradio.route_utils import API_PREFIX


STYLESHEET = Path(__file__).parent / "extra_files" / "demo.css"
ASSET_DIRECTORY = (Path(__file__).parent / "diffusionGS/utils/mesh_viewer").resolve()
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
        gr.HTML(f'<h1>{TITLE}</h1>', elem_classes="dgs-title")
        if usage is not None:
            usage.render_header()
        gr.HTML(f'<nav aria-label="Project resources">{"".join(badges)}</nav>', elem_classes="dgs-badges")


@contextmanager
def demo_page(*, mesh, mode_title=None, usage=None):
    styles = [STYLESHEET]
    if mesh:
        styles.append(ASSET_DIRECTORY / "viewer.css")
    with gr.Blocks(title=TITLE, theme=demo_theme(), css_paths=styles,
                   head=viewer_head() if mesh else None) as page:
        demo_header(usage)
        if mode_title:
            gr.HTML(f"<h2>{escape(mode_title)}</h2>", elem_classes="dgs-mode-heading")
        yield page


def local_parser(description, default_port):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-dir", default="CaiYuanhao/DiffusionGS",
                        help="Hugging Face model repository or local checkpoint directory")
    parser.add_argument("--cache-dir", help="Hugging Face checkpoint cache")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=default_port)
    parser.add_argument("--share", action="store_true")
    return parser


def launch_local(demo, args, *output_dirs):
    demo.launch(server_name=args.server_name, server_port=args.server_port, share=args.share,
                show_error=True, allowed_paths=[str(path.resolve()) for path in output_dirs])


def _file_url(path):
    # Relative URLs also work when Gradio is mounted below a URL prefix.
    return "." + API_PREFIX + "/file=" + quote(str(Path(path).resolve()), safe="/")


def viewer_head():
    script = ASSET_DIRECTORY / "viewer.js"
    source = _file_url(script) + f"?v={script.stat().st_mtime_ns}"
    return f'<script type="module" src="{escape(source, quote=True)}"></script>'


def mesh_preview_html(path=None):
    if path is None:
        return ('<div class="object-mesh-preview"><p class="mesh-status">'
                'Extract a mesh to preview it here.</p></div>')
    path = Path(path)
    source = escape(_file_url(path) + f"?v={path.stat().st_mtime_ns}", quote=True)
    return f'''<div class="object-mesh-preview">
      <model-viewer src="{source}" aria-label="Interactive exported object mesh"
        loading="eager" camera-controls auto-rotate rotation-per-second="16deg"
        camera-orbit="-45deg 80deg 160%" field-of-view="35deg"
        min-camera-orbit="auto 5deg 35%" max-camera-orbit="auto 175deg 300%"
        shadow-intensity="1" shadow-softness="0.85" environment-image="neutral"
        exposure="1" interaction-prompt="none" touch-action="pan-y">
        <div slot="progress-bar" class="mesh-progress"><span></span></div>
      </model-viewer>
      <p class="mesh-status" role="status">Loading mesh…</p>
      <div class="mesh-controls">
        <button type="button" data-mesh-action="rotation" aria-pressed="true">Pause rotation</button>
        <button type="button" data-mesh-action="reset">Reset view</button>
      </div>
      <span class="mesh-hint">Drag to orbit · Scroll or pinch to zoom</span>
    </div>'''
