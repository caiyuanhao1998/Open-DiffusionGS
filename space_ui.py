"""Object and Scene generation on the same Gradio page."""
import gradio as gr

from demo_ui import ASSET_DIRECTORY, STYLESHEET, TITLE, demo_header, demo_theme, viewer_head
from object_demo import render_object
from scene_demo import render_scene


def build_space_demo(object_service, scene_service, usage=None, *, initial_mode="object",
                     resume_result=None, scene_concurrency_id=None):
    with gr.Blocks(title=TITLE, theme=demo_theme(), head=viewer_head(),
                   css_paths=[STYLESHEET, ASSET_DIRECTORY / "viewer.css"]) as demo:
        demo_header(usage)
        with gr.Column(elem_id="dgs-mode-picker"):
            gr.HTML('<span>Select a mode:</span>', elem_id="dgs-mode-label")
            with gr.Tabs(selected=initial_mode, elem_id="dgs-modes"):
                with gr.Tab("Object Generation", id="object", elem_id="dgs-object-mode"):
                    object_generation = render_object(object_service, resume_result)
                with gr.Tab("Scene Generation", id="scene", elem_id="dgs-scene-mode"):
                    scene_generation = render_scene(scene_service, concurrency_id=scene_concurrency_id)
        demo.load(fn=None, js="""() => {
            const mode = new URLSearchParams(window.location.search).get("mode");
            if (mode === "object" || mode === "scene") {
                document.getElementById("dgs-" + mode + "-mode-button")?.click();
            }
            if (window.parent !== window) {
                const fitToHub = () => {
                    if (!window.parentIFrame?.getPageInfo) return;
                    window.removeEventListener("message", fitToHub);
                    window.parentIFrame.getPageInfo(({clientHeight, offsetTop}) => {
                        // Gradio adds footer space when it reports the iframe height to the Hub.
                        const available = clientHeight - Math.max(0, offsetTop) - 54;
                        if (available > 0) {
                            document.documentElement.style.setProperty("--dgs-hub-height", available + "px");
                        }
                    });
                };
                window.addEventListener("message", fitToHub);
                fitToHub();
                document.getElementById("dgs-mode-picker").addEventListener("click", event => {
                    const link = event.target.closest?.(".dgs-mobile-jump a");
                    if (!link || !window.parentIFrame?.scrollToOffset) return;
                    const section = document.getElementById(link.hash.slice(1));
                    if (section) {
                        event.preventDefault();
                        window.parentIFrame.scrollToOffset(0, section.getBoundingClientRect().top + window.scrollY - 8);
                    }
                });
            }
        }""", api_name=False)
        if usage is not None:
            usage.bind(demo, object_generation, scene_generation)
    return demo.queue(max_size=8, default_concurrency_limit=1)
