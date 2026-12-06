"""Gradio demo for single-image 3D scene generation and camera control."""
import argparse
import gc
import json
import math
from pathlib import Path
import tempfile
import threading
import time

import gradio as gr
from PIL import Image

from camera_trajectories import TRAJECTORY_PRESETS, build_trajectory, trajectory_figure
from demo_ui import STYLESHEET, demo_header, demo_theme


EXAMPLE_IMAGE = Path(__file__).parent / "extra_files/test_cases/scene_room.png"
EXAMPLE_DIRECTORY = Path(__file__).parent / "extra_files/scene_examples"
SCENE_EXAMPLES = [
    ("Living room", EXAMPLE_IMAGE),
    ("RealEstate10K open kitchen", EXAMPLE_DIRECTORY / "re10k_0bf152ef84195293.png"),
    ("RealEstate10K home office", EXAMPLE_DIRECTORY / "re10k_0f47577ab3441480.png"),
]


def forward_frame_count(duration_seconds, fps):
    """Frames to render for the forward half of a symmetric round-trip video."""
    if (not math.isfinite(duration_seconds) or int(duration_seconds) != duration_seconds
            or not 2 <= duration_seconds <= 20 or int(duration_seconds) % 2):
        raise ValueError("Round-trip video duration must be an even number between 2 and 20 seconds.")
    if not math.isfinite(fps) or int(fps) != fps or not 1 <= fps <= 60:
        raise ValueError("Video FPS must be an integer between 1 and 60.")
    return int(duration_seconds) // 2 * int(fps)


def preview_trajectory(preset, translation_scale, rotation_degrees, fov_degrees,
                       duration_seconds, resolution, fps=24):
    trajectory = build_trajectory(preset, translation_scale, rotation_degrees,
                                  fov_degrees, forward_frame_count(duration_seconds, fps), int(resolution))
    return trajectory_figure(trajectory)


class SceneDemo:
    def __init__(self, model_dir="CaiYuanhao/DiffusionGS", cache_dir=None,
                 output_dir="outputs/scene_demo", device="cuda:0"):
        self.model_dir = model_dir
        self.cache_dir = cache_dir
        self.output_dir = Path(output_dir).resolve()
        self.device = device
        self.pipeline = None
        self.lock = threading.Lock()

    def generate(self, image, preset, translation_scale, rotation_degrees,
                 fov_degrees, duration_seconds, resolution, steps, seed, fps,
                 progress=gr.Progress()):
        if image is None:
            raise gr.Error("Upload a scene image first.")
        trajectory = build_trajectory(preset, translation_scale, rotation_degrees,
                                      fov_degrees, forward_frame_count(duration_seconds, fps), int(resolution))

        import imageio.v2 as imageio
        import torch
        from diffusionGS.pipeline_scene import DiffusionGSScenePipeline
        from diffusionGS.models.gsrenderer.gs_core import render_opencv_cam

        with self.lock:
            if self.pipeline is None or self.pipeline.resolution != int(resolution):
                # Retain only one checkpoint on the GPU when switching resolution.
                self.pipeline = None
                gc.collect()
                torch.cuda.empty_cache()
                progress(0, desc=f"Loading {int(resolution)}px scene model")
                self.pipeline = DiffusionGSScenePipeline.from_pretrained(
                    self.model_dir, resolution=int(resolution), device=self.device,
                    cache_dir=self.cache_dir,
                )
            self.output_dir.mkdir(parents=True, exist_ok=True)
            directory = Path(tempfile.mkdtemp(prefix="scene-", dir=self.output_dir))
            start = time.perf_counter()
            anchors = trajectory.keyframe_indices

            def update_progress(step, total):
                progress(0.7 * step / total, desc=f"Generating scene: {step}/{total}")

            output = self.pipeline(
                image, trajectory.c2ws[anchors], trajectory.intrinsics[anchors],
                seed=seed, num_inference_steps=steps,
                progress_callback=update_progress,
            )
            generation_seconds = time.perf_counter() - start
            output.input_image.save(directory / "input.png")
            output.gaussians.save_ply(str(directory / "scene.ply"))
            video_path = directory / "scene.mp4"
            # Render only the forward half. Retain its uint8 frames on the CPU
            # and append them in reverse order without another rendering pass.
            forward_frames = []
            with torch.inference_mode(), torch.cuda.device(self.pipeline.device), imageio.get_writer(
                    str(video_path), fps=int(fps), codec="libx264",
                    pixelformat="yuv420p", macro_block_size=1) as writer:
                cameras = torch.from_numpy(trajectory.c2ws).to(self.pipeline.device)
                intrinsics = torch.from_numpy(trajectory.intrinsics).to(self.pipeline.device)
                for index in range(len(cameras)):
                    frame = render_opencv_cam(
                        output.gaussians, int(resolution), int(resolution),
                        cameras[index], intrinsics[index],
                    )["render"]
                    if not torch.isfinite(frame).all():
                        raise RuntimeError("Video rendering produced nonfinite pixels.")
                    frame = frame.clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
                    forward_frames.append(frame)
                    writer.append_data(frame)
                    progress(0.7 + 0.2 * (index + 1) / len(cameras),
                             desc=f"Rendering forward path: {index + 1}/{len(cameras)}")
                for index, frame in enumerate(reversed(forward_frames)):
                    writer.append_data(frame)
                    progress(0.9 + 0.1 * (index + 1) / len(forward_frames),
                             desc=f"Encoding reverse playback: {index + 1}/{len(forward_frames)}")

            camera_data = trajectory.to_dict()
            playback_indices = list(range(len(cameras))) + list(range(len(cameras) - 1, -1, -1))
            for key in ("c2ws", "intrinsics"):
                forward_values = camera_data[key]
                camera_data[key] = [forward_values[index] for index in playback_indices]
            camera_data.update(seed=int(seed), inference_steps=int(steps), fps=int(fps),
                               duration_seconds=int(duration_seconds),
                               forward_duration_seconds=int(duration_seconds) // 2,
                               reverse_duration_seconds=int(duration_seconds) // 2,
                               rendered_frames=len(forward_frames),
                               playback="forward_then_reverse",
                               playback_frame_indices=playback_indices,
                               translation_scale=float(translation_scale),
                               rotation_degrees=float(rotation_degrees),
                               fov_degrees=float(fov_degrees))
            camera_path = directory / "cameras.json"
            camera_path.write_text(json.dumps(camera_data, indent=2))
            gallery = []
            for index, tensor in zip(anchors, output.render_images):
                pixels = tensor.clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
                gallery.append((Image.fromarray(pixels),
                                f"{'Input camera' if index == 0 else 'Generated camera'} · frame {index}"))
            elapsed = time.perf_counter() - start
            count = len(output.gaussians.get_xyz)
            (directory / "result.json").write_text(json.dumps({
                "status": "passed", "generation_seconds": generation_seconds,
                "total_seconds": elapsed, "gaussian_count": count,
                "resolution": int(resolution), "frames": len(playback_indices),
                "rendered_frames": len(forward_frames),
                "fps": int(fps), "duration_seconds": int(duration_seconds),
                "forward_duration_seconds": int(duration_seconds) // 2,
                "reverse_duration_seconds": int(duration_seconds) // 2,
                "seed": int(seed), "inference_steps": int(steps), "preset": preset,
            }, indent=2))
            status = (f"**Done.** {int(resolution)}×{int(resolution)} · {int(duration_seconds)}s · "
                      f"{int(duration_seconds) // 2}s forward + {int(duration_seconds) // 2}s reverse · "
                      f"{len(playback_indices)} frames at {int(fps)} FPS · "
                      f"{count:,} Gaussians · generation {generation_seconds:.1f}s · total {elapsed:.1f}s")
            return (str(video_path), gallery, str(directory / "scene.ply"),
                    str(camera_path), trajectory_figure(trajectory), status)


def build_demo(model_dir="CaiYuanhao/DiffusionGS", cache_dir=None,
               output_dir="outputs/scene_demo", device="cuda:0", *, service=None, usage=None):
    service = service if service is not None else SceneDemo(model_dir, cache_dir, output_dir, device)
    with gr.Blocks(title="DiffusionGS · Scene Generation", theme=demo_theme(), css_paths=STYLESHEET) as demo:
        demo_header("Scene Generation", "Reconstruct a 3D scene and render a video along your camera path.", usage)
        with gr.Row(elem_classes="dgs-workspace"):
            with gr.Column(elem_id="scene-controls", elem_classes="dgs-pane"):
                image = gr.Image(value=str(EXAMPLE_IMAGE), type="pil", image_mode="RGB",
                                 label="Scene image", height="clamp(148px, 24vh, 210px)", elem_id="scene-input")
                gr.Examples(
                    examples=[[str(path)] for _, path in SCENE_EXAMPLES],
                    inputs=[image], examples_per_page=len(SCENE_EXAMPLES),
                    label="Examples", cache_examples=False,
                    api_name=False, elem_id="scene-examples",
                )
                with gr.Row(elem_classes="dgs-preset"):
                    preset = gr.Dropdown(list(TRAJECTORY_PRESETS), value="Spiral forward",
                                         label="Camera trajectory", scale=4, min_width=145)
                    preview = gr.Button("Preview path", size="sm", scale=1, min_width=76)
                with gr.Accordion("Advanced settings", open=False):
                    with gr.Row():
                        translation = gr.Slider(0, 2, value=1, step=0.05, label="Translation scale")
                        rotation = gr.Slider(0, 45, value=15, step=1, label="Rotation (°)")
                    with gr.Row():
                        fov = gr.Slider(30, 90, value=60, step=1, label="Horizontal field of view (°)")
                        resolution = gr.Radio([256, 512], value=256, label="Resolution")
                    with gr.Row():
                        steps = gr.Slider(10, 100, value=30, step=1, label="Diffusion steps")
                        seed = gr.Number(value=62, precision=0, minimum=0, maximum=2**32 - 1, label="Seed")
                    with gr.Row():
                        duration = gr.Slider(2, 20, value=10, step=2, label="Video duration (s)")
                        fps = gr.Slider(8, 30, value=24, step=1, label="Frames per second")
                with gr.Row(elem_classes="dgs-actions"):
                    generate = gr.Button("Generate scene & video", variant="primary")
                    gr.HTML('<a href="#scene-results">Results ↓</a>', elem_classes="dgs-mobile-jump")
            with gr.Column(elem_id="scene-results", elem_classes="dgs-pane"):
                with gr.Tabs(selected="path", elem_classes="dgs-tabs") as result_tabs:
                    with gr.Tab("Camera path", id="path"):
                        plot = gr.Plot(value=preview_trajectory("Spiral forward", 1, 15, 60, 10, 256, 24),
                                       label="Camera trajectory", show_label=False, elem_classes="dgs-plot")
                        gr.Markdown("Pink is the input camera, gold marks keyframes, and green shows travel direction.",
                                    elem_classes="dgs-note")
                    with gr.Tab("Video", id="video"):
                        video = gr.Video(label="Generated scene video", show_label=False, format="mp4",
                                         height=310, interactive=False)
                    with gr.Tab("Keyframes", id="keyframes"):
                        gallery = gr.Gallery(label="Generated keyframe views", show_label=False, columns=2,
                                             rows=2, height=310, object_fit="contain", interactive=False)
                with gr.Row(elem_classes="dgs-actions"):
                    ply = gr.DownloadButton("Download point cloud (.ply)",
                                            size="sm", interactive=False)
                    camera_file = gr.DownloadButton("Download cameras (.json)", size="sm", interactive=False)
                with gr.Row(elem_classes="dgs-status-row"):
                    status = gr.Markdown("The video follows the camera path forward, then plays it in reverse.",
                                         elem_classes="dgs-note")
                    gr.HTML('<a href="#scene-controls">Input ↑</a>', elem_classes="dgs-mobile-jump")
        camera_inputs = [preset, translation, rotation, fov, duration, resolution, fps]
        preview.click(preview_trajectory, camera_inputs, plot,
                      api_name="preview_trajectory", queue=False).success(
            lambda: gr.update(selected="path"), outputs=result_tabs, queue=False, api_name=False,
        )
        for control in camera_inputs:
            control.change(preview_trajectory, camera_inputs, plot, queue=False, api_name=False)
        generation = generate.click(
            service.generate,
            [image, preset, translation, rotation, fov, duration, resolution, steps, seed, fps],
            [video, gallery, ply, camera_file, plot, status],
            api_name="generate_scene", concurrency_limit=1,
        )
        generation.success(
            lambda: (gr.update(interactive=True), gr.update(interactive=True), gr.update(selected="video")),
            outputs=[ply, camera_file, result_tabs], queue=False, api_name=False,
        )
        if usage is not None:
            usage.bind(demo, generation)
    return demo.queue(max_size=8, default_concurrency_limit=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="CaiYuanhao/DiffusionGS",
                        help="Hugging Face repo or local directory with scene_ckpt_256/512.ckpt")
    parser.add_argument("--cache-dir", default=None, help="Hugging Face checkpoint cache")
    parser.add_argument("--output-dir", default="outputs/scene_demo")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    demo = build_demo(args.model_dir, args.cache_dir, args.output_dir, args.device)
    demo.launch(server_name=args.server_name, server_port=args.server_port,
                share=args.share, show_error=True,
                allowed_paths=[str(Path(args.output_dir).resolve())])


if __name__ == "__main__":
    main()
