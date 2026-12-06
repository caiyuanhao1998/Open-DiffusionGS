"""Local DiffusionGS Gradio demo for Object Generation and Scene Generation."""
import argparse
from pathlib import Path

from object_demo import ObjectDemo
from scene_demo import SceneDemo
from space_ui import build_space_demo


def build_local_demo(model_dir="CaiYuanhao/DiffusionGS", *, device="cuda:0", cache_dir=None,
                     object_dir="outputs/object_demo", scene_dir="outputs/scene_demo",
                     initial_mode="object", resume_result=None, object_service=None, scene_service=None):
    if object_service is None:
        object_service = ObjectDemo(model_dir, object_dir, device, cache_dir=cache_dir)
    if scene_service is None:
        scene_service = SceneDemo(model_dir, cache_dir, scene_dir, device)
    return build_space_demo(object_service, scene_service, initial_mode=initial_mode,
                            resume_result=resume_result, scene_concurrency_id="object_gpu")


def main(*, initial_mode="object", default_port=7860):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="CaiYuanhao/DiffusionGS",
                        help="Hugging Face model repository or local checkpoint directory")
    parser.add_argument("--cache-dir", help="Hugging Face checkpoint cache")
    parser.add_argument("--object-output-dir", default="outputs/object_demo", type=Path)
    parser.add_argument("--scene-output-dir", default="outputs/scene_demo", type=Path)
    parser.add_argument("--output-dir", dest=f"{initial_mode}_output_dir", type=Path,
                        default=argparse.SUPPRESS, help=f"Alias for --{initial_mode}-output-dir")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=default_port)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--resume-result", help="Restore a saved object from the object output directory")
    args = parser.parse_args()
    demo = build_local_demo(args.model_dir, device=args.device, cache_dir=args.cache_dir,
                            object_dir=args.object_output_dir, scene_dir=args.scene_output_dir,
                            resume_result=args.resume_result, initial_mode=initial_mode)
    demo.launch(server_name=args.server_name, server_port=args.server_port, share=args.share,
                show_error=True, allowed_paths=[str(args.object_output_dir.resolve()),
                                               str(args.scene_output_dir.resolve())])


if __name__ == "__main__":
    main()
