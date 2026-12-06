"""Local DiffusionGS Gradio demo for Object Generation and Scene Generation."""
import argparse
from pathlib import Path

from demo_ui import launch_local, local_parser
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
    parser = local_parser(__doc__, default_port)
    parser.add_argument("--object-output-dir", default="outputs/object_demo", type=Path)
    parser.add_argument("--scene-output-dir", default="outputs/scene_demo", type=Path)
    parser.add_argument("--output-dir", dest=f"{initial_mode}_output_dir", type=Path,
                        default=argparse.SUPPRESS, help=f"Alias for --{initial_mode}-output-dir")
    parser.add_argument("--resume-result", help="Restore a saved object from the object output directory")
    args = parser.parse_args()
    demo = build_local_demo(args.model_dir, device=args.device, cache_dir=args.cache_dir,
                            object_dir=args.object_output_dir, scene_dir=args.scene_output_dir,
                            resume_result=args.resume_result, initial_mode=initial_mode)
    launch_local(demo, args, args.object_output_dir, args.scene_output_dir)


if __name__ == "__main__":
    main()
