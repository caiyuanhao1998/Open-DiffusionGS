"""Publish the DiffusionGS Space from the demo source and a prebuilt CUDA wheel."""
import argparse
from pathlib import Path
import subprocess

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[1]


def tracked_files(directory):
    return subprocess.check_output(
        ["git", "ls-files", "-z", directory], cwd=ROOT,
    ).decode().strip("\0").split("\0")


def deploy(wheel):
    api = HfApi()
    files = [(path, ROOT / path) for directory in ("diffusionGS", "extra_files", "img/demos")
             for path in tracked_files(directory) if path]
    files += [(name, ROOT / name) for name in
              ("demo.py", "object_demo.py", "scene_demo.py", "demo_ui.py", "space_ui.py", "camera_trajectories.py")]
    files += [(name, ROOT / "huggingface/object" / name) for name in
              ("README.md", "space_app.py", "space_success_stats.py", "requirements.txt", "packages.txt")]
    files += [(f"wheels/{wheel.name}", wheel),
              ("wheels/RASTERIZER_LICENSE.md", ROOT / "submodules/diff-gaussian-rasterization/LICENSE.md")]
    commit = api.create_commit(
        repo_id="CaiYuanhao/DiffusionGS", repo_type="space", commit_message="Deploy the DiffusionGS Space",
        operations=[CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(source)) for dest, source in files],
    )
    print(commit.commit_url, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    args = parser.parse_args()
    deploy(args.wheel.resolve(strict=True))
