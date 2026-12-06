---
title: DiffusionGS · ICCV 2025
emoji: 🧸
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.50.0
python_version: 3.12.12
app_file: space_app.py
pinned: false
short_description: Single-image 3D object generation and scene reconstruction
models:
  - CaiYuanhao/DiffusionGS
datasets:
  - CaiYuanhao/DiffusionGS
tags:
  - image-to-3d
  - gaussian-splatting
  - diffusiongs
---

# DiffusionGS · ICCV 2025

Choose **Object Generation** or **Scene Generation**, then upload an image or select an example.

- **Object Generation** produces four rendered views and a Gaussian point cloud. **Extract mesh** adds an interactive textured mesh with GLB and OBJ ZIP downloads. [Open Object Generation](https://huggingface.co/spaces/CaiYuanhao/DiffusionGS?mode=object)
- **Scene Generation** reconstructs a scene and renders a video along the selected camera path. Download the point cloud and camera parameters after generation. [Open Scene Generation](https://huggingface.co/spaces/CaiYuanhao/DiffusionGS?mode=scene)

[GitHub](https://github.com/caiyuanhao1998/Open-DiffusionGS) · [Models](https://huggingface.co/CaiYuanhao/DiffusionGS) · [Paper](https://arxiv.org/abs/2411.14384)
