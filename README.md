<div align="center">
<p align="center"> <img src="img/logo.png" width="200px"> </p>

[![arXiv](https://img.shields.io/badge/arXiv-paper-B31B1B)](https://arxiv.org/abs/2411.14384)
[![zhihu](https://img.shields.io/badge/zhihu-知乎解读-0084FF?logo=zhihu&logoColor=white)](https://zhuanlan.zhihu.com/p/1962623398749372601)
[![Project](https://img.shields.io/badge/Project-page-2EA44F)](https://caiyuanhao1998.github.io/project/DiffusionGS/)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Dataset-yellow)](https://huggingface.co/datasets/CaiYuanhao/DiffusionGS)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Model-yellow)](https://huggingface.co/CaiYuanhao/DiffusionGS)
[![Object Demo](https://img.shields.io/badge/🤗%20Online-Demo-yellow)](https://huggingface.co/spaces/CaiYuanhao/DiffusionGS)

<h3>Baking Gaussian Splatting into Diffusion Denoiser for Fast and <br> Scalable Single-stage Image-to-3D Generation and Reconstruction</h3> 

</div>


<p align="center">
  <img src="img/abo.gif" width="24%" alt="abo">
  <img src="img/gso.gif" width="24%" alt="gso">
  <img src="img/real_img.gif" width="24%" alt="real_img">
  <img src="img/wild.gif" width="24%" alt="wild">
</p>
<p align="center">
  <img src="img/sd_2.gif" width="24%" alt="sd_2">
  <img src="img/sd_1.gif" width="24%" alt="sd_1">
  <img src="img/flux_1.gif" width="24%" alt="flux_1">
  <img src="img/green_man.gif" width="24%" alt="green_man">
</p>
<p align="center">
  <img src="img/plaza.gif" width="50%" alt="plaza">
  <img src="img/town.gif" width="48%" alt="town">
</p>
<p align="center">
  <img src="img/cliff.gif" width="49.5%" alt="cliff">
  <img src="img/art_gallery.gif" width="48.5%" alt="art_gallery">
</p>



### Introduction
This is an implementation of our work "Baking Gaussian Splatting into Diffusion Denoiser for Fast and Scalable Single-stage Image-to-3D Generation and Reconstruction
". The code and checkpoints here is a **re-implementation** and **re-training** and **differs** from the original version developed at Adobe. Our DiffusionGS is single-stage and does not rely on 2D multi-view diffusion model. DiffusionGS can be applied to single-view 3D object generation with mesh exportation and scene reconstruction without using depth estimator in ~6 seconds. If you find our repo useful, please give it a star ⭐ and consider citing our paper. Thank you :)

<!-- The SVG preserves regular-weight 20px text and adjustable spacing on GitHub. -->
<h3 align="center"><img src="img/exported-mesh-heading.svg" width="600" height="40" alt="Exported Meshes - Click each to open its interactive viewer"></h3>

<p align="center">
  <a href="https://caiyuanhao1998.github.io/project/DiffusionGS/viewer/mesh.html?asset=SD%2Fwarrier"><img src="img/meshes/link.png" width="32%" alt="Link exported mesh" title="Open interactive mesh viewer"></a>
  <a href="https://caiyuanhao1998.github.io/project/DiffusionGS/viewer/mesh.html?asset=flux%2Fdoctor"><img src="img/meshes/doctor.png" width="32%" alt="Doctor exported mesh" title="Open interactive mesh viewer"></a>
  <a href="https://caiyuanhao1998.github.io/project/DiffusionGS/viewer/mesh.html?asset=demo%2Fjige"><img src="img/meshes/jige.png" width="32%" alt="Jige exported mesh" title="Open interactive mesh viewer"></a>
</p>

### News
- **2026.11.13 :** We release the [exported mesh results](https://huggingface.co/datasets/CaiYuanhao/DiffusionGS/tree/main/meshes) for all 95 object point clouds, with interactive mesh viewers on our [project page](https://caiyuanhao1998.github.io/project/DiffusionGS/).
- **2026.11.09 :** Try our [Object Generation demo](https://huggingface.co/spaces/CaiYuanhao/DiffusionGS) on Hugging Face. 🤗
- **2025.11.20 :** Added mesh exportation code. Feel free to have a try. 💫
- **2025.10.23 :** Add mesh exportion example. Code of this part will also will be released. 🤗
- **2025.10.17 :** Add visual comparisons between Hunyuan-v2.5 and our open-source model.  Our method is over **7.5x** Hunyuan-v2.5 model.  🚀
- **2025.10.10 :** Code and models have been released. Feel free to check and use them.  💫
- **2024.11.22 :** Our [project page](https://caiyuanhao1998.github.io/project/DiffusionGS/) has been built up. Feel free to check the video and interactive generation results on the project page.
- **2024.11.21 :** We upload the prompt image and our generation results to our [hugging face dataset](https://huggingface.co/datasets/CaiYuanhao/DiffusionGS). Feel free to download and make a comparison with your method. 🤗
- **2024.11.20 :** Our paper is on [arxiv](https://arxiv.org/abs/2411.14384) now. 🚀

### Comparison with State-of-the-Art Methods


<details close>
<summary><b>Quantitative Comparison in the Paper</b></summary>

![results1](img/compare_table.png)

</details>

<details close>
<summary><b>Qualitative Comparison in the paper</b></summary>

![visual_results](img/compare_figure.png)

</details>

<details open>
<summary><b>Qualitative Comparison between Hunyuan-v2.5 and Our Open-source Version Model</b></summary>


`Note:` The first row is the prompt image. The second row is Hunyuan-v2.5. The third row is our open-source model. Our model only takes 24s for inference, while Hunyuan-v2.5 takes about 180s. Our model is **7.5x** faster. As for the training cost, our open-source model only takes 16-32 GPUs to train and can be applied on scene-level generation, while Hunyuan-v2.5 is much more expensive.

<!-- ===== Row 1: Prompt Image ===== -->
<table align="center" width="100%" cellspacing="0" cellpadding="0" style="border-collapse:collapse;">
  <tr>
    <td align="center">
      <img src="img/1.png" width="32%" alt="1">
      <img src="img/2.jpg" width="32%" alt="2">
      <img src="img/3.png" width="32%" alt="3">
    </td>
  </tr>
  <tr>
    <td align="center" style="padding-top:0px;font-style:italic;">
      Prompt Images at Any Viewpoints
    </td>
  </tr>
</table>
<!-- ===== Row 2: Hunyuan3D ===== -->
<table align="center" width="100%" cellspacing="0" cellpadding="0" style="border-collapse:collapse;">
  <tr>
    <td align="center">
      <img src="img/hunyuan_1.gif" width="32%" alt="hunyuan_1">
      <img src="img/hunyuan_2.gif" width="32%" alt="hunyuan_2">
      <img src="img/hunyuan_3.gif" width="32%" alt="hunyuan_3">
    </td>
  </tr>
  <tr>
    <td align="center" style="padding-top:0px;font-style:italic;">
      Tencent Hunyuan3D-v2.5 (Inference Time: 180 seconds)
    </td>
  </tr>
</table>
<!-- ===== Row 3: DiffusionGS ===== -->
<table align="center" width="100%" cellspacing="0" cellpadding="0" style="border-collapse:collapse;">
  <tr>
    <td align="center">
      <img src="img/ours_1.gif" width="32%" alt="ours_1">
      <img src="img/ours_2.gif" width="32%" alt="ours_2">
      <img src="img/ours_3.gif" width="32%" alt="ours_3">
    </td>
  </tr>
  <tr>
    <td align="center" style="padding-top:0px;font-style:italic;">
      Our DiffusionGS (Inference Time: 24 seconds)
    </td>
  </tr>
</table>


</details>

&nbsp;

&nbsp;

## 1. Create Environment

Clone the repository and activate a new environment:

```sh
git clone https://github.com/caiyuanhao1998/Open-DiffusionGS.git
cd Open-DiffusionGS
conda create -n diffusiongs python=3.11 -y
conda activate diffusiongs
```

Use a local CUDA 12.1 toolkit and GCC/G++ 12. Adjust these paths to your installation:

```sh
export CUDA_HOME=/usr/local/cuda-12.1
export PATH="$CUDA_HOME/bin:$PATH"
export CC=gcc-12
export CXX=g++-12
python -m pip install torch==2.5.1 torchvision==0.20.1 xformers==0.0.29.post1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirement.txt
pip install --no-build-isolation -e submodules/diff-gaussian-rasterization
pip install --no-build-isolation -e submodules/simple-knn
pip check
```

This setup targets Linux with an NVIDIA GPU. A matching CUDA toolkit is needed to compile the extensions; installing the PyTorch wheel alone does not provide `nvcc`. Dependency pins include the Gradio/Pydantic, Lightning/setuptools and datasets/PyArrow compatibility constraints.

See the [fresh-install validation report](docs/README_VALIDATION.md) for tested commands, fixes and verification limits.

&nbsp;

## 2. Quick Demo

### 2.1. Gradio Demo

![Object Generation in the hosted DiffusionGS demo, with four rendered views](img/demos/online_demos.png)

Try the [online demo](https://huggingface.co/spaces/CaiYuanhao/DiffusionGS) on Hugging Face, or launch the same interface locally.

```sh
python demo.py
```

Open http://127.0.0.1:7860 and upload a reference image or choose a bundled example.

To run a single mode, use its command below. For local weights, add `--model-dir path/to/model`.

```sh
python object_demo.py
python scene_demo.py
```

Open <http://127.0.0.1:7863> to view the object demo or <http://127.0.0.1:7860> to view the scene demo.

### 2.2. Inference Demo

For command-line inference on a single image, run one of the scripts below:

**Object Generation**

```sh
python object_infer.py
```

The generated views, point cloud, and textured mesh are saved under `outputs/object_infer/` or the root specified by `--output-dir`. The script removes the final extension and replaces any remaining dots in the filename with underscores. The bundled `dp.png` writes to `outputs/object_infer/dp/`, and `doctor.v2.jpg` writes to `outputs/object_infer/doctor_v2/`. Images that map to the same folder share their outputs.

**Scene Generation**

```sh
python scene_infer.py
```

The generated views, point cloud, camera data, and 10-second video will be saved in `outputs/scene_infer/`

Both scripts use a bundled image by default. To use your own, add `--image path/to/image.png`

&nbsp;

## 3. Data Preparation

### 3.1. Scene-level Dataset

Download the RealEstate10K **`.torch` chunks** following [pixelSplat's dataset instructions](https://github.com/dcharatan/pixelsplat#acquiring-datasets). Place them under `YOUR_RAW_DATAPATH/train/` and `YOUR_RAW_DATAPATH/test/`. This converter expects encoded images and cameras in those chunks; the original RealEstate10K camera annotation files alone are insufficient.
Run the following command to preprocess the data into our format.
```bash
python process_data.py --base_path YOUR_RAW_DATAPATH --output_dir YOUR_PROCESSED_DATAPATH --mode train
python process_data.py --base_path YOUR_RAW_DATAPATH --output_dir YOUR_PROCESSED_DATAPATH --mode test
```

### 3.2. Object-level Dataset

We retrained our model using only the Objaverse dataset, which differs from the approaches adopted by Adobe. Additionally, we provide a dataloader that allows you to leverage the open-source G-Objaverse to train object models from scratch.

For prepare the G-objaverse dataset, please follow the instructions in [G-objaverse](https://github.com/modelscope/richdreamer/tree/main/dataset/gobjaverse).

After you download and unzip the dataset. You can see the following structure:
```
gobjaverse
├──0
    ├── 10010
    ├── 10013
    └── ...          
```

Place the three split files in one directory, for example `json/`.

```
json
├── test.json ## set a subset for eval
├── train.json ##Use the download script as the training jsons
└── val.json  ## set a subset for eval
```

In `diffusionGS/configs/diffusionGS_rel.yaml` (stage 1) or `diffusionGS/configs/diffusionGS_rel_512.yaml` (stage 2), set `data.local_dir` to the directory containing the three JSON files. Set `data.image_dir` to the extracted `gobjaverse/` directory containing `0/`.

```yaml
data:
  local_dir: /path/to/json/
  image_dir: /path/to/gobjaverse/
```


&nbsp;

## 4. Evaluation for Single-view Scene Reconstruction

We evaluate scene reconstruction on [RealEstate10K](http://schadenfreude.csail.mit.edu:8000/) using the data preprocessed by [pixelSplat](https://github.com/dcharatan/pixelsplat). The table gives the reported scores for the [released checkpoints](https://huggingface.co/CaiYuanhao/DiffusionGS/tree/main).

| Model | PSNR  | SSIM  | LPIPS |
| ----- | ----- | ----- | ----- |
| [Open-DiffusionGS(res256)](https://huggingface.co/CaiYuanhao/DiffusionGS/blob/main/scene_ckpt_256.ckpt) | 21.26 | 0.672 | 0.257 |
| [Open-DiffusionGS(res512)](https://huggingface.co/CaiYuanhao/DiffusionGS/blob/main/scene_ckpt_512.ckpt) | - | - | - |

The release protocol scores four final renders per scene. They correspond to the input view and the three target views in pixelSplat's `extra_files/evaluation_index_re10k.json`.

Set `data.local_eval_dir` to the processed test `full_list.txt` and `system.shape_model.pretrained_model_name_or_path` to the 256px checkpoint in `diffusionGS/configs/diffusionGS_scene_eval.yaml`. Then run

```bash
bash scripts/eval.sh
```

For 512px, set the test list and 512px checkpoint in `diffusionGS/configs/diffusionGS_scene_eval_512.yaml`. Enable prediction saving to calculate metrics for this resolution.

```bash
bash scripts/eval_512.sh system.save_result_for_eval=true
```

Both configs select up to 16 scenes by default. Append `data.eval_subset=-1` to evaluate the full indexed test set. The original 256px launcher used eight GPUs (`CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/eval.sh`). On GPUs with limited memory, append `data.eval_batch_size=1`.

Results are saved under `{exp_root_dir}/{name}/{trial_name}/save/it0`. By default, single-GPU runs append a timestamp to the tag. The multi-GPU evaluation scripts append a unique `torchrun` ID shared by all ranks and print the output directory. If you set `use_timestamp=false` or reuse a fixed `timestamp`, choose a fresh `tag` for each run to avoid scoring old `.pt` files. Set `system.save_intermediate_video=true` to also save videos and Gaussians.

```text
outputs/diffusion_gs_scene_re10k_256_stage1_eval_test/diffusion-gs-model-scene+lr0.0001@YYYYMMDD-HHMMSS/save/it0
├── 0a3b5fb184936a83.pt
├── 0a4cf8d9b81b4c6e.pt
├── ...
```

Each `.pt` contains the rendered and ground-truth images for one scene. If you have three-view files from the target-only evaluator, rerun evaluation in a fresh output directory to generate all four views.

The `val/*` values printed during validation are placeholders. To write PSNR, SSIM and LPIPS to `eval_result.json`, pass the directory containing this run's `.pt` files to the scoring script.

```bash
bash scripts/cal_metrics.sh --path YOUR_EVALUATION_RESULT_DIR --chunk 64
```

&nbsp;


## 5. Training

For scene training, set both paths in `diffusionGS/configs/diffusionGS_scene.yaml` (stage 1) or `diffusionGS/configs/diffusionGS_scene_512.yaml` (stage 2). Training reads both lists from Section 3.1 at startup and uses the `test` split for validation.

```yaml
data:
  local_dir: YOUR_PROCESSED_DATAPATH/train/full_list.txt
  local_eval_dir: YOUR_PROCESSED_DATAPATH/test/full_list.txt
```

For object training, use the two directories shown in [Section 3.2](#32-object-level-dataset).

Run the script for your model and training stage.

```bash
bash scripts/train_obj_stage1.sh   # object model (res256)
bash scripts/train_obj_stage2.sh   # object model (res512)
bash scripts/train_scene_stage1.sh # scene model (res256)
bash scripts/train_scene_stage2.sh # scene model (res512)
```
Launch scripts use the active environment and default to one GPU. Set `CUDA_VISIBLE_DEVICES` to a comma-separated device list for multi-GPU training. Config overrides can be appended to the commands above. Adjust `data.batch_size` for available GPU memory; the released training configs use large batches.

For host-specific NCCL initialization issues, see the [multi-GPU validation notes](docs/README_VALIDATION.md#multi-gpu-check).

Note: when you train the second stage model, remember to replace   `shape_model.pretrained_model_name_or_path: ` to the trained first stage checkpoint.

&nbsp;

## 6. Citation
```sh
@inproceedings{diffusiongs,
  title={Baking Gaussian Splatting into Diffusion Denoiser for Fast and Scalable Single-stage Image-to-3D Generation and Reconstruction},
  author={Yuanhao Cai and He Zhang and Kai Zhang and Yixun Liang and Mengwei Ren and Fujun Luan and Qing Liu and Soo Ye Kim and Jianming Zhang and Zhifei Zhang and Yuqian Zhou and Yulun Zhang and Xiaokang Yang and Zhe Lin and Alan Yuille},
  booktitle={ICCV},
  year={2025}
}
```

&nbsp;

## Acknowledgments
We would like to thank the following projects: [DiffSplat](https://github.com/chenguolin/DiffSplat), [CraftsMan3D](https://github.com/HKUST-SAIL/CraftsMan3D), [LVSM](https://github.com/Haian-Jin/LVSM), and [DreamGaussian](https://github.com/dreamgaussian/dreamgaussian)
