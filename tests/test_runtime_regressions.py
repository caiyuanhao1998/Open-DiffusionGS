import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from diffusionGS.data.base import BaseDataset as ObjectDataset, BaseDataModuleConfig
from diffusionGS.data.base_scene import BaseDataset as SceneDataset
from diffusionGS.systems.diffusion_gs_system_scene import PointDiffusionSystem
from diffusionGS.utils.checkpoint import load_denoiser_checkpoint
from diffusionGS.utils.config import load_config
from diffusionGS.utils.losses import LossComputer
from diffusionGS.utils.misc import get_device, get_rank
from diffusionGS.utils.callbacks import EarlyEnvironmentSetter
from diffusionGS.models.denoiser.denoiser_utils import SplitData
from eval_scene_result import compute_metrics
from process_data import process_directory, process_torch_file


class RuntimeRegressionTests(unittest.TestCase):
    def test_distributed_evaluation_shares_one_directory_per_launch(self):
        with tempfile.TemporaryDirectory() as root:
            def eval_dir(run_id, rank, subset):
                with patch.dict(os.environ, TORCHELASTIC_RUN_ID=run_id, RANK=str(rank)):
                    cfg = load_config(
                        "tag: scene", from_string=True, is_eval=True, n_gpus=2,
                        exp_root_dir=root, cli_args=[f"data.eval_subset={subset}"],
                    )
                return Path(cfg.trial_dir)

            first = eval_dir("run-a", 0, 4)
            self.assertEqual(first, eval_dir("run-a", 1, 4))
            (first / "old.pt").touch()
            second = eval_dir("run-b", 0, 2)
            self.assertEqual(second, eval_dir("run-b", 1, 2))
            self.assertNotEqual(first, second)
            self.assertFalse((second / "old.pt").exists())
            self.assertTrue((first / "old.pt").exists())

    def test_eval_run_id_preserves_other_directory_settings(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, TORCHELASTIC_RUN_ID="run-a"):
            def trial_name(is_eval=True, n_gpus=2, **overrides):
                return load_config(
                    "tag: scene", from_string=True, exp_root_dir=root,
                    is_eval=is_eval, n_gpus=n_gpus, **overrides,
                ).trial_name

            self.assertEqual(trial_name(is_eval=False), "scene")
            self.assertRegex(trial_name(n_gpus=1), r"^scene@\d{8}-\d{6}$")
            self.assertEqual(trial_name(resume="last.ckpt"), "scene")
            self.assertEqual(trial_name(timestamp="@fixed"), "scene@fixed")
            self.assertEqual(trial_name(cli_args=["use_timestamp=false"]), "scene")
            for run_id in ("", "none", "../outside"):
                with self.subTest(run_id=run_id), patch.dict(os.environ, TORCHELASTIC_RUN_ID=run_id):
                    self.assertEqual(trial_name(), "scene")

    def test_empty_foreground_mask_has_finite_training_losses(self):
        computer = SimpleNamespace(
            lpips_loss_module=lambda x, y: torch.zeros(len(x), 1, 1, 1),
            ssim_loss_module=lambda x, y: torch.zeros(len(x)),
        )
        images = torch.zeros(1, 4, 3, 16, 16)
        for dtype in (torch.float32, torch.float16):
            with self.subTest(mask_dtype=dtype):
                masks = torch.zeros(1, 4, 1, 16, 16, dtype=dtype)
                losses = LossComputer.forward(computer, images, images, masks, masks, images,
                                              img_aligned_xyz=images, gt_img_aligned_xyz=images)
                self.assertTrue(all(torch.isfinite(loss).all() for loss in losses))
                self.assertEqual(losses[-1].item(), 0)

    def test_distributed_device_uses_local_rank_without_overwriting_global_rank(self):
        trainer = SimpleNamespace(world_size=8, num_devices=4, global_rank=5,
                                  strategy=SimpleNamespace(local_rank=1))
        with patch.dict(os.environ, {"RANK": "5", "LOCAL_RANK": "1"}):
            self.assertEqual(get_rank(), 5)
            self.assertEqual(get_device().index, 1)
            EarlyEnvironmentSetter().setup(trainer, None, "fit")
            self.assertEqual(os.environ["RANK"], "5")
            self.assertEqual(os.environ["WORLD_SIZE"], "8")
            self.assertEqual(os.environ["LOCAL_WORLD_SIZE"], "4")

    def test_invalid_batch_does_not_enter_debugger(self):
        cfg = SimpleNamespace(training=SimpleNamespace(num_input_views=4, num_target_views=4))
        batch = {"image": torch.rand(1, 4, 3, 16, 16), "uid": ["example"]}
        with patch("builtins.breakpoint") as debugger:
            with self.assertRaisesRegex(ValueError, "Batch field 'uid'"):
                SplitData(cfg)(batch)
            debugger.assert_not_called()

    def test_stage_two_accepts_training_and_raw_checkpoints(self):
        expected = torch.nn.Linear(3, 2).state_dict()
        formats = [
            expected,
            {"state_dict": {"shape_model." + k: v for k, v in expected.items()}},
            {"state_dict": {"module.shape_model." + k: v for k, v in expected.items()}},
            {"model": {"denoiser." + k: v for k, v in expected.items()}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stage1.ckpt"
            for checkpoint in formats:
                with self.subTest(keys=list(checkpoint)):
                    torch.save(checkpoint, path)
                    actual = load_denoiser_checkpoint(path)
                    model = torch.nn.Linear(3, 2)
                    model.load_state_dict(actual, strict=True)
                    for key in expected:
                        torch.testing.assert_close(actual[key], expected[key])

    def test_static_scene_cameras_remain_finite(self):
        dataset = SceneDataset.__new__(SceneDataset)
        result = dataset.preprocess_poses(torch.eye(4).repeat(4, 1, 1))
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result, torch.eye(4).repeat(4, 1, 1))

    def test_bad_dataset_item_reports_error_without_recursive_retry(self):
        for cls in (ObjectDataset, SceneDataset):
            with self.subTest(dataset=cls.__module__):
                dataset = cls.__new__(cls)
                dataset.uids = ["missing"]
                dataset._get_data = Mock(side_effect=FileNotFoundError("missing.png"))
                with self.assertRaisesRegex(RuntimeError, "Could not load.*missing"):
                    dataset[0]
                dataset._get_data.assert_called_once_with(0)

    def test_object_image_root_does_not_require_trailing_slash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train.json").write_text(json.dumps(["object"]))
            for index in range(5):
                folder = root / "object/campos_512_v4" / f"{index:05d}"
                folder.mkdir(parents=True)
                prefix = folder / f"{index:05d}"
                Image.new("RGBA", (16, 16), (100, 150, 200, 255)).save(prefix.with_suffix(".png"))
                prefix.with_suffix(".json").write_text(json.dumps({
                    "x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1], "origin": [0, 0, 3],
                }))
            cfg = BaseDataModuleConfig(local_dir=str(root), image_dir=str(root),
                                       gen_idxs=[0, 1, 2, 3], all_idxs=list(range(5)),
                                       sel_views=1, training_res=[16, 16], norm_camera=False)
            with patch("diffusionGS.data.base.read_dnormal", return_value=np.ones((16, 16, 1))):
                result = ObjectDataset(cfg, "train")[0]
            self.assertEqual(tuple(result["rgbs"].shape), (5, 3, 16, 16))

    def test_scene_evaluation_saves_all_four_final_rendered_views(self):
        truth = torch.linspace(0, 1, 4 * 3 * 8 * 8).reshape(1, 4, 3, 8, 8)
        renders = 1 - truth
        batch = {
            "uid": ["example"],
            "rgbs_input": truth,
            "c2ws_input": torch.eye(4).repeat(1, 4, 1, 1),
            "fxfycxcys_input": torch.ones(1, 4, 4),
        }
        system = Mock(device=torch.device("cpu"), true_global_step=0)
        system.cfg.save_result_for_eval = True
        system.cfg.save_intermediate_video = False
        system.diffusion_inference.timestep_map = [0, 1]
        system.diffusion_inference.p_sample_loop_progressive.return_value = [
            {"sample": truth[:, 1:], "pred_xstart": truth[:, 1:],
             "denoiser_output_dict": {"render_images": prediction}}
            for prediction in (torch.zeros_like(truth), renders)
        ]
        PointDiffusionSystem.validation_step(system, batch, 0)

        system.save_torch.assert_called_once()
        name, saved = system.save_torch.call_args.args
        self.assertEqual(name, "it0/example.pt")
        self.assertEqual(set(saved), {"render_images", "image"})
        torch.testing.assert_close(saved["render_images"], renders[0])
        torch.testing.assert_close(saved["image"], truth[0])

    @unittest.skipUnless(torch.cuda.is_available(), "The release scoring script requires CUDA")
    def test_release_metrics_average_input_and_target_views(self):
        class PixelDistance(torch.nn.Module):
            def forward(self, left, right):
                return (left - right).square().mean(dim=(1, 2, 3), keepdim=True)

        with tempfile.TemporaryDirectory() as directory:
            errors = torch.tensor([[0.125, 0.25, 0.25, 0.25], [0.25, 0.5, 0.5, 0.5]])
            for scene, values in enumerate(errors):
                renders = values[:, None, None, None].expand(4, 3, 16, 16)
                torch.save({"render_images": renders, "image": torch.zeros_like(renders)},
                           Path(directory) / f"{scene}.pt")
            with patch("diffusionGS.utils.losses.lpips.LPIPS", return_value=PixelDistance()):
                compute_metrics(directory, chunk=1)
            result = json.loads((Path(directory) / "eval_result.json").read_text())
            self.assertEqual(set(result), {"psnr", "ssim", "lpips"})
            self.assertAlmostEqual(result["psnr"], (-20 * errors.log10()).mean().item(), places=5)
            self.assertAlmostEqual(result["lpips"], (2 * errors).square().mean().item(), places=5)

    def test_corrupt_preprocessing_is_reported_as_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt.torch"
            torch.save([{"key": "broken", "cameras": torch.zeros(1, 18),
                         "images": [torch.tensor([1, 2, 3], dtype=torch.uint8)]}], path)
            with self.assertLogs(level="ERROR"):
                success, _ = process_torch_file(str(path), str(Path(directory) / "processed"))
            self.assertFalse(success)
            self.assertFalse((Path(directory) / "processed/metadata/broken.json").exists())

    def test_empty_preprocessing_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "No .torch files"):
                process_directory(directory, str(Path(directory) / "out"), num_processes=1)


if __name__ == "__main__":
    unittest.main()
