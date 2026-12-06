from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from demo import build_local_demo
from huggingface.object.space_success_stats import SuccessStats, UsageDisplay
from object_demo import ObjectDemo, build_demo as object_demo
from scene_demo import SceneDemo, build_demo as scene_demo
from space_ui import build_space_demo


class DemoModesTest(unittest.TestCase):
    def test_combined_local_demo_offers_both_modes_without_usage_counts(self):
        demo = build_local_demo()
        self.addCleanup(demo.close)
        components = [c["props"] for c in demo.config["components"]]
        picker = next(c for c in components if c.get("elem_id") == "dgs-modes")
        self.assertEqual(picker["selected"], "object")
        self.assertFalse(any("success-counts" in (c.get("elem_classes") or []) for c in components))
        actions = {fn.api_name: fn for fn in demo.fns.values() if fn.api_name}
        self.assertEqual(set(actions), {"generate_object", "extract_mesh", "preview_trajectory", "generate_scene"})
        self.assertIs(actions["generate_object"].fn.__func__, ObjectDemo.generate)
        self.assertIs(actions["generate_scene"].fn.__func__, SceneDemo.generate)

    def test_standalone_demos_expose_only_the_requested_mode(self):
        for build, mode, other, actions in [
            (object_demo, "object", "scene", {"generate_object", "extract_mesh"}),
            (scene_demo, "scene", "object", {"generate_scene", "preview_trajectory"}),
        ]:
            with self.subTest(mode=mode):
                demo = build()
                self.addCleanup(demo.close)
                props = [c["props"] for c in demo.config["components"]]
                ids = {p.get("elem_id") for p in props}
                self.assertIn(f"{mode}-controls", ids)
                self.assertNotIn(f"{other}-controls", ids)
                self.assertTrue(ids.isdisjoint({"dgs-mode-picker", "dgs-mode-label", "dgs-modes"}))
                heading = next(p for p in props if "dgs-mode-heading" in (p.get("elem_classes") or []))
                self.assertIn(f"{mode.title()} Generation", heading["value"])
                self.assertEqual({fn.api_name for fn in demo.fns.values() if fn.api_name}, actions)
                self.assertEqual("viewer.js" in (demo.head or ""), mode == "object")

    def test_single_local_scene_checkpoint_sets_the_resolution(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / "scene_ckpt_512.ckpt").touch()
            demo = scene_demo(model_dir=folder)
            self.addCleanup(demo.close)
            resolution = next(c["props"] for c in demo.config["components"] if c["props"].get("label") == "Resolution")
            self.assertEqual(resolution["value"], 512)
            self.assertEqual([value for _, value in resolution["choices"]], [512])

    def test_hosted_header_displays_supplied_counts(self):
        usage = UsageDisplay(SuccessStats(store=None), ("diffusiongs-object", "diffusiongs-scene"))
        demo = build_space_demo(ObjectDemo(), SceneDemo(), usage)
        self.addCleanup(demo.close)
        counters = [c for c in demo.config["components"] if "success-counts" in (c["props"].get("elem_classes") or [])]
        self.assertEqual(len(counters), 1)
