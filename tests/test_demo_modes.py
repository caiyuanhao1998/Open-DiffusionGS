import unittest

from demo import build_local_demo
from huggingface.object.space_success_stats import SuccessStats, UsageDisplay
from object_demo import ObjectDemo, build_demo as object_demo
from scene_demo import SceneDemo, build_demo as scene_demo
from space_ui import build_space_demo


class DemoModesTest(unittest.TestCase):
    def test_local_entry_points_offer_both_modes_without_usage_counts(self):
        for build, mode in [(build_local_demo, "object"), (object_demo, "object"), (scene_demo, "scene")]:
            with self.subTest(entry=build.__module__):
                demo = build()
                self.addCleanup(demo.close)
                components = [c["props"] for c in demo.config["components"]]
                picker = next(c for c in components if c.get("elem_id") == "dgs-modes")
                self.assertEqual(picker["selected"], mode)
                self.assertFalse(any("success-counts" in (c.get("elem_classes") or []) for c in components))
                actions = {fn.api_name: fn for fn in demo.fns.values() if fn.api_name}
                self.assertEqual(set(actions), {"generate_object", "extract_mesh", "preview_trajectory", "generate_scene"})
                self.assertIs(actions["generate_object"].fn.__func__, ObjectDemo.generate)
                self.assertIs(actions["generate_scene"].fn.__func__, SceneDemo.generate)

    def test_hosted_header_displays_supplied_counts(self):
        usage = UsageDisplay(SuccessStats(store=None), ("diffusiongs-object", "diffusiongs-scene"))
        demo = build_space_demo(ObjectDemo(), SceneDemo(), usage)
        self.addCleanup(demo.close)
        counters = [c for c in demo.config["components"] if "success-counts" in (c["props"].get("elem_classes") or [])]
        self.assertEqual(len(counters), 1)
