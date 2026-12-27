import tempfile
import unittest
from pathlib import Path

from llm.identity import FIRST_LIGHT_PARAMETERS, RELEASES, identity_for, model_card
from llm.export.huggingface import export_stage


class IdentityTests(unittest.TestCase):
    def test_v01_releases_are_distinct(self):
        identities = [identity_for("hybrid-100m", FIRST_LIGHT_PARAMETERS, stage=stage)
                      for stage in RELEASES]
        self.assertEqual(len(identities), 7)
        self.assertEqual(len({entry["id"] for entry in identities}), len(identities))
        for entry in identities:
            self.assertTrue(entry["id"].startswith("first-light-174m-v0.1-"))
            self.assertIn("v0.1", entry["display_name"])
            self.assertEqual(entry["release_version"], "0.1")
            self.assertIn(entry["display_name"], model_card(entry))

    def test_other_architectures_not_renamed(self):
        result = identity_for("hybrid-300m", 300_299_472)
        self.assertEqual(result["id"], "hybrid-300m")
        self.assertNotIn("release_version", result)

    def test_sft_and_dpo_exports_keep_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sft = root / "sft-v1"
            sft.mkdir()
            self.assertEqual(export_stage(sft / "epoch-1.pt"), "sft-epoch-1")
            self.assertEqual(export_stage(sft / "epoch-2.pt"), "sft-epoch-2")
            dpo = root / "dpo-pilot"
            dpo.mkdir()
            (dpo / "config.json").write_text('{"stage":"dpo"}')
            self.assertEqual(export_stage(dpo / "epoch-1.pt"), "dpo-pilot")
