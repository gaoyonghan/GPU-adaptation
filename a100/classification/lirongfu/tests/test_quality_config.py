"""Check that maintained files cannot inherit dependency lint exemptions."""

import json
import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


class QualityConfigurationTests(unittest.TestCase):
    def test_infrastructure_is_checked(self):
        config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
        for name in (
            ".pre-commit-config.yaml",
            "ruff.toml",
            ".github/workflows/pre-commit.yml",
            "classification/evaluate.py",
            "classification/lirongfu/serve.py",
            "mask-generation/evaluate.py",
        ):
            self.assertRegex(name, config["files"])
            self.assertIsNone(re.search(config["exclude"], name))
        self.assertIsNone(
            re.search(config["files"], "classification/other_person/inference.py")
        )

    def test_only_archived_dependencies_skip_ruff(self):
        config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
        ruff = next(
            repo for repo in config["repos"] if "ruff-pre-commit" in repo["repo"]
        )
        exclusion = ruff["hooks"][0]["exclude"]
        for task in ("classification", "mask-generation"):
            owner = ROOT / task / "lirongfu"
            manifest = json.loads((owner / "sources/manifest.json").read_text())
            for relative, record in manifest.items():
                full = f"{task}/lirongfu/{relative}"
                matched = re.search(exclusion, full) is not None
                self.assertEqual(
                    matched,
                    record.get("origin_kind") == "archived_dependency",
                    full,
                )
                self.assertTrue((owner / relative).is_file(), full)


if __name__ == "__main__":
    unittest.main()
