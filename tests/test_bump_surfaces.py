"""Every component version surface must move in one bump, including pairs inside one file."""
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bump_release


class BumpSurfaceTests(unittest.TestCase):
    def setUp(self):
        import uuid
        self.root = ROOT / (".bump-surface-test-" + uuid.uuid4().hex)
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        for name in ("component", "cli", "scripts", "tooling", ".github/workflows"):
            shutil.copytree(ROOT / name, self.root / name,
                            ignore=shutil.ignore_patterns("target", "build"))
        for name in ("template.json", "package.json", "README.md", "release-policy.json",
                     "workflow-contract.json"):
            shutil.copy2(ROOT / name, self.root / name)
        (self.root / "tests").mkdir()
        shutil.copy2(ROOT / "tests/test_cli.py", self.root / "tests/test_cli.py")
        shutil.copy2(ROOT / "tests/cli-contract.json", self.root / "tests/cli-contract.json")
        shutil.copytree(ROOT / "tests/host", self.root / "tests/host")
        for args in (("init", "-q"),
                     ("config", "user.name", "Surface fixture"),
                     ("config", "user.email", "surface-fixture@example.invalid"),
                     ("remote", "add", "origin", "https://github.com/miyako/Chatterbox.git"),
                     ("commit", "-q", "--allow-empty", "-m", "fixture")):
            subprocess.run(("git",) + args, cwd=self.root, check=True, capture_output=True, text=True)

    def plan(self, version):
        with patch.dict(os.environ, {"GITHUB_REPOSITORY": "miyako/Chatterbox"}):
            return bump_release.plan(self.root, version)

    def test_protocol_payload_and_decoded_assertion_bump_together(self):
        config = json.loads((self.root / "template.json").read_text())
        old = config["version"]
        major, minor, patch_number = (int(part) for part in old.split("."))
        new = f"{major}.{minor}.{patch_number + 1}"
        _, updates = self.plan(new)
        text = updates["tests/test_cli.py"]
        self.assertEqual(text.count('"protocol":1,"version":"' + new + '"'), 2, text)
        self.assertEqual(text.count('value["version"], "' + new + '"'), 1, text)
        self.assertNotIn('"' + old + '"', text)
        self.assertIn('"version": "' + new + '"', updates["template.json"])

    def test_bumped_source_satisfies_the_next_plan_without_a_second_edit(self):
        config = json.loads((self.root / "template.json").read_text())
        old = config["version"]
        major, minor, patch_number = (int(part) for part in old.split("."))
        new = f"{major}.{minor}.{patch_number + 1}"
        for relative, text in self.plan(new)[1].items():
            (self.root / relative).write_text(text, encoding="utf-8")
        later = f"{major}.{minor}.{patch_number + 2}"
        again = self.plan(later)[1]
        self.assertEqual(again["tests/test_cli.py"].count('"version":"' + later + '"'), 2)
        self.assertNotIn('"' + new + '"', again["tests/test_cli.py"])


if __name__ == "__main__":
    unittest.main()
