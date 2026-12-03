import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class TestRemovedProjects(unittest.TestCase):
    def test_my_own_accelerator_is_removed(self):
        project = "my-own-accelerator"
        workflow = "build_my_own_accelerator_docs.yml"
        homepage = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertNotIn(project, homepage)
        self.assertNotIn(workflow, homepage)
        self.assertFalse((ROOT / "docs" / project).exists())
        self.assertFalse((ROOT / ".github" / "workflows" / workflow).exists())
        manifest = json.loads(
            (ROOT / "assets" / "workflow-manifest.json").read_text(encoding="utf-8")
        )
        self.assertNotIn(
            f".github/workflows/{workflow}", {item["path"] for item in manifest}
        )


if __name__ == "__main__":
    unittest.main()
