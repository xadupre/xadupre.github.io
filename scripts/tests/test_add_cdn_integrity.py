import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "add_cdn_integrity.py"

GALLERY_HTML = """<script src="https://code.jquery.com/jquery-3.7.0.js"></script>
<script src="https://cdn.datatables.net/1.13.6/js/jquery.dataTables.min.js"></script>
<script src="https://cdn.example.com/unknown.js"></script>
"""


class TestAddCdnIntegrity(unittest.TestCase):
    def run_script(self, directory):
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(directory)],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_integrity_is_recursive_and_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            nested = output / "auto_examples"
            nested.mkdir()
            affected = nested / "sg_execution_times.html"
            affected.write_text(GALLERY_HTML, encoding="utf-8")
            (output / "index.html").write_text("<p>Unrelated</p>", encoding="utf-8")

            for count in (1, 0):
                result = self.run_script(output)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"to {count} HTML pages", result.stdout)
                lines = affected.read_text(encoding="utf-8").splitlines()
                for line in lines[:2]:
                    self.assertRegex(
                        line, r' integrity="sha384-[A-Za-z0-9+/=]+" crossorigin="anonymous">'
                    )
                self.assertEqual(
                    lines[2], '<script src="https://cdn.example.com/unknown.js"></script>'
                )

    def test_missing_and_empty_directories_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            for path in (Path(temporary), Path(temporary) / "missing"):
                with self.subTest(path=path):
                    self.assertNotEqual(self.run_script(path).returncode, 0)


if __name__ == "__main__":
    unittest.main()
