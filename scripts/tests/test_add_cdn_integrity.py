import base64
import hashlib
import http.server
import subprocess
import sys
import tempfile
import threading
import unittest
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "add_cdn_integrity.py"
LIBRARY = b"window.cdnLibrary = true;\n"


class TestAddCdnIntegrity(unittest.TestCase):
    def run_script(self, directory):
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(directory)],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_integrity_is_computed_recursive_and_idempotent(self):
        with tempfile.TemporaryDirectory() as served, tempfile.TemporaryDirectory() as temporary:
            Path(served, "lib-1.2.3.js").write_bytes(LIBRARY)
            handler = partial(http.server.SimpleHTTPRequestHandler, directory=served)
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            url = f"http://127.0.0.1:{server.server_port}/lib-1.2.3.js"
            digest = "sha384-" + base64.b64encode(hashlib.sha384(LIBRARY).digest()).decode()

            output = Path(temporary)
            nested = output / "auto_examples"
            nested.mkdir()
            affected = nested / "sg_execution_times.html"
            affected.write_text(
                f'<script src="{url}"></script>\n'
                '<script src="../_static/local.js"></script>\n'
                '<script src="https://cdn.example.com/x.js" integrity="sha384-kept"></script>\n'
                '<script src="http://127.0.0.1:9/npm/lib@4/floating.js"></script>\n',
                encoding="utf-8",
            )
            (output / "index.html").write_text("<p>Unrelated</p>", encoding="utf-8")

            expected = (
                f'<script src="{url}" crossorigin="anonymous" integrity="{digest}"></script>\n'
                '<script src="../_static/local.js"></script>\n'
                '<script src="https://cdn.example.com/x.js" integrity="sha384-kept"></script>\n'
                '<script src="http://127.0.0.1:9/npm/lib@4/floating.js"></script>\n'
            )
            for count in (1, 0):
                result = self.run_script(output)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"to {count} HTML pages", result.stdout)
                self.assertEqual(affected.read_text(encoding="utf-8"), expected)
            self.assertEqual((output / "index.html").read_text(encoding="utf-8"), "<p>Unrelated</p>")

    def test_unreachable_script_fails_the_build(self):
        with tempfile.TemporaryDirectory() as temporary:
            page = Path(temporary, "index.html")
            page.write_text('<script src="http://127.0.0.1:9/missing-1.0.0.js"></script>', encoding="utf-8")
            self.assertNotEqual(self.run_script(temporary).returncode, 0)

    def test_missing_and_empty_directories_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            for path in (Path(temporary), Path(temporary) / "missing"):
                with self.subTest(path=path):
                    self.assertNotEqual(self.run_script(path).returncode, 0)


if __name__ == "__main__":
    unittest.main()
