import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MERMAID_SCRIPT = ROOT / "scripts" / "fix_sphinx_mermaid_xss.py"

MERMAID_HTML = """<script type="module">
if(!el.hasAttribute("data-original-code")) {
    // console.log(`Storing original code for first run: `, el.innerHTML);
    el.setAttribute('data-original-code', el.innerHTML);
}
if(el.getAttribute("data-processed") === "true") {
    el.innerHTML = el.getAttribute('data-original-code');
} else {
    // console.log(`Storing original code for re-run: `, el.innerHTML);
    el.setAttribute('data-original-code', el.innerHTML);
}
</script>
<pre class="mermaid">flowchart TD\n  a["A &lt;br/&gt; B"]</pre>
"""

SAFE_MERMAID_HTML = MERMAID_HTML.replace("el.innerHTML", "el.textContent")


class TestFixSphinxMermaidXss(unittest.TestCase):
    def test_hardening_is_recursive_and_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            nested = output / "api"
            nested.mkdir(parents=True)
            affected = [output / "search.html", nested / "example.html"]
            unaffected = output / "index.html"
            for path in affected:
                path.write_text(MERMAID_HTML, encoding="utf-8")
            unaffected.write_text("<p>Unrelated HTML</p>", encoding="utf-8")

            for count in (2, 0):
                result = subprocess.run(
                    [sys.executable, str(MERMAID_SCRIPT), str(output)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertIn(f"{count} HTML pages", result.stdout)
                for path in affected:
                    self.assertEqual(
                        path.read_text(encoding="utf-8"), SAFE_MERMAID_HTML
                    )
                self.assertEqual(
                    unaffected.read_text(encoding="utf-8"), "<p>Unrelated HTML</p>"
                )

    def test_hardening_rejects_unexpected_capture(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "search.html"
            content = MERMAID_HTML.replace(
                "el.setAttribute('data-original-code', el.innerHTML);",
                "storeOriginalCode(el);",
            )
            path.write_text(content, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(MERMAID_SCRIPT), temporary],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Unrecognized Mermaid source capture", result.stderr)
            self.assertEqual(path.read_text(encoding="utf-8"), content)

    def test_missing_and_empty_directories_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            for path in (Path(temporary), Path(temporary) / "missing"):
                with self.subTest(path=path):
                    result = subprocess.run(
                        [sys.executable, str(MERMAID_SCRIPT), str(path)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
