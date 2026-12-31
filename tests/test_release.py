import gzip
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

SCANNER = Path(__file__).resolve().parents[1] / "tools" / "check_release.py"


class ReleasePrivacyTests(unittest.TestCase):
    def scan(self, path, *options):
        return subprocess.run(
            [sys.executable, str(SCANNER), str(path), *options],
            capture_output=True,
            text=True,
        )

    def test_clean_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "module.py").write_text("value = 1\n")
            self.assertEqual(self.scan(root).returncode, 0)

    def test_compressed_identifiers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            address = "private.person" + "@" + "example.test"
            payload = gzip.compress(address.encode(), mtime=0)
            with zipfile.ZipFile(root / "artifact.zip", "w") as archive:
                archive.writestr("report.json.gz", payload)
            result = self.scan(root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("personal_email", result.stdout)
            self.assertNotIn(address, result.stdout)

    def test_commit_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(
                ["git", "init", "-q", str(root)], check=True, capture_output=True
            )
            (root / "module.py").write_text("value = 1\n")
            subprocess.run(
                ["git", "-C", str(root), "add", "."], check=True, capture_output=True
            )
            address = "private.author" + "@" + "example.test"
            env = dict(
                os.environ,
                GIT_AUTHOR_NAME="Test author",
                GIT_AUTHOR_EMAIL=address,
                GIT_COMMITTER_NAME="Test author",
                GIT_COMMITTER_EMAIL=address,
            )
            subprocess.run(
                ["git", "-C", str(root), "commit", "-q", "-m", "Fixture"],
                env=env,
                check=True,
                capture_output=True,
            )
            result = self.scan(root, "--git-history")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("personal_email", result.stdout)
            self.assertNotIn(address, result.stdout)


if __name__ == "__main__":
    unittest.main()
