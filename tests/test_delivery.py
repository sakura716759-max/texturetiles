"""Release integrity checks do not require weights or a network connection."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.verify_delivery import MANIFEST, REQUIRED, check_files


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.entries = {}
        for name in REQUIRED:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            self.entries[name] = sha256(path.read_bytes()).hexdigest()
        self.save()

    def save(self):
        (self.root/MANIFEST).write_text(json.dumps({"format":1, "files":self.entries}), encoding="utf8")

    def test_runtime_outputs_are_ignored(self):
        (self.root/"results").mkdir()
        (self.root/"results"/"log").write_text("example")
        self.assertEqual(check_files(self.root), len(REQUIRED))

    def test_modified_or_missing_file_fails(self):
        (self.root/"app.py").unlink()
        (self.root/"models/gravel/zeros.pt").write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, ".*gravel/zeros.pt.*app.py|.*app.py.*gravel/zeros.pt"):
            check_files(self.root)

    def test_incomplete_manifest_fails(self):
        del self.entries["app.py"]
        self.save()
        with self.assertRaisesRegex(ValueError, "app.py"):
            check_files(self.root)

    def test_manifest_cannot_point_outside_project(self):
        self.entries["../app.py"] = self.entries["app.py"]
        self.save()
        with self.assertRaises(ValueError):
            check_files(self.root)
