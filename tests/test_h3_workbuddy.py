import hashlib
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    workbuddy_image_path = importlib.import_module("h3_workbuddy").workbuddy_image_path


class WorkBuddyAttachmentTest(unittest.TestCase):
    def record(self, home, workspace, data, *, age=0, override_path=None):
        blob = hashlib.sha256(data).hexdigest()
        image = home / "blobs" / blob[:2] / f"{blob}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(data)
        project = home / "projects" / workspace.name
        project.mkdir(parents=True, exist_ok=True)
        message = {"type": "message", "role": "user", "timestamp": int((time.time() - age) * 1000),
                   "cwd": str(workspace), "content": [{"type": "image_blob_ref", "blob_id": blob,
                   "original_filename": "photo.png", "blob_path": str(override_path or image), "mime": "image/png"}]}
        with (project / "task.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(message) + "\n")
        return image

    def test_resolves_recent_chat_image_by_filename_or_workspace(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            workspace = home / "task"
            image = self.record(home, workspace, b"test data")
            self.assertEqual(workbuddy_image_path(home, "photo.png"), image)
            self.assertEqual(workbuddy_image_path(home, workspace=str(workspace)), image)
            with self.assertRaisesRegex(ValueError, "No matching recent"):
                workbuddy_image_path(home, "photo.png", str(home / "other-task"))

    def test_conflicting_filenames_require_the_correct_workspace(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            workspace = home / "task"
            image = self.record(home, workspace, b"test image one")
            self.record(home, home / "other-task", b"test image two")
            with self.assertRaisesRegex(ValueError, "More than one image"):
                workbuddy_image_path(home, "photo.png")
            self.assertEqual(workbuddy_image_path(home, "photo.png", str(workspace)), image)

    def test_old_attachment_and_path_outside_blob_store_are_rejected(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            workspace = home / "task"
            self.record(home, workspace, b"old image", age=3600)
            with self.assertRaisesRegex(ValueError, "No matching recent"):
                workbuddy_image_path(home, "photo.png")
            self.record(home, workspace, b"outside image", override_path=home / "outside.png")
            with self.assertRaisesRegex(ValueError, "attachment store"):
                workbuddy_image_path(home, "photo.png")
