import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from scripts.h3_api import ComfyClient, TURBO_MODEL, WORKFLOW, build_prompt, local_image_path


class H3ServiceTest(unittest.TestCase):
    def test_template_and_turbo_use_the_same_tp4_graph(self):
        template = json.loads(WORKFLOW.read_text(encoding="utf-8"))
        self.assertEqual(build_prompt("input.png", template["6"]["inputs"]["prompt"]), template)
        turbo = build_prompt("example/test.png", "Moving clouds", frames=39, turbo=True)
        self.assertEqual(turbo["2"]["class_type"], "UNETLoaderH3TensorParallel4")
        self.assertEqual(turbo["2"]["inputs"]["lora_name"], TURBO_MODEL)
        self.assertEqual(turbo["8"]["inputs"]["steps"], 6)
        self.assertEqual(turbo["6"]["inputs"]["length"], 39)
        self.assertEqual(turbo["1"]["inputs"]["image"], "example/test.png")

    def test_input_names_are_relative_to_comfy_input(self):
        for name in ("../test.png", ".. /test.png", "D:/test.png", "/test.png", "test.png [output]"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                build_prompt(name, "Tracking shot")

    def test_mcp_upload_only_accepts_files_within_the_image_folder(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "allowed"
            root.mkdir()
            photo = root / "photo.png"
            photo.touch()
            (root.parent / "outside.png").touch()
            self.assertEqual(local_image_path(root, "photo.png"), photo.resolve())
            for name in ("../outside.png", str(root.parent / "outside.png"), "missing.png"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    local_image_path(root, name)

    def test_mcp_upload_rejects_a_resolved_path_outside_the_image_folder(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "allowed"
            root.mkdir()
            outside = root.parent / "outside.png"
            outside.touch()
            with patch.object(Path, "resolve", side_effect=[root, outside]):
                with self.assertRaisesRegex(ValueError, "must resolve inside"):
                    local_image_path(root, "junction/photo.png")

    def test_history_returns_video_link_from_the_save_node(self):
        client = ComfyClient("http://127.0.0.1:8188")
        prompt_id = str(uuid4())
        entry = {"filename": "test video.mp4", "type": "output", "subfolder": "video"}
        history = {prompt_id: {"status": {"status_str": "success"}, "outputs": {"13": {"images": [entry]}}}}
        with patch.object(client, "request", side_effect=[{}, history]):
            result = client.status(prompt_id)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["videos"][0]["url"],
                         "http://127.0.0.1:8188/view?filename=test+video.mp4&subfolder=video&type=output")
