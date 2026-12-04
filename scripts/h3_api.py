"""Submit the fixed H3 image-to-video graph to the native ComfyUI API."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
from typing import Optional, TypedDict
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from uuid import UUID, uuid4


IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
MAX_UPLOAD = 32 << 20
SERVER = os.environ.get("H3_COMFY_URL", "http://127.0.0.1:8188")
TURBO_MODEL = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
SAVE_NODE = "13"
WORKFLOW = Path(__file__).resolve().parents[1] / "workflows" / "h3-tp4-i2v-api.json"


class Submission(TypedDict):
    prompt_id: str
    number: Optional[float]


class UploadedImage(TypedDict):
    image: str


class Video(TypedDict):
    filename: str
    url: str


class JobStatus(TypedDict):
    prompt_id: str
    status: str
    videos: list[Video]


def image_name(value):
    pieces = value.split("/")
    if (len(value) > 220 or any(not p or p != p.strip() or p.endswith(".") for p in pieces)
            or any(ch in value for ch in '\\:<>|?*"[]') or any(ord(ch) < 32 for ch in value)
            or PurePosixPath(value).suffix.lower() not in IMAGE_TYPES):
        raise ValueError("Use a PNG, JPEG or WebP filename inside ComfyUI input, e.g. h3/photo.png")
    return value


def local_image_path(root, image):
    relative = image_name(image.replace("\\", "/"))
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Create the MCP image folder first: {root}")
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("Image must resolve inside the configured MCP image folder")
    if not candidate.is_file():
        raise ValueError(f"Image {relative} was not found in the MCP image folder: {root}")
    return candidate


def build_prompt(image, prompt, width=768, height=448, frames=124, seed=1, turbo=False):
    image = image_name(image)
    if not 1 <= len(prompt.strip()) <= 4000:
        raise ValueError("Prompt must contain 1 to 4000 characters")
    if (any(side < 32 or side > 1344 or side % 32 for side in (width, height))
            or width * height > 1344 * 768):
        raise ValueError("Use width and height divisible by 32, with area at most 1344×768")
    if not 5 <= frames <= 362 or (frames - 5) % 17:
        raise ValueError("Frame count must follow 17k+5, e.g. 39, 73 or 124")
    if not 0 <= seed < 2**64:
        raise ValueError("Seed must be an unsigned 64-bit integer")

    with WORKFLOW.open(encoding="utf-8") as stream:
        workflow = json.load(stream)
    workflow["1"]["inputs"]["image"] = image
    workflow["2"]["inputs"]["lora_name"] = TURBO_MODEL if turbo else "None"
    workflow["6"]["inputs"].update(prompt=prompt, width=width, height=height, length=frames)
    workflow["8"]["inputs"]["steps"] = 6 if turbo else 20
    workflow["10"]["inputs"]["noise_seed"] = seed
    return workflow


class ComfyClient:
    def __init__(self, server):
        location = urlsplit(server)
        if (location.scheme not in ("http", "https") or not location.hostname or location.username is not None
                or location.query or location.fragment):
            raise ValueError("ComfyUI URL must be an HTTP(S) base URL without user info")
        self.server = server.rstrip("/")

    def request(self, route, *, body=None, content_type="application/json"):
        headers = {"Content-Type": content_type} if body is not None else {}
        request = Request(self.server + route, data=body, headers=headers)
        try:
            with urlopen(request, timeout=30) as response:
                return json.load(response)
        except HTTPError as error:
            details = error.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"ComfyUI {route} returned HTTP {error.code}. {details}") from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"Could not contact ComfyUI at {self.server}. {error}") from error

    def upload(self, path):
        if path.suffix.lower() not in IMAGE_TYPES:
            raise ValueError("Choose a PNG, JPEG or WebP file")
        with path.open("rb") as stream:
            data = stream.read(MAX_UPLOAD + 1)
        if not 0 < len(data) <= MAX_UPLOAD:
            raise ValueError("Image upload must be between 1 byte and 32 MiB")
        boundary = uuid4().hex
        filename = f"{uuid4().hex}{path.suffix.lower()}"
        mime = IMAGE_TYPES[path.suffix.lower()]
        body = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{filename}"\r\n'
            f'Content-Type: {mime}\r\n\r\n'
        ).encode() + data + f'\r\n--{boundary}--\r\n'.encode()
        result = self.request("/upload/image", body=body, content_type=f"multipart/form-data; boundary={boundary}")
        return image_name("/".join(filter(None, (result.get("subfolder"), result["name"]))))

    def submit(self, workflow) -> Submission:
        body = json.dumps({"prompt": workflow}, ensure_ascii=False).encode("utf-8")
        result = self.request("/prompt", body=body)
        return {"prompt_id": result["prompt_id"], "number": result.get("number")}

    def status(self, prompt_id) -> JobStatus:
        prompt_id = str(UUID(prompt_id))
        queue = self.request("/queue")
        for key, status in (("queue_running", "running"), ("queue_pending", "queued")):
            if any(len(row) > 1 and row[1] == prompt_id for row in queue.get(key, [])):
                return {"prompt_id": prompt_id, "status": status, "videos": []}
        history = self.request(f"/history/{prompt_id}").get(prompt_id)
        if history is None:
            return {"prompt_id": prompt_id, "status": "unknown", "videos": []}

        files = []
        outputs = history.get("outputs", {}).get(SAVE_NODE, {})
        for entries in outputs.values():
            if not isinstance(entries, list):
                continue
            for file in entries:
                if isinstance(file, dict) and file.get("type") == "output" and file.get("filename", "").lower().endswith(".mp4"):
                    query = urlencode({"filename": file["filename"], "subfolder": file.get("subfolder", ""), "type": "output"})
                    files.append({"filename": file["filename"], "url": f"{self.server}/view?{query}"})
        status = history.get("status", {}).get("status_str", "unknown")
        return {"prompt_id": prompt_id, "status": status, "videos": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default=SERVER)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("upload").add_argument("path", type=Path)
    actions.add_parser("status").add_argument("prompt_id")
    for action in ("submit", "workflow"):
        command = actions.add_parser(action)
        command.add_argument("--image", required=True)
        command.add_argument("--prompt", required=True)
        command.add_argument("--width", type=int, default=768)
        command.add_argument("--height", type=int, default=448)
        command.add_argument("--frames", type=int, default=124)
        command.add_argument("--seed", type=int, default=1)
        command.add_argument("--turbo", action="store_true")
    args = parser.parse_args()
    try:
        client = ComfyClient(args.server)
        if args.action == "upload":
            result = {"image": client.upload(args.path)}
        elif args.action == "status":
            result = client.status(args.prompt_id)
        else:
            workflow = build_prompt(args.image, args.prompt, args.width, args.height, args.frames, args.seed, args.turbo)
            result = client.submit(workflow) if args.action == "submit" else workflow
        print(json.dumps(result, ensure_ascii=True, indent=2))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
