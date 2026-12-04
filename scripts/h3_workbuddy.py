"""Resolve image attachments staged by the WorkBuddy desktop client."""

import hashlib
import json
from pathlib import Path
import re
import time

from h3_api import IMAGE_TYPES, MAX_UPLOAD, image_name


MAX_AGE_SECONDS = 30 * 60
MAX_SESSION_BYTES = 1 << 20


def recent_attachment_turns(projects, cutoff, workspace):
    for transcript in projects.glob("*/*.jsonl"):
        try:
            stat = transcript.stat()
            if stat.st_mtime < cutoff:
                continue
            with transcript.open("rb") as stream:
                offset = max(0, stat.st_size - MAX_SESSION_BYTES)
                stream.seek(offset)
                if offset:
                    stream.readline(MAX_SESSION_BYTES)
                lines = stream.read(MAX_SESSION_BYTES).splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            if b'image_blob_ref' not in line:
                continue
            try:
                turn = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(turn, dict):
                continue
            timestamp = turn.get("timestamp")
            if (turn.get("type") != "message" or turn.get("role") != "user"
                    or not isinstance(timestamp, (int, float)) or timestamp < cutoff * 1000):
                continue
            cwd = turn.get("cwd")
            if workspace and (not isinstance(cwd, str) or Path(cwd) != workspace):
                continue
            parts = turn.get("content")
            if not isinstance(parts, list):
                continue
            attachments = [part for part in parts if isinstance(part, dict) and part.get("type") == "image_blob_ref"]
            if attachments:
                yield timestamp, attachments


def workbuddy_image_path(home, image="", workspace=""):
    if image:
        image_name(image)
        if "/" in image:
            raise ValueError("Use the attachment's original filename without directories")
    task_folder = Path(workspace) if workspace else None
    if task_folder and not task_folder.is_absolute():
        raise ValueError("WorkBuddy task workspace must be an absolute path")
    if not image and not task_folder:
        raise ValueError("Provide the attachment filename or the current WorkBuddy task workspace")

    turns = recent_attachment_turns(home / "projects", time.time() - MAX_AGE_SECONDS, task_folder)
    if image:
        candidates = [part for _, parts in turns for part in parts if part.get("original_filename") == image]
    else:
        _, candidates = max(turns, key=lambda item: item[0], default=(0, []))
    if not candidates:
        raise ValueError("No matching recent WorkBuddy image attachment. Attach the picture again and retry.")
    if any(part.get("blob_id") != candidates[0].get("blob_id") for part in candidates):
        raise ValueError("More than one image matched. Use the exact attachment filename and current task workspace, or reattach with a unique name.")

    attachment = candidates[0]
    blob_id = attachment.get("blob_id")
    path_hint = attachment.get("blob_path")
    if not isinstance(blob_id, str) or not re.fullmatch(r"[a-f0-9]{64}", blob_id) or not isinstance(path_hint, str):
        raise ValueError("Invalid WorkBuddy image attachment metadata")
    blobs = home.resolve() / "blobs"
    path = Path(path_hint)
    mime = IMAGE_TYPES.get(path.suffix.lower())
    if (path.parent != blobs / blob_id[:2] or path.stem != blob_id or not mime
            or mime != attachment.get("mime") or path.resolve() != path):
        raise ValueError("The image does not match the WorkBuddy attachment store")
    with path.open("rb") as stream:
        data = stream.read(MAX_UPLOAD + 1)
    if not 0 < len(data) <= MAX_UPLOAD or hashlib.sha256(data).hexdigest() != blob_id:
        raise ValueError("The WorkBuddy image is too large or its contents changed")
    return path
