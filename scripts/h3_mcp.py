"""WorkBuddy-compatible MCP stdio tools for the fixed H3 workflow."""

import os
from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP

from h3_api import SERVER, ComfyClient, JobStatus, Submission, UploadedImage, build_prompt, local_image_path
from h3_workbuddy import workbuddy_image_path


mcp = FastMCP("MiniMax H3 TP4")
client = ComfyClient(SERVER)
image_root = Path(os.environ.get("H3_IMAGE_ROOT") or Path(__file__).resolve().parents[1] / "artifacts" / "h3-input")
workbuddy_home = Path(os.environ.get("H3_WORKBUDDY_HOME") or Path.home() / ".workbuddy")


@mcp.tool()
def upload_h3_image(image: str = "", source: Literal["local", "workbuddy"] = "local",
                    workspace: str = "") -> UploadedImage:
    """Upload a PNG, JPEG or WebP and return its server-side image name.

    For an image attached in the WorkBuddy chat, use source='workbuddy' and its
    original filename. If the filename is unknown, pass the current task's
    absolute workspace path and leave image empty to select its latest attachment.
    For source='local', pass a path relative to the configured image folder.
    Uploading does not start a job.
    """
    path = workbuddy_image_path(workbuddy_home, image, workspace) if source == "workbuddy" else local_image_path(image_root, image)
    return {"image": client.upload(path)}


@mcp.tool()
def submit_h3_video(image: str, prompt: str, width: int = 768, height: int = 448,
                    frames: int = 124, seed: int = 1, turbo: bool = False,
                    source: Literal["server", "workbuddy"] = "server", workspace: str = "") -> Submission:
    """Queue one H3 video and return its prompt ID.

    For a picture attached to the current WorkBuddy conversation, use
    source='workbuddy' to upload and submit in one call. Pass its original image
    filename and the current task's absolute workspace if known. If the original
    filename is unavailable, use image='' and provide that workspace.
    For source='server', image must already be in ComfyUI input.
    Use dimensions divisible by 32, and 17k+5 frames (124 is ~5s at 24 fps).
    """
    workflow = build_prompt("attachment.png" if source == "workbuddy" else image,
                            prompt, width, height, frames, seed, turbo)
    if source == "workbuddy":
        uploaded = upload_h3_image(image, source, workspace)
        workflow["1"]["inputs"]["image"] = uploaded["image"]
    return client.submit(workflow)


@mcp.tool()
def get_h3_video_status(prompt_id: str) -> JobStatus:
    """Check a queued H3 prompt and return its MP4 links when ready."""
    return client.status(prompt_id)


if __name__ == "__main__":
    mcp.run(transport="stdio")
