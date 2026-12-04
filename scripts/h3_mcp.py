"""WorkBuddy-compatible MCP stdio tools for the fixed H3 workflow."""

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from h3_api import SERVER, ComfyClient, JobStatus, Submission, UploadedImage, build_prompt, local_image_path


mcp = FastMCP("MiniMax H3 TP4")
client = ComfyClient(SERVER)
image_root = Path(os.environ.get("H3_IMAGE_ROOT") or Path(__file__).resolve().parents[1] / "artifacts" / "h3-input")


@mcp.tool()
def upload_h3_image(image: str) -> UploadedImage:
    """Upload a PNG, JPEG or WebP from the configured local H3 image folder.

    Pass a relative filename like photo.png or batch/photo.png. Use the returned
    server-side image name in submit_h3_video. Uploading does not start a job.
    """
    return {"image": client.upload(local_image_path(image_root, image))}


@mcp.tool()
def submit_h3_video(image: str, prompt: str, width: int = 768, height: int = 448,
                    frames: int = 124, seed: int = 1, turbo: bool = False) -> Submission:
    """Queue one H3 video from an image already in ComfyUI input. Returns a prompt ID.

    For a local file, call upload_h3_image first and use its returned image name.
    Use dimensions divisible by 32 and a frame count of 17k+5 (124 is ~5s at
    24 fps). Turbo requires the installed LoRA.
    """
    return client.submit(build_prompt(image, prompt, width, height, frames, seed, turbo))


@mcp.tool()
def get_h3_video_status(prompt_id: str) -> JobStatus:
    """Check a queued H3 prompt and return its MP4 links when ready."""
    return client.status(prompt_id)


if __name__ == "__main__":
    mcp.run(transport="stdio")
