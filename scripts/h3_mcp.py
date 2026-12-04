"""WorkBuddy-compatible MCP stdio tools for the fixed H3 workflow."""

from mcp.server.fastmcp import FastMCP

from h3_api import SERVER, ComfyClient, JobStatus, Submission, build_prompt


mcp = FastMCP("MiniMax H3 TP4")
client = ComfyClient(SERVER)


@mcp.tool()
def submit_h3_video(image: str, prompt: str, width: int = 768, height: int = 448,
                    frames: int = 124, seed: int = 1, turbo: bool = False) -> Submission:
    """Queue one H3 video from an image already in ComfyUI input. Returns a prompt ID.

    Use a relative image name like photo.png, dimensions divisible by 32 and
    a frame count of 17k+5 (124 is ~5s at 24 fps). Turbo requires the installed LoRA.
    """
    return client.submit(build_prompt(image, prompt, width, height, frames, seed, turbo))


@mcp.tool()
def get_h3_video_status(prompt_id: str) -> JobStatus:
    """Check a queued H3 prompt and return its MP4 links when ready."""
    return client.status(prompt_id)


if __name__ == "__main__":
    mcp.run(transport="stdio")
