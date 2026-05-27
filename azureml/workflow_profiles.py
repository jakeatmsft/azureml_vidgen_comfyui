from __future__ import annotations

from dataclasses import dataclass


WAN_DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)

LTX_DEFAULT_NEGATIVE_PROMPT = "pc game, console game, video game, cartoon, childish, ugly"


@dataclass(frozen=True)
class WorkflowProfile:
    key: str
    label: str
    description: str
    workflow: str
    environment_name: str
    models_name: str
    experiment_name: str
    display_name_prefix: str
    models_subdir: str
    width: int
    height: int
    fps: float
    steps: int
    cfg: float
    sampler_name: str
    scheduler: str
    denoise: float
    batch_size: int
    filename_prefix: str
    duration_seconds: float
    negative_prompt: str
    frame_quantum: int
    supports_image: bool
    requires_image: bool
    enable_custom_nodes: bool


WAN_PROFILE = WorkflowProfile(
    key="wan",
    label="Wan 2.2",
    description="Image-to-video Wan 2.2 workflow with a required reference image.",
    workflow="azureml/workflows/image_to_video_wan22_i2v_api.json",
    environment_name="comfyui-wan-cu128",
    models_name="comfyui-wan-models",
    experiment_name="comfyui-wan",
    display_name_prefix="comfyui-wan22-video-",
    models_subdir="wan",
    width=768,
    height=768,
    fps=16.0,
    steps=20,
    cfg=3.5,
    sampler_name="euler",
    scheduler="simple",
    denoise=1.0,
    batch_size=1,
    filename_prefix="ComfyUI",
    duration_seconds=5.0,
    negative_prompt=WAN_DEFAULT_NEGATIVE_PROMPT,
    frame_quantum=4,
    supports_image=True,
    requires_image=True,
    enable_custom_nodes=False,
)


LTX_PROFILE = WorkflowProfile(
    key="ltx",
    label="LTX 2.3",
    description="LTX 2.3 text/image-to-video workflow with optional reference image.",
    workflow="src/blueprints/Text to Video (LTX-2.3).json",
    environment_name="comfyui-ltx-cu128",
    models_name="comfyui-ltx-models",
    experiment_name="comfyui-ltx",
    display_name_prefix="comfyui-ltx23-video-",
    models_subdir="ltx",
    width=960,
    height=544,
    fps=24.0,
    steps=9,
    cfg=1.0,
    sampler_name="euler_ancestral_cfg_pp",
    scheduler="manual",
    denoise=1.0,
    batch_size=1,
    filename_prefix="video/ComfyUI",
    duration_seconds=5.0,
    negative_prompt=LTX_DEFAULT_NEGATIVE_PROMPT,
    frame_quantum=8,
    supports_image=True,
    requires_image=False,
    enable_custom_nodes=False,
)


PROFILES: dict[str, WorkflowProfile] = {
    WAN_PROFILE.key: WAN_PROFILE,
    LTX_PROFILE.key: LTX_PROFILE,
}


def get_profile(key: str) -> WorkflowProfile:
    try:
        return PROFILES[key]
    except KeyError as exc:
        choices = ", ".join(sorted(PROFILES))
        raise KeyError(f"Unknown workflow profile {key!r}. Expected one of: {choices}.") from exc
