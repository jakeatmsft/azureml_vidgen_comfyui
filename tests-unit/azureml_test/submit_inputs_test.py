import sys
from pathlib import Path
from unittest.mock import patch

from azureml import register_and_submit, web_submit


def test_register_and_submit_accepts_clip_text_encode_prompt_alias() -> None:
    argv = [
        "register_and_submit.py",
        "--compute",
        "wannd40spot",
        "--clip-text-encode-prompt",
        "camera drifts from the first frame into the last frame",
        "--start-image-url",
        "https://example.invalid/start.png",
        "--end-image-url",
        "https://example.invalid/end.png",
    ]
    with patch.object(sys, "argv", argv):
        args = register_and_submit.parse_args()

    assert args.positive_prompt == "camera drifts from the first frame into the last frame"


def test_build_job_uses_clip_text_encode_prompt_input_for_ltx() -> None:
    argv = [
        "register_and_submit.py",
        "--compute",
        "wannd40spot",
        "--clip-text-encode-prompt",
        "camera drifts from the first frame into the last frame",
        "--start-image-url",
        "https://example.invalid/start.png",
        "--end-image-url",
        "https://example.invalid/end.png",
    ]
    with patch.object(sys, "argv", argv):
        args = register_and_submit.parse_args()

    profile = register_and_submit.resolved_profile(args)
    job = register_and_submit.build_job(
        args,
        Path.cwd(),
        environment_ref="azureml:test-env:1",
        models_ref="azureml:test-models:1",
        profile=profile,
    )

    assert "clip_text_encode_prompt" in job.inputs
    assert "positive_prompt" not in job.inputs
    assert '--positive-prompt "${{inputs.clip_text_encode_prompt}}"' in job.command
    assert "--batch-size ${{inputs.batch_size}}" in job.command


def test_build_job_uses_clip_text_encode_prompt_input_for_ltx_i2v() -> None:
    argv = [
        "register_and_submit.py",
        "--profile",
        "ltx_i2v",
        "--compute",
        "wannd40spot",
        "--clip-text-encode-prompt",
        "camera moves around the subject from one still image",
        "--input-image-url",
        "https://example.invalid/input.png",
    ]
    with patch.object(sys, "argv", argv):
        args = register_and_submit.parse_args()

    profile = register_and_submit.resolved_profile(args)
    job = register_and_submit.build_job(
        args,
        Path.cwd(),
        environment_ref="azureml:test-env:1",
        models_ref="azureml:test-models:1",
        profile=profile,
    )

    assert "clip_text_encode_prompt" in job.inputs
    assert "positive_prompt" not in job.inputs
    assert '--positive-prompt "${{inputs.clip_text_encode_prompt}}"' in job.command
    assert "bootstrap_ltx_and_run.py" in job.command


def test_minimax_h3_profile_uses_low_vram_runner_and_custom_model_mount() -> None:
    argv = [
        "register_and_submit.py",
        "--profile",
        "minimax_h3",
        "--compute",
        "wannd40spot",
        "--positive-prompt",
        "the subject turns toward camera; audio: soft wind",
        "--input-image-url",
        "https://example.invalid/input.png",
    ]
    with patch.object(sys, "argv", argv):
        args = register_and_submit.parse_args()

    profile = register_and_submit.resolved_profile(args)
    job = register_and_submit.build_job(
        args,
        Path.cwd(),
        environment_ref="azureml:test-h3-env:1",
        models_ref="azureml:test-h3-models:1",
        profile=profile,
    )

    assert args.length == 56
    assert args.models_asset_kind == "model"
    assert job.inputs["models"].type == "custom_model"
    assert "run_workflow_job.py" in job.command
    assert "--comfy-low-vram" in job.command
    assert "--comfy-disable-smart-memory" in job.command
    assert "--comfy-reserve-vram 2" in job.command


def test_build_job_uses_custom_model_input_when_requested() -> None:
    argv = [
        "register_and_submit.py",
        "--compute",
        "wannd40spot",
        "--models-asset-kind",
        "model",
        "--clip-text-encode-prompt",
        "camera drifts from the first frame into the last frame",
        "--start-image-url",
        "https://example.invalid/start.png",
        "--end-image-url",
        "https://example.invalid/end.png",
    ]
    with patch.object(sys, "argv", argv):
        args = register_and_submit.parse_args()

    profile = register_and_submit.resolved_profile(args)
    job = register_and_submit.build_job(
        args,
        Path.cwd(),
        environment_ref="azureml:test-env:1",
        models_ref="azureml:test-models:1",
        profile=profile,
    )

    assert job.inputs["models"].type == "custom_model"
    assert job.inputs["models"].path == "azureml:test-models:1"
    assert job.inputs["models"].mode == "ro_mount"


def test_resolve_models_ref_registers_custom_model_asset_when_requested() -> None:
    argv = [
        "register_and_submit.py",
        "--compute",
        "wannd40spot",
        "--models-asset-kind",
        "model",
        "--clip-text-encode-prompt",
        "camera drifts from the first frame into the last frame",
        "--start-image-url",
        "https://example.invalid/start.png",
        "--end-image-url",
        "https://example.invalid/end.png",
    ]
    with patch.object(sys, "argv", argv):
        args = register_and_submit.parse_args()

    fake_model = type(
        "FakeModel",
        (),
        {
            "name": "comfyui-ltx-models",
            "version": "1",
            "id": "/subscriptions/test/resourceGroups/test/providers/Microsoft.MachineLearningServices/workspaces/test/models/comfyui-ltx-models/versions/1",
        },
    )()

    with patch.object(register_and_submit, "register_models_model", return_value=fake_model) as register_model:
        models_ref, models_info = register_and_submit.resolve_models_ref(object(), args, Path.cwd())

    register_model.assert_called_once()
    assert models_ref == "azureml:comfyui-ltx-models:1"
    assert models_info["asset_kind"] == "model"
    assert models_info["name"] == "comfyui-ltx-models"
    assert models_info["version"] == "1"


def test_web_submit_uses_ltx_prompt_label() -> None:
    argv = [
        "web_submit.py",
        "--compute",
        "wannd40spot",
    ]
    with patch.object(sys, "argv", argv):
        settings = web_submit.resolve_settings(web_submit.parse_args())

    assert settings.profiles["ltx"].prompt_label == "CLIP Text Encode (Prompt)"
    assert settings.profiles["ltx_i2v"].prompt_label == "CLIP Text Encode (Prompt)"
    assert settings.profiles["wan"].prompt_label == "Prompt"
    assert settings.profiles["minimax_h3"].prompt_label == "Prompt (include audio direction)"
    assert "CLIP Text Encode (Prompt)" in web_submit.page_html(settings)
    assert "MiniMax H3" in web_submit.page_html(settings)


def test_web_submit_uses_custom_model_asset_for_ltx_profile() -> None:
    argv = [
        "web_submit.py",
        "--compute",
        "wannd40spot",
        "--ltx-models-path",
        "azureml:comfyui-ltx-workflow-models:20260605060000",
        "--ltx-models-asset-kind",
        "model",
    ]
    with patch.object(sys, "argv", argv):
        settings = web_submit.resolve_settings(web_submit.parse_args())

    profile = settings.profiles["ltx"]
    submit_args = web_submit.build_submission_args(
        settings,
        profile,
        prompt="camera drifts from the first frame into the last frame",
        negative_prompt=profile.negative_prompt,
        duration_seconds=profile.duration_seconds,
        uploaded_images={
            "start_image": {
                "url": "https://example.invalid/start.png",
                "filename": "start.png",
            },
            "end_image": {
                "url": "https://example.invalid/end.png",
                "filename": "end.png",
            },
        },
    )

    assert profile.models_path == "azureml:comfyui-ltx-workflow-models:20260605060000"
    assert profile.models_asset_kind == "model"
    assert submit_args.models_path == "azureml:comfyui-ltx-workflow-models:20260605060000"
    assert submit_args.models_asset_kind == "model"
