import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from azureml import register_and_submit, web_submit


def test_gallery_capacity_includes_previous_successful_generations() -> None:
    assert web_submit.GALLERY_LIMIT >= 50
    assert web_submit.GALLERY_SCAN_LIMIT >= web_submit.GALLERY_LIMIT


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
    assert '<option value="minimax_h3">MiniMax H3</option>' in web_submit.page_html(settings)
    assert "Job type" in web_submit.page_html(settings)
    assert settings.upload_storage_account == settings.storage_account
    assert settings.upload_storage_container == settings.storage_container


def test_web_submit_uses_dedicated_upload_storage(tmp_path: Path) -> None:
    argv = [
        "web_submit.py",
        "--compute",
        "wannd40spotpe",
        "--upload-storage-account",
        "webinputstorage",
        "--upload-storage-container",
        "web-inputs",
    ]
    with patch.object(sys, "argv", argv):
        settings = web_submit.resolve_settings(web_submit.parse_args())

    local_path = tmp_path / "input.png"
    local_path.write_bytes(b"test image bytes")
    blob_service = MagicMock()
    blob_service.get_user_delegation_key.return_value = object()

    with (
        patch.object(web_submit, "make_blob_service_client", return_value=blob_service) as make_client,
        patch.object(web_submit, "make_signed_blob_url", return_value="https://signed.invalid/input.png") as sign,
    ):
        result = web_submit.upload_blob(local_path, "uploads/input.png", settings)

    assert result == "https://signed.invalid/input.png"
    make_client.assert_called_once_with(settings, account_name="webinputstorage")
    blob_service.get_blob_client.assert_called_once_with(
        container="web-inputs",
        blob="uploads/input.png",
    )
    sign.assert_called_once()
    assert sign.call_args.kwargs["account_name"] == "webinputstorage"
    assert sign.call_args.kwargs["container_name"] == "web-inputs"


def test_web_submit_routes_new_outputs_to_gallery_datastore() -> None:
    argv = [
        "web_submit.py",
        "--compute",
        "wannd40spotpe",
        "--gallery-storage-account",
        "webstorage",
        "--gallery-storage-container",
        "web-assets",
        "--gallery-output-datastore",
        "webgallery",
        "--gallery-output-prefix",
        "video-library",
    ]
    with patch.object(sys, "argv", argv):
        settings = web_submit.resolve_settings(web_submit.parse_args())

    profile = settings.profiles["wan"]
    submit_args = web_submit.build_submission_args(
        settings,
        profile,
        prompt="camera circles the subject",
        negative_prompt="",
        duration_seconds=profile.duration_seconds,
        uploaded_images={},
    )

    assert settings.gallery_storage_account == "webstorage"
    assert settings.gallery_storage_container == "web-assets"
    assert submit_args.generated_output_path == (
        f"azureml://datastores/webgallery/paths/video-library/{submit_args.version}/"
    )


def test_gallery_reads_configured_store_and_custom_output_prefix() -> None:
    argv = [
        "web_submit.py",
        "--compute",
        "wannd40spotpe",
        "--gallery-storage-account",
        "webstorage",
        "--gallery-storage-container",
        "web-assets",
    ]
    with patch.object(sys, "argv", argv):
        settings = web_submit.resolve_settings(web_submit.parse_args())

    job = SimpleNamespace(
        name="completed-job",
        status="Completed",
        experiment_name="comfyui-wan",
        display_name="comfyui-wan-video-1",
        outputs={
            "generated": {
                "path": "azureml://datastores/webgallery/paths/video-library/20260901/"
            }
        },
        _job_inputs={},
        _services={},
        creation_context=SimpleNamespace(created_at=None, created_by="tester"),
    )
    video_blob = SimpleNamespace(
        name="video-library/20260901/video/output.mp4",
        size=1024,
    )
    ml_client = MagicMock()
    ml_client.jobs.list.return_value = [job]
    blob_service = MagicMock()
    blob_service.get_container_client.return_value.list_blobs.return_value = [video_blob]

    with (
        patch.object(web_submit, "workspace_ml_client", return_value=ml_client),
        patch.object(web_submit, "make_blob_service_client", return_value=blob_service) as make_client,
    ):
        payload = web_submit.build_gallery_source_payload(settings)

    make_client.assert_called_once_with(settings, account_name="webstorage")
    blob_service.get_container_client.assert_called_once_with("web-assets")
    blob_service.get_container_client.return_value.list_blobs.assert_called_once_with(
        name_starts_with="video-library/20260901/"
    )
    assert payload["count"] == 1
    assert payload["items"][0]["video_filename"] == "output.mp4"


def test_gallery_signs_assets_without_contacting_workspace_storage() -> None:
    argv = [
        "web_submit.py",
        "--compute",
        "wannd40spotpe",
        "--upload-storage-account",
        "webstorage",
        "--upload-storage-container",
        "web-assets",
        "--gallery-storage-account",
        "webstorage",
        "--gallery-storage-container",
        "web-assets",
    ]
    with patch.object(sys, "argv", argv):
        settings = web_submit.resolve_settings(web_submit.parse_args())

    source_payload = {
        "items": [
            {
                "video_blob_name": "video-library/run/video.mp4",
                "poster_blob_name": None,
                "images": [
                    {
                        "url": "https://sc1mlworkspace1687429816.blob.core.windows.net/old/input.png?sig=old",
                        "blob_name": None,
                        "blob_account": None,
                        "blob_container": None,
                    }
                ],
            }
        ],
        "count": 1,
        "generated_at": "2026-09-01T00:00:00+00:00",
        "scanned_jobs": 1,
    }
    blob_service = MagicMock()
    blob_service.get_user_delegation_key.return_value = object()

    with (
        patch.object(web_submit, "make_blob_service_client", return_value=blob_service) as make_client,
        patch.object(web_submit, "make_signed_blob_url", return_value="https://signed.invalid/video.mp4"),
    ):
        payload = web_submit.build_gallery_payload(settings, source_payload)

    make_client.assert_called_once_with(settings, account_name="webstorage")
    assert payload["items"][0]["video_url"] == "https://signed.invalid/video.mp4"
    assert payload["items"][0]["images"][0]["url"].startswith(
        "https://sc1mlworkspace1687429816.blob.core.windows.net/"
    )


def test_web_submit_builds_minimax_h3_bootstrap_job() -> None:
    argv = [
        "web_submit.py",
        "--compute",
        "wannd40spotpe",
        "--minimax_h3-environment-id",
        "azureml:comfyui-ltx-cu128:20260521201834",
    ]
    with patch.object(sys, "argv", argv):
        settings = web_submit.resolve_settings(web_submit.parse_args())

    profile = settings.profiles["minimax_h3"]
    submit_args = web_submit.build_submission_args(
        settings,
        profile,
        prompt="the subject turns toward camera; audio: soft wind",
        negative_prompt="",
        duration_seconds=10.0,
        uploaded_images={
            "input_image": {
                "url": "https://example.invalid/input.png?sig=test",
                "filename": "input.png",
            },
        },
    )

    job = web_submit.build_minimax_h3_job(submit_args)
    serialized_job = job._to_dict()

    assert job.environment == "azureml:comfyui-ltx-cu128:20260521201834"
    assert job.compute == "wannd40spotpe"
    assert serialized_job["inputs"]["positive_prompt"] == "the subject turns toward camera; audio: soft wind"
    assert serialized_job["inputs"]["duration_seconds"] == 10.0
    assert serialized_job["inputs"]["length"] == 243
    assert serialized_job["inputs"]["input_image_filename"] == "input.png"
    assert "models" not in serialized_job["inputs"]
    assert "hf download Comfy-Org/MiniMax-H3" in job.command
    assert web_submit.MINIMAX_H3_COMFY_REVISION in job.command
    assert "--lowvram" in web_submit.MINIMAX_H3_LAUNCHER
    assert "--disable-smart-memory" in web_submit.MINIMAX_H3_LAUNCHER
    assert "--reserve-vram" in web_submit.MINIMAX_H3_LAUNCHER
    assert '--positive-prompt "${{inputs.positive_prompt}}"' in job.command
    assert '--duration-seconds "${{inputs.duration_seconds}}"' in job.command
    assert '--length "${{inputs.length}}"' in job.command
    assert '--input-image-url "${{inputs.input_image_url}}"' in job.command
    assert '--input-image-filename "${{inputs.input_image_filename}}"' in job.command
    assert "--run-timeout 14400" in job.command


def test_web_submit_routes_minimax_h3_to_bootstrap_submission() -> None:
    submit_args = type("SubmitArgs", (), {"profile": "minimax_h3"})()
    expected = {"profile": "minimax_h3", "job": {"name": "test-job"}}

    with patch.object(web_submit, "submit_minimax_h3_job", return_value=expected) as submit_h3:
        result = web_submit.submit_job(submit_args)

    assert result == expected
    submit_h3.assert_called_once_with(submit_args)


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
