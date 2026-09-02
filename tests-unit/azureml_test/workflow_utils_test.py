import json
from pathlib import Path
from types import SimpleNamespace

from azureml import workflow_profiles, workflow_utils


def _editor_node_by_id(workflow: dict, node_id: str) -> dict:
    for node in workflow["nodes"]:
        if str(node.get("id")) == node_id:
            return node
    raise KeyError(node_id)


def test_minimax_h3_api_workflow_is_minimal_and_patchable() -> None:
    workflow_path = Path("azureml/workflows/image_to_video_minimax_h3_api.json")
    payload = workflow_utils.load_workflow_payload(workflow_path)
    args = SimpleNamespace(
        positive_prompt="A slow orbit; audio: gentle rain",
        negative_prompt=None,
        seed=1234,
        steps=12,
        cfg=None,
        sampler_name="res_multistep",
        scheduler="simple",
        denoise=0.9,
        width=608,
        height=352,
        length=39,
        batch_size=1,
        fps=24.0,
        filename_prefix="video/test_h3",
        input_image_url="https://example.invalid/input.png",
        start_image_url=None,
        end_image_url=None,
    )

    assert workflow_utils.workflow_is_api_prompt(payload)
    assert len(payload) == 15
    assert workflow_utils.collect_required_model_references(payload) == {
        workflow_utils.ModelReference("diffusion_models", "minimax_h3_fl2va_pruned_fp8_scaled.safetensors"),
        workflow_utils.ModelReference("text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
        workflow_utils.ModelReference("vae", "minimax_h3_video_vae_fp16.safetensors"),
        workflow_utils.ModelReference("vae", "minimax_h3_audio_vae_fp32.safetensors"),
    }

    workflow_utils.patch_prompt(payload, args)

    assert payload["6"]["inputs"]["prompt"] == args.positive_prompt
    assert payload["6"]["inputs"]["width"] == 608
    assert payload["6"]["inputs"]["height"] == 352
    assert payload["6"]["inputs"]["length"] == 39
    assert payload["7"]["inputs"]["noise_seed"] == 1234
    assert payload["10"]["inputs"]["steps"] == 12
    assert payload["10"]["inputs"]["denoise"] == 0.9
    assert payload["14"]["inputs"]["fps"] == 24.0
    assert payload["15"]["inputs"]["filename_prefix"] == "video/test_h3"


def test_minimax_h3_duration_snaps_to_supported_frame_grid() -> None:
    profile = workflow_profiles.get_profile("minimax_h3")

    assert workflow_profiles.duration_seconds_to_length(profile, 2.0) == 56
    assert workflow_profiles.duration_seconds_to_length(profile, 5.0) == 124
    assert workflow_profiles.duration_seconds_to_length(profile, 10.0) == 243
    assert profile.duration_step_seconds == 0.5


def test_prepare_minimax_h3_input_image_updates_connected_first_frame(monkeypatch, tmp_path: Path) -> None:
    downloads: list[tuple[str, Path]] = []
    monkeypatch.setattr(
        workflow_utils,
        "download_file",
        lambda url, destination: downloads.append((url, destination)),
    )
    prompt = workflow_utils.load_workflow_payload(
        Path("azureml/workflows/image_to_video_minimax_h3_api.json")
    )
    args = SimpleNamespace(
        input_image_url="https://example.invalid/uploaded-photo.png",
        input_image_filename="uploaded-photo.png",
        start_image_url=None,
        end_image_url=None,
    )

    workflow_utils.prepare_input_images(prompt, args, tmp_path)

    assert prompt["6"]["inputs"]["first_frame"] == ["1", 0]
    assert prompt["1"]["inputs"]["image"] == "uploaded-photo.png"
    assert downloads == [
        (
            "https://example.invalid/uploaded-photo.png",
            tmp_path / "uploaded-photo.png",
        )
    ]


def test_prepare_minimax_h3_input_image_rejects_disconnected_first_frame(tmp_path: Path) -> None:
    prompt = workflow_utils.load_workflow_payload(
        Path("azureml/workflows/image_to_video_minimax_h3_api.json")
    )
    prompt["6"]["inputs"].pop("first_frame")
    args = SimpleNamespace(
        input_image_url="https://example.invalid/uploaded-photo.png",
        input_image_filename="uploaded-photo.png",
        start_image_url=None,
        end_image_url=None,
    )

    try:
        workflow_utils.prepare_input_images(prompt, args, tmp_path)
    except ValueError as exc:
        assert "MiniMax H3 first_frame input" in str(exc)
    else:
        raise AssertionError("Expected a disconnected MiniMax H3 first frame to be rejected")


def test_minimax_h3_manifest_matches_workflow_model_references() -> None:
    workflow = workflow_utils.load_workflow_payload(
        Path("azureml/workflows/image_to_video_minimax_h3_api.json")
    )
    manifest = json.loads(
        Path("azureml/minimax_h3_model_manifest.json").read_text(encoding="utf-8")
    )

    workflow_models = {
        (reference.folder_name, reference.filename)
        for reference in workflow_utils.collect_required_model_references(workflow)
    }
    manifest_models = {
        (entry["folder_name"], entry["filename"])
        for entry in manifest
    }

    assert manifest_models == workflow_models
    assert all(
        entry["url"].endswith(f'/{entry["folder_name"]}/{entry["filename"]}')
        for entry in manifest
    )


def test_load_workflow_payload_materializes_blueprint_image_inputs() -> None:
    payload = workflow_utils.load_workflow_payload(
        Path("src/blueprints/First-Last-Frame to Video (LTX-2.3).json")
    )

    assert workflow_utils.workflow_is_editor_graph(payload)

    load_nodes = [
        node
        for node in payload["nodes"]
        if (node.get("type") or node.get("properties", {}).get("Node name for S&R")) == "LoadImage"
    ]
    assert [node["widgets_values"][0] for node in load_nodes] == [
        "first_frame.png",
        "last_frame.png",
    ]
    assert payload["_azureml_blueprint"]["duration"]["target_node_id"] == "198"
    assert payload["_azureml_blueprint"]["fps"]["target_node_id"] == "205"


def test_load_workflow_payload_materializes_single_blueprint_image_input() -> None:
    payload = workflow_utils.load_workflow_payload(
        Path("src/blueprints/Image to Video (LTX-2.3).json")
    )

    assert workflow_utils.workflow_is_editor_graph(payload)

    load_nodes = [
        node
        for node in payload["nodes"]
        if (node.get("type") or node.get("properties", {}).get("Node name for S&R")) == "LoadImage"
    ]
    assert [node["widgets_values"][0] for node in load_nodes] == ["first_frame.png"]
    assert payload["_azureml_blueprint"]["duration"]["target_node_id"] == "301"
    assert payload["_azureml_blueprint"]["fps"]["target_node_id"] == "285"


def test_patch_editor_workflow_inputs_updates_blueprint_proxy_widgets() -> None:
    payload = workflow_utils.load_workflow_payload(
        Path("src/blueprints/First-Last-Frame to Video (LTX-2.3).json")
    )
    args = SimpleNamespace(
        positive_prompt="camera tracks from the first frame into the second",
        width=640,
        height=360,
        duration_seconds=6.0,
        fps=12.0,
        seed=1234,
    )

    workflow_utils.patch_editor_workflow_inputs(payload, args)

    assert _editor_node_by_id(payload, "222")["widgets_values"][0] == args.positive_prompt
    assert _editor_node_by_id(payload, "215")["widgets_values"][0] == 640
    assert _editor_node_by_id(payload, "216")["widgets_values"][0] == 360
    assert _editor_node_by_id(payload, "198")["widgets_values"][0] == 6
    assert _editor_node_by_id(payload, "205")["widgets_values"][0] == 12
    assert _editor_node_by_id(payload, "196")["widgets_values"][0] == 1234


def test_convert_editor_workflow_inlines_unsupported_constant_sources() -> None:
    workflow = {
        "nodes": [
            {
                "id": "1",
                "type": "PrimitiveNode",
                "widgets_values": ["ltx-2-19b-dev.safetensors", "fixed", ""],
                "inputs": [],
                "outputs": [
                    {"name": "COMBO", "links": [11]},
                ],
            },
            {
                "id": "2",
                "type": "CheckpointLoaderSimple",
                "inputs": [
                    {"name": "ckpt_name", "link": 11, "widget": {"name": "ckpt_name"}},
                ],
                "outputs": [],
                "widgets_values": ["old.safetensors"],
            },
            {
                "id": "3",
                "type": "INTConstant",
                "widgets_values": [121],
                "inputs": [
                    {"name": "value", "widget": {"name": "value"}},
                ],
                "outputs": [
                    {"name": "value", "links": [12]},
                ],
            },
            {
                "id": "4",
                "type": "PrimitiveInt",
                "inputs": [
                    {"name": "value", "link": 12, "widget": {"name": "value"}},
                ],
                "outputs": [],
                "widgets_values": [149, "fixed"],
            },
            {
                "id": "5",
                "type": "FloatConstant",
                "widgets_values": [1.0],
                "inputs": [
                    {"name": "value", "widget": {"name": "value"}},
                ],
                "outputs": [
                    {"name": "value", "links": [13]},
                ],
            },
            {
                "id": "6",
                "type": "CustomSink",
                "inputs": [
                    {"name": "first_strength", "link": 13, "widget": {"name": "first_strength"}},
                ],
                "outputs": [],
                "widgets_values": [0.5],
            },
        ],
        "links": [
            [11, 1, 0, 2, 0, "COMBO"],
            [12, 3, 0, 4, 0, "INT"],
            [13, 5, 0, 6, 0, "FLOAT"],
        ],
    }
    object_info = {
        "CheckpointLoaderSimple": {},
        "PrimitiveInt": {},
        "CustomSink": {},
    }

    prompt = workflow_utils.convert_editor_workflow_to_prompt(
        workflow,
        object_info,
        reachable_only=False,
    )

    assert prompt["2"]["inputs"]["ckpt_name"] == "ltx-2-19b-dev.safetensors"
    assert prompt["4"]["inputs"]["value"] == 121
    assert prompt["6"]["inputs"]["first_strength"] == 1.0


def test_convert_editor_workflow_preserves_hidden_widget_only_inputs() -> None:
    workflow = {
        "nodes": [
            {
                "id": "200",
                "type": "LTXAVTextEncoderLoader",
                "inputs": [
                    {"name": "text_encoder", "widget": {"name": "text_encoder"}},
                    {"name": "ckpt_name", "widget": {"name": "ckpt_name"}},
                ],
                "outputs": [],
                "widgets_values": [
                    "gemma_3_12B_it.safetensors",
                    "ltx-2-19b-dev.safetensors",
                    "default",
                ],
            },
        ],
        "links": [],
    }
    object_info = {
        "LTXAVTextEncoderLoader": {
            "input_order": {
                "required": ["text_encoder", "ckpt_name", "device"],
            },
            "input": {
                "required": {
                    "text_encoder": ["COMBO", {}],
                    "ckpt_name": ["COMBO", {}],
                    "device": ["COMBO", {}],
                },
            },
        },
    }

    prompt = workflow_utils.convert_editor_workflow_to_prompt(
        workflow,
        object_info,
        reachable_only=False,
    )

    assert prompt["200"]["inputs"]["text_encoder"] == "gemma_3_12B_it.safetensors"
    assert prompt["200"]["inputs"]["ckpt_name"] == "ltx-2-19b-dev.safetensors"
    assert prompt["200"]["inputs"]["device"] == "default"


def test_convert_editor_workflow_preserves_editor_widget_order_with_links_and_optional_inputs() -> None:
    workflow = {
        "nodes": [
            {
                "id": "190",
                "type": "SourceImage",
                "outputs": [{"name": "IMAGE", "links": [410]}],
            },
            {
                "id": "98",
                "type": "SourceImage",
                "outputs": [{"name": "IMAGE", "links": [502]}],
            },
            {
                "id": "111",
                "type": "SourceInt",
                "outputs": [{"name": "INT", "links": [503]}],
            },
            {
                "id": "112",
                "type": "SourceInt",
                "outputs": [{"name": "INT", "links": [504]}],
            },
            {
                "id": "192",
                "type": "ImageScaleBy",
                "inputs": [
                    {"name": "image", "link": 410},
                    {"name": "upscale_method", "widget": {"name": "upscale_method"}},
                    {"name": "scale_by", "widget": {"name": "scale_by"}},
                ],
                "widgets_values": ["lanczos", 0.5],
                "outputs": [],
            },
            {
                "id": "250",
                "type": "ImageResizeKJv2",
                "inputs": [
                    {"name": "image", "link": 502},
                    {"name": "mask"},
                    {"name": "width", "link": 503, "widget": {"name": "width"}},
                    {"name": "height", "link": 504, "widget": {"name": "height"}},
                    {"name": "upscale_method", "widget": {"name": "upscale_method"}},
                    {"name": "keep_proportion", "widget": {"name": "keep_proportion"}},
                    {"name": "pad_color", "widget": {"name": "pad_color"}},
                    {"name": "crop_position", "widget": {"name": "crop_position"}},
                    {"name": "divisible_by", "widget": {"name": "divisible_by"}},
                    {"name": "device", "widget": {"name": "device"}},
                ],
                "widgets_values": [
                    512,
                    512,
                    "nearest-exact",
                    "crop",
                    "0, 0, 0",
                    "center",
                    0,
                    "cpu",
                ],
                "outputs": [],
            },
        ],
        "links": [
            [410, 190, 0, 192, 0, "IMAGE"],
            [502, 98, 0, 250, 0, "IMAGE"],
            [503, 111, 0, 250, 2, "INT"],
            [504, 112, 0, 250, 3, "INT"],
        ],
    }
    object_info = {
        "ImageScaleBy": {
            "input_order": {"required": ["image", "upscale_method", "scale_by"]},
            "input": {
                "required": {
                    "image": ["IMAGE", {}],
                    "upscale_method": [["nearest-exact", "bilinear", "area", "bicubic", "lanczos"], {}],
                    "scale_by": ["FLOAT", {}],
                }
            },
        },
        "ImageResizeKJv2": {
            "input_order": {
                "required": [
                    "image",
                    "mask",
                    "width",
                    "height",
                    "upscale_method",
                    "keep_proportion",
                    "pad_color",
                    "crop_position",
                    "divisible_by",
                    "device",
                ]
            },
            "input": {
                "required": {
                    "image": ["IMAGE", {}],
                    "mask": ["MASK", {}],
                    "width": ["INT", {}],
                    "height": ["INT", {}],
                    "upscale_method": [["nearest-exact", "bilinear", "area", "bicubic", "lanczos"], {}],
                    "keep_proportion": [["stretch", "resize", "pad", "pad_edge", "pad_edge_pixel", "crop", "pillarbox_blur", "total_pixels"], {}],
                    "pad_color": ["STRING", {}],
                    "crop_position": [["center", "top", "bottom", "left", "right"], {}],
                    "divisible_by": ["INT", {}],
                    "device": [["cpu"], {}],
                }
            },
        },
        "SourceImage": {},
        "SourceInt": {},
    }

    prompt = workflow_utils.convert_editor_workflow_to_prompt(
        workflow,
        object_info,
        reachable_only=False,
    )

    assert prompt["192"]["inputs"]["upscale_method"] == "lanczos"
    assert prompt["192"]["inputs"]["scale_by"] == 0.5
    assert prompt["250"]["inputs"]["width"] == ["111", 0]
    assert prompt["250"]["inputs"]["height"] == ["112", 0]
    assert prompt["250"]["inputs"]["upscale_method"] == "nearest-exact"
    assert prompt["250"]["inputs"]["keep_proportion"] == "crop"
    assert prompt["250"]["inputs"]["pad_color"] == "0, 0, 0"
    assert prompt["250"]["inputs"]["crop_position"] == "center"
    assert prompt["250"]["inputs"]["divisible_by"] == 0
    assert prompt["250"]["inputs"]["device"] == "cpu"


def test_prepare_editor_workflow_disconnects_middle_frames_when_not_provided() -> None:
    payload = {
        "nodes": [
            {
                "id": "1",
                "type": "LTXVFirstLastFrameControl_TTP",
                "inputs": [
                    {"name": "first_image", "link": 11},
                    {"name": "middle_frames", "link": 99},
                ],
            },
            {
                "id": "2",
                "type": "LTXVMiddleFrame_TTP",
                "inputs": [
                    {"name": "image", "link": 10},
                ],
            },
        ],
    }
    args = SimpleNamespace(
        middle_image_url=None,
        positive_prompt=None,
        width=None,
        height=None,
        duration_seconds=None,
        fps=None,
        seed=None,
    )

    workflow_utils.prepare_editor_workflow(payload, args)

    node = _editor_node_by_id(payload, "1")
    assert node["inputs"][1]["link"] is None


def test_patch_prompt_updates_vhs_video_combine_defaults() -> None:
    prompt = {
        "1": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "filename_prefix": "old-prefix",
                "frame_rate": 24.0,
            },
        },
    }
    args = SimpleNamespace(
        seed=None,
        steps=None,
        cfg=None,
        sampler_name=None,
        scheduler=None,
        denoise=None,
        width=None,
        height=None,
        length=None,
        batch_size=None,
        fps=12.0,
        filename_prefix="video/ComfyUI",
        positive_prompt=None,
        negative_prompt=None,
        input_image_url=None,
        start_image_url=None,
        end_image_url=None,
    )

    workflow_utils.patch_prompt(prompt, args)

    assert prompt["1"]["inputs"]["filename_prefix"] == "video/ComfyUI"
    assert prompt["1"]["inputs"]["frame_rate"] == 12.0


def test_prepare_input_images_maps_start_end_by_add_guide(monkeypatch, tmp_path: Path) -> None:
    downloads: list[tuple[str, str]] = []
    monkeypatch.setattr(
        workflow_utils,
        "download_file",
        lambda url, destination: downloads.append((url, destination.name)),
    )
    prompt = {
        "1": {
            "class_type": "LoadImage",
            "inputs": {
                "image": "first_frame.png",
            },
        },
        "2": {
            "class_type": "LoadImage",
            "inputs": {
                "image": "last_frame.png",
            },
        },
        "10": {
            "class_type": "LTXVAddGuide",
            "inputs": {
                "image": ["1", 0],
                "frame_idx": 0,
            },
        },
        "11": {
            "class_type": "LTXVAddGuide",
            "inputs": {
                "image": ["2", 0],
                "frame_idx": -1,
            },
        },
    }
    args = SimpleNamespace(
        start_image_url="https://example.invalid/start.png",
        start_image_filename="start.png",
        end_image_url="https://example.invalid/end.png",
        end_image_filename="end.png",
        input_image_url=None,
    )

    workflow_utils.prepare_input_images(prompt, args, tmp_path)

    assert prompt["1"]["inputs"]["image"] == "start.png"
    assert prompt["2"]["inputs"]["image"] == "end.png"
    assert downloads == [
        ("https://example.invalid/start.png", "start.png"),
        ("https://example.invalid/end.png", "end.png"),
    ]


def test_prepare_input_images_maps_start_end_by_first_last_control(monkeypatch, tmp_path: Path) -> None:
    downloads: list[tuple[str, str]] = []
    monkeypatch.setattr(
        workflow_utils,
        "download_file",
        lambda url, destination: downloads.append((url, destination.name)),
    )
    prompt = {
        "1": {
            "class_type": "LoadImage",
            "inputs": {
                "image": "first_input.png",
            },
        },
        "2": {
            "class_type": "LoadImage",
            "inputs": {
                "image": "last_input.png",
            },
        },
        "3": {
            "class_type": "LTXVFirstLastFrameControl_TTP",
            "inputs": {
                "first_image": ["1", 0],
                "last_image": ["2", 0],
            },
        },
    }
    args = SimpleNamespace(
        start_image_url="https://example.invalid/start.png",
        start_image_filename=None,
        end_image_url="https://example.invalid/end.png",
        end_image_filename=None,
        input_image_url=None,
    )

    workflow_utils.prepare_input_images(prompt, args, tmp_path)

    assert prompt["1"]["inputs"]["image"] == "first_input.png"
    assert prompt["2"]["inputs"]["image"] == "last_input.png"
    assert downloads == [
        ("https://example.invalid/start.png", "first_input.png"),
        ("https://example.invalid/end.png", "last_input.png"),
    ]
