#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

try:
    from .aml_project_layout import app_root as resolve_app_root
    from .aml_project_layout import project_root as resolve_project_root
    from . import workflow_utils
except ImportError:
    from aml_project_layout import app_root as resolve_app_root
    from aml_project_layout import project_root as resolve_project_root
    import workflow_utils


LTX_MODEL_URLS = {
    workflow_utils.ModelReference(
        "checkpoints",
        "ltx-2.3-22b-dev.safetensors",
    ): "https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-22b-dev.safetensors",
    workflow_utils.ModelReference(
        "checkpoints",
        "ltx-2.3-22b-dev-fp8.safetensors",
    ): "https://huggingface.co/Lightricks/LTX-2.3-fp8/resolve/main/ltx-2.3-22b-dev-fp8.safetensors",
    workflow_utils.ModelReference(
        "loras",
        "ltxv/ltx2/ltx-2.3-22b-distilled-lora-384-1.1.safetensors",
    ): "https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-22b-distilled-lora-384-1.1.safetensors",
    workflow_utils.ModelReference(
        "loras",
        "ltx-2.3-22b-distilled-lora-384.safetensors",
    ): "https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-22b-distilled-lora-384.safetensors",
    workflow_utils.ModelReference(
        "latent_upscale_models",
        "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
    ): "https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
    workflow_utils.ModelReference(
        "text_encoders",
        "comfy_gemma_3_12B_it.safetensors",
    ): (
        "https://huggingface.co/Comfy-Org/ltx-2/resolve/main/"
        "split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors"
    ),
    workflow_utils.ModelReference(
        "text_encoders",
        "gemma_3_12B_it_fp4_mixed.safetensors",
    ): (
        "https://huggingface.co/Comfy-Org/ltx-2/resolve/main/"
        "split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--enable-custom-nodes", action="store_true")
    parser.add_argument("--startup-timeout", default="900")
    parser.add_argument("--run-timeout", default="7200")
    parser.add_argument("--positive-prompt", default=None)
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--seed", default=None)
    parser.add_argument("--steps", default=None)
    parser.add_argument("--cfg", default=None)
    parser.add_argument("--sampler-name", default=None)
    parser.add_argument("--scheduler", default=None)
    parser.add_argument("--denoise", default=None)
    parser.add_argument("--width", default=None)
    parser.add_argument("--height", default=None)
    parser.add_argument("--length", default=None)
    parser.add_argument("--batch-size", default=None)
    parser.add_argument("--fps", default=None)
    parser.add_argument("--filename-prefix", default=None)
    parser.add_argument("--input-image-url", default=None)
    parser.add_argument("--input-image-filename", default=None)
    return parser.parse_args()


def resolve_workflow_path(project_root: Path, workflow_arg: str) -> Path:
    workflow_path = Path(workflow_arg)
    if not workflow_path.is_absolute():
        workflow_path = project_root / workflow_path
    return workflow_path.resolve()


def copy_configs(source_root: Path, models_dir: Path) -> None:
    source = source_root / "models" / "configs"
    if not source.is_dir():
        return
    destination = models_dir / "configs"
    destination.mkdir(parents=True, exist_ok=True)
    for config_path in sorted(source.glob("*.yaml")):
        shutil.copy2(config_path, destination / config_path.name)


def download_file(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(destination.suffix + ".part")
    if temp_path.exists():
        temp_path.unlink()
    with urllib.request.urlopen(url) as response, temp_path.open("wb") as output:
        shutil.copyfileobj(response, output, length=16 * 1024 * 1024)
    temp_path.replace(destination)


def stage_required_models(workflow_path: Path, models_dir: Path) -> None:
    payload = workflow_utils.load_workflow_payload(workflow_path)
    model_refs = workflow_utils.collect_required_model_references(payload)
    if not model_refs:
        raise ValueError(f"Could not infer any required models from workflow {workflow_path}.")

    unknown_refs = sorted(
        (
            ref
            for ref in model_refs
            if ref not in LTX_MODEL_URLS
        ),
        key=lambda item: (item.folder_name, item.filename),
    )
    if unknown_refs:
        unknown_list = "\n".join(f"{ref.folder_name}:{ref.filename}" for ref in unknown_refs)
        raise ValueError("Missing download sources for workflow-required LTX models:\n" + unknown_list)

    for ref in sorted(model_refs, key=lambda item: (item.folder_name, item.filename)):
        destination = models_dir / ref.folder_name / ref.filename
        download_file(LTX_MODEL_URLS[ref], destination)


def stage_writable_models_dir(source_root: Path, mounted_models_dir: Path) -> Path:
    scratch_models_dir = Path("/tmp/ltx-models")
    scratch_models_dir.mkdir(parents=True, exist_ok=True)
    if mounted_models_dir.is_dir():
        shutil.copytree(mounted_models_dir, scratch_models_dir, dirs_exist_ok=True)
    copy_configs(source_root, scratch_models_dir)
    return scratch_models_dir


def append_if_value(command: list[str], flag: str, value: str | None) -> None:
    if value is None:
        return
    command.extend([flag, value])


def main() -> int:
    args = parse_args()
    project_root = resolve_project_root()
    source_root = resolve_app_root(project_root)
    workflow_path = resolve_workflow_path(project_root, args.workflow)
    mounted_models_dir = Path(args.models_dir).resolve()
    models_dir = stage_writable_models_dir(source_root, mounted_models_dir)

    stage_required_models(workflow_path, models_dir)

    command = [
        sys.executable,
        str(project_root / "azureml" / "run_workflow_job.py"),
        "--workflow",
        str(workflow_path),
        "--models-dir",
        str(models_dir),
        "--output-dir",
        args.output_dir,
        "--startup-timeout",
        args.startup_timeout,
        "--run-timeout",
        args.run_timeout,
    ]
    if args.enable_custom_nodes:
        command.append("--enable-custom-nodes")

    append_if_value(command, "--positive-prompt", args.positive_prompt)
    append_if_value(command, "--negative-prompt", args.negative_prompt)
    append_if_value(command, "--seed", args.seed)
    append_if_value(command, "--steps", args.steps)
    append_if_value(command, "--cfg", args.cfg)
    append_if_value(command, "--sampler-name", args.sampler_name)
    append_if_value(command, "--scheduler", args.scheduler)
    append_if_value(command, "--denoise", args.denoise)
    append_if_value(command, "--width", args.width)
    append_if_value(command, "--height", args.height)
    append_if_value(command, "--length", args.length)
    append_if_value(command, "--batch-size", args.batch_size)
    append_if_value(command, "--fps", args.fps)
    append_if_value(command, "--filename-prefix", args.filename_prefix)
    append_if_value(command, "--input-image-url", args.input_image_url)
    append_if_value(command, "--input-image-filename", args.input_image_filename)

    completed = subprocess.run(command, cwd=project_root, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
