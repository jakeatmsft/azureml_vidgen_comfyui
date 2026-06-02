#!/usr/bin/env python3

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shlex
import tempfile
from typing import Any

from azure.ai.ml import Input, MLClient, Output, command
from azure.ai.ml.entities import BuildContext, Data, Environment

try:
    from .credential import build_credential
    from .aml_project_layout import models_root as resolve_models_root
    from .aml_project_layout import project_root as resolve_project_root
    from . import defaults as aml_defaults
    from .workflow_profiles import PROFILES, WorkflowProfile, get_profile
    from .workflow_utils import load_workflow_payload, stage_models_package
except ImportError:
    from credential import build_credential
    from aml_project_layout import models_root as resolve_models_root
    from aml_project_layout import project_root as resolve_project_root
    import defaults as aml_defaults
    from workflow_profiles import PROFILES, WorkflowProfile, get_profile
    from workflow_utils import load_workflow_payload, stage_models_package


DEFAULT_SUBSCRIPTION_ID = aml_defaults.DEFAULT_SUBSCRIPTION_ID
DEFAULT_RESOURCE_GROUP = aml_defaults.DEFAULT_RESOURCE_GROUP
DEFAULT_WORKSPACE_NAME = aml_defaults.DEFAULT_WORKSPACE_NAME
DEFAULT_COMPUTE = aml_defaults.DEFAULT_COMPUTE
DEFAULT_PROFILE = aml_defaults.DEFAULT_PROFILE
DEFAULT_ENVIRONMENT_NAME = aml_defaults.DEFAULT_ENVIRONMENT_NAME
DEFAULT_MODELS_NAME = aml_defaults.DEFAULT_MODELS_NAME

COMPUTE_HELP = aml_defaults.COMPUTE_HELP
MISSING_COMPUTE_ERROR = aml_defaults.MISSING_COMPUTE_ERROR
normalize_compute_name = aml_defaults.normalize_compute_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subscription-id", default=DEFAULT_SUBSCRIPTION_ID)
    parser.add_argument("--resource-group", default=DEFAULT_RESOURCE_GROUP)
    parser.add_argument("--workspace-name", default=DEFAULT_WORKSPACE_NAME)
    parser.add_argument("--profile", default=DEFAULT_PROFILE, choices=sorted(PROFILES))
    parser.add_argument(
        "--compute",
        default=DEFAULT_COMPUTE,
        required=DEFAULT_COMPUTE is None,
        help=COMPUTE_HELP,
    )
    parser.add_argument("--environment-name", default=None)
    parser.add_argument("--models-name", default=None)
    parser.add_argument("--version", default=datetime.now().strftime("%Y%m%d%H%M%S"))
    parser.add_argument(
        "--code-path",
        default=None,
        help="Remote AzureML datastore URI to the uploaded repo folder. Mounted as a job input to avoid AML code staging.",
    )
    parser.add_argument(
        "--models-path",
        default=None,
        help="Remote AzureML datastore URI or azureml:<data>:<version> reference for the models input.",
    )
    parser.add_argument(
        "--environment-id",
        default=None,
        help="Existing AzureML environment reference to use directly. Skips environment registration.",
    )
    parser.add_argument(
        "--environment-image",
        default=None,
        help="Container image to register as this environment version instead of building from the local context.",
    )
    parser.add_argument(
        "--workflow",
        default=None,
        help="Repo-relative path to the workflow JSON. Supports API prompts and editor workflows.",
    )
    parser.add_argument(
        "--skip-data-upload",
        action="store_true",
        help="Reuse an existing data asset version instead of uploading the local models/ folder.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream the submitted job after creation.",
    )
    parser.add_argument(
        "--install-runtime-deps",
        action="store_true",
        help="Install azureml/context/requirements-azureml-runtime.txt at job start.",
    )
    parser.add_argument(
        "--positive-prompt",
        default="drone video of men working in factory along side robotic arms",
    )
    parser.add_argument(
        "--negative-prompt",
        default=None,
    )
    parser.add_argument("--seed", type=int, default=857413335685417)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--cfg", type=float, default=None)
    parser.add_argument("--sampler-name", default=None)
    parser.add_argument("--scheduler", default=None)
    parser.add_argument("--denoise", type=float, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--length", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--filename-prefix", default=None)
    parser.add_argument("--input-image-url", default=None)
    parser.add_argument("--input-image-filename", default=None)
    args = parser.parse_args()
    args.compute = normalize_compute_name(args.compute)
    if not args.compute:
        parser.error(MISSING_COMPUTE_ERROR)
    apply_profile_defaults(args)
    return args


def apply_profile_defaults(args: argparse.Namespace) -> None:
    profile = get_profile(args.profile)
    args.environment_name = args.environment_name or profile.environment_name
    args.models_name = args.models_name or profile.models_name
    args.workflow = args.workflow or profile.workflow
    args.negative_prompt = args.negative_prompt or profile.negative_prompt
    args.steps = profile.steps if args.steps is None else args.steps
    args.cfg = profile.cfg if args.cfg is None else args.cfg
    args.sampler_name = profile.sampler_name if args.sampler_name is None else args.sampler_name
    args.scheduler = profile.scheduler if args.scheduler is None else args.scheduler
    args.denoise = profile.denoise if args.denoise is None else args.denoise
    args.width = profile.width if args.width is None else args.width
    args.height = profile.height if args.height is None else args.height
    if args.length is None:
        args.length = default_profile_length(profile)
    args.batch_size = profile.batch_size if args.batch_size is None else args.batch_size
    args.fps = profile.fps if args.fps is None else args.fps
    args.filename_prefix = profile.filename_prefix if args.filename_prefix is None else args.filename_prefix


def default_profile_length(profile: WorkflowProfile) -> int:
    target_frames = max(1, round(profile.duration_seconds * profile.fps))
    remainder = (target_frames - 1) % profile.frame_quantum
    if remainder:
        target_frames += profile.frame_quantum - remainder
    return int(target_frames)


def resolved_profile(args: argparse.Namespace) -> WorkflowProfile:
    return get_profile(args.profile)


def repo_root() -> Path:
    return resolve_project_root()


def ml_client(args: argparse.Namespace) -> MLClient:
    return MLClient(
        credential=build_credential(),
        subscription_id=args.subscription_id,
        resource_group_name=args.resource_group,
        workspace_name=args.workspace_name,
    )


def register_environment(client: MLClient, args: argparse.Namespace, root: Path) -> Environment:
    profile = resolved_profile(args)
    if args.environment_image:
        env = Environment(
            name=args.environment_name,
            version=args.version,
            description=f"ComfyUI {profile.label} workflow environment built from a prebuilt container image.",
            image=args.environment_image,
        )
    else:
        env = Environment(
            name=args.environment_name,
            version=args.version,
            description=f"ComfyUI {profile.label} workflow environment built from the local repo.",
            build=BuildContext(
                path=str(root / "azureml" / "context"),
                dockerfile_path="Dockerfile",
            ),
        )
    return client.environments.create_or_update(env)


def register_models_data(client: MLClient, args: argparse.Namespace, root: Path) -> Data:
    profile = resolved_profile(args)
    models_dir = resolve_models_root(root)
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Could not find the local models directory at {models_dir}")

    workflow_path = Path(args.workflow)
    if not workflow_path.is_absolute():
        workflow_path = root / workflow_path
    workflow_payload = load_workflow_payload(workflow_path.resolve())

    with tempfile.TemporaryDirectory(prefix=f"aml-models-{profile.key}-") as temp_dir:
        staged_models_dir = Path(temp_dir) / "models"
        stage_models_package(models_dir, staged_models_dir, workflow_payload)
        data = Data(
            name=args.models_name,
            version=args.version,
            description=f"Minimal ComfyUI model package for the {profile.label} workflow.",
            path=str(staged_models_dir),
            type="uri_folder",
        )
        return client.data.create_or_update(data)


def build_job(
    args: argparse.Namespace,
    root: Path,
    *,
    environment_ref: str,
    models_ref: str,
    profile: WorkflowProfile,
):
    command_prefix = ""
    if args.install_runtime_deps:
        command_prefix = (
            "python -m pip install --upgrade pip setuptools wheel && "
            "python -m pip install -r azureml/context/requirements-azureml-runtime.txt && "
        )
    runner_script = "azureml/bootstrap_ltx_and_run.py" if profile.key == "ltx" else "azureml/run_workflow_job.py"
    workflow_arg = shlex.quote(args.workflow)
    runner_script_arg = shlex.quote(runner_script)
    inputs = {
        "models": Input(type="uri_folder", path=models_ref, mode="ro_mount"),
        "positive_prompt": args.positive_prompt,
        "negative_prompt": args.negative_prompt,
        "seed": args.seed,
        "steps": args.steps,
        "cfg": args.cfg,
        "sampler_name": args.sampler_name,
        "scheduler": args.scheduler,
        "denoise": args.denoise,
        "width": args.width,
        "height": args.height,
        "length": args.length,
        "batch_size": args.batch_size,
        "fps": args.fps,
        "filename_prefix": args.filename_prefix,
    }
    if args.input_image_url is not None:
        inputs["input_image_url"] = args.input_image_url
    if args.input_image_filename is not None:
        inputs["input_image_filename"] = args.input_image_filename

    runner_command = (
        command_prefix
        + f"python {runner_script_arg} "
        + f"--workflow {workflow_arg} "
        + "--models-dir ${{inputs.models}} "
        + "--output-dir ${{outputs.generated}} "
        + "--positive-prompt \"${{inputs.positive_prompt}}\" "
        + "--negative-prompt \"${{inputs.negative_prompt}}\" "
        + "--seed ${{inputs.seed}} "
        + "--steps ${{inputs.steps}} "
        + "--cfg ${{inputs.cfg}} "
        + "--sampler-name ${{inputs.sampler_name}} "
        + "--scheduler ${{inputs.scheduler}} "
        + "--denoise ${{inputs.denoise}} "
        + "--width ${{inputs.width}} "
        + "--height ${{inputs.height}} "
        + "--length ${{inputs.length}} "
        + "--batch-size ${{inputs.batch_size}} "
        + "--fps ${{inputs.fps}} "
        + "--filename-prefix \"${{inputs.filename_prefix}}\" "
        + "--startup-timeout 900 "
        + "--run-timeout 7200"
    )
    if profile.enable_custom_nodes:
        runner_command += " --enable-custom-nodes"
    if args.input_image_url is not None:
        runner_command += " --input-image-url \"${{inputs.input_image_url}}\""
    if args.input_image_filename is not None:
        runner_command += " --input-image-filename \"${{inputs.input_image_filename}}\""

    command_kwargs = {
        "command": runner_command,
        "inputs": inputs,
        "outputs": {
            "generated": Output(type="uri_folder", mode="rw_mount"),
        },
        "environment": environment_ref,
        "compute": args.compute,
        "experiment_name": profile.experiment_name,
        "display_name": f"{profile.display_name_prefix}{args.version}",
    }

    if args.code_path:
        inputs["repo"] = Input(type="uri_folder", path=args.code_path, mode="ro_mount")
        command_kwargs["command"] = f"cd \"${{inputs.repo}}\" && {runner_command}"
    else:
        command_kwargs["code"] = str(root)

    return command(**command_kwargs)


def summarize_asset(asset: Any) -> dict[str, Any]:
    return {
        "name": getattr(asset, "name", None),
        "version": getattr(asset, "version", None),
        "id": getattr(asset, "id", None),
    }


def resolve_environment_ref(client: MLClient, args: argparse.Namespace, root: Path) -> tuple[str, dict[str, Any]]:
    if args.environment_id:
        environment_ref = args.environment_id
        environment_info = {"id": environment_ref}
    else:
        environment = register_environment(client, args, root)
        environment_ref = environment.id or f"azureml:{args.environment_name}:{args.version}"
        environment_info = summarize_asset(environment)
    return environment_ref, environment_info


def resolve_models_ref(client: MLClient, args: argparse.Namespace, root: Path) -> tuple[str, dict[str, Any]]:
    if args.models_path:
        models_ref = args.models_path
        models_info = {"id": models_ref}
    elif args.skip_data_upload:
        models_ref = f"azureml:{args.models_name}:{args.version}"
        models_info = {
            "name": args.models_name,
            "version": args.version,
            "id": models_ref,
        }
    else:
        data = register_models_data(client, args, root)
        models_ref = data.id or f"azureml:{args.models_name}:{args.version}"
        models_info = summarize_asset(data)
    return models_ref, models_info


def create_job_submission(args: argparse.Namespace) -> tuple[MLClient, Any, dict[str, Any]]:
    root = repo_root()
    client = ml_client(args)
    profile = resolved_profile(args)
    environment_ref, environment_info = resolve_environment_ref(client, args, root)
    models_ref, models_info = resolve_models_ref(client, args, root)
    job = build_job(
        args,
        root,
        environment_ref=environment_ref,
        models_ref=models_ref,
        profile=profile,
    )
    created_job = client.jobs.create_or_update(job)
    result = {
        "profile": profile.key,
        "environment": environment_info,
        "models": models_info,
        "job": {
            "name": created_job.name,
            "display_name": created_job.display_name,
            "status": created_job.status,
            "studio_url": created_job.studio_url,
        },
    }
    return client, created_job, result


def main() -> int:
    args = parse_args()
    client, created_job, result = create_job_submission(args)
    print(json.dumps({"environment": result["environment"]}, indent=2))
    print(json.dumps({"models": result["models"]}, indent=2))
    print(json.dumps({"job": result["job"]}, indent=2))

    if args.stream:
        client.jobs.stream(created_job.name)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
