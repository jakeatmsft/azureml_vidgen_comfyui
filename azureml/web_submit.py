#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import html
import itertools
import json
import random
import re
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace
from urllib.parse import unquote, urlparse
import uuid

from aiohttp import web
from PIL import Image
from azure.storage.blob import BlobSasPermissions, BlobServiceClient, generate_blob_sas

try:
    from .credential import build_credential
    from . import register_and_submit as aml_submit
except ImportError:
    from credential import build_credential
    import register_and_submit as aml_submit


DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)
WAN_GALLERY_DISPLAY_PREFIX = "comfyui-wan22-video-"
WAN_GALLERY_EXPERIMENT = "comfyui-wan"
WAN_GALLERY_LIMIT = 12
WAN_GALLERY_SCAN_LIMIT = 40
WAN_GALLERY_PAYLOAD_CACHE_SECONDS = 60
WAN_GALLERY_SOURCE_CACHE_SECONDS = 15 * 60
WAN_VIDEO_SUFFIXES = (".mp4", ".webm", ".mov", ".mkv")
WAN_POSTER_SUFFIXES = (".webp", ".png", ".jpg", ".jpeg")


@dataclass(frozen=True)
class AppSettings:
    host: str
    port: int
    subscription_id: str
    resource_group: str
    workspace_name: str
    compute: str
    environment_name: str
    environment_id: str
    environment_version: str
    code_path: str
    code_version: str
    models_path: str
    models_version: str
    workflow: str
    storage_account: str
    storage_container: str
    upload_prefix: str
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
    sas_ttl_hours: int
    max_upload_mb: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--subscription-id", default=aml_submit.DEFAULT_SUBSCRIPTION_ID)
    parser.add_argument("--resource-group", default=aml_submit.DEFAULT_RESOURCE_GROUP)
    parser.add_argument("--workspace-name", default=aml_submit.DEFAULT_WORKSPACE_NAME)
    parser.add_argument(
        "--compute",
        default=aml_submit.DEFAULT_COMPUTE,
        required=aml_submit.DEFAULT_COMPUTE is None,
        help=aml_submit.COMPUTE_HELP,
    )
    parser.add_argument("--environment-name", default=aml_submit.DEFAULT_ENVIRONMENT_NAME)
    parser.add_argument("--environment-id", default=None)
    parser.add_argument("--environment-version", default=None)
    parser.add_argument("--workflow", default="azureml/workflows/image_to_video_wan22_i2v_api.json")
    parser.add_argument("--code-path", default=None)
    parser.add_argument("--code-version", default=None)
    parser.add_argument("--models-path", default=None)
    parser.add_argument("--models-version", default=None)
    parser.add_argument("--remote-root", default="codex/comfyui")
    parser.add_argument("--storage-account", default="sc1mlworkspace1687429816")
    parser.add_argument(
        "--storage-container",
        default="azureml-blobstore-a2f597f4-1a31-4e25-9c39-aa7e2d3b6df0",
    )
    parser.add_argument("--upload-prefix", default=None)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--fps", type=float, default=16.0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--cfg", type=float, default=3.5)
    parser.add_argument("--sampler-name", default="euler")
    parser.add_argument("--scheduler", default="simple")
    parser.add_argument("--denoise", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--filename-prefix", default="ComfyUI")
    parser.add_argument("--duration-seconds", type=float, default=5.0)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--sas-ttl-hours", type=int, default=48)
    parser.add_argument("--max-upload-mb", type=int, default=64)
    args = parser.parse_args()
    args.compute = aml_submit.normalize_compute_name(args.compute)
    if not args.compute:
        parser.error(aml_submit.MISSING_COMPUTE_ERROR)
    return args


def read_version_file(path: Path, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} file: {path}")
    value = path.read_text(encoding="utf-8").strip()
    if not value:
        raise ValueError(f"{label} file is empty: {path}")
    return value


def resolve_settings(args: argparse.Namespace) -> AppSettings:
    azureml_dir = Path(__file__).resolve().parent
    code_version = args.code_version or read_version_file(azureml_dir / ".current_version", "code version")
    models_version = args.models_version or code_version
    environment_version = args.environment_version or read_version_file(
        azureml_dir / ".latest_env_version",
        "environment version",
    )
    code_path = args.code_path or (
        f"azureml://datastores/workspaceblobstore/paths/{args.remote_root}/code/{code_version}/"
    )
    models_path = args.models_path or (
        f"azureml://datastores/workspaceblobstore/paths/{args.remote_root}/models/{models_version}/"
    )
    environment_id = args.environment_id or f"azureml:{args.environment_name}:{environment_version}"
    upload_prefix = args.upload_prefix or f"{args.remote_root}/web-inputs"
    return AppSettings(
        host=args.host,
        port=args.port,
        subscription_id=args.subscription_id,
        resource_group=args.resource_group,
        workspace_name=args.workspace_name,
        compute=args.compute,
        environment_name=args.environment_name,
        environment_id=environment_id,
        environment_version=environment_version,
        code_path=code_path,
        code_version=code_version,
        models_path=models_path,
        models_version=models_version,
        workflow=args.workflow,
        storage_account=args.storage_account,
        storage_container=args.storage_container,
        upload_prefix=upload_prefix,
        width=args.width,
        height=args.height,
        fps=args.fps,
        steps=args.steps,
        cfg=args.cfg,
        sampler_name=args.sampler_name,
        scheduler=args.scheduler,
        denoise=args.denoise,
        batch_size=args.batch_size,
        filename_prefix=args.filename_prefix,
        duration_seconds=args.duration_seconds,
        negative_prompt=args.negative_prompt,
        sas_ttl_hours=args.sas_ttl_hours,
        max_upload_mb=args.max_upload_mb,
    )


def utc_version() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")


def sanitize_filename(name: str) -> str:
    cleaned = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", cleaned).strip(".-")
    if not cleaned:
        cleaned = "upload.png"
    if "." not in cleaned:
        cleaned += ".png"
    return cleaned[:120]


def seconds_to_wan_length(seconds: float, fps: float) -> int:
    if seconds <= 0:
        raise ValueError("Duration must be greater than 0 seconds.")
    target_frames = max(1, round(seconds * fps))
    remainder = (target_frames - 1) % 4
    if remainder:
        target_frames += 4 - remainder
    return int(target_frames)


def validate_image(path: Path) -> dict[str, int | str]:
    with Image.open(path) as image:
        image.load()
        return {
            "width": image.width,
            "height": image.height,
            "format": image.format or path.suffix.lstrip(".").upper() or "UNKNOWN",
        }


def upload_blob(local_path: Path, blob_name: str, settings: AppSettings) -> str:
    blob_service = make_blob_service_client(settings)
    blob_client = blob_service.get_blob_client(
        container=settings.storage_container,
        blob=blob_name,
    )
    with local_path.open("rb") as handle:
        blob_client.upload_blob(handle, overwrite=True)

    start_time = datetime.now(timezone.utc) - timedelta(minutes=5)
    expiry_time = start_time + timedelta(hours=settings.sas_ttl_hours)
    user_delegation_key = blob_service.get_user_delegation_key(start_time, expiry_time)
    return make_signed_blob_url(
        settings,
        blob_name,
        user_delegation_key=user_delegation_key,
        start_time=start_time,
        expiry_time=expiry_time,
    )


def make_blob_name(settings: AppSettings, filename: str) -> str:
    stamp = utc_version()
    date_prefix = stamp[:8]
    unique = uuid.uuid4().hex[:10]
    return f"{settings.upload_prefix}/{date_prefix}/{stamp}-{unique}-{filename}"


def build_submission_args(
    settings: AppSettings,
    *,
    prompt: str,
    negative_prompt: str,
    duration_seconds: float,
    image_url: str,
    image_filename: str,
) -> argparse.Namespace:
    return argparse.Namespace(
        subscription_id=settings.subscription_id,
        resource_group=settings.resource_group,
        workspace_name=settings.workspace_name,
        compute=settings.compute,
        environment_name=settings.environment_name,
        models_name=aml_submit.DEFAULT_MODELS_NAME,
        version=utc_version(),
        code_path=settings.code_path,
        models_path=settings.models_path,
        environment_id=settings.environment_id,
        environment_image=None,
        workflow=settings.workflow,
        skip_data_upload=False,
        stream=False,
        install_runtime_deps=False,
        positive_prompt=prompt,
        negative_prompt=negative_prompt,
        seed=random.SystemRandom().randrange(10**14, 10**15),
        steps=settings.steps,
        cfg=settings.cfg,
        sampler_name=settings.sampler_name,
        scheduler=settings.scheduler,
        denoise=settings.denoise,
        width=settings.width,
        height=settings.height,
        length=seconds_to_wan_length(duration_seconds, settings.fps),
        batch_size=settings.batch_size,
        fps=settings.fps,
        filename_prefix=settings.filename_prefix,
        input_image_url=image_url,
        input_image_filename=image_filename,
    )


def submit_job(submit_args: argparse.Namespace) -> dict[str, object]:
    _, _, result = aml_submit.create_job_submission(submit_args)
    return result


def workspace_ml_client(settings: AppSettings):
    return aml_submit.ml_client(
        SimpleNamespace(
            subscription_id=settings.subscription_id,
            resource_group=settings.resource_group,
            workspace_name=settings.workspace_name,
        )
    )


def fetch_job(job_name: str, settings: AppSettings) -> dict[str, str | None]:
    client = workspace_ml_client(settings)
    job = client.jobs.get(job_name)
    return {
        "name": job.name,
        "display_name": job.display_name,
        "status": job.status,
        "studio_url": job.studio_url,
    }


def make_blob_service_client(settings: AppSettings) -> BlobServiceClient:
    return BlobServiceClient(
        account_url=f"https://{settings.storage_account}.blob.core.windows.net",
        credential=build_credential(),
    )


def maybe_float(value: object) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def maybe_int(value: object) -> int | None:
    numeric = maybe_float(value)
    if numeric is None:
        return None
    return int(numeric)


def isoformat_or_none(value: object) -> str | None:
    if isinstance(value, datetime):
        return value.isoformat()
    return None


def gallery_output_prefix(job_name: str) -> str:
    return f"azureml/{job_name}/generated/"


def gallery_input_value(job: object, key: str) -> str | None:
    raw_inputs = getattr(job, "_job_inputs", None) or {}
    value = raw_inputs.get(key)
    if value in (None, ""):
        return None
    if isinstance(value, dict):
        return None
    return str(value)


def gallery_studio_url(job: object) -> str | None:
    services = getattr(job, "_services", None) or {}
    if isinstance(services, dict):
        studio = services.get("Studio")
        if isinstance(studio, dict) and studio.get("endpoint"):
            return str(studio["endpoint"])
    studio_url = getattr(job, "studio_url", None)
    if studio_url:
        return str(studio_url)
    return None


def pick_blob_by_suffix(blobs: list[object], suffixes: tuple[str, ...]) -> object | None:
    lower_pairs = [(blob, str(getattr(blob, "name", "")).lower()) for blob in blobs]
    for suffix in suffixes:
        for blob, name in lower_pairs:
            if name.endswith(suffix):
                return blob
    return None


def blob_name_from_url(url: str | None, container_name: str) -> str | None:
    if not url:
        return None
    parsed = urlparse(url)
    path = unquote(parsed.path.lstrip("/"))
    prefix = f"{container_name}/"
    if not path.startswith(prefix):
        return None
    blob_name = path.removeprefix(prefix)
    return blob_name or None


def make_signed_blob_url(
    settings: AppSettings,
    blob_name: str,
    *,
    user_delegation_key: object,
    start_time: datetime,
    expiry_time: datetime,
) -> str:
    sas = generate_blob_sas(
        account_name=settings.storage_account,
        container_name=settings.storage_container,
        blob_name=blob_name,
        user_delegation_key=user_delegation_key,
        permission=BlobSasPermissions(read=True),
        start=start_time,
        expiry=expiry_time,
        protocol="https",
    )
    return (
        f"https://{settings.storage_account}.blob.core.windows.net/"
        f"{settings.storage_container}/{blob_name}?{sas}"
    )


def build_gallery_source_payload(settings: AppSettings) -> dict[str, object]:
    client = workspace_ml_client(settings)
    blob_service = make_blob_service_client(settings)
    container_client = blob_service.get_container_client(settings.storage_container)

    items: list[dict[str, object]] = []
    scanned_jobs = 0

    for job in itertools.islice(client.jobs.list(max_results=WAN_GALLERY_SCAN_LIMIT), WAN_GALLERY_SCAN_LIMIT):
        scanned_jobs += 1
        display_name = str(getattr(job, "display_name", "") or "")
        if not display_name.startswith(WAN_GALLERY_DISPLAY_PREFIX):
            continue
        if str(getattr(job, "experiment_name", "") or "") != WAN_GALLERY_EXPERIMENT:
            continue
        if str(getattr(job, "status", "") or "") != "Completed":
            continue

        blobs = sorted(
            container_client.list_blobs(name_starts_with=gallery_output_prefix(job.name)),
            key=lambda blob: str(getattr(blob, "name", "")),
        )
        video_blob = pick_blob_by_suffix(blobs, WAN_VIDEO_SUFFIXES)
        if video_blob is None:
            continue
        poster_blob = pick_blob_by_suffix(blobs, WAN_POSTER_SUFFIXES)

        input_image_url = gallery_input_value(job, "input_image_url")
        input_image_blob_name = blob_name_from_url(input_image_url, settings.storage_container)

        fps = maybe_float(gallery_input_value(job, "fps"))
        length = maybe_int(gallery_input_value(job, "length"))
        width = maybe_int(gallery_input_value(job, "width"))
        height = maybe_int(gallery_input_value(job, "height"))
        duration_seconds = round(length / fps, 2) if fps and length else None
        created_at = getattr(getattr(job, "creation_context", None), "created_at", None)
        video_blob_name = str(getattr(video_blob, "name", ""))
        video_size = getattr(video_blob, "size", None)

        item = {
            "job_name": job.name,
            "display_name": display_name,
            "prompt": gallery_input_value(job, "positive_prompt") or "",
            "created_at": isoformat_or_none(created_at),
            "created_by": getattr(getattr(job, "creation_context", None), "created_by", None),
            "studio_url": gallery_studio_url(job),
            "video_blob_name": video_blob_name,
            "video_filename": Path(video_blob_name).name,
            "video_size_mb": round(video_size / (1024 * 1024), 2) if isinstance(video_size, int | float) else None,
            "poster_blob_name": str(getattr(poster_blob, "name", "")) if poster_blob is not None else None,
            "input_image_blob_name": input_image_blob_name,
            "input_image_url": input_image_url if input_image_blob_name is None else None,
            "input_image_filename": gallery_input_value(job, "input_image_filename"),
            "width": width,
            "height": height,
            "fps": fps,
            "length": length,
            "duration_seconds": duration_seconds,
        }
        items.append(item)
        if len(items) >= WAN_GALLERY_LIMIT:
            break

    return {
        "items": items,
        "count": len(items),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scanned_jobs": scanned_jobs,
    }


def build_gallery_payload(
    settings: AppSettings,
    source_payload: dict[str, object],
) -> dict[str, object]:
    raw_items = source_payload.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        return {
            "items": [],
            "count": int(source_payload.get("count", 0) or 0),
            "generated_at": source_payload.get("generated_at"),
            "scanned_jobs": int(source_payload.get("scanned_jobs", 0) or 0),
        }

    blob_service = make_blob_service_client(settings)
    start_time = datetime.now(timezone.utc) - timedelta(minutes=5)
    expiry_time = datetime.now(timezone.utc) + timedelta(hours=settings.sas_ttl_hours)
    user_delegation_key = blob_service.get_user_delegation_key(start_time, expiry_time)

    items: list[dict[str, object]] = []
    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            continue
        item = dict(raw_item)
        video_blob_name = str(item.pop("video_blob_name", "") or "")
        poster_blob_name = item.pop("poster_blob_name", None)
        input_image_blob_name = item.pop("input_image_blob_name", None)

        if not video_blob_name:
            continue

        item["video_url"] = make_signed_blob_url(
            settings,
            video_blob_name,
            user_delegation_key=user_delegation_key,
            start_time=start_time,
            expiry_time=expiry_time,
        )
        item["poster_url"] = (
            make_signed_blob_url(
                settings,
                str(poster_blob_name),
                user_delegation_key=user_delegation_key,
                start_time=start_time,
                expiry_time=expiry_time,
            )
            if poster_blob_name
            else None
        )
        if input_image_blob_name:
            item["input_image_url"] = make_signed_blob_url(
                settings,
                str(input_image_blob_name),
                user_delegation_key=user_delegation_key,
                start_time=start_time,
                expiry_time=expiry_time,
            )
        items.append(item)

    return {
        "items": items,
        "count": len(items),
        "generated_at": source_payload.get("generated_at"),
        "scanned_jobs": int(source_payload.get("scanned_jobs", 0) or 0),
    }


def shared_style_block(extra_css: str = "") -> str:
    return (
        """<style>
    :root {
      --bg: #10151b;
      --panel: rgba(18, 27, 35, 0.84);
      --panel-2: rgba(28, 39, 49, 0.92);
      --line: rgba(122, 149, 170, 0.22);
      --text: #edf3f8;
      --muted: #94a7b8;
      --accent: #ff8a3d;
      --accent-2: #ffd36b;
      --danger: #ff6c61;
      --ok: #4fd1a5;
      --shadow: 0 28px 80px rgba(0, 0, 0, 0.35);
      --radius: 22px;
      --font-ui: "Aptos", "Segoe UI Variable", "Segoe UI", sans-serif;
      --font-mono: "Cascadia Code", "SFMono-Regular", "Consolas", monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: var(--font-ui);
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(255, 138, 61, 0.18), transparent 32%),
        radial-gradient(circle at top right, rgba(79, 209, 165, 0.12), transparent 28%),
        linear-gradient(160deg, #0c1015 0%, #121923 42%, #0a0f13 100%);
    }
    .shell {
      width: min(1120px, calc(100vw - 32px));
      margin: 24px auto 32px;
      display: grid;
      gap: 18px;
    }
    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    .brand {
      display: inline-flex;
      align-items: center;
      padding: 10px 14px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.03);
      color: var(--text);
      font-size: 13px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }
    .brand:hover {
      text-decoration: none;
      background: rgba(255, 255, 255, 0.05);
    }
    .nav-links {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }
    .nav-link {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 10px 14px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.03);
      color: var(--muted);
      font-size: 14px;
    }
    .nav-link:hover {
      text-decoration: none;
      color: var(--text);
      background: rgba(255, 255, 255, 0.06);
    }
    .nav-link.active {
      color: var(--text);
      border-color: rgba(255, 211, 107, 0.35);
      background: linear-gradient(135deg, rgba(255, 211, 107, 0.16), rgba(255, 138, 61, 0.1));
    }
    .hero, .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      backdrop-filter: blur(18px);
    }
    .hero {
      padding: 20px 24px 18px;
      display: grid;
      gap: 16px;
      overflow: hidden;
      position: relative;
    }
    .hero::after {
      content: "";
      position: absolute;
      inset: auto -40px -60px auto;
      width: 220px;
      height: 220px;
      background: linear-gradient(135deg, rgba(255, 138, 61, 0.42), rgba(255, 211, 107, 0.04));
      border-radius: 999px;
      filter: blur(8px);
    }
    .eyebrow {
      font-size: 12px;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      color: var(--accent-2);
      margin: 0;
    }
    .hero-header {
      position: relative;
      z-index: 1;
      display: grid;
      gap: 8px;
      max-width: min(760px, 100%);
      margin: 0 auto;
      text-align: center;
    }
    h1 {
      margin: 0;
      font-size: clamp(24px, 3.2vw, 36px);
      line-height: 1.04;
      letter-spacing: -0.03em;
      max-width: none;
    }
    .subtitle {
      margin: 0;
      color: var(--muted);
      max-width: 64ch;
      margin-inline: auto;
      line-height: 1.55;
    }
    .grid {
      display: grid;
      grid-template-columns: minmax(0, 1.25fr) minmax(320px, 0.75fr);
      gap: 18px;
    }
    .panel {
      padding: 20px;
    }
    .meta {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-top: 2px;
      position: relative;
      z-index: 1;
    }
    .chip {
      padding: 12px 14px;
      border-radius: 16px;
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--line);
    }
    .chip span {
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 4px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }
    form {
      display: grid;
      gap: 14px;
    }
    label {
      display: grid;
      gap: 8px;
      font-size: 14px;
      color: var(--muted);
    }
    textarea, input, button {
      font: inherit;
    }
    textarea, input[type="number"], input[type="file"] {
      width: 100%;
      border: 1px solid rgba(148, 167, 184, 0.22);
      background: var(--panel-2);
      color: var(--text);
      border-radius: 16px;
      padding: 14px 16px;
    }
    textarea {
      min-height: 132px;
      resize: vertical;
      line-height: 1.5;
    }
    input[type="file"] {
      padding: 12px;
    }
    .row {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 160px;
      gap: 12px;
    }
    details {
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 12px 14px;
      background: rgba(255, 255, 255, 0.025);
    }
    summary {
      cursor: pointer;
      color: var(--text);
      font-weight: 600;
      margin-bottom: 10px;
    }
    .actions {
      display: flex;
      align-items: center;
      gap: 14px;
      flex-wrap: wrap;
    }
    button {
      border: 0;
      border-radius: 999px;
      padding: 14px 20px;
      font-weight: 700;
      color: #11161c;
      background: linear-gradient(135deg, var(--accent-2), var(--accent));
      cursor: pointer;
      min-width: 180px;
    }
    button.secondary {
      color: var(--text);
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid var(--line);
      box-shadow: none;
      min-width: auto;
    }
    button.secondary:hover:not(:disabled) {
      background: rgba(255, 255, 255, 0.08);
    }
    button:disabled {
      cursor: wait;
      opacity: 0.65;
    }
    .hint, .status-note {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }
    .status-card {
      display: grid;
      gap: 12px;
    }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      width: fit-content;
      padding: 8px 12px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.03);
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }
    .status-pill::before {
      content: "";
      width: 10px;
      height: 10px;
      border-radius: 999px;
      background: var(--accent);
      box-shadow: 0 0 20px rgba(255, 138, 61, 0.55);
    }
    .status-pill.completed::before { background: var(--ok); box-shadow: 0 0 20px rgba(79, 209, 165, 0.55); }
    .status-pill.failed::before,
    .status-pill.canceled::before { background: var(--danger); box-shadow: 0 0 20px rgba(255, 108, 97, 0.55); }
    .job-meta {
      display: grid;
      gap: 10px;
      padding: 14px;
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--line);
    }
    .job-meta code {
      font-family: var(--font-mono);
      font-size: 12px;
      word-break: break-all;
    }
    code {
      font-family: var(--font-mono);
      font-size: 0.94em;
    }
    .hidden { display: none; }
    .error {
      color: #ffd1cc;
      background: rgba(255, 108, 97, 0.12);
      border: 1px solid rgba(255, 108, 97, 0.24);
      padding: 12px 14px;
      border-radius: 14px;
      white-space: pre-wrap;
    }
    a {
      color: #a7dcff;
      text-decoration: none;
    }
    a:hover { text-decoration: underline; }
"""
        + extra_css
        + """
    @media (max-width: 860px) {
      .grid, .meta, .row {
        grid-template-columns: 1fr;
      }
      .shell {
        width: min(100vw - 20px, 1120px);
        margin: 10px auto 20px;
      }
      .hero, .panel {
        border-radius: 18px;
      }
      .topbar {
        align-items: stretch;
      }
      .nav-links {
        width: 100%;
      }
      .nav-link {
        flex: 1 1 0;
      }
    }
  </style>"""
    )


def page_head(title: str, extra_css: str = "") -> str:
    return (
        "<head>"
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(title)}</title>"
        f"{shared_style_block(extra_css)}"
        "</head>"
    )


def page_nav(active: str) -> str:
    submit_class = "nav-link active" if active == "submit" else "nav-link"
    videos_class = "nav-link active" if active == "videos" else "nav-link"
    return (
        '<header class="topbar">'
        '<a class="brand" href="/">Wan 2.2 Console</a>'
        '<nav class="nav-links">'
        f'<a class="{submit_class}" href="/">Submit</a>'
        f'<a class="{videos_class}" href="/videos">Video Library</a>'
        "</nav>"
        "</header>"
    )


def gallery_extra_css() -> str:
    return """
    .library-panel {
      display: grid;
      gap: 16px;
    }
    .toolbar {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 14px;
      flex-wrap: wrap;
    }
    .toolbar-copy {
      display: grid;
      gap: 6px;
      max-width: 64ch;
    }
    .toolbar-copy h2 {
      margin: 0;
      font-size: 22px;
      line-height: 1.15;
    }
    .toolbar-copy p {
      margin: 0;
      color: var(--muted);
      line-height: 1.55;
    }
    .gallery-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 16px;
    }
    .video-card {
      display: grid;
      gap: 14px;
      padding: 14px;
      border-radius: 18px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.03);
    }
    .media-frame {
      position: relative;
    }
    .gallery-video {
      width: 100%;
      display: block;
      background: #05070a;
      border-radius: 16px;
      border: 1px solid rgba(148, 167, 184, 0.16);
    }
    .reference-thumb {
      position: absolute;
      right: 12px;
      bottom: 12px;
      width: 72px;
      height: 72px;
      border-radius: 16px;
      overflow: hidden;
      border: 1px solid rgba(148, 167, 184, 0.22);
      box-shadow: 0 14px 30px rgba(0, 0, 0, 0.3);
      background: #0a0f13;
    }
    .reference-thumb img {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }
    .card-head {
      display: grid;
      gap: 8px;
    }
    .card-kicker {
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }
    .card-title {
      margin: 0;
      font-size: 16px;
      line-height: 1.25;
    }
    .card-prompt {
      margin: 0;
      color: var(--text);
      line-height: 1.5;
      display: -webkit-box;
      -webkit-line-clamp: 4;
      -webkit-box-orient: vertical;
      overflow: hidden;
    }
    .mini-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .mini-chip {
      padding: 6px 10px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--line);
      color: var(--muted);
      font-size: 12px;
    }
    .card-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }
    .action-link {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-height: 40px;
      padding: 10px 14px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.03);
      color: var(--text);
    }
    .action-link:hover {
      text-decoration: none;
      background: rgba(255, 255, 255, 0.06);
    }
    .empty-state {
      padding: 28px;
      border-radius: 18px;
      border: 1px dashed var(--line);
      color: var(--muted);
      text-align: center;
      background: rgba(255, 255, 255, 0.02);
    }
"""


def page_html(settings: AppSettings) -> str:
    workflow = html.escape(settings.workflow)
    compute = html.escape(settings.compute)
    environment = html.escape(settings.environment_id)
    defaults = html.escape(
        f"{settings.width}x{settings.height} | {settings.fps:g} fps | {settings.duration_seconds:g}s default"
    )
    negative_prompt = html.escape(settings.negative_prompt)
    code_version = html.escape(settings.code_version)
    models_version = html.escape(settings.models_version)
    return f"""<!doctype html>
<html lang="en">
{page_head("AzureML Wan Submit")}
<body>
  <main class="shell">
    {page_nav("submit")}
    <section class="hero">
      <div class="hero-header">
        <div class="eyebrow">AzureML Submit Console</div>
        <h1>Ship Wan I2V jobs from a local upload.</h1>
        <p class="subtitle">
          Upload a reference image, describe the shot, and submit the existing Wan 2.2 image-to-video workflow to AzureML.
          This app stays local by default and relies on your current <code>az login</code> session.
        </p>
      </div>
      <div class="meta">
        <div class="chip"><span>Workflow</span><code>{workflow}</code></div>
        <div class="chip"><span>Profile</span>{defaults}</div>
        <div class="chip"><span>Compute</span>{compute}</div>
        <div class="chip"><span>Environment</span><code>{environment}</code></div>
        <div class="chip"><span>Code Snapshot</span><code>{code_version}</code></div>
        <div class="chip"><span>Models Snapshot</span><code>{models_version}</code></div>
      </div>
    </section>

    <section class="grid">
      <section class="panel">
        <form id="submit-form">
          <label>
            Prompt
            <textarea name="prompt" required placeholder="drone video of robot factory with human and robots assembling machines in lockstep cooperating"></textarea>
          </label>

          <label>
            Reference image
            <input type="file" name="image" accept="image/*" required>
          </label>

          <div class="row">
            <label>
              Duration in seconds
              <input type="number" name="duration_seconds" min="0.5" max="30" step="0.25" value="{settings.duration_seconds:g}" required>
            </label>
            <label>
              FPS
              <input type="number" name="fps" value="{settings.fps:g}" disabled>
            </label>
          </div>

          <details>
            <summary>Negative Prompt</summary>
            <label>
              Optional override
              <textarea name="negative_prompt" placeholder="Leave blank to use the default negative prompt">{negative_prompt}</textarea>
            </label>
          </details>

          <div class="actions">
            <button id="submit-button" type="submit">Submit AzureML Job</button>
            <div class="hint">The server uploads your image to workspace blob storage and returns an AML Studio link as soon as the job is created.</div>
          </div>
        </form>
      </section>

      <section class="panel status-card">
        <div>
          <div class="eyebrow">Run Status</div>
          <div id="job-status" class="status-pill hidden">Idle</div>
        </div>
        <div id="status-note" class="status-note">No submission yet.</div>
        <div id="job-meta" class="job-meta hidden">
          <div><strong>Job</strong><br><code id="job-name"></code></div>
          <div><strong>Display name</strong><br><span id="job-display-name"></span></div>
          <div><strong>Studio</strong><br><a id="job-url" href="#" target="_blank" rel="noreferrer">Open in AzureML Studio</a></div>
          <div><strong>Frames</strong><br><span id="job-length"></span></div>
          <div><strong>Uploaded image</strong><br><span id="image-summary"></span></div>
        </div>
        <div id="error-box" class="error hidden"></div>
      </section>
    </section>
  </main>

  <script>
    const form = document.getElementById("submit-form");
    const button = document.getElementById("submit-button");
    const statusPill = document.getElementById("job-status");
    const statusNote = document.getElementById("status-note");
    const jobMeta = document.getElementById("job-meta");
    const errorBox = document.getElementById("error-box");
    const jobName = document.getElementById("job-name");
    const jobDisplayName = document.getElementById("job-display-name");
    const jobUrl = document.getElementById("job-url");
    const jobLength = document.getElementById("job-length");
    const imageSummary = document.getElementById("image-summary");

    let pollTimer = null;

    function setStatus(value) {{
      const normalized = (value || "idle").toLowerCase();
      statusPill.className = `status-pill ${{
        normalized === "completed" ? "completed" :
        normalized === "failed" ? "failed" :
        normalized === "canceled" ? "canceled" : ""
      }}`.trim();
      statusPill.textContent = value || "Idle";
      statusPill.classList.remove("hidden");
    }}

    function setError(message) {{
      errorBox.textContent = message;
      errorBox.classList.remove("hidden");
    }}

    function clearError() {{
      errorBox.textContent = "";
      errorBox.classList.add("hidden");
    }}

    async function refreshJob(jobId) {{
      const response = await fetch(`/api/jobs/${{encodeURIComponent(jobId)}}`);
      const payload = await response.json();
      if (!response.ok) {{
        throw new Error(payload.error || "Failed to read job status.");
      }}
      setStatus(payload.status);
      statusNote.textContent = payload.status === "Queued"
        ? "AzureML has the run; waiting for compute allocation."
        : `Latest workspace state: ${{payload.status}}`;
      if (["Completed", "Failed", "Canceled"].includes(payload.status)) {{
        window.clearInterval(pollTimer);
        pollTimer = null;
      }}
    }}

    form.addEventListener("submit", async (event) => {{
      event.preventDefault();
      clearError();
      button.disabled = true;
      statusNote.textContent = "Uploading the image and creating the AzureML job.";
      setStatus("Submitting");

      if (pollTimer) {{
        window.clearInterval(pollTimer);
        pollTimer = null;
      }}

      try {{
        const response = await fetch("/api/submit", {{
          method: "POST",
          body: new FormData(form),
        }});
        const payload = await response.json();
        if (!response.ok) {{
          throw new Error(payload.error || "Submission failed.");
        }}

        jobMeta.classList.remove("hidden");
        jobName.textContent = payload.job.name;
        jobDisplayName.textContent = payload.job.display_name;
        jobUrl.href = payload.job.studio_url;
        jobLength.textContent = `${{payload.length}} frames at ${{payload.fps}} fps`;
        imageSummary.textContent = `${{payload.image.filename}} | ${{payload.image.format}} | ${{payload.image.width}}x${{payload.image.height}}`;
        setStatus(payload.job.status);
        statusNote.textContent = "Job created successfully. Polling AzureML for updates.";

        pollTimer = window.setInterval(() => {{
          refreshJob(payload.job.name).catch((error) => {{
            setError(error.message);
            window.clearInterval(pollTimer);
            pollTimer = null;
          }});
        }}, 15000);
      }} catch (error) {{
        setStatus("Failed");
        statusNote.textContent = "The submit request did not complete.";
        setError(error.message);
      }} finally {{
        button.disabled = false;
      }}
    }});
  </script>
</body>
</html>
"""


def videos_page_html(settings: AppSettings) -> str:
    environment = html.escape(settings.environment_id)
    signed_ttl = html.escape(f"{settings.sas_ttl_hours}h signed asset links")
    output_root = html.escape("workspaceblobstore/azureml/<job>/generated")
    return f"""<!doctype html>
<html lang="en">
{page_head("Wan 2.2 Video Library", extra_css=gallery_extra_css())}
<body>
  <main class="shell">
    {page_nav("videos")}
    <section class="hero">
      <div class="hero-header">
        <div class="eyebrow">Comfy Wan22 Library</div>
        <h1>Browse completed Wan 2.2 video runs.</h1>
        <p class="subtitle">
          This page pulls recent <code>{WAN_GALLERY_DISPLAY_PREFIX}*</code> jobs from the <code>{WAN_GALLERY_EXPERIMENT}</code>
          experiment and streams their generated videos directly from workspace blob storage.
        </p>
      </div>
      <div class="meta">
        <div class="chip"><span>Experiment</span><code>{WAN_GALLERY_EXPERIMENT}</code></div>
        <div class="chip"><span>Run Prefix</span><code>{WAN_GALLERY_DISPLAY_PREFIX}*</code></div>
        <div class="chip"><span>Output Root</span><code>{output_root}</code></div>
        <div class="chip"><span>Asset Access</span>{signed_ttl}</div>
        <div class="chip"><span>Environment</span><code>{environment}</code></div>
        <div class="chip"><span>Scope</span>Recent completed AzureML jobs only</div>
      </div>
    </section>

    <section class="panel library-panel">
      <div class="toolbar">
        <div class="toolbar-copy">
          <h2>Recent Outputs</h2>
          <p>Each card includes the generated video, the original prompt, a fresh signed link to the blob asset, and a shortcut back to AzureML Studio.</p>
        </div>
        <button id="refresh-button" class="secondary" type="button">Refresh Library</button>
      </div>
      <div id="gallery-status" class="status-note">Loading recent videos from AzureML.</div>
      <div id="gallery-error" class="error hidden"></div>
      <div id="gallery-empty" class="empty-state hidden">No completed comfy-wan22 videos were found in the recent AML job history.</div>
      <div id="gallery-grid" class="gallery-grid"></div>
    </section>
  </main>

  <script>
    const galleryGrid = document.getElementById("gallery-grid");
    const galleryStatus = document.getElementById("gallery-status");
    const galleryError = document.getElementById("gallery-error");
    const galleryEmpty = document.getElementById("gallery-empty");
    const refreshButton = document.getElementById("refresh-button");

    function setGalleryError(message) {{
      galleryError.textContent = message;
      galleryError.classList.remove("hidden");
    }}

    function clearGalleryError() {{
      galleryError.textContent = "";
      galleryError.classList.add("hidden");
    }}

    function formatTimestamp(value) {{
      if (!value) return "unknown time";
      const date = new Date(value);
      return Number.isNaN(date.valueOf()) ? value : date.toLocaleString();
    }}

    function createChip(text) {{
      const chip = document.createElement("span");
      chip.className = "mini-chip";
      chip.textContent = text;
      return chip;
    }}

    function createAction(label, href) {{
      const link = document.createElement("a");
      link.className = "action-link";
      link.href = href;
      link.target = "_blank";
      link.rel = "noreferrer";
      link.textContent = label;
      return link;
    }}

    function createCard(item) {{
      const card = document.createElement("article");
      card.className = "video-card";

      const media = document.createElement("div");
      media.className = "media-frame";

      const video = document.createElement("video");
      video.className = "gallery-video";
      video.controls = true;
      video.preload = "metadata";
      video.playsInline = true;
      video.src = item.video_url;
      if (item.poster_url) {{
        video.poster = item.poster_url;
      }}
      if (item.width && item.height) {{
        video.style.aspectRatio = `${{item.width}} / ${{item.height}}`;
      }} else {{
        video.style.aspectRatio = "16 / 9";
      }}
      media.appendChild(video);

      if (item.input_image_url) {{
        const reference = document.createElement("a");
        reference.className = "reference-thumb";
        reference.href = item.input_image_url;
        reference.target = "_blank";
        reference.rel = "noreferrer";
        reference.title = item.input_image_filename
          ? `Reference image: ${{item.input_image_filename}}`
          : "Reference image";

        const img = document.createElement("img");
        img.src = item.input_image_url;
        img.alt = item.input_image_filename || "Reference image";
        reference.appendChild(img);
        media.appendChild(reference);
      }}

      const head = document.createElement("div");
      head.className = "card-head";

      const kicker = document.createElement("div");
      kicker.className = "card-kicker";
      kicker.textContent = `${{formatTimestamp(item.created_at)}}${{item.created_by ? ` | ${{item.created_by}}` : ""}}`;
      head.appendChild(kicker);

      const title = document.createElement("h2");
      title.className = "card-title";
      title.textContent = item.display_name || item.job_name;
      head.appendChild(title);

      const prompt = document.createElement("p");
      prompt.className = "card-prompt";
      prompt.textContent = item.prompt || "Prompt unavailable.";
      head.appendChild(prompt);

      const meta = document.createElement("div");
      meta.className = "mini-meta";
      meta.appendChild(createChip(item.job_name));
      if (item.width && item.height) {{
        meta.appendChild(createChip(`${{item.width}}x${{item.height}}`));
      }}
      if (item.fps && item.length) {{
        meta.appendChild(createChip(`${{item.length}} frames @ ${{item.fps}} fps`));
      }}
      if (item.duration_seconds) {{
        meta.appendChild(createChip(`${{item.duration_seconds}}s`));
      }}
      if (item.video_size_mb) {{
        meta.appendChild(createChip(`${{item.video_size_mb}} MB`));
      }}

      const actions = document.createElement("div");
      actions.className = "card-actions";
      actions.appendChild(createAction("Open Video", item.video_url));
      if (item.studio_url) {{
        actions.appendChild(createAction("AzureML Studio", item.studio_url));
      }}
      if (item.input_image_url) {{
        actions.appendChild(createAction("Reference Image", item.input_image_url));
      }}

      card.appendChild(media);
      card.appendChild(head);
      card.appendChild(meta);
      card.appendChild(actions);
      return card;
    }}

    async function loadGallery(forceRefresh = false) {{
      clearGalleryError();
      refreshButton.disabled = true;
      galleryEmpty.classList.add("hidden");
      galleryStatus.textContent = forceRefresh
        ? "Refreshing the video library from AzureML and blob storage."
        : "Loading recent videos from AzureML.";

      try {{
        const response = await fetch(forceRefresh ? "/api/gallery?refresh=1" : "/api/gallery");
        const payload = await response.json();
        if (!response.ok) {{
          throw new Error(payload.error || "Failed to load the video library.");
        }}

        galleryGrid.replaceChildren();
        if (!payload.items.length) {{
          galleryEmpty.classList.remove("hidden");
          galleryStatus.textContent = `Scanned ${{payload.scanned_jobs}} recent AML jobs and found no completed video outputs.`;
          return;
        }}

        const cards = payload.items.map((item) => createCard(item));
        galleryGrid.replaceChildren(...cards);
        galleryStatus.textContent = `Showing ${{payload.count}} completed runs from the latest ${{payload.scanned_jobs}} AML jobs. Refreshed ${{formatTimestamp(payload.generated_at)}}.`;
      }} catch (error) {{
        galleryGrid.replaceChildren();
        galleryStatus.textContent = "The video library could not be loaded.";
        setGalleryError(error.message);
      }} finally {{
        refreshButton.disabled = false;
      }}
    }}

    refreshButton.addEventListener("click", () => loadGallery(true));
    loadGallery();
  </script>
</body>
</html>
"""


async def handle_index(request: web.Request) -> web.Response:
    settings: AppSettings = request.app["settings"]
    return web.Response(text=page_html(settings), content_type="text/html")


async def handle_videos(request: web.Request) -> web.Response:
    settings: AppSettings = request.app["settings"]
    return web.Response(text=videos_page_html(settings), content_type="text/html")


async def handle_submit(request: web.Request) -> web.Response:
    settings: AppSettings = request.app["settings"]
    form = await request.post()

    prompt = str(form.get("prompt", "")).strip()
    if not prompt:
        return web.json_response({"error": "Prompt is required."}, status=400)

    upload = form.get("image")
    if not isinstance(upload, web.FileField):
        return web.json_response({"error": "Reference image is required."}, status=400)

    negative_prompt = str(form.get("negative_prompt", "")).strip() or settings.negative_prompt
    try:
        duration_seconds = float(str(form.get("duration_seconds", settings.duration_seconds)).strip())
    except ValueError:
        return web.json_response({"error": "Duration must be a number."}, status=400)

    safe_name = sanitize_filename(upload.filename or "upload.png")

    try:
        with tempfile.TemporaryDirectory(prefix="wan-web-upload-") as temp_dir:
            local_path = Path(temp_dir) / safe_name
            with local_path.open("wb") as output:
                shutil.copyfileobj(upload.file, output)

            image_info = await asyncio.to_thread(validate_image, local_path)
            blob_name = make_blob_name(settings, safe_name)
            image_url = await asyncio.to_thread(upload_blob, local_path, blob_name, settings)
            submit_args = build_submission_args(
                settings,
                prompt=prompt,
                negative_prompt=negative_prompt,
                duration_seconds=duration_seconds,
                image_url=image_url,
                image_filename=safe_name,
            )
            result = await asyncio.to_thread(submit_job, submit_args)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)

    return web.json_response(
        {
            "job": result["job"],
            "length": submit_args.length,
            "fps": submit_args.fps,
            "image": {
                "filename": safe_name,
                **image_info,
            },
            "blob_name": blob_name,
        }
    )


async def handle_job_status(request: web.Request) -> web.Response:
    settings: AppSettings = request.app["settings"]
    job_name = request.match_info["job_name"]
    try:
        job = await asyncio.to_thread(fetch_job, job_name, settings)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)
    return web.json_response(job)


async def handle_gallery(request: web.Request) -> web.Response:
    settings: AppSettings = request.app["settings"]
    refresh = request.query.get("refresh") == "1"
    cache = request.app["gallery_cache"]
    now = time.monotonic()

    if (
        not refresh
        and cache["payload"] is not None
        and now - cache["payload_fetched_at"] < WAN_GALLERY_PAYLOAD_CACHE_SECONDS
    ):
        return web.json_response(cache["payload"])

    try:
        if (
            refresh
            or cache["source"] is None
            or now - cache["source_fetched_at"] >= WAN_GALLERY_SOURCE_CACHE_SECONDS
        ):
            source_payload = await asyncio.to_thread(build_gallery_source_payload, settings)
            cache["source"] = source_payload
            cache["source_fetched_at"] = now
        else:
            source_payload = cache["source"]
        payload = await asyncio.to_thread(build_gallery_payload, settings, source_payload)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)

    cache["payload"] = payload
    cache["payload_fetched_at"] = now
    return web.json_response(payload)


async def handle_health(request: web.Request) -> web.Response:
    settings: AppSettings = request.app["settings"]
    return web.json_response(
        {
            "status": "ok",
            "workflow": settings.workflow,
            "code_version": settings.code_version,
            "models_version": settings.models_version,
            "environment_version": settings.environment_version,
        }
    )


def make_app(settings: AppSettings) -> web.Application:
    app = web.Application(client_max_size=settings.max_upload_mb * 1024 * 1024)
    app["settings"] = settings
    app["gallery_cache"] = {
        "source": None,
        "source_fetched_at": 0.0,
        "payload": None,
        "payload_fetched_at": 0.0,
    }
    app.router.add_get("/", handle_index)
    app.router.add_get("/videos", handle_videos)
    app.router.add_get("/healthz", handle_health)
    app.router.add_post("/api/submit", handle_submit)
    app.router.add_get("/api/jobs/{job_name}", handle_job_status)
    app.router.add_get("/api/gallery", handle_gallery)
    return app


def main() -> int:
    args = parse_args()
    settings = resolve_settings(args)
    print(
        json.dumps(
            {
                "host": settings.host,
                "port": settings.port,
                "workflow": settings.workflow,
                "code_path": settings.code_path,
                "models_path": settings.models_path,
                "environment_id": settings.environment_id,
            },
            indent=2,
        )
    )
    web.run_app(make_app(settings), host=settings.host, port=settings.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
