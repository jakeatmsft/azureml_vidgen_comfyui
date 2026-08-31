import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from tempfile import TemporaryDirectory

from azureml import run_workflow_job


def test_create_job_root_uses_tmp_root() -> None:
    tmp_root = Path("/mnt/fast-tmp")
    created_path = tmp_root / "comfyui-job-123"

    with patch.object(run_workflow_job.tempfile, "mkdtemp", return_value=str(created_path)) as mkdtemp:
        job_root = run_workflow_job.create_job_root(tmp_root)

    mkdtemp.assert_called_once_with(prefix="comfyui-job-", dir=str(tmp_root))
    assert job_root == created_path


def test_resolve_tmp_root_prefers_batch_node_root() -> None:
    batch_root = Path("/mnt/root_dir")
    expected = batch_root / run_workflow_job.NODE_LOCAL_TMP_DIRNAME
    mkdir_calls: list[Path] = []

    def fake_mkdir(path: Path, *args, **kwargs) -> None:
        mkdir_calls.append(path)

    with patch.dict(os.environ, {run_workflow_job.NODE_LOCAL_TMP_ROOT_ENV: str(batch_root)}, clear=True):
        with patch.object(Path, "mkdir", autospec=True, side_effect=fake_mkdir):
            with patch.object(
                run_workflow_job.os,
                "access",
                side_effect=lambda path, mode: Path(path) == expected,
            ):
                tmp_root = run_workflow_job.resolve_tmp_root()

    assert tmp_root == expected
    assert mkdir_calls == [expected]


def test_resolve_tmp_root_falls_back_to_default() -> None:
    default = Path("/tmp/fallback")
    candidate = Path("/mnt") / run_workflow_job.NODE_LOCAL_TMP_DIRNAME
    mkdir_calls: list[Path] = []

    def fake_mkdir(path: Path, *args, **kwargs) -> None:
        mkdir_calls.append(path)

    with patch.dict(os.environ, {}, clear=True):
        with patch.object(Path, "mkdir", autospec=True, side_effect=fake_mkdir):
            with patch.object(run_workflow_job.os, "access", return_value=False):
                tmp_root = run_workflow_job.resolve_tmp_root(default=default)

    assert tmp_root == default
    assert mkdir_calls == [candidate, default]


def test_build_runtime_env_redirects_temp_and_cache_paths() -> None:
    source_root = Path("/repo/src")
    models_dir = Path("/mnt/models")
    job_root = Path("/tmp/comfyui-job-123")
    tmp_root = Path("/mnt/large-tmp")

    with patch.dict(os.environ, {"EXISTING_VAR": "kept"}, clear=True):
        env = run_workflow_job.build_runtime_env(
            source_root=source_root,
            models_dir=models_dir,
            job_root=job_root,
            tmp_root=tmp_root,
        )

    assert env["EXISTING_VAR"] == "kept"
    assert env["COMFY_MODELS_DIR"] == str(models_dir)
    assert env["COMFY_APP_DIR"] == str(source_root)
    assert env["TMPDIR"] == str(tmp_root)
    assert env["TMP"] == str(tmp_root)
    assert env["TEMP"] == str(tmp_root)
    assert env["HOME"] == str(job_root / "home")
    assert env["XDG_CACHE_HOME"] == str(job_root / "cache")
    assert env["XDG_CONFIG_HOME"] == str(job_root / "config")
    assert env["XDG_DATA_HOME"] == str(job_root / "share")
    assert env["HF_HOME"] == str(job_root / "cache" / "huggingface")
    assert env["HUGGINGFACE_HUB_CACHE"] == str(job_root / "cache" / "huggingface" / "hub")
    assert env["HF_ASSETS_CACHE"] == str(job_root / "cache" / "huggingface" / "assets")
    assert env["HF_DATASETS_CACHE"] == str(job_root / "cache" / "huggingface" / "datasets")
    assert env["TRANSFORMERS_CACHE"] == str(job_root / "cache" / "huggingface" / "transformers")
    assert env["SENTENCE_TRANSFORMERS_HOME"] == str(job_root / "cache" / "sentence_transformers")
    assert env["TORCH_HOME"] == str(job_root / "cache" / "torch")
    assert env["TORCH_EXTENSIONS_DIR"] == str(job_root / "cache" / "torch_extensions")
    assert env["TORCHINDUCTOR_CACHE_DIR"] == str(job_root / "cache" / "torchinductor")
    assert env["PIP_CACHE_DIR"] == str(job_root / "cache" / "pip")
    assert env["CUDA_CACHE_PATH"] == str(job_root / "cache" / "cuda")
    assert env["TRITON_CACHE_DIR"] == str(job_root / "cache" / "triton")
    assert env["NUMBA_CACHE_DIR"] == str(job_root / "cache" / "numba")
    assert env["MPLCONFIGDIR"] == str(job_root / "cache" / "matplotlib")
    assert env["PYTHONPYCACHEPREFIX"] == str(job_root / "cache" / "pycache")
    assert env["JOBLIB_TEMP_FOLDER"] == str(tmp_root / "joblib")
    assert env["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert env["DO_NOT_TRACK"] == "1"
    assert run_workflow_job.LTX_MINIMAL_CUSTOM_NODES_ENV not in env


def test_build_runtime_env_enables_minimal_ltx_custom_nodes() -> None:
    source_root = Path("/repo/src")
    models_dir = Path("/mnt/models")
    job_root = Path("/tmp/comfyui-job-123")

    with patch.dict(os.environ, {}, clear=True):
        env = run_workflow_job.build_runtime_env(
            source_root=source_root,
            models_dir=models_dir,
            job_root=job_root,
            minimal_ltx_custom_nodes=True,
        )

    assert env[run_workflow_job.LTX_MINIMAL_CUSTOM_NODES_ENV] == "1"


def test_copy_file_creates_parents_and_copies_contents() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        source = root / "local" / "comfyui_stdout.log"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("log-output\n", encoding="utf-8")
        destination = root / "published" / "logs" / source.name

        copied = run_workflow_job.copy_file(source, destination)

        assert copied == str(destination)
        assert destination.read_text(encoding="utf-8") == "log-output\n"


def test_append_debug_progress_writes_jsonl_entries() -> None:
    with TemporaryDirectory() as temp_dir:
        output_dir = Path(temp_dir)

        run_workflow_job.append_debug_progress(output_dir, "start", value=1)
        run_workflow_job.append_debug_progress(output_dir, "finish", value=2)

        progress_path = output_dir / "run_debug_progress.jsonl"
        entries = [
            json.loads(line)
            for line in progress_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [entry["stage"] for entry in entries] == ["start", "finish"]
        assert entries[0]["details"] == {"value": 1}
        assert entries[1]["details"] == {"value": 2}


def test_resolve_log_write_paths_includes_aml_user_logs() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        output_dir = root / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        user_logs_dir = root / "user_logs"

        with patch.dict(
            os.environ,
            {run_workflow_job.AML_USER_LOGS_ENV: str(user_logs_dir)},
            clear=True,
        ):
            paths = run_workflow_job.resolve_log_write_paths(output_dir, "run_debug_progress.jsonl")

        assert paths == [user_logs_dir / "run_debug_progress.jsonl"]


def test_append_debug_progress_prefers_aml_user_logs() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        output_dir = root / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        user_logs_dir = root / "user_logs"

        with patch.dict(
            os.environ,
            {run_workflow_job.AML_USER_LOGS_ENV: str(user_logs_dir)},
            clear=True,
        ):
            run_workflow_job.append_debug_progress(output_dir, "start", value=1)

        progress_path = user_logs_dir / "run_debug_progress.jsonl"
        entries = [
            json.loads(line)
            for line in progress_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(entries) == 1
        assert entries[0]["stage"] == "start"
        assert entries[0]["details"] == {"value": 1}
        assert not (output_dir / "run_debug_progress.jsonl").exists()


def test_emit_preimport_breadcrumb_writes_to_aml_user_logs() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        user_logs_dir = root / "user_logs"

        with patch.dict(
            os.environ,
            {run_workflow_job.PREIMPORT_AML_USER_LOGS_ENV: str(user_logs_dir)},
            clear=True,
        ):
            run_workflow_job.emit_preimport_breadcrumb("preimport.log", "module_import_start")

        breadcrumb = user_logs_dir / "preimport.log"
        text = breadcrumb.read_text(encoding="utf-8")
        assert "module_import_start" in text
        assert "pid=" in text


def test_main_reaches_tmp_root_after_runner_start_progress() -> None:
    args = SimpleNamespace(
        workflow="azureml/workflows/ltx_2_first_last_ttp_workflow.json",
        models_dir="/mnt/models",
        output_dir="/mnt/output",
    )
    project_root = Path("/repo")
    source_root = Path("/repo/src")
    progress_calls: list[tuple[Path, str, dict[str, object]]] = []

    def fake_append_debug_progress(output_dir: Path, stage: str, **details: object) -> None:
        progress_calls.append((output_dir, stage, details))

    def fake_resolve_tmp_root() -> Path:
        raise RuntimeError("stop-after-runner-start")

    with patch.object(run_workflow_job, "parse_args", return_value=args):
        with patch.object(run_workflow_job, "resolve_project_root", return_value=project_root):
            with patch.object(run_workflow_job, "resolve_app_root", return_value=source_root):
                with patch.object(run_workflow_job, "append_debug_progress", side_effect=fake_append_debug_progress):
                    with patch.object(run_workflow_job, "resolve_tmp_root", side_effect=fake_resolve_tmp_root):
                        try:
                            run_workflow_job.main()
                        except RuntimeError as exc:
                            assert str(exc) == "stop-after-runner-start"
                        else:
                            raise AssertionError("Expected main() to stop at resolve_tmp_root")

    assert len(progress_calls) == 1
    output_dir, stage, details = progress_calls[0]
    assert output_dir == Path("/mnt/output")
    assert stage == "runner_start"
    assert details["workflow"] == str((project_root / args.workflow).resolve())
    assert details["models_dir"] == "/mnt/models"
    assert details["aml_output_dir"] == "/mnt/output"
    assert "disk_usage" in details


def test_build_comfy_command_whitelists_ltx_custom_nodes() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        output_dir = root / "output"
        output_dir.mkdir(parents=True, exist_ok=True)

        command = run_workflow_job.build_comfy_command(
            source_root=Path("/repo/src"),
            workflow_path=Path("/repo/azureml/workflows/ltx_2_first_last_ttp_workflow.json"),
            job_root=Path("/mnt/job-root"),
            output_dir=output_dir,
            extra_model_paths=Path("/repo/azureml/extra_model_paths.yaml"),
            port=8188,
            enable_custom_nodes=True,
        )

    assert "--disable-all-custom-nodes" in command
    whitelist_index = command.index("--whitelist-custom-nodes")
    assert command[whitelist_index + 1 : whitelist_index + 3] == list(
        run_workflow_job.LTX_REQUIRED_CUSTOM_NODE_PACKAGES
    )


def test_build_comfy_command_applies_h3_memory_safety_flags() -> None:
    with TemporaryDirectory() as temp_dir:
        output_dir = Path(temp_dir) / "output"
        output_dir.mkdir(parents=True, exist_ok=True)

        command = run_workflow_job.build_comfy_command(
            source_root=Path("/repo/src"),
            workflow_path=Path("/repo/azureml/workflows/image_to_video_minimax_h3_api.json"),
            job_root=Path("/mnt/job-root"),
            output_dir=output_dir,
            extra_model_paths=Path("/repo/azureml/extra_model_paths.yaml"),
            port=8188,
            enable_custom_nodes=False,
            low_vram=True,
            disable_smart_memory=True,
            reserve_vram_gb=2.0,
        )

    assert "--lowvram" in command
    assert "--disable-smart-memory" in command
    assert command[command.index("--reserve-vram") + 1] == "2"
