from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from azureml import bootstrap_ltx_and_run, workflow_utils


def test_resolve_preloaded_models_dir_prefers_configured_env() -> None:
    with TemporaryDirectory() as temp_dir:
        path = Path(temp_dir).resolve()
        with patch.dict(os.environ, {bootstrap_ltx_and_run.PRELOADED_MODELS_ENV: str(path)}, clear=False):
            resolved = bootstrap_ltx_and_run.resolve_preloaded_models_dir()

    assert resolved == path


def test_stage_required_models_uses_preloaded_models_before_download() -> None:
    ref = workflow_utils.ModelReference("checkpoints", "example.safetensors")

    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        workflow_path = root / "workflow.json"
        workflow_path.write_text("{}", encoding="utf-8")
        models_dir = root / "models"
        preloaded_dir = root / "preloaded"
        source = preloaded_dir / ref.folder_name / ref.filename
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("preloaded-model\n", encoding="utf-8")

        with (
            patch.object(bootstrap_ltx_and_run.workflow_utils, "load_workflow_payload", return_value={"dummy": True}),
            patch.object(
                bootstrap_ltx_and_run.workflow_utils,
                "collect_required_model_references",
                return_value={ref},
            ),
            patch.dict(
                bootstrap_ltx_and_run.LTX_MODEL_URLS,
                {ref: "https://example.invalid/example.safetensors"},
                clear=False,
            ),
            patch.object(
                bootstrap_ltx_and_run,
                "download_file",
                side_effect=AssertionError("download_file should not run when a preloaded model is available"),
            ),
        ):
            bootstrap_ltx_and_run.stage_required_models(
                workflow_path,
                models_dir,
                preloaded_models_dir=preloaded_dir,
            )

        destination = models_dir / ref.folder_name / ref.filename
        assert destination.exists()
        assert destination.read_text(encoding="utf-8") == "preloaded-model\n"


def test_stage_required_models_uses_mounted_models_before_download() -> None:
    ref = workflow_utils.ModelReference("checkpoints", "example.safetensors")

    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        workflow_path = root / "workflow.json"
        workflow_path.write_text("{}", encoding="utf-8")
        models_dir = root / "models"
        mounted_models_dir = root / "mounted-models"
        source = mounted_models_dir / ref.folder_name / ref.filename
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("mounted-model\n", encoding="utf-8")

        with (
            patch.object(bootstrap_ltx_and_run.workflow_utils, "load_workflow_payload", return_value={"dummy": True}),
            patch.object(
                bootstrap_ltx_and_run.workflow_utils,
                "collect_required_model_references",
                return_value={ref},
            ),
            patch.dict(
                bootstrap_ltx_and_run.LTX_MODEL_URLS,
                {ref: "https://example.invalid/example.safetensors"},
                clear=False,
            ),
            patch.object(
                bootstrap_ltx_and_run,
                "download_file",
                side_effect=AssertionError("download_file should not run when a mounted model is available"),
            ),
        ):
            bootstrap_ltx_and_run.stage_required_models(
                workflow_path,
                models_dir,
                mounted_models_dir=mounted_models_dir,
            )

        destination = models_dir / ref.folder_name / ref.filename
        assert destination.exists()
        assert destination.read_text(encoding="utf-8") == "mounted-model\n"


def test_append_progress_prefers_aml_user_logs() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        output_dir = root / "output"
        user_logs_dir = root / "user_logs"

        with patch.dict(
            os.environ,
            {bootstrap_ltx_and_run.PREIMPORT_AML_USER_LOGS_ENV: str(user_logs_dir)},
            clear=True,
        ):
            bootstrap_ltx_and_run.append_progress(output_dir, "bootstrap_start", value=1)

        progress_path = user_logs_dir / "bootstrap_progress.jsonl"
        entries = [
            json.loads(line)
            for line in progress_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(entries) == 1
        assert entries[0]["stage"] == "bootstrap_start"
        assert entries[0]["details"] == {"value": 1}
        assert not (output_dir / "bootstrap_progress.jsonl").exists()


def test_emit_preimport_breadcrumb_writes_to_aml_user_logs() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        user_logs_dir = root / "user_logs"

        with patch.dict(
            os.environ,
            {bootstrap_ltx_and_run.PREIMPORT_AML_USER_LOGS_ENV: str(user_logs_dir)},
            clear=True,
        ):
            bootstrap_ltx_and_run.emit_preimport_breadcrumb("preimport.log", "module_import_start")

        breadcrumb = user_logs_dir / "preimport.log"
        text = breadcrumb.read_text(encoding="utf-8")
        assert "module_import_start" in text
        assert "pid=" in text


def test_main_uses_temporary_models_dir_and_cleans_it() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        workflow_path = root / "workflow.json"
        workflow_path.write_text("{}", encoding="utf-8")
        ref = workflow_utils.ModelReference("checkpoints", "example.safetensors")
        mounted_models_dir = root / "mounted-models"
        mounted_models_dir.mkdir(parents=True, exist_ok=True)
        output_dir = root / "output"
        tmp_root = root / "tmp-root"
        tmp_root.mkdir(parents=True, exist_ok=True)

        args = SimpleNamespace(
            workflow=str(workflow_path),
            models_dir=str(mounted_models_dir),
            output_dir=str(output_dir),
            enable_custom_nodes=False,
            startup_timeout="900",
            run_timeout="7200",
            positive_prompt=None,
            negative_prompt=None,
            seed=None,
            steps=None,
            cfg=None,
            sampler_name=None,
            scheduler=None,
            denoise=None,
            width=None,
            height=None,
            duration_seconds=None,
            length=None,
            batch_size=None,
            fps=None,
            filename_prefix=None,
            input_image_url=None,
            input_image_filename=None,
            start_image_url=None,
            start_image_filename=None,
            end_image_url=None,
            end_image_filename=None,
        )
        captured: dict[str, Path | list[str]] = {}

        def fake_stage_required_models(
            workflow_path_arg: Path,
            models_dir_arg: Path,
            *,
            mounted_models_dir: Path | None = None,
            preloaded_models_dir: Path | None = None,
        ) -> None:
            del workflow_path_arg, mounted_models_dir, preloaded_models_dir
            models_dir_arg.mkdir(parents=True, exist_ok=True)
            (models_dir_arg / "configs").mkdir(parents=True, exist_ok=True)
            captured["models_dir"] = models_dir_arg

        def fake_run(command: list[str], cwd: Path, env: dict[str, str], check: bool) -> SimpleNamespace:
            del check
            models_dir = captured["models_dir"]
            assert isinstance(models_dir, Path)
            assert models_dir.is_dir()
            captured["command"] = command
            captured["cwd"] = cwd
            captured["env"] = env
            return SimpleNamespace(returncode=0)

        with (
            patch.object(bootstrap_ltx_and_run, "parse_args", return_value=args),
            patch.object(bootstrap_ltx_and_run, "required_model_references", return_value={ref}),
            patch.object(bootstrap_ltx_and_run, "stage_required_models", side_effect=fake_stage_required_models),
            patch.object(bootstrap_ltx_and_run, "resolve_preloaded_models_dir", return_value=None),
            patch.object(bootstrap_ltx_and_run, "resolve_runner_tmp_root", return_value=tmp_root),
            patch.object(bootstrap_ltx_and_run.subprocess, "run", side_effect=fake_run),
        ):
            result = bootstrap_ltx_and_run.main()

        assert result == 0
        models_dir = captured["models_dir"]
        assert isinstance(models_dir, Path)
        assert not models_dir.exists()
        assert captured["cwd"] == tmp_root
        env = captured["env"]
        assert env[bootstrap_ltx_and_run.RUNNER_TMP_ROOT_ENV] == str(tmp_root)
        assert env["TMPDIR"] == str(tmp_root)
        progress_path = output_dir / "bootstrap_progress.jsonl"
        progress_entries = [
            json.loads(line)
            for line in progress_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [entry["stage"] for entry in progress_entries] == [
            "bootstrap_start",
            "tmp_root_resolved",
            "scratch_dir_created",
            "model_stage_complete",
            "runner_start",
            "runner_complete",
        ]


def test_main_uses_mounted_models_dir_directly_when_complete() -> None:
    ref = workflow_utils.ModelReference("checkpoints", "example.safetensors")

    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        workflow_path = root / "workflow.json"
        workflow_path.write_text("{}", encoding="utf-8")
        mounted_models_dir = root / "mounted-models"
        mounted_file = mounted_models_dir / ref.folder_name / ref.filename
        mounted_file.parent.mkdir(parents=True, exist_ok=True)
        mounted_file.write_text("mounted-model\n", encoding="utf-8")
        source_configs_dir = root / "src-app" / "models" / "configs"
        source_configs_dir.mkdir(parents=True, exist_ok=True)
        (source_configs_dir / "v1-inference.yaml").write_text("config\n", encoding="utf-8")
        mounted_configs_dir = mounted_models_dir / "configs"
        mounted_configs_dir.mkdir(parents=True, exist_ok=True)
        (mounted_configs_dir / "v1-inference.yaml").write_text("config\n", encoding="utf-8")
        output_dir = root / "output"
        tmp_root = root / "tmp-root"
        tmp_root.mkdir(parents=True, exist_ok=True)

        args = SimpleNamespace(
            workflow=str(workflow_path),
            models_dir=str(mounted_models_dir),
            output_dir=str(output_dir),
            enable_custom_nodes=False,
            startup_timeout="900",
            run_timeout="7200",
            positive_prompt=None,
            negative_prompt=None,
            seed=None,
            steps=None,
            cfg=None,
            sampler_name=None,
            scheduler=None,
            denoise=None,
            width=None,
            height=None,
            duration_seconds=None,
            length=None,
            batch_size=None,
            fps=None,
            filename_prefix=None,
            input_image_url=None,
            input_image_filename=None,
            start_image_url=None,
            start_image_filename=None,
            end_image_url=None,
            end_image_filename=None,
        )
        captured: dict[str, object] = {}

        def fake_run(command: list[str], cwd: Path, env: dict[str, str], check: bool) -> SimpleNamespace:
            del check
            captured["command"] = command
            captured["cwd"] = cwd
            captured["env"] = env
            return SimpleNamespace(returncode=0)

        with (
            patch.object(bootstrap_ltx_and_run, "parse_args", return_value=args),
            patch.object(bootstrap_ltx_and_run, "required_model_references", return_value={ref}),
            patch.object(bootstrap_ltx_and_run, "resolve_project_root", return_value=root),
            patch.object(bootstrap_ltx_and_run, "resolve_app_root", return_value=root / "src-app"),
            patch.object(bootstrap_ltx_and_run, "resolve_preloaded_models_dir", return_value=None),
            patch.object(bootstrap_ltx_and_run, "resolve_runner_tmp_root", return_value=tmp_root),
            patch.object(
                bootstrap_ltx_and_run,
                "stage_required_models",
                side_effect=AssertionError("stage_required_models should not run for a complete mounted bundle"),
            ),
            patch.object(bootstrap_ltx_and_run.subprocess, "run", side_effect=fake_run),
        ):
            result = bootstrap_ltx_and_run.main()

        assert result == 0
        assert captured["cwd"] == tmp_root
        command = captured["command"]
        assert isinstance(command, list)
        models_arg_index = command.index("--models-dir") + 1
        assert command[models_arg_index] == str(mounted_models_dir)
        progress_path = output_dir / "bootstrap_progress.jsonl"
        progress_entries = [
            json.loads(line)
            for line in progress_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [entry["stage"] for entry in progress_entries] == [
            "bootstrap_start",
            "tmp_root_resolved",
            "model_stage_complete",
            "runner_start",
            "runner_complete",
        ]
        assert progress_entries[2]["details"]["stage_mode"] == "mounted_direct"
