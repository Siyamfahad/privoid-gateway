#!/usr/bin/env python3
"""Idempotent Hugging Face model downloader driven by privoid.yaml.

Checks `/models` (or `config.models_dir`) and downloads only missing GGUF / ONNX
files from Hugging Face so subsequent `docker compose up` restarts are instant.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import HfHubHTTPError

from privoid_gateway.config import PrivoidConfig, load_config
from privoid_gateway.telemetry.logging import configure_logging, get_logger

logger = get_logger("privoid.model_downloader")


@dataclass(frozen=True)
class ModelArtifact:
    """Describes a single model artifact required by an enabled pipeline stage."""

    component: str
    repo_id: str
    filename: str
    subdir: str = ""
    optional: bool = False


def collect_required_artifacts(config: PrivoidConfig) -> list[ModelArtifact]:
    """Collect model artifacts required by currently enabled pipeline components."""
    artifacts: list[ModelArtifact] = []

    if config.guard.enabled:
        artifacts.append(
            ModelArtifact(
                component="guard",
                repo_id=config.guard.hf_repo,
                filename=config.guard.hf_filename,
            )
        )

    if config.pii_redaction.enabled:
        if config.pii_redaction.engine == "onnx":
            ner_slug = config.pii_redaction.onnx_hf_repo.split("/")[-1]
            artifacts.extend(
                [
                    ModelArtifact(
                        component="pii_redaction_onnx",
                        repo_id=config.pii_redaction.onnx_hf_repo,
                        filename=config.pii_redaction.onnx_hf_filename,
                        subdir=ner_slug,
                    ),
                    ModelArtifact(
                        component="pii_redaction_config",
                        repo_id=config.pii_redaction.onnx_hf_repo,
                        filename=config.pii_redaction.onnx_config_filename,
                        subdir=ner_slug,
                    ),
                    ModelArtifact(
                        component="pii_redaction_tokenizer",
                        repo_id=config.pii_redaction.onnx_hf_repo,
                        filename=config.pii_redaction.onnx_tokenizer_filename,
                        subdir=ner_slug,
                    ),
                ]
            )
        else:
            artifacts.append(
                ModelArtifact(
                    component="pii_redaction",
                    repo_id=config.pii_redaction.hf_repo,
                    filename=config.pii_redaction.hf_filename,
                )
            )

    artifacts.append(
        ModelArtifact(
            component="local_llm",
            repo_id=config.backends.local.hf_repo,
            filename=config.backends.local.hf_filename,
        )
    )

    if config.router.enabled and not config.router.endpoint:
        router_slug = config.router.hf_repo.split("/")[-1]
        artifacts.extend(
            [
                ModelArtifact(
                    component="router_weights",
                    repo_id=config.router.hf_repo,
                    filename=config.router.hf_filename,
                    subdir=router_slug,
                ),
                ModelArtifact(
                    component="router_config",
                    repo_id=config.router.hf_repo,
                    filename=config.router.config_filename,
                    subdir=router_slug,
                ),
                ModelArtifact(
                    component="router_tokenizer",
                    repo_id=config.router.hf_repo,
                    filename=config.router.tokenizer_filename,
                    subdir=router_slug,
                ),
                ModelArtifact(
                    component="router_model_code",
                    repo_id=config.router.hf_repo,
                    filename="privoid_model.py",
                    subdir=router_slug,
                    optional=True,
                ),
            ]
        )

    return artifacts


def ensure_artifact(
    artifact: ModelArtifact,
    *,
    models_dir: Path,
    hf_token: str | None,
    dry_run: bool = False,
) -> Path | None:
    """Verify artifact exists locally, or download it atomically from Hugging Face."""
    target_dir = models_dir / artifact.subdir if artifact.subdir else models_dir
    target_path = target_dir / artifact.filename

    if target_path.is_file() and target_path.stat().st_size > 0:
        logger.info(
            "model_artifact_already_cached",
            component=artifact.component,
            path=str(target_path),
            size_mb=round(target_path.stat().st_size / (1024 * 1024), 2),
        )
        return target_path

    if dry_run:
        logger.info(
            "model_artifact_dry_run_would_download",
            component=artifact.component,
            repo_id=artifact.repo_id,
            filename=artifact.filename,
            target=str(target_path),
        )
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(
        "model_artifact_downloading",
        component=artifact.component,
        repo_id=artifact.repo_id,
        filename=artifact.filename,
    )

    try:
        downloaded = Path(
            hf_hub_download(
                repo_id=artifact.repo_id,
                filename=artifact.filename,
                local_dir=str(target_dir),
                token=hf_token or None,
            )
        )
        if downloaded.resolve() != target_path.resolve():
            shutil.move(str(downloaded), str(target_path))
        logger.info(
            "model_artifact_downloaded",
            component=artifact.component,
            path=str(target_path),
            size_mb=round(target_path.stat().st_size / (1024 * 1024), 2),
        )
        return target_path
    except (HfHubHTTPError, OSError) as exc:
        if artifact.optional:
            logger.warning(
                "optional_model_artifact_skipped",
                component=artifact.component,
                repo_id=artifact.repo_id,
                filename=artifact.filename,
                error_type=type(exc).__name__,
            )
            return None
        logger.error(
            "model_artifact_download_failed",
            component=artifact.component,
            repo_id=artifact.repo_id,
            filename=artifact.filename,
            error_type=type(exc).__name__,
        )
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Privoid Gateway idempotent HF model downloader")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to privoid.yaml (defaults to PRIVOID_CONFIG or privoid.yaml)",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=None,
        help="Override target models directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads without fetching weights",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(config_path=args.config)
    configure_logging(log_level=config.gateway.log_level, json_logs=config.gateway.json_logs)

    models_dir = Path(args.models_dir or config.models_dir)
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    artifacts = collect_required_artifacts(config)

    logger.info(
        "model_downloader_started",
        models_dir=str(models_dir),
        artifact_count=len(artifacts),
        dry_run=args.dry_run,
    )

    for artifact in artifacts:
        ensure_artifact(
            artifact,
            models_dir=models_dir,
            hf_token=hf_token,
            dry_run=args.dry_run,
        )

    logger.info("model_downloader_completed", models_dir=str(models_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
