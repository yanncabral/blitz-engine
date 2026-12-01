"""Hugging Face Hub implementation of `BaseCheckpointManager`."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationDelete,
    HfApi,
    hf_hub_download,
)

from checkpoint_manager.base import BaseCheckpointManager, STEP_PATTERN
from model import strip_compiled_prefix

logger = logging.getLogger("blitz_engine.checkpoint.hf")


class HuggingFaceCheckpointManager(BaseCheckpointManager):
    """Stores, auto-resumes, and asynchronously syncs checkpoints with a private HF Hub repo.

    Reads `HF_TOKEN` and `HF_REPO_ID` from environment variables (or constructor overrides).
    If `HF_TOKEN` / `HF_REPO_ID` are unset (unless `require_hub=True`), falls back cleanly
    to local-only persistence in `local_dir`.
    """

    def __init__(
        self,
        local_dir: str | os.PathLike[str] = "./checkpoints",
        *,
        repo_id: str | None = None,
        token: str | None = None,
        save_every_minutes: float = 20.0,
        save_every_steps: int = 500,
        keep_last_versioned: int = 2,
        is_main_process: bool = True,
        require_hub: bool = False,
    ) -> None:
        super().__init__(
            local_dir=local_dir,
            save_every_minutes=save_every_minutes,
            save_every_steps=save_every_steps,
            keep_last_versioned=keep_last_versioned,
            is_main_process=is_main_process,
        )
        self.repo_id = (repo_id or os.environ.get("HF_REPO_ID") or "").strip() or None
        self.token = (token or os.environ.get("HF_TOKEN") or "").strip() or None
        self.api: HfApi | None = None

        if self.repo_id and self.token:
            self.api = HfApi(token=self.token)
            if self.is_main_process:
                self.api.create_repo(
                    repo_id=self.repo_id,
                    token=self.token,
                    repo_type="model",
                    private=True,
                    exist_ok=True,
                )
                logger.info("Connected to Hugging Face Hub checkpoint repo: %s", self.repo_id)
        elif require_hub:
            raise RuntimeError(
                "Both `HF_TOKEN` and `HF_REPO_ID` environment variables are required when `require_hub=True`."
            )
        else:
            logger.warning(
                "HF_TOKEN or HF_REPO_ID not set — checkpoints will be persisted locally in %s only.",
                self.local_dir,
            )

    def list_remote_checkpoints(self) -> list[str]:
        if self.api is None or self.repo_id is None:
            return []
        return list(
            self.api.list_repo_files(
                repo_id=self.repo_id, repo_type="model", token=self.token
            )
        )

    def download_remote_checkpoint(self, filename: str) -> tuple[Path, str]:
        if self.repo_id is None:
            raise RuntimeError("HF_REPO_ID is not configured.")
        cache_dir = self.local_dir / ".hf_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_file = hf_hub_download(
            repo_id=self.repo_id,
            filename=filename,
            repo_type="model",
            token=self.token,
            cache_dir=str(cache_dir),
            force_download=(filename == "latest.pt"),
        )
        return Path(local_file), f"hf://{self.repo_id}/{filename}"

    def upload_artifacts(
        self,
        *,
        step_path: Path,
        latest_path: Path,
        safetensors_path: Path,
        config_path: Path,
        step_filename: str,
        payload: dict[str, Any],
    ) -> None:
        if self.api is None or self.repo_id is None:
            return

        operations: list[CommitOperationAdd | CommitOperationDelete] = [
            CommitOperationAdd(
                path_in_repo=step_filename, path_or_fileobj=str(step_path)
            ),
            CommitOperationAdd(
                path_in_repo="latest.pt", path_or_fileobj=str(latest_path)
            ),
            CommitOperationAdd(
                path_in_repo="model.safetensors",
                path_or_fileobj=str(safetensors_path),
            ),
            CommitOperationAdd(
                path_in_repo="config.json", path_or_fileobj=str(config_path)
            ),
        ]

        try:
            remote_files = self.api.list_repo_files(
                repo_id=self.repo_id, repo_type="model", token=self.token
            )
            remote_steps: list[tuple[int, str]] = []
            for rname in remote_files:
                m = STEP_PATTERN.match(os.path.basename(rname))
                if m and rname != step_filename:
                    remote_steps.append((int(m.group(1)), rname))
            remote_steps.sort(key=lambda item: item[0], reverse=True)
            keep_remote_others = max(0, self.keep_last_versioned - 1)
            for _, stale_remote in remote_steps[keep_remote_others:]:
                operations.append(CommitOperationDelete(path_in_repo=stale_remote))
        except Exception as list_exc:
            logger.warning("Could not list remote files for pruning: %s", list_exc)

        self.api.create_commit(
            repo_id=self.repo_id,
            repo_type="model",
            token=self.token,
            operations=operations,
            commit_message=f"Checkpoint {step_filename} (samples={payload['samples_seen']})",
        )
        logger.info(
            "Uploaded %s + latest.pt to Hugging Face Hub (%s)",
            step_filename,
            self.repo_id,
        )


def download_inference_artifacts(
    repo_id: str | None = None,
    *,
    token: str | None = None,
    local_checkpoint: str | os.PathLike[str] | None = None,
    prefer_safetensors: bool = True,
    cache_dir: str | os.PathLike[str] = "./checkpoints/.hf_infer_cache",
) -> tuple[dict[str, torch.Tensor], dict[str, Any], str]:
    """Load `(state_dict, config_dict, source_label)` from local path or Hugging Face Hub."""
    if local_checkpoint is not None:
        p = Path(local_checkpoint)
        if p.suffix == ".safetensors":
            from safetensors.torch import load_file as load_safetensors

            cfg_file = p.with_name("config.json")
            cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
            return load_safetensors(str(p), device="cpu"), cfg, f"local://{p}"

        payload = torch.load(p, map_location="cpu", weights_only=False)
        if "model_state_dict" in payload:
            return (
                strip_compiled_prefix(payload["model_state_dict"]),
                dict(payload.get("model_config", {})),
                f"local://{p}",
            )
        return strip_compiled_prefix(payload), {}, f"local://{p}"

    resolved_repo = (repo_id or os.environ.get("HF_REPO_ID") or "").strip()
    resolved_token = (token or os.environ.get("HF_TOKEN") or "").strip() or None
    if not resolved_repo:
        raise ValueError(
            "Provide `--checkpoint <path>` or set `HF_REPO_ID` (and `HF_TOKEN` for private repos)."
        )

    if prefer_safetensors:
        try:
            from safetensors.torch import load_file as load_safetensors

            sf_path = hf_hub_download(
                repo_id=resolved_repo,
                filename="model.safetensors",
                repo_type="model",
                token=resolved_token,
                cache_dir=str(cache_dir),
            )
            cfg_path = hf_hub_download(
                repo_id=resolved_repo,
                filename="config.json",
                repo_type="model",
                token=resolved_token,
                cache_dir=str(cache_dir),
            )
            cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
            return (
                load_safetensors(sf_path, device="cpu"),
                cfg,
                f"hf://{resolved_repo}/model.safetensors",
            )
        except Exception:
            pass

    pt_path = hf_hub_download(
        repo_id=resolved_repo,
        filename="latest.pt",
        repo_type="model",
        token=resolved_token,
        cache_dir=str(cache_dir),
    )
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    return (
        strip_compiled_prefix(payload["model_state_dict"]),
        dict(payload.get("model_config", {})),
        f"hf://{resolved_repo}/latest.pt",
    )
