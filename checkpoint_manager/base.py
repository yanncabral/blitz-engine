"""Abstract Base Checkpoint Manager with Auto-Resume, Weight Surgery Adaptation & Async Persistence."""

from __future__ import annotations

import abc
import concurrent.futures
import dataclasses
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from safetensors.torch import save_file as save_safetensors

from model import BlitzEngine, strip_compiled_prefix

logger = logging.getLogger("blitz_engine.checkpoint")

STEP_PATTERN = re.compile(r"^step_(\d+)\.pt$")


@dataclasses.dataclass
class ResumeState:
    """Restored training metadata returned by `BaseCheckpointManager.auto_resume`."""

    resumed: bool = False
    global_step: int = 0
    samples_seen: int = 0
    dataset_offset: int = 0
    dataset_state: dict[str, Any] = dataclasses.field(default_factory=dict)
    source: str = "scratch"
    surgery_report: dict[str, Any] = dataclasses.field(default_factory=dict)


def unwrap_model(model: torch.nn.Module) -> BlitzEngine:
    """Unwrap `DDP` (`module`) and `torch.compile` (`_orig_mod`) wrappers to access `BlitzEngine`."""
    cur: Any = model
    while True:
        if hasattr(cur, "_orig_mod"):
            cur = cur._orig_mod
        elif hasattr(cur, "module"):
            cur = cur.module
        else:
            break
    return cur  # type: ignore[return-value]


def _clone_to_cpu(obj: Any) -> Any:
    """Recursively detach and clone tensors to CPU memory so background I/O never races GPU ops."""
    if torch.is_tensor(obj):
        return obj.detach().to(device="cpu").clone(memory_format=torch.preserve_format)
    if isinstance(obj, dict):
        return {k: _clone_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_to_cpu(v) for v in obj)
    return obj


def align_optimizer_and_grads(optimizer: torch.optim.Optimizer) -> None:
    """Align `grad`, `exp_avg`, `exp_avg_sq`, and `step` to each parameter's dtype, device, and stride.

    PyTorch's fused AdamW C++/CUDA kernel (`torch._fused_adamw_`) requires strict equality of
    `dtype`, `device`, and memory layout/strides across `(param, grad, exp_avg, exp_avg_sq)`.
    This guarantees exact stride alignment when combining `channels_last` 4D conv weights,
    `torch.compile` backward passes, Weight Surgery, and cross-device checkpoint `auto_resume`.
    """
    for group in optimizer.param_groups:
        is_fused_or_capturable = bool(group.get("fused")) or bool(group.get("capturable"))
        for param in group["params"]:
            if not torch.is_tensor(param):
                continue

            grad = param.grad
            if grad is not None and not grad.is_sparse:
                if (
                    grad.device != param.device
                    or grad.dtype != param.dtype
                    or grad.stride() != param.stride()
                ):
                    aligned_grad = torch.empty_strided(
                        param.shape, param.stride(), dtype=param.dtype, device=param.device
                    )
                    aligned_grad.copy_(grad)
                    param.grad = aligned_grad

            p_state = optimizer.state.get(param)
            if not isinstance(p_state, dict):
                continue

            for buf_key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                buf = p_state.get(buf_key)
                if torch.is_tensor(buf) and buf.shape == param.shape:
                    if (
                        buf.device != param.device
                        or buf.dtype != param.dtype
                        or buf.stride() != param.stride()
                    ):
                        aligned_buf = torch.empty_strided(
                            param.shape, param.stride(), dtype=param.dtype, device=param.device
                        )
                        aligned_buf.copy_(buf)
                        p_state[buf_key] = aligned_buf

            step_val = p_state.get("step")
            if torch.is_tensor(step_val):
                step_dev = param.device if is_fused_or_capturable else torch.device("cpu")
                if step_val.device != step_dev or step_val.dtype != torch.float32:
                    p_state["step"] = step_val.to(device=step_dev, dtype=torch.float32)


def _adapt_optimizer_state_for_surgery(
    opt_state_dict: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    stem_param: torch.nn.Parameter,
    old_manifest: Sequence[str] | None,
    new_manifest: Sequence[str],
) -> dict[str, Any]:
    """Adapt AdamW momentum buffers if `stem_conv.weight` changed due to plug-and-play features."""
    state = opt_state_dict.get("state", {})
    if not state:
        return opt_state_dict

    live_params: list[torch.nn.Parameter] = []
    for group in optimizer.param_groups:
        live_params.extend(group["params"])

    saved_param_ids: list[Any] = []
    for group in opt_state_dict.get("param_groups", []):
        saved_param_ids.extend(group.get("params", []))

    if len(live_params) != len(saved_param_ids):
        return opt_state_dict

    for pid, param in zip(saved_param_ids, live_params):
        if param is not stem_param:
            continue
        p_state = state.get(pid)
        if not isinstance(p_state, dict):
            continue
        for buf_name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            buf = p_state.get(buf_name)
            if not torch.is_tensor(buf) or buf.ndim != 4 or buf.shape[0] != param.shape[0]:
                continue
            adapted = torch.empty_strided(
                param.shape, param.stride(), dtype=buf.dtype, device=buf.device
            )
            adapted.zero_()
            if old_manifest is not None and len(old_manifest) == buf.shape[1]:
                old_map = {name: i for i, name in enumerate(old_manifest)}
                for new_i, name in enumerate(new_manifest):
                    if name in old_map:
                        adapted[:, new_i] = buf[:, old_map[name]]
            else:
                common = min(buf.shape[1], param.shape[1])
                adapted[:, :common] = buf[:, :common]
            p_state[buf_name] = adapted
    return opt_state_dict


class BaseCheckpointManager(abc.ABC):
    """Abstract Checkpoint Manager handling atomic local persistence, rotation, and auto-resume.

    Subclasses implement remote storage discovery, download, and upload hooks:
    - `list_remote_checkpoints()`
    - `download_remote_checkpoint(filename)`
    - `upload_artifacts(...)`
    """

    def __init__(
        self,
        local_dir: str | os.PathLike[str] = "./checkpoints",
        *,
        save_every_minutes: float = 20.0,
        save_every_steps: int = 500,
        keep_last_versioned: int = 2,
        is_main_process: bool = True,
    ) -> None:
        self.local_dir = Path(local_dir).resolve()
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.save_every_seconds = max(10.0, float(save_every_minutes) * 60.0)
        self.save_every_steps = max(1, int(save_every_steps))
        self.keep_last_versioned = max(1, int(keep_last_versioned))
        self.is_main_process = is_main_process

        self._last_save_time = time.monotonic()
        self._last_saved_step = -1
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ckpt_uploader"
        )
        self._pending_futures: list[concurrent.futures.Future[None]] = []

    # ------------------------------------------------------------------
    # Abstract Storage Backend Hooks
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def list_remote_checkpoints(self) -> list[str]:
        """Return filenames available on remote backend (e.g. `latest.pt`, `step_001000.pt`)."""

    @abc.abstractmethod
    def download_remote_checkpoint(self, filename: str) -> tuple[Path, str]:
        """Download `filename` from remote backend and return `(local_path, source_uri)`."""

    @abc.abstractmethod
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
        """Upload checkpoint artifacts to remote backend (called from background thread)."""

    # ------------------------------------------------------------------
    # Discovery & Auto-Resume
    # ------------------------------------------------------------------

    @staticmethod
    def rank_checkpoint_filenames(filenames: Sequence[str]) -> list[str]:
        """Order checkpoint candidates so `latest.pt` and highest `step_XXXXXX.pt` come first."""
        step_files: list[tuple[int, str]] = []
        has_latest = False
        for name in filenames:
            base = os.path.basename(name)
            if base == "latest.pt":
                has_latest = True
            else:
                m = STEP_PATTERN.match(base)
                if m:
                    step_files.append((int(m.group(1)), base))

        step_files.sort(key=lambda item: item[0], reverse=True)
        ordered: list[str] = []
        if has_latest:
            ordered.append("latest.pt")
        for _, sname in step_files:
            if sname not in ordered:
                ordered.append(sname)
        return ordered

    def _collect_candidates(self) -> list[tuple[str, str]]:
        candidates: list[tuple[str, str]] = []
        try:
            for fname in self.rank_checkpoint_filenames(self.list_remote_checkpoints()):
                candidates.append(("remote", fname))
        except Exception as exc:
            logger.warning("Could not list remote checkpoints: %s", exc)

        local_names = [p.name for p in self.local_dir.glob("*.pt")]
        for fname in self.rank_checkpoint_filenames(local_names):
            candidates.append(("local", str(self.local_dir / fname)))
        return candidates

    def _load_payload_from_candidate(self, kind: str, ident: str) -> tuple[dict[str, Any], str]:
        if kind == "remote":
            local_file, source_uri = self.download_remote_checkpoint(ident)
            payload = torch.load(local_file, map_location="cpu", weights_only=False)
            return payload, source_uri

        payload = torch.load(ident, map_location="cpu", weights_only=False)
        return payload, f"local://{ident}"

    def auto_resume(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        scaler: torch.amp.GradScaler | None = None,
        device: torch.device | str = "cpu",
    ) -> ResumeState:
        """Automatically discover, download, and restore the newest valid checkpoint."""
        candidates = self._collect_candidates()
        if not candidates:
            logger.info("No existing checkpoint found. Starting fresh from step 0.")
            return ResumeState(resumed=False)

        loaded_payload: dict[str, Any] | None = None
        loaded_source = ""
        for kind, ident in candidates:
            try:
                payload, src = self._load_payload_from_candidate(kind, ident)
                if not isinstance(payload, dict) or "model_state_dict" not in payload:
                    raise ValueError("Missing `model_state_dict` key in checkpoint.")
                if loaded_payload is None or int(payload.get("global_step", 0)) > int(
                    loaded_payload.get("global_step", -1)
                ):
                    loaded_payload = payload
                    loaded_source = src
                if loaded_payload is not None and ident != "latest.pt":
                    break
                if (
                    loaded_payload is not None
                    and ident == "latest.pt"
                    and len(candidates) == 1
                ):
                    break
            except Exception as exc:
                logger.warning(
                    "Skipping unreadable checkpoint candidate (%s:%s): %s", kind, ident, exc
                )

        if loaded_payload is None:
            logger.warning("All checkpoint candidates failed to load. Starting fresh from step 0.")
            return ResumeState(resumed=False)

        raw_model = unwrap_model(model)
        saved_cfg = loaded_payload.get("model_config", {})
        old_manifest = (
            saved_cfg.get("channel_manifest") if isinstance(saved_cfg, dict) else None
        )

        surgery_report = raw_model.load_compatible_state_dict(
            loaded_payload["model_state_dict"],
            old_channel_manifest=old_manifest,
        )

        if optimizer is not None and loaded_payload.get("optimizer_state_dict") is not None:
            try:
                opt_sd = loaded_payload["optimizer_state_dict"]
                if surgery_report.get("performed_surgery"):
                    opt_sd = _adapt_optimizer_state_for_surgery(
                        opt_sd,
                        optimizer=optimizer,
                        stem_param=raw_model.input_block.stem_conv.weight,
                        old_manifest=old_manifest,
                        new_manifest=raw_model.pipeline.channel_manifest,
                    )
                saved_groups = opt_sd.get("param_groups", [])
                if len(saved_groups) == len(optimizer.param_groups):
                    for live_pg, saved_pg in zip(optimizer.param_groups, saved_groups):
                        for hw_key in ("fused", "foreach", "capturable", "differentiable"):
                            if hw_key in live_pg:
                                saved_pg[hw_key] = live_pg[hw_key]
                optimizer.load_state_dict(opt_sd)
                align_optimizer_and_grads(optimizer)
            except Exception as exc:
                logger.warning("Optimizer state incompatible (continuing with fresh moments): %s", exc)

        if scheduler is not None and loaded_payload.get("scheduler_state_dict") is not None:
            try:
                scheduler.load_state_dict(loaded_payload["scheduler_state_dict"])
            except Exception as exc:
                logger.warning("Scheduler state could not be restored: %s", exc)

        if (
            scaler is not None
            and scaler.is_enabled()
            and loaded_payload.get("scaler_state_dict")
        ):
            try:
                scaler.load_state_dict(loaded_payload["scaler_state_dict"])
            except Exception as exc:
                logger.warning("GradScaler state could not be restored: %s", exc)

        global_step = int(loaded_payload.get("global_step", 0))
        samples_seen = int(loaded_payload.get("samples_seen", 0))
        dataset_offset = int(loaded_payload.get("dataset_offset", samples_seen))
        dataset_state = dict(loaded_payload.get("dataset_state", {}))

        self._last_saved_step = global_step
        self._last_save_time = time.monotonic()

        logger.info(
            "Resumed from %s at step=%d (samples_seen=%d, dataset_offset=%d, surgery=%s)",
            loaded_source,
            global_step,
            samples_seen,
            dataset_offset,
            surgery_report.get("performed_surgery"),
        )
        return ResumeState(
            resumed=True,
            global_step=global_step,
            samples_seen=samples_seen,
            dataset_offset=dataset_offset,
            dataset_state=dataset_state,
            source=loaded_source,
            surgery_report=surgery_report,
        )

    # ------------------------------------------------------------------
    # Saving & Non-Blocking Background Persistence
    # ------------------------------------------------------------------

    def should_save(self, global_step: int) -> bool:
        if global_step <= 0 or global_step == self._last_saved_step:
            return False
        if global_step % self.save_every_steps == 0:
            return True
        if (time.monotonic() - self._last_save_time) >= self.save_every_seconds:
            return True
        return False

    def maybe_save(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any | None,
        scaler: torch.amp.GradScaler | None,
        global_step: int,
        samples_seen: int,
        dataset_offset: int,
        dataset_state: dict[str, Any] | None = None,
        extra_metrics: dict[str, Any] | None = None,
    ) -> bool:
        if not self.should_save(global_step):
            return False
        self.save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            global_step=global_step,
            samples_seen=samples_seen,
            dataset_offset=dataset_offset,
            dataset_state=dataset_state,
            extra_metrics=extra_metrics,
        )
        return True

    def save_checkpoint(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any | None,
        scaler: torch.amp.GradScaler | None,
        global_step: int,
        samples_seen: int,
        dataset_offset: int,
        dataset_state: dict[str, Any] | None = None,
        extra_metrics: dict[str, Any] | None = None,
    ) -> Path | None:
        """Snapshot training state to CPU and dispatch local persistence + remote upload in background."""
        self._last_saved_step = global_step
        self._last_save_time = time.monotonic()

        if not self.is_main_process:
            return None

        raw_model = unwrap_model(model)
        clean_model_sd = _clone_to_cpu(strip_compiled_prefix(raw_model.state_dict()))
        model_cfg_dict = raw_model.config.to_dict()

        payload: dict[str, Any] = {
            "global_step": int(global_step),
            "samples_seen": int(samples_seen),
            "dataset_offset": int(dataset_offset),
            "dataset_state": dict(dataset_state or {}),
            "model_config": model_cfg_dict,
            "model_state_dict": clean_model_sd,
            "optimizer_state_dict": _clone_to_cpu(optimizer.state_dict()),
            "scheduler_state_dict": (
                _clone_to_cpu(scheduler.state_dict()) if scheduler is not None else None
            ),
            "scaler_state_dict": (
                _clone_to_cpu(scaler.state_dict())
                if (scaler is not None and scaler.is_enabled())
                else None
            ),
            "metrics": dict(extra_metrics or {}),
            "saved_at_unix": time.time(),
        }

        step_filename = f"step_{global_step:06d}.pt"
        step_path = self.local_dir / step_filename

        self._pending_futures = [f for f in self._pending_futures if not f.done()]
        fut = self._executor.submit(
            self._persist_and_upload_worker, payload, step_filename, model_cfg_dict
        )
        self._pending_futures.append(fut)
        return step_path

    def _persist_and_upload_worker(
        self,
        payload: dict[str, Any],
        step_filename: str,
        model_cfg_dict: dict[str, object],
    ) -> None:
        try:
            self.local_dir.mkdir(parents=True, exist_ok=True)
            step_path = self.local_dir / step_filename
            latest_path = self.local_dir / "latest.pt"
            safetensors_path = self.local_dir / "model.safetensors"
            config_path = self.local_dir / "config.json"

            tmp_pt = self.local_dir / f".{step_filename}.tmp"
            torch.save(payload, tmp_pt)
            os.replace(tmp_pt, step_path)

            tmp_latest = self.local_dir / ".latest.pt.tmp"
            shutil.copy2(step_path, tmp_latest)
            os.replace(tmp_latest, latest_path)

            tmp_safe = self.local_dir / ".model.safetensors.tmp"
            contiguous_sd = {
                k: v.contiguous() for k, v in payload["model_state_dict"].items()
            }
            save_safetensors(
                contiguous_sd,
                str(tmp_safe),
                metadata={"global_step": str(payload["global_step"])},
            )
            os.replace(tmp_safe, safetensors_path)

            tmp_cfg = self.local_dir / ".config.json.tmp"
            tmp_cfg.write_text(
                json.dumps(
                    {
                        **model_cfg_dict,
                        "global_step": payload["global_step"],
                        "samples_seen": payload["samples_seen"],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(tmp_cfg, config_path)

            # Prune stale local `step_XXXXXX.pt` files
            local_step_files: list[tuple[int, Path]] = []
            for p in self.local_dir.glob("step_*.pt"):
                m = STEP_PATTERN.match(p.name)
                if m:
                    local_step_files.append((int(m.group(1)), p))
            local_step_files.sort(key=lambda item: item[0], reverse=True)
            for _, stale_path in local_step_files[self.keep_last_versioned :]:
                stale_path.unlink(missing_ok=True)

            self.upload_artifacts(
                step_path=step_path,
                latest_path=latest_path,
                safetensors_path=safetensors_path,
                config_path=config_path,
                step_filename=step_filename,
                payload=payload,
            )
        except Exception as exc:
            logger.error(
                "Background checkpoint persistence/upload failed for %s: %s",
                step_filename,
                exc,
            )

    def wait_for_pending_uploads(self) -> None:
        for fut in list(self._pending_futures):
            try:
                fut.result()
            except Exception as exc:
                logger.error("Error while awaiting checkpoint upload: %s", exc)
        self._pending_futures.clear()

    def close(self) -> None:
        self.wait_for_pending_uploads()
        self._executor.shutdown(wait=True)


class LocalCheckpointManager(BaseCheckpointManager):
    """Disk-only `BaseCheckpointManager` implementation without remote sync."""

    def list_remote_checkpoints(self) -> list[str]:
        return []

    def download_remote_checkpoint(self, filename: str) -> tuple[Path, str]:
        raise FileNotFoundError(f"LocalCheckpointManager has no remote backend for {filename}")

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
        return None
