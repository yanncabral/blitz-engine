"""Decoupled Portable Multi-Hardware Training Engine for `BlitzEngine`.

100% independent of Knowledge Distillation or any teacher network (`distill.py` plugs into
`Trainer` via the `TrainingObjective` interface). Also ships with `SupervisedChessObjective`
so `python train.py` can train `BlitzEngine` standalone from PGNs or HF datasets.

Hardware & Resilience Features:
- Auto-detects `bfloat16` (A100 / L4, no GradScaler) vs `float16` + `GradScaler` (Tesla T4).
- Maintains a fixed `effective_batch_size` (default `2048`) by adjusting `micro_batch_size`
  and `gradient_accumulation_steps` per GPU.
- Auto-spawns `DistributedDataParallel` across multiple GPUs (e.g. Kaggle `T4 x2`) or uses `torchrun`.
- Integrates with `BaseCheckpointManager` (default: `HuggingFaceCheckpointManager`) for
  auto-resume across Colab/Kaggle and non-blocking async uploads.
"""

from __future__ import annotations

import abc
import argparse
import dataclasses
import gc
import logging
import math
import os
import random
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

# Keep Triton FP fusion enabled and silence Triton 3.9's unset default warning before importing torch
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import chess
import chess.pgn
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from checkpoint_manager import (
    BaseCheckpointManager,
    HuggingFaceCheckpointManager,
    ResumeState,
    align_optimizer_and_grads,
)
from features import (
    DEFAULT_FEATURES,
    FeatureContext,
    FeaturePipeline,
    LichessDivider,
    iter_pgn_positions,
)
from lczero.policy_map import move_to_lc0_index
from model import BlitzEngine, BlitzEngineConfig, supports_native_bf16

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
# Prevent `httpx`/`httpx2` from flooding stdout with 302/206 Parquet range-request logs
for _noisy_logger in (
    "httpx",
    "httpx2",
    "httpcore",
    "httpcore2",
    "urllib3",
    "fsspec",
    "filelock",
    "huggingface_hub.utils._http",
):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)
logger = logging.getLogger("blitz_engine.train")

DEFAULT_HF_DATASET = "Lichess/chess-position-evaluations"


# ============================================================================
# 1. Hardware Auto-Detection, Optimizer & Scheduler Builders
# ============================================================================


@dataclasses.dataclass
class HardwareProfile:
    device: torch.device
    device_name: str
    world_size: int
    rank: int
    local_rank: int
    use_cuda: bool
    use_amp: bool
    amp_dtype: torch.dtype
    use_scaler: bool
    channels_last: bool
    micro_batch_size: int
    grad_accum_steps: int
    effective_batch_size: int


def detect_hardware_profile(
    *,
    effective_batch_size: int | None = None,
    override_micro_batch: int | None = None,
    rank: int = 0,
    local_rank: int = 0,
    world_size: int = 1,
) -> HardwareProfile:
    """Detect GPU capabilities (A100 / L4 / T4 / CPU) and compute batching + AMP precision."""
    if torch.cuda.is_available():
        resolved_effective = 2048 if effective_batch_size is None else int(effective_batch_size)
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        props = torch.cuda.get_device_properties(local_rank)
        vram_gb = props.total_memory / (1024**3)
        gpu_name = props.name

        bf16_ok = supports_native_bf16(local_rank)
        amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
        use_scaler = not bf16_ok

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

        if override_micro_batch is not None and override_micro_batch > 0:
            micro = override_micro_batch
        elif vram_gb >= 36.0 or "A100" in gpu_name or "H100" in gpu_name:
            micro = 2048
        elif vram_gb >= 20.0 or "L4" in gpu_name:
            micro = 1024
        elif vram_gb >= 12.0 or "T4" in gpu_name:
            micro = 512
        else:
            micro = 256

        max_per_gpu = max(1, resolved_effective // world_size)
        micro = min(micro, max_per_gpu)
        while micro > 1 and (resolved_effective % (micro * world_size)) != 0:
            micro //= 2

        grad_accum = max(1, resolved_effective // (micro * world_size))
        actual_effective = micro * world_size * grad_accum

        return HardwareProfile(
            device=device,
            device_name=f"{gpu_name} ({vram_gb:.1f} GB)",
            world_size=world_size,
            rank=rank,
            local_rank=local_rank,
            use_cuda=True,
            use_amp=True,
            amp_dtype=amp_dtype,
            use_scaler=use_scaler,
            channels_last=True,
            micro_batch_size=micro,
            grad_accum_steps=grad_accum,
            effective_batch_size=actual_effective,
        )

    device = torch.device("cpu")
    resolved_effective = 32 if effective_batch_size is None else int(effective_batch_size)
    micro = (
        override_micro_batch
        if (override_micro_batch and override_micro_batch > 0)
        else min(32, resolved_effective)
    )
    grad_accum = max(1, resolved_effective // micro)
    return HardwareProfile(
        device=device,
        device_name="CPU",
        world_size=1,
        rank=0,
        local_rank=0,
        use_cuda=False,
        use_amp=False,
        amp_dtype=torch.float32,
        use_scaler=False,
        channels_last=False,
        micro_batch_size=micro,
        grad_accum_steps=grad_accum,
        effective_batch_size=micro * grad_accum,
    )


def build_optimizer(
    model: BlitzEngine,
    *,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    use_cuda: bool = True,
) -> torch.optim.AdamW:
    """Create `AdamW(..., fused=True)` with safe fallback if fused kernel is unavailable."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "norm" not in name:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    if use_cuda:
        try:
            return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.99), fused=True)
        except (RuntimeError, TypeError, ValueError):
            logger.warning(
                "`AdamW(fused=True)` unsupported on this build; falling back to standard AdamW."
            )
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.99))


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int = 500,
    max_steps: int = 100_000,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def move_input_tensor(x: torch.Tensor, hw: HardwareProfile) -> torch.Tensor:
    if hw.channels_last and x.ndim == 4:
        return x.to(hw.device, non_blocking=True, memory_format=torch.channels_last)
    return x.to(hw.device, non_blocking=True)


# ============================================================================
# 2. Abstract Training Objective Interface
# ============================================================================


class TrainingObjective(abc.ABC):
    """Strategy interface decoupling `Trainer` from distillation / supervised / RL objectives."""

    def setup(self, hw: HardwareProfile, is_main: bool) -> None:
        """Optional per-rank setup hook executed before training starts."""

    @abc.abstractmethod
    def create_dataset(
        self,
        pipeline: FeaturePipeline,
        *,
        start_offset: int,
        rank: int,
        world_size: int,
    ) -> IterableDataset[Any]:
        """Return a resumable sharded `IterableDataset` yielding batches for `compute_loss`."""

    @abc.abstractmethod
    def compute_loss(
        self,
        train_model: torch.nn.Module,
        batch: Any,
        num_loops: int,
        hw: HardwareProfile,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Forward `train_model` and return `(loss_tensor, detached_metrics_dict)`."""

    def dataset_state(self) -> dict[str, Any]:
        return {}


# ============================================================================
# 3. Built-In Standalone Supervised Objective (No Teacher Needed)
# ============================================================================


def _cp_mate_to_wdl(cp: float | None, mate: float | None, turn: chess.Color) -> list[float]:
    """Convert Stockfish/Lichess white-relative `cp`/`mate` into side-to-move `[W, D, L]` target."""
    if mate is not None:
        sign = 1.0 if mate > 0 else -1.0
        if turn == chess.BLACK:
            sign = -sign
        return [1.0, 0.0, 0.0] if sign > 0 else [0.0, 0.0, 1.0]

    cp_val = float(cp or 0.0)
    if turn == chess.BLACK:
        cp_val = -cp_val
    # Standard Lc0/Stockfish WDL logistic curve (~111.7cp scaling)
    win_prob = 1.0 / (1.0 + math.exp(-max(-4000.0, min(4000.0, cp_val)) / 150.0))
    return [win_prob, 0.0, 1.0 - win_prob]


def _pgn_result_to_wdl(result: str, turn: chess.Color) -> list[float]:
    if result == "1-0":
        return [1.0, 0.0, 0.0] if turn == chess.WHITE else [0.0, 0.0, 1.0]
    if result == "0-1":
        return [0.0, 0.0, 1.0] if turn == chess.WHITE else [1.0, 0.0, 0.0]
    return [0.0, 1.0, 0.0]


class SupervisedChessIterableDataset(IterableDataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Streams `(student_Cx8x8, move_target_idx, wdl_target_3)` from PGNs or HF datasets."""

    def __init__(
        self,
        pipeline: FeaturePipeline,
        *,
        data_path: str | None = None,
        hf_dataset: str = DEFAULT_HF_DATASET,
        hf_split: str = "train",
        start_offset: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.data_path = data_path
        self.hf_dataset = hf_dataset
        self.hf_split = hf_split
        self.start_offset = max(0, int(start_offset))
        self.rank = rank
        self.world_size = max(1, world_size)

    def _shard_info(self) -> tuple[int, int]:
        winfo = get_worker_info()
        num_workers = winfo.num_workers if winfo is not None else 1
        worker_id = winfo.id if winfo is not None else 0
        return self.rank * num_workers + worker_id, self.world_size * num_workers

    def _iter_pgn(self, path: Path, shard_id: int, total_shards: int) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        idx = 0
        while True:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                while True:
                    game = chess.pgn.read_game(f)
                    if game is None:
                        break
                    result = game.headers.get("Result", "1/2-1/2")
                    for sample in iter_pgn_positions(game, include_terminal=False):
                        if sample.next_move is None:
                            continue
                        if idx >= self.start_offset and (idx % total_shards) == shard_id:
                            ctx = FeatureContext(
                                game_phase=sample.game_phase, ply_index=sample.ply_index
                            )
                            x = self.pipeline.encode_board(sample.board, ctx=ctx)
                            move_idx = move_to_lc0_index(sample.next_move, sample.board.turn)
                            wdl = _pgn_result_to_wdl(result, sample.board.turn)
                            yield (
                                torch.from_numpy(x),
                                torch.tensor(move_idx, dtype=torch.long),
                                torch.tensor(wdl, dtype=torch.float32),
                            )
                        idx += 1
            if idx == 0:
                raise RuntimeError(f"No valid PGN positions found in {path}")

    def _iter_hf(self, shard_id: int, total_shards: int) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        from datasets import load_dataset

        token = (os.environ.get("HF_TOKEN") or "").strip() or None
        while True:
            ds = load_dataset(
                self.hf_dataset, split=self.hf_split, streaming=True, token=token
            )
            if self.start_offset > 0:
                ds = ds.skip(self.start_offset)
            row_idx = 0
            last_fen: str | None = None
            for row in ds:
                if (row_idx % total_shards) != shard_id:
                    row_idx += 1
                    continue
                row_idx += 1
                fen = row.get("fen") or row.get("FEN")
                line = row.get("line") or row.get("best_move") or ""
                if not isinstance(fen, str) or not isinstance(line, str) or not line.strip():
                    continue
                if fen == last_fen:
                    continue
                last_fen = fen
                try:
                    board = chess.Board(fen)
                    mv = chess.Move.from_uci(line.strip().split()[0])
                    if mv not in board.legal_moves:
                        continue
                    ctx = FeatureContext(game_phase=LichessDivider.classify_board(board))
                    x = self.pipeline.encode_board(board, ctx=ctx)
                    move_idx = move_to_lc0_index(mv, board.turn)
                    wdl = _cp_mate_to_wdl(row.get("cp"), row.get("mate"), board.turn)
                    yield (
                        torch.from_numpy(x),
                        torch.tensor(move_idx, dtype=torch.long),
                        torch.tensor(wdl, dtype=torch.float32),
                    )
                except ValueError:
                    continue
            self.start_offset = 0

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        shard_id, total_shards = self._shard_info()
        if self.data_path:
            yield from self._iter_pgn(Path(self.data_path), shard_id, total_shards)
        else:
            yield from self._iter_hf(shard_id, total_shards)


class SupervisedChessObjective(TrainingObjective):
    """Standalone supervised training objective (CrossEntropy move policy + WDL outcome)."""

    def __init__(
        self,
        *,
        data_path: str | None = None,
        hf_dataset: str = DEFAULT_HF_DATASET,
        wdl_alpha: float = 0.5,
    ) -> None:
        self.data_path = data_path
        self.hf_dataset = hf_dataset
        self.wdl_alpha = float(wdl_alpha)

    def create_dataset(
        self,
        pipeline: FeaturePipeline,
        *,
        start_offset: int,
        rank: int,
        world_size: int,
    ) -> IterableDataset[Any]:
        return SupervisedChessIterableDataset(
            pipeline=pipeline,
            data_path=self.data_path,
            hf_dataset=self.hf_dataset,
            start_offset=start_offset,
            rank=rank,
            world_size=world_size,
        )

    def compute_loss(
        self,
        train_model: torch.nn.Module,
        batch: Any,
        num_loops: int,
        hw: HardwareProfile,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        student_x, move_targets, wdl_targets = batch
        student_x = move_input_tensor(student_x, hw)
        move_targets = move_targets.to(hw.device, non_blocking=True)
        wdl_targets = wdl_targets.to(hw.device, non_blocking=True)

        amp_device = "cuda" if hw.use_cuda else "cpu"
        with torch.amp.autocast(device_type=amp_device, dtype=hw.amp_dtype, enabled=hw.use_amp):
            pol_logits, wdl_logits = train_model(student_x, num_loops=num_loops)
            policy_loss = F.cross_entropy(pol_logits.float(), move_targets)
            value_loss = F.kl_div(
                F.log_softmax(wdl_logits.float(), dim=-1),
                wdl_targets.float(),
                reduction="batchmean",
            )
            total_loss = policy_loss + self.wdl_alpha * value_loss

        return total_loss, {
            "policy_loss": float(policy_loss.detach().item()),
            "value_loss": float(value_loss.detach().item()),
        }

    def dataset_state(self) -> dict[str, Any]:
        return {"mode": "supervised", "hf_dataset": self.hf_dataset, "data_path": self.data_path}


# ============================================================================
# 4. Generic Multi-Hardware Trainer
# ============================================================================


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Trainer:
    """Generic portable training engine supporting DDP, AMP, `torch.compile`, and HF Auto-Resume."""

    def __init__(
        self,
        args: argparse.Namespace,
        objective: TrainingObjective,
        checkpoint_manager_factory: Callable[[HardwareProfile, bool], BaseCheckpointManager]
        | None = None,
    ) -> None:
        self.args = args
        self.objective = objective
        self.checkpoint_manager_factory = checkpoint_manager_factory

    def _default_checkpoint_manager(
        self, is_main: bool
    ) -> BaseCheckpointManager:
        return HuggingFaceCheckpointManager(
            local_dir=self.args.checkpoint_dir,
            repo_id=self.args.hf_repo_id,
            token=self.args.hf_token,
            save_every_minutes=self.args.save_every_minutes,
            save_every_steps=self.args.save_every_steps,
            keep_last_versioned=2,
            is_main_process=is_main,
        )

    def run_worker(self, local_rank: int, world_size: int) -> None:
        args = self.args
        is_ddp = world_size > 1
        rank = int(os.environ.get("RANK", local_rank))
        if is_ddp and not dist.is_initialized():
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

        is_main = rank == 0
        hw = detect_hardware_profile(
            effective_batch_size=args.effective_batch_size,
            override_micro_batch=args.micro_batch_size,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
        )

        if is_main:
            logger.info(
                "Hardware Profile: %s | world_size=%d | dtype=%s | scaler=%s | micro_batch=%d | grad_accum=%d | effective_batch=%d",
                hw.device_name,
                hw.world_size,
                hw.amp_dtype,
                hw.use_scaler,
                hw.micro_batch_size,
                hw.grad_accum_steps,
                hw.effective_batch_size,
            )

        # Objective setup (e.g., Rank 0 downloads teacher weights before barrier)
        self.objective.setup(hw, is_main=is_main)
        if is_ddp:
            dist.barrier()

        feature_names = [f.strip() for f in args.features.split(",") if f.strip()]
        config = BlitzEngineConfig(
            feature_names=feature_names,
            channels=args.channels,
            max_loops=4,
        )
        student = BlitzEngine(config=config)
        if hw.channels_last:
            student = student.to(device=hw.device, memory_format=torch.channels_last)
        else:
            student = student.to(device=hw.device)

        if is_main:
            logger.info(
                "Initialized BlitzEngine (%s params | %d input channels | features=%s)",
                f"{student.count_parameters():,}",
                student.in_channels,
                feature_names,
            )

        optimizer = build_optimizer(
            student, lr=args.lr, weight_decay=args.weight_decay, use_cuda=hw.use_cuda
        )
        scheduler = build_warmup_cosine_scheduler(
            optimizer, warmup_steps=args.warmup_steps, max_steps=args.max_steps
        )
        scaler = torch.amp.GradScaler("cuda", enabled=hw.use_scaler) if hw.use_cuda else None

        ckpt_manager = (
            self.checkpoint_manager_factory(hw, is_main)
            if self.checkpoint_manager_factory is not None
            else self._default_checkpoint_manager(is_main)
        )

        if is_main:
            resume_state = ckpt_manager.auto_resume(
                model=student,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=hw.device,
            )
        else:
            resume_state = ResumeState()

        if is_ddp:
            obj_list = [resume_state]
            dist.broadcast_object_list(obj_list, src=0)
            resume_state = obj_list[0]
            if not is_main and resume_state.resumed:
                ckpt_manager.auto_resume(
                    model=student,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    device=hw.device,
                )
            dist.barrier()

        train_model: torch.nn.Module = student
        if is_ddp:
            train_model = DDP(
                train_model,
                device_ids=[local_rank] if hw.use_cuda else None,
                find_unused_parameters=False,
            )

        if args.compile and hw.use_cuda:
            try:
                train_model = torch.compile(train_model, dynamic=True)  # type: ignore[assignment]
                if is_main:
                    logger.info("Enabled `torch.compile(model, dynamic=True)`.")
            except Exception as comp_exc:
                if is_main:
                    logger.warning(
                        "`torch.compile` unavailable (%s); continuing in eager mode.", comp_exc
                    )

        num_workers = (2 if hw.use_cuda else 0) if args.num_workers is None else int(args.num_workers)
        dataset = self.objective.create_dataset(
            student.pipeline,
            start_offset=resume_state.dataset_offset,
            rank=rank,
            world_size=world_size,
        )
        loader = DataLoader(
            dataset,
            batch_size=hw.micro_batch_size,
            num_workers=num_workers,
            pin_memory=hw.use_cuda,
            drop_last=True,
            prefetch_factor=2 if num_workers > 0 else None,
        )
        batch_iter: Any = iter(loader)
        if is_main and resume_state.global_step < args.max_steps:
            logger.info("Connecting to dataset stream and preparing first batch (workers=%d)...", num_workers)

        stop_requested = False

        def _handle_signal(signum: int, _frame: Any) -> None:
            nonlocal stop_requested
            stop_requested = True
            if is_main:
                logger.warning(
                    "Received signal %d — saving checkpoint cleanly before exit...", signum
                )

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        global_step = resume_state.global_step
        samples_seen = resume_state.samples_seen
        dataset_offset = resume_state.dataset_offset

        train_model.train()
        step_t0 = time.perf_counter()
        last_metrics: dict[str, float] = {}

        try:
            while global_step < args.max_steps and not stop_requested:
                optimizer.zero_grad(set_to_none=True)

                loop_rng = random.Random(args.seed + global_step * 7919)
                num_loops = loop_rng.choice((1, 2, 3, 4))

                accum_loss = 0.0
                accum_metrics: dict[str, float] = {}

                for micro_idx in range(hw.grad_accum_steps):
                    batch = next(batch_iter)
                    sync_ctx = (
                        train_model.no_sync()  # type: ignore[operator]
                        if (
                            is_ddp
                            and hasattr(train_model, "no_sync")
                            and micro_idx < hw.grad_accum_steps - 1
                        )
                        else torch.enable_grad()
                    )
                    with sync_ctx:
                        raw_loss, step_metrics = self.objective.compute_loss(
                            train_model=train_model,
                            batch=batch,
                            num_loops=num_loops,
                            hw=hw,
                        )
                        scaled_loss = raw_loss / hw.grad_accum_steps
                        if scaler is not None and scaler.is_enabled():
                            scaler.scale(scaled_loss).backward()
                        else:
                            scaled_loss.backward()

                    accum_loss += float(raw_loss.detach().item()) / hw.grad_accum_steps
                    for k, v in step_metrics.items():
                        accum_metrics[k] = accum_metrics.get(k, 0.0) + float(v) / hw.grad_accum_steps

                align_optimizer_and_grads(optimizer)
                if scaler is not None and scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
                    optimizer.step()

                scheduler.step()
                global_step += 1
                samples_seen += hw.effective_batch_size
                dataset_offset += hw.effective_batch_size
                last_metrics = {"loss": accum_loss, **accum_metrics, "last_loops": float(num_loops)}

                if is_main and (global_step % args.log_every == 0 or global_step == 1):
                    elapsed = max(1e-6, time.perf_counter() - step_t0)
                    steps_measured = args.log_every if global_step > 1 else 1
                    pos_per_sec = (hw.effective_batch_size * steps_measured) / elapsed
                    cur_lr = optimizer.param_groups[0]["lr"]
                    metrics_str = ", ".join(
                        f"{k}={v:.4f}" for k, v in accum_metrics.items()
                    )
                    logger.info(
                        "step=%06d | loops=%d | loss=%.4f (%s) | lr=%.2e | %.0f pos/s | samples=%s",
                        global_step,
                        num_loops,
                        accum_loss,
                        metrics_str,
                        cur_lr,
                        pos_per_sec,
                        f"{samples_seen:,}",
                    )
                    step_t0 = time.perf_counter()

                ckpt_manager.maybe_save(
                    model=train_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    global_step=global_step,
                    samples_seen=samples_seen,
                    dataset_offset=dataset_offset,
                    dataset_state=self.objective.dataset_state(),
                    extra_metrics=last_metrics,
                )

            if is_main and global_step > resume_state.global_step:
                ckpt_manager.save_checkpoint(
                    model=train_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    global_step=global_step,
                    samples_seen=samples_seen,
                    dataset_offset=dataset_offset,
                    dataset_state=self.objective.dataset_state(),
                    extra_metrics=last_metrics,
                )
        finally:
            try:
                ds_iter = getattr(batch_iter, "_dataset_iter", None)
                if ds_iter is not None and hasattr(ds_iter, "close"):
                    ds_iter.close()
            except Exception:
                pass
            del batch_iter, loader
            gc.collect()
            ckpt_manager.close()
            if is_ddp and dist.is_initialized():
                dist.destroy_process_group()


def _spawn_entry(local_rank: int, world_size: int, trainer: Trainer) -> None:
    trainer.run_worker(local_rank, world_size)


def run_training(
    args: argparse.Namespace,
    objective: TrainingObjective,
    checkpoint_manager_factory: Callable[[HardwareProfile, bool], BaseCheckpointManager]
    | None = None,
) -> None:
    """Launch `Trainer` seamlessly across single GPU, `mp.spawn` multi-GPU, `torchrun`, or CPU."""
    trainer = Trainer(
        args=args,
        objective=objective,
        checkpoint_manager_factory=checkpoint_manager_factory,
    )

    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])
        trainer.run_worker(local_rank, world_size)
        return

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if args.auto_ddp and gpu_count > 1:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(_find_free_port()))
        logger.info("Detected %d GPUs — auto-spawning DistributedDataParallel.", gpu_count)
        mp.spawn(_spawn_entry, args=(gpu_count, trainer), nprocs=gpu_count, join=True)
        return

    trainer.run_worker(0, 1)


def add_common_train_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register shared architecture, optimization, hardware, and checkpoint CLI arguments."""
    parser.add_argument(
        "--features",
        type=str,
        default=",".join(DEFAULT_FEATURES),
        help="Comma-separated plug-and-play feature names appended to the 12 base piece planes.",
    )
    parser.add_argument("--channels", type=int, default=128, help="Latent trunk channels.")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--hf-repo-id", type=str, default=None, help="Overrides HF_REPO_ID env var.")
    parser.add_argument("--hf-token", type=str, default=None, help="Overrides HF_TOKEN env var.")

    parser.add_argument("--data-path", type=str, default=None, help="Optional local `.pgn`/`.fen` path.")
    parser.add_argument("--hf-dataset", type=str, default=DEFAULT_HF_DATASET)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader workers (defaults to 2 on CUDA, 0 on CPU).",
    )

    parser.add_argument(
        "--effective-batch-size",
        type=int,
        default=None,
        help="Global batch size across all GPUs & grad-accum (defaults to 2048 on CUDA, 32 on CPU).",
    )
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=100_000)
    parser.add_argument("--wdl-alpha", type=float, default=0.5)

    parser.add_argument("--save-every-minutes", type=float, default=20.0)
    parser.add_argument("--save-every-steps", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use `torch.compile(model, dynamic=True)` when running on CUDA.",
    )
    parser.add_argument(
        "--auto-ddp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-spawn DistributedDataParallel across all GPUs (e.g. Kaggle T4 x2).",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BlitzEngine — Standalone Portable Supervised Training (`train.py`)"
    )
    add_common_train_args(parser)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    objective = SupervisedChessObjective(
        data_path=args.data_path,
        hf_dataset=args.hf_dataset,
        wdl_alpha=args.wdl_alpha,
    )
    run_training(args, objective)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
