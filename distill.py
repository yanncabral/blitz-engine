"""On-the-Fly Leela Chess Zero (Lc0) Knowledge Distillation Pipeline for `BlitzEngine`.

Decoupled from the core training infrastructure in `train.py`: implements `Lc0DistillObjective`
(plugging into `Trainer` via `TrainingObjective`), paired `(student_C, lc0_112)` FEN/PGN converters,
and the `distill.py` CLI entrypoint.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Iterator, Sequence

# Keep Triton FP fusion enabled and silence Triton 3.9's unset default warning before importing torch
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import chess
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, get_worker_info

from features import (
    FeatureContext,
    FeaturePipeline,
    LichessDivider,
    get_default_pipeline,
    iter_pgn_positions,
)
from lczero import (
    DEFAULT_LC0_TEACHER_URL,
    LC0_INPUT_CLASSICAL_112,
    Lc0TeacherNet,
    encode_lc0_112_planes,
    ensure_lc0_weights,
    legal_move_mask,
    load_lc0_teacher,
)
from train import (
    DEFAULT_HF_DATASET,
    HardwareProfile,
    TrainingObjective,
    add_common_train_args,
    move_input_tensor,
    run_training,
)

logger = logging.getLogger("blitz_engine.distill")


# ============================================================================
# 1. Paired Student + Lc0 Teacher Tensor Converters (FEN & PGN)
# ============================================================================


def fen_to_tensors(
    fen: str,
    pipeline: FeaturePipeline | None = None,
    *,
    lc0_input_format: int = LC0_INPUT_CLASSICAL_112,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a single FEN into `(student_tensor_Cx8x8, lc0_tensor_112x8x8)`."""
    pipe = pipeline or get_default_pipeline()
    board = chess.Board(fen)
    ctx = FeatureContext(game_phase=LichessDivider.classify_board(board))
    student_np = pipe.encode_board(board, ctx=ctx)
    lc0_np = encode_lc0_112_planes(board, input_format=lc0_input_format)
    return torch.from_numpy(student_np), torch.from_numpy(lc0_np)


def pgn_to_tensors(
    pgn_source: str | io.TextIOBase,
    pipeline: FeaturePipeline | None = None,
    *,
    lc0_input_format: int = LC0_INPUT_CLASSICAL_112,
    include_terminal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert PGN game(s) into paired `(student_NxCx8x8, lc0_Nx112x8x8)` tensors."""
    pipe = pipeline or get_default_pipeline()
    samples = list(iter_pgn_positions(pgn_source, include_terminal=include_terminal))
    if not samples:
        return (
            torch.zeros((0, pipe.num_channels, 8, 8), dtype=torch.float32),
            torch.zeros((0, 112, 8, 8), dtype=torch.float32),
        )

    n = len(samples)
    student_batch = np.zeros((n, pipe.num_channels, 8, 8), dtype=np.float32)
    lc0_batch = np.zeros((n, 112, 8, 8), dtype=np.float32)
    for idx, sample in enumerate(samples):
        ctx = FeatureContext(game_phase=sample.game_phase, ply_index=sample.ply_index)
        pipe.encode_board(sample.board, ctx=ctx, out=student_batch[idx])
        encode_lc0_112_planes(
            sample.history,
            input_format=lc0_input_format,
            out=lc0_batch[idx],
        )
    return torch.from_numpy(student_batch), torch.from_numpy(lc0_batch)


# ============================================================================
# 2. Resumable Distillation Streaming Dataset
# ============================================================================


class DistillChessIterableDataset(IterableDataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Streams paired `(student_Cx8x8, lc0_112x8x8, legal_mask_1858)` tensors with exact resume."""

    def __init__(
        self,
        pipeline: FeaturePipeline,
        *,
        data_source: str = "hf",
        data_path: str | None = None,
        hf_dataset: str = DEFAULT_HF_DATASET,
        hf_split: str = "train",
        lc0_input_format: int = LC0_INPUT_CLASSICAL_112,
        start_offset: int = 0,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.data_source = data_source
        self.data_path = data_path
        self.hf_dataset = hf_dataset
        self.hf_split = hf_split
        self.lc0_input_format = lc0_input_format
        self.start_offset = max(0, int(start_offset))
        self.rank = rank
        self.world_size = max(1, world_size)
        self.seed = seed

    def _shard_info(self) -> tuple[int, int]:
        winfo = get_worker_info()
        num_workers = winfo.num_workers if winfo is not None else 1
        worker_id = winfo.id if winfo is not None else 0
        return self.rank * num_workers + worker_id, self.world_size * num_workers

    def _encode_single_board(
        self, board: chess.Board
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx = FeatureContext(game_phase=LichessDivider.classify_board(board))
        s_np = self.pipeline.encode_board(board, ctx=ctx)
        t_np = encode_lc0_112_planes(board, input_format=self.lc0_input_format)
        mask = legal_move_mask(board)
        return torch.from_numpy(s_np), torch.from_numpy(t_np), mask

    def _iter_local_file(
        self, path: Path, shard_id: int, total_shards: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        suffix = path.suffix.lower()
        idx = 0
        while True:
            if suffix == ".pgn":
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    for sample in iter_pgn_positions(f, include_terminal=False):
                        if sample.board.is_game_over():
                            continue
                        if idx >= self.start_offset and (idx % total_shards) == shard_id:
                            ctx = FeatureContext(
                                game_phase=sample.game_phase, ply_index=sample.ply_index
                            )
                            s_np = self.pipeline.encode_board(sample.board, ctx=ctx)
                            t_np = encode_lc0_112_planes(
                                sample.history, input_format=self.lc0_input_format
                            )
                            yield (
                                torch.from_numpy(s_np),
                                torch.from_numpy(t_np),
                                legal_move_mask(sample.board),
                            )
                        idx += 1
            else:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        fen = line.strip()
                        if not fen or fen.startswith("#"):
                            continue
                        if idx >= self.start_offset and (idx % total_shards) == shard_id:
                            try:
                                board = chess.Board(fen)
                                if not board.is_game_over():
                                    yield self._encode_single_board(board)
                            except ValueError:
                                pass
                        idx += 1
            if idx == 0:
                raise RuntimeError(f"No valid positions found in local file {path}")

    def _iter_hf_streaming(
        self, shard_id: int, total_shards: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        from datasets import load_dataset

        token = (os.environ.get("HF_TOKEN") or "").strip() or None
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
            if isinstance(fen, str) and fen:
                if fen == last_fen:
                    continue
                last_fen = fen
                try:
                    board = chess.Board(fen)
                    if not board.is_game_over():
                        yield self._encode_single_board(board)
                except ValueError:
                    continue
                continue

            pgn_txt = row.get("movetext") or row.get("pgn") or row.get("moves")
            if isinstance(pgn_txt, str) and pgn_txt:
                for sample in iter_pgn_positions(pgn_txt, include_terminal=False):
                    if sample.board.is_game_over():
                        continue
                    ctx = FeatureContext(
                        game_phase=sample.game_phase, ply_index=sample.ply_index
                    )
                    s_np = self.pipeline.encode_board(sample.board, ctx=ctx)
                    t_np = encode_lc0_112_planes(
                        sample.history, input_format=self.lc0_input_format
                    )
                    yield (
                        torch.from_numpy(s_np),
                        torch.from_numpy(t_np),
                        legal_move_mask(sample.board),
                    )

    def _iter_selfgen(
        self, shard_id: int, total_shards: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        rng = random.Random(self.seed + shard_id * 100_003 + self.start_offset)
        while True:
            board = chess.Board()
            boards: list[chess.Board] = [board.copy(stack=False)]
            max_plies = rng.randint(24, 110)
            for _ in range(max_plies):
                legal = list(board.legal_moves)
                if not legal or board.is_game_over():
                    break
                captures = [m for m in legal if board.is_capture(m)]
                mv = rng.choice(captures) if (captures and rng.random() < 0.35) else rng.choice(legal)
                board.push(mv)
                boards.append(board.copy(stack=False))

            division = LichessDivider.divide(boards)
            for idx in range(max(0, len(boards) - 1)):
                if boards[idx].is_game_over():
                    continue
                hist = boards[max(0, idx - 7) : idx + 1]
                ctx = FeatureContext(game_phase=division.phase_at(idx), ply_index=idx)
                s_np = self.pipeline.encode_board(boards[idx], ctx=ctx)
                t_np = encode_lc0_112_planes(hist, input_format=self.lc0_input_format)
                yield (
                    torch.from_numpy(s_np),
                    torch.from_numpy(t_np),
                    legal_move_mask(boards[idx]),
                )

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        shard_id, total_shards = self._shard_info()
        if self.data_path:
            yield from self._iter_local_file(Path(self.data_path), shard_id, total_shards)
            return
        if self.data_source == "selfgen":
            yield from self._iter_selfgen(shard_id, total_shards)
            return

        while True:
            try:
                yield from self._iter_hf_streaming(shard_id, total_shards)
                self.start_offset = 0
            except Exception as exc:
                logger.warning(
                    "HF dataset stream interrupted (%s); falling back to generated legal rollouts.",
                    exc,
                )
                yield from self._iter_selfgen(shard_id, total_shards)
                return


# ============================================================================
# 3. Knowledge Distillation Loss & Objective
# ============================================================================


def compute_distillation_loss(
    student_policy: torch.Tensor,
    student_wdl: torch.Tensor,
    teacher_policy: torch.Tensor,
    teacher_wdl: torch.Tensor,
    *,
    legal_mask: torch.Tensor | None = None,
    temperature: float = 2.0,
    wdl_alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute legal-move Policy KL (scaled by `T^2`) + `alpha *` Value WDL KL in float32.

    Lc0 networks only train on legal moves, leaving illegal move logits uncalibrated.
    Masking illegal moves to `-1e9` before `softmax` / `log_softmax` focuses 100% of
    the distillation gradient on the legal moves while staying NaN-free.
    """
    t = float(temperature)
    s_pol = student_policy.float()
    t_pol = teacher_policy.float()
    if legal_mask is not None:
        illegal = ~legal_mask
        s_pol = s_pol.masked_fill(illegal, -1e9)
        t_pol = t_pol.masked_fill(illegal, -1e9)

    s_pol_logp = F.log_softmax(s_pol / t, dim=-1)
    t_pol_prob = F.softmax(t_pol / t, dim=-1)
    policy_loss = F.kl_div(s_pol_logp, t_pol_prob, reduction="batchmean") * (t * t)

    s_wdl_logp = F.log_softmax(student_wdl.float(), dim=-1)
    t_wdl_prob = F.softmax(teacher_wdl.float(), dim=-1)
    value_loss = F.kl_div(s_wdl_logp, t_wdl_prob, reduction="batchmean")

    total_loss = policy_loss + float(wdl_alpha) * value_loss
    return total_loss, policy_loss.detach(), value_loss.detach()


class Lc0DistillObjective(TrainingObjective):
    """Pluggable Lc0 Knowledge Distillation objective for `train.Trainer`."""

    def __init__(
        self,
        *,
        lc0_weights: str | None = None,
        weights_dir: str = "./weights",
        data_source: str = "hf",
        data_path: str | None = None,
        hf_dataset: str = DEFAULT_HF_DATASET,
        temperature: float = 2.0,
        wdl_alpha: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.lc0_weights = lc0_weights
        self.weights_dir = weights_dir
        self.data_source = data_source
        self.data_path = data_path
        self.hf_dataset = hf_dataset
        self.temperature = float(temperature)
        self.wdl_alpha = float(wdl_alpha)
        self.seed = seed
        self.teacher: Lc0TeacherNet | None = None

    def setup(self, hw: HardwareProfile, is_main: bool) -> None:
        if is_main:
            ensure_lc0_weights(self.lc0_weights, cache_dir=self.weights_dir)
        # Note: `Trainer.run_worker` executes a DDP barrier right after `setup()`.
        if is_main or not torch.distributed.is_initialized():
            self._load_teacher(hw)

    def _ensure_teacher_loaded(self, hw: HardwareProfile) -> Lc0TeacherNet:
        if self.teacher is None:
            self._load_teacher(hw)
        assert self.teacher is not None
        return self.teacher

    def _load_teacher(self, hw: HardwareProfile) -> None:
        self.teacher = load_lc0_teacher(
            self.lc0_weights,
            device=hw.device,
            cache_dir=self.weights_dir,
            channels_last=hw.channels_last,
        )
        if hw.rank == 0:
            logger.info(
                "Loaded frozen Lc0 Teacher (%dx%d, policy_fmt=%d, value_fmt=%d, input_fmt=%d)",
                self.teacher.channels,
                self.teacher.num_blocks,
                self.teacher.policy_format,
                self.teacher.value_format,
                self.teacher.input_format,
            )

    def create_dataset(
        self,
        pipeline: FeaturePipeline,
        *,
        start_offset: int,
        rank: int,
        world_size: int,
    ) -> IterableDataset[Any]:
        input_fmt = (
            self.teacher.input_format
            if self.teacher is not None
            else LC0_INPUT_CLASSICAL_112
        )
        return DistillChessIterableDataset(
            pipeline=pipeline,
            data_source=self.data_source,
            data_path=self.data_path,
            hf_dataset=self.hf_dataset,
            lc0_input_format=input_fmt,
            start_offset=start_offset,
            rank=rank,
            world_size=world_size,
            seed=self.seed,
        )

    def compute_loss(
        self,
        train_model: torch.nn.Module,
        batch: Any,
        num_loops: int,
        hw: HardwareProfile,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        teacher = self._ensure_teacher_loaded(hw)
        student_x, lc0_x, legal_mask = batch
        student_x = move_input_tensor(student_x, hw)
        lc0_x = move_input_tensor(lc0_x, hw)
        legal_mask = legal_mask.to(hw.device, non_blocking=True)

        amp_device = "cuda" if hw.use_cuda else "cpu"
        with torch.no_grad(), torch.amp.autocast(
            device_type=amp_device, dtype=hw.amp_dtype, enabled=hw.use_amp
        ):
            teacher_pol, teacher_wdl = teacher(lc0_x)

        with torch.amp.autocast(
            device_type=amp_device, dtype=hw.amp_dtype, enabled=hw.use_amp
        ):
            student_pol, student_wdl = train_model(student_x, num_loops=num_loops)
            total_loss, pol_l, val_l = compute_distillation_loss(
                student_pol,
                student_wdl,
                teacher_pol,
                teacher_wdl,
                legal_mask=legal_mask,
                temperature=self.temperature,
                wdl_alpha=self.wdl_alpha,
            )

        return total_loss, {
            "pol": float(pol_l.item()),
            "wdl": float(val_l.item()),
        }

    def dataset_state(self) -> dict[str, Any]:
        return {
            "mode": "distill",
            "hf_dataset": self.hf_dataset,
            "data_source": self.data_source,
            "data_path": self.data_path,
        }


# ============================================================================
# 4. CLI Entrypoint (`distill.py`)
# ============================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BlitzEngine — On-the-Fly Lc0 Knowledge Distillation (`distill.py`)"
    )
    add_common_train_args(parser)
    parser.add_argument(
        "--lc0-weights",
        type=str,
        default=None,
        help=f"Local path or URL to Lc0 `.pb.gz` teacher (default: {DEFAULT_LC0_TEACHER_URL}).",
    )
    parser.add_argument("--weights-dir", type=str, default="./weights")
    parser.add_argument(
        "--data-source",
        choices=("hf", "selfgen"),
        default="hf",
        help="Position source when `--data-path` is not given (`hf` streaming or `selfgen`).",
    )
    parser.add_argument("--temperature", type=float, default=2.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    objective = Lc0DistillObjective(
        lc0_weights=args.lc0_weights,
        weights_dir=args.weights_dir,
        data_source=args.data_source,
        data_path=args.data_path,
        hf_dataset=args.hf_dataset,
        temperature=args.temperature,
        wdl_alpha=args.wdl_alpha,
        seed=args.seed,
    )
    run_training(args, objective)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
