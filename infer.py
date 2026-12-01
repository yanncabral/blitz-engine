"""Ultra-Low Latency (< 2ms GPU) Inference & Benchmark Engine for `BlitzEngine`.

Features:
- Loads weights directly from Hugging Face Hub (`model.safetensors` or `latest.pt`) or local disk.
- Supports both single FENs (`fen_to_input`) and full PGNs (with exact Lichess `Divider.scala` phase).
- Elastic inference depth (`loops` in `{1, 2, 3, 4}`) without MCTS / Alpha-Beta search.
- Exact 1,858 Lc0 legal move masking via `python-chess`, outputting Top-K moves + WDL evaluation.
- Sub-millisecond accurate latency benchmark using `torch.cuda.Event(enable_timing=True)` +
  `torch.inference_mode()` (with CPU `perf_counter` fallback).
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import os
import statistics
import time
from typing import Sequence

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import chess
import chess.pgn
import torch
import torch.nn.functional as F

from checkpoint_manager import download_inference_artifacts
from features import FeatureContext, GamePhase, LichessDivider
from lczero import lc0_index_to_move, legal_move_mask, move_to_lc0_index
from model import BlitzEngine, BlitzEngineConfig, supports_native_bf16


@dataclasses.dataclass
class MovePrediction:
    uci: str
    san: str
    probability: float
    logit: float


@dataclasses.dataclass
class InferenceResult:
    fen: str
    turn: str
    game_phase: str
    loops: int
    best_move_uci: str
    best_move_san: str
    top_moves: list[MovePrediction]
    wdl: tuple[float, float, float]  # (Win, Draw, Loss) from side-to-move perspective
    expected_score: float


class BlitzInferenceEngine:
    """High-speed pure-policy/WDL chess engine wrapper around `BlitzEngine`."""

    def __init__(
        self,
        model: BlitzEngine,
        *,
        device: torch.device | str | None = None,
        use_half_precision: bool = True,
        compile_model: bool = False,
    ) -> None:
        if device is None:
            resolved_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            resolved_dev = torch.device(device)

        self.device = resolved_dev
        self.use_cuda = self.device.type == "cuda"
        self.channels_last = self.use_cuda
        self.pipeline = model.pipeline

        if self.use_cuda and use_half_precision:
            self.dtype = torch.bfloat16 if supports_native_bf16(self.device) else torch.float16
        else:
            self.dtype = torch.float32

        model.eval()
        model.requires_grad_(False)
        if self.channels_last:
            model = model.to(device=self.device, dtype=self.dtype, memory_format=torch.channels_last)
        else:
            model = model.to(device=self.device, dtype=self.dtype)

        self.raw_model = model
        self.forward_model: torch.nn.Module = model
        if compile_model and self.use_cuda:
            try:
                self.forward_model = torch.compile(model, mode="reduce-overhead", dynamic=True)  # type: ignore[assignment]
            except Exception:
                self.forward_model = model

    @classmethod
    def from_pretrained(
        cls,
        *,
        repo_id: str | None = None,
        token: str | None = None,
        checkpoint_path: str | None = None,
        device: torch.device | str | None = None,
        compile_model: bool = False,
    ) -> tuple["BlitzInferenceEngine", str]:
        """Instantiate `BlitzInferenceEngine` from Hugging Face Hub or local `.pt`/`.safetensors`."""
        state_dict, cfg_dict, source = download_inference_artifacts(
            repo_id=repo_id,
            token=token,
            local_checkpoint=checkpoint_path,
            prefer_safetensors=True,
        )
        config = BlitzEngineConfig.from_dict(cfg_dict) if cfg_dict else BlitzEngineConfig()
        model = BlitzEngine(config=config)
        old_manifest = cfg_dict.get("channel_manifest") if isinstance(cfg_dict, dict) else None
        model.load_compatible_state_dict(state_dict, old_channel_manifest=old_manifest)
        engine = cls(model=model, device=device, compile_model=compile_model)
        return engine, source

    def prepare_tensor(
        self,
        board: chess.Board,
        game_phase: GamePhase | None = None,
    ) -> torch.Tensor:
        """Encode `board` + features into a `(1, C, 8, 8)` tensor on target device & dtype."""
        phase = game_phase if game_phase is not None else LichessDivider.classify_board(board)
        ctx = FeatureContext(game_phase=phase)
        arr = self.pipeline.encode_board(board, ctx=ctx)
        tensor = torch.from_numpy(arr).unsqueeze(0)
        if self.channels_last:
            return tensor.to(
                device=self.device, dtype=self.dtype, memory_format=torch.channels_last
            )
        return tensor.to(device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def predict_board(
        self,
        board: chess.Board,
        *,
        loops: int = 1,
        top_k: int = 5,
        game_phase: GamePhase | None = None,
    ) -> InferenceResult:
        if not (1 <= loops <= 4):
            raise ValueError(f"`loops` must be between 1 and 4, got {loops}.")
        if board.is_game_over():
            raise ValueError(f"Position is already terminal ({board.result()}): {board.fen()}")

        resolved_phase = (
            game_phase if game_phase is not None else LichessDivider.classify_board(board)
        )
        x = self.prepare_tensor(board, game_phase=resolved_phase)
        pol_logits_batch, wdl_logits_batch = self.forward_model(x, num_loops=loops)

        pol_logits = pol_logits_batch[0].float().cpu()
        wdl_probs = F.softmax(wdl_logits_batch[0].float().cpu(), dim=-1)

        # Mask illegal moves out of the 1,858 Lc0 logits
        mask = legal_move_mask(board)
        masked_logits = pol_logits.masked_fill(~mask, float("-inf"))
        probs = F.softmax(masked_logits, dim=-1)

        num_legal = int(mask.sum().item())
        k = min(max(1, top_k), num_legal)
        top_probs, top_indices = torch.topk(probs, k=k)

        top_moves: list[MovePrediction] = []
        for p_val, idx_val in zip(top_probs.tolist(), top_indices.tolist()):
            idx_int = int(idx_val)
            mv = lc0_index_to_move(idx_int, board)
            # Ensure exact legal move resolution (e.g. if multiple promotions exist)
            if mv not in board.legal_moves:
                for cand in board.legal_moves:
                    if move_to_lc0_index(cand, board.turn) == idx_int:
                        mv = cand
                        break
            top_moves.append(
                MovePrediction(
                    uci=mv.uci(),
                    san=board.san(mv),
                    probability=float(p_val),
                    logit=float(pol_logits[idx_int].item()),
                )
            )

        win_p, draw_p, loss_p = (
            float(wdl_probs[0].item()),
            float(wdl_probs[1].item()),
            float(wdl_probs[2].item()),
        )
        return InferenceResult(
            fen=board.fen(),
            turn="White" if board.turn == chess.WHITE else "Black",
            game_phase=resolved_phase.name,
            loops=loops,
            best_move_uci=top_moves[0].uci,
            best_move_san=top_moves[0].san,
            top_moves=top_moves,
            wdl=(win_p, draw_p, loss_p),
            expected_score=win_p + 0.5 * draw_p,
        )

    def predict_fen(self, fen: str, *, loops: int = 1, top_k: int = 5) -> InferenceResult:
        board = chess.Board(fen)
        return self.predict_board(board, loops=loops, top_k=top_k)

    def predict_pgn(self, pgn_text: str, *, loops: int = 1, top_k: int = 5) -> InferenceResult:
        """Parse a PGN, compute exact Lichess `Divider.scala` phase across the game, and predict next move."""
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None:
            raise ValueError("Could not parse a valid game from the provided PGN string.")
        board = game.board()
        boards = [board.copy(stack=False)]
        for mv in game.mainline_moves():
            board.push(mv)
            boards.append(board.copy(stack=False))
        division = LichessDivider.divide(boards)
        phase = division.phase_at(len(boards) - 1)
        return self.predict_board(board, loops=loops, top_k=top_k, game_phase=phase)

    @torch.inference_mode()
    def benchmark_latency(
        self,
        fen: str = chess.STARTING_FEN,
        *,
        loops: int = 1,
        warmup: int = 50,
        iterations: int = 200,
    ) -> dict[str, float]:
        """Measure pure forward-pass neural inference latency in milliseconds (`torch.cuda.Event`)."""
        board = chess.Board(fen)
        x = self.prepare_tensor(board)

        for _ in range(max(1, warmup)):
            _ = self.forward_model(x, num_loops=loops)
        if self.use_cuda:
            torch.cuda.synchronize(self.device)

        timings_ms: list[float] = []
        if self.use_cuda:
            start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
            end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
            for i in range(iterations):
                start_events[i].record()
                _ = self.forward_model(x, num_loops=loops)
                end_events[i].record()
            torch.cuda.synchronize(self.device)
            timings_ms = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
        else:
            for _ in range(iterations):
                t0 = time.perf_counter()
                _ = self.forward_model(x, num_loops=loops)
                timings_ms.append((time.perf_counter() - t0) * 1000.0)

        timings_sorted = sorted(timings_ms)
        p95_idx = min(len(timings_sorted) - 1, int(0.95 * len(timings_sorted)))
        p99_idx = min(len(timings_sorted) - 1, int(0.99 * len(timings_sorted)))
        return {
            "loops": float(loops),
            "mean_ms": float(statistics.fmean(timings_sorted)),
            "p50_ms": float(statistics.median(timings_sorted)),
            "p95_ms": float(timings_sorted[p95_idx]),
            "p99_ms": float(timings_sorted[p99_idx]),
            "min_ms": float(timings_sorted[0]),
        }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BlitzEngine (< 2ms Looped Chess NN) — Inference & Latency Benchmark"
    )
    parser.add_argument("--fen", type=str, default=chess.STARTING_FEN, help="FEN position to evaluate.")
    parser.add_argument(
        "--pgn",
        type=str,
        default=None,
        help="Optional PGN string or `.pgn` file path (uses full Lichess Divider trajectory).",
    )
    parser.add_argument(
        "--loops",
        type=int,
        default=1,
        choices=(1, 2, 3, 4),
        help="Number of recurrent Dory loop iterations (1..4).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--checkpoint", type=str, default=None, help="Local `.pt` or `.safetensors` path.")
    parser.add_argument("--hf-repo-id", type=str, default=None, help="Overrides HF_REPO_ID env var.")
    parser.add_argument("--hf-token", type=str, default=None, help="Overrides HF_TOKEN env var.")
    parser.add_argument(
        "--untrained",
        action="store_true",
        help="Instantiate fresh untrained weights (useful for pure hardware latency benchmarking).",
    )
    parser.add_argument("--device", type=str, default=None, help="Target device (`cuda` or `cpu`).")
    parser.add_argument("--compile", action="store_true", help="Compile model with `reduce-overhead`.")
    parser.add_argument("--benchmark", action="store_true", help="Run latency benchmark.")
    parser.add_argument(
        "--benchmark-all-loops",
        action="store_true",
        help="Benchmark all loop depths k in {1, 2, 3, 4}.",
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    if args.untrained:
        model = BlitzEngine()
        engine = BlitzInferenceEngine(
            model=model, device=args.device, compile_model=args.compile
        )
        source = "untrained (random init)"
    else:
        engine, source = BlitzInferenceEngine.from_pretrained(
            repo_id=args.hf_repo_id,
            token=args.hf_token,
            checkpoint_path=args.checkpoint,
            device=args.device,
            compile_model=args.compile,
        )

    if args.pgn:
        pgn_content = (
            open(args.pgn, "r", encoding="utf-8").read()
            if args.pgn.endswith(".pgn")
            else args.pgn
        )
        res = engine.predict_pgn(pgn_content, loops=args.loops, top_k=args.top_k)
    else:
        res = engine.predict_fen(args.fen, loops=args.loops, top_k=args.top_k)

    w, d, l = res.wdl
    print(f"=== BlitzEngine Inference ({source} | device={engine.device} | dtype={engine.dtype}) ===")
    print(f"FEN        : {res.fen}")
    print(f"Side / Phase: {res.turn} to move | Lichess Phase: {res.game_phase} | Loops: {res.loops}")
    print(f"Best Move  : {res.best_move_san} ({res.best_move_uci})")
    print(f"WDL (STM)  : Win={w*100:.1f}% | Draw={d*100:.1f}% | Loss={l*100:.1f}% (Score={res.expected_score:.3f})")
    print("Top Legal Moves:")
    for rank_i, mv in enumerate(res.top_moves, start=1):
        print(f"  {rank_i}. {mv.san:<7} ({mv.uci:<5})  prob={mv.probability*100:6.2f}%  logit={mv.logit:+.3f}")

    if args.benchmark or args.benchmark_all_loops:
        loop_list = [1, 2, 3, 4] if args.benchmark_all_loops else [args.loops]
        print(f"\n=== Latency Benchmark (warmup={args.warmup}, iterations={args.iterations}) ===")
        for k in loop_list:
            stats = engine.benchmark_latency(
                res.fen, loops=k, warmup=args.warmup, iterations=args.iterations
            )
            print(
                f"  loops={k} -> mean={stats['mean_ms']:.3f} ms | p50={stats['p50_ms']:.3f} ms | "
                f"p95={stats['p95_ms']:.3f} ms | p99={stats['p99_ms']:.3f} ms | min={stats['min_ms']:.3f} ms"
            )


if __name__ == "__main__":
    main()
