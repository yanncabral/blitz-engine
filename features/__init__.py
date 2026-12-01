"""Modular Plug-and-Play Feature Package for BlitzEngine.

Adding a new feature is as simple as creating a new `.py` file inside `features/`
with a Pydantic `FeatureSchema` subclass + `BoardFeature` decorated with `@register_feature`.
All feature modules in this folder are auto-discovered and registered on import.
"""

from __future__ import annotations

import dataclasses
import importlib
import io
import pkgutil
from typing import Any, Iterable, Sequence

import chess
import chess.pgn
import numpy as np
import torch

from features.base import (
    BASE_PIECE_CHANNEL_NAMES,
    FEATURE_REGISTRY,
    NUM_BASE_CHANNELS,
    PIECE_TYPES_ORDER,
    BoardFeature,
    FeatureContext,
    FeatureSchema,
    Plane8x8,
    bitboard_to_plane,
    encode_base_pieces,
    orient_bitboard,
    orient_square,
    register_feature,
)
from features.castling_rights import CastlingRightsFeature, CastlingRightsSchema
from features.divider import Division, GamePhase, LichessDivider
from features.edge_plane import EdgePlaneFeature, EdgePlaneSchema
from features.en_passant import EnPassantFeature, EnPassantSchema
from features.game_phase import GamePhaseFeature, GamePhaseSchema
from features.is_black import IsBlackFeature, IsBlackSchema
from features.pinned_pieces import PinnedPiecesFeature, PinnedPiecesSchema
from features.possible_checks import PossibleChecksFeature, PossibleChecksSchema

# Auto-discover any extra plug-and-play feature files dropped into `features/`
_INFRA_MODULES = {"base", "divider"}
for _mod_info in pkgutil.iter_modules(__path__):
    if not _mod_info.name.startswith("_") and _mod_info.name not in _INFRA_MODULES:
        importlib.import_module(f"{__name__}.{_mod_info.name}")

# Preset feature configurations
CLASSIC_19_FEATURES: tuple[str, ...] = (
    "castling_rights",
    "en_passant",
    "is_black",
    "edge_plane",
)

DEFAULT_FEATURES: tuple[str, ...] = (
    "castling_rights",
    "en_passant",
    "is_black",
    "edge_plane",
    "game_phase",
    "pinned_pieces",
    "possible_checks",
)


class FeaturePipeline:
    """Composable pipeline combining the 12 canonical piece planes with plug-and-play features."""

    def __init__(self, feature_names: Sequence[str] | None = None) -> None:
        names = list(DEFAULT_FEATURES if feature_names is None else feature_names)
        seen: set[str] = set()
        self.features: list[BoardFeature[Any]] = []
        for name in names:
            if name in seen:
                raise ValueError(f"Duplicate feature in pipeline: {name!r}")
            if name not in FEATURE_REGISTRY:
                available = ", ".join(sorted(FEATURE_REGISTRY))
                raise KeyError(
                    f"Unknown feature {name!r}. Registered features: [{available}]"
                )
            seen.add(name)
            self.features.append(FEATURE_REGISTRY[name]())

        self.feature_names: list[str] = names
        self.channel_manifest: list[str] = list(BASE_PIECE_CHANNEL_NAMES)
        self._slices: list[tuple[BoardFeature[Any], slice]] = []
        offset = NUM_BASE_CHANNELS
        for feat in self.features:
            nxt = offset + feat.num_channels
            self._slices.append((feat, slice(offset, nxt)))
            self.channel_manifest.extend(feat.channel_names)
            offset = nxt
        self.num_channels: int = offset

    def encode_board(
        self,
        board: chess.Board,
        ctx: FeatureContext | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Encode a `chess.Board` into a `(C, 8, 8)` float32 numpy array."""
        if out is None:
            arr = np.zeros((self.num_channels, 8, 8), dtype=np.float32)
        else:
            arr = out
            arr.fill(0.0)

        encode_base_pieces(board, arr[:NUM_BASE_CHANNELS])
        for feat, sl in self._slices:
            feat.encode_into(board, arr[sl], ctx=ctx)
        return arr

    def to_config(self) -> dict[str, object]:
        return {
            "feature_names": list(self.feature_names),
            "num_channels": self.num_channels,
            "channel_manifest": list(self.channel_manifest),
        }

    @classmethod
    def from_config(cls, config: dict[str, object]) -> "FeaturePipeline":
        names = config.get("feature_names")
        if names is None:
            return cls(CLASSIC_19_FEATURES)
        return cls([str(x) for x in names])  # type: ignore[arg-type]


_DEFAULT_PIPELINE: FeaturePipeline | None = None


def get_default_pipeline() -> FeaturePipeline:
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None:
        _DEFAULT_PIPELINE = FeaturePipeline(DEFAULT_FEATURES)
    return _DEFAULT_PIPELINE


def fen_to_input(
    fen: str,
    pipeline: FeaturePipeline | None = None,
    *,
    as_tensor: bool = True,
) -> torch.Tensor | np.ndarray:
    """Convert a single FEN string into a BlitzEngine input tensor `(C, 8, 8)`."""
    pipe = pipeline or get_default_pipeline()
    board = chess.Board(fen)
    ctx = FeatureContext(game_phase=LichessDivider.classify_board(board))
    arr = pipe.encode_board(board, ctx=ctx)
    return torch.from_numpy(arr) if as_tensor else arr


@dataclasses.dataclass
class PGNPositionSample:
    """Rich per-ply record extracted from a PGN game."""

    board: chess.Board
    history: list[chess.Board]
    ply_index: int
    game_phase: GamePhase
    next_move: chess.Move | None


def iter_pgn_positions(
    pgn_source: str | io.TextIOBase | chess.pgn.Game,
    *,
    include_terminal: bool = False,
    max_history: int = 8,
) -> Iterable[PGNPositionSample]:
    """Iterate over positions in one or more PGN games with exact Lichess `Divider` phases."""
    if isinstance(pgn_source, chess.pgn.Game):
        games: Iterable[chess.pgn.Game] = [pgn_source]
    else:
        handle = io.StringIO(pgn_source) if isinstance(pgn_source, str) else pgn_source

        def _game_gen() -> Iterable[chess.pgn.Game]:
            while True:
                g = chess.pgn.read_game(handle)
                if g is None:
                    break
                yield g

        games = _game_gen()

    for game in games:
        board = game.board()
        moves = list(game.mainline_moves())
        boards: list[chess.Board] = [board.copy(stack=False)]
        for mv in moves:
            board.push(mv)
            boards.append(board.copy(stack=False))

        division = LichessDivider.divide(boards)
        limit = len(boards) if include_terminal else max(0, len(boards) - 1)

        for idx in range(limit):
            start_hist = max(0, idx - max_history + 1)
            hist = boards[start_hist : idx + 1]
            next_mv = moves[idx] if idx < len(moves) else None
            yield PGNPositionSample(
                board=boards[idx],
                history=hist,
                ply_index=idx,
                game_phase=division.phase_at(idx),
                next_move=next_mv,
            )


def pgn_to_inputs(
    pgn_source: str | io.TextIOBase | chess.pgn.Game,
    pipeline: FeaturePipeline | None = None,
    *,
    include_terminal: bool = False,
    as_tensor: bool = True,
) -> torch.Tensor | np.ndarray:
    """Convert a PGN string/file/Game into a batch of BlitzEngine inputs `(N_plies, C, 8, 8)`.

    Uses the full game board trajectory to compute exact Lichess `Divider.scala`
    game phases (Opening / Middlegame / Endgame) for every ply.
    """
    pipe = pipeline or get_default_pipeline()
    samples = list(iter_pgn_positions(pgn_source, include_terminal=include_terminal))
    if not samples:
        empty = np.zeros((0, pipe.num_channels, 8, 8), dtype=np.float32)
        return torch.from_numpy(empty) if as_tensor else empty

    batch = np.zeros((len(samples), pipe.num_channels, 8, 8), dtype=np.float32)
    for i, sample in enumerate(samples):
        ctx = FeatureContext(game_phase=sample.game_phase, ply_index=sample.ply_index)
        pipe.encode_board(sample.board, ctx=ctx, out=batch[i])

    return torch.from_numpy(batch) if as_tensor else batch


__all__ = [
    "BASE_PIECE_CHANNEL_NAMES",
    "CLASSIC_19_FEATURES",
    "DEFAULT_FEATURES",
    "FEATURE_REGISTRY",
    "NUM_BASE_CHANNELS",
    "PIECE_TYPES_ORDER",
    "BoardFeature",
    "CastlingRightsFeature",
    "CastlingRightsSchema",
    "Division",
    "EdgePlaneFeature",
    "EdgePlaneSchema",
    "EnPassantFeature",
    "EnPassantSchema",
    "FeatureContext",
    "FeaturePipeline",
    "FeatureSchema",
    "GamePhase",
    "GamePhaseFeature",
    "GamePhaseSchema",
    "IsBlackFeature",
    "IsBlackSchema",
    "LichessDivider",
    "PGNPositionSample",
    "PinnedPiecesFeature",
    "PinnedPiecesSchema",
    "Plane8x8",
    "PossibleChecksFeature",
    "PossibleChecksSchema",
    "bitboard_to_plane",
    "encode_base_pieces",
    "fen_to_input",
    "get_default_pipeline",
    "iter_pgn_positions",
    "orient_bitboard",
    "orient_square",
    "pgn_to_inputs",
    "register_feature",
]
