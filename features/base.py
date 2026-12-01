"""Base classes, Pydantic feature schema, registry, and canonical bitboard utilities."""

from __future__ import annotations

import abc
import dataclasses
from typing import Annotated, Any, Generic, Self, TypeVar

import chess
import numpy as np
from pydantic import BaseModel, BeforeValidator, ConfigDict

from features.divider import GamePhase

PIECE_TYPES_ORDER: tuple[chess.PieceType, ...] = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)

BASE_PIECE_CHANNEL_NAMES: tuple[str, ...] = (
    "base:us_pawn",
    "base:us_knight",
    "base:us_bishop",
    "base:us_rook",
    "base:us_queen",
    "base:us_king",
    "base:them_pawn",
    "base:them_knight",
    "base:them_bishop",
    "base:them_rook",
    "base:them_queen",
    "base:them_king",
)
NUM_BASE_CHANNELS = len(BASE_PIECE_CHANNEL_NAMES)  # 12


def orient_square(sq: int, turn: chess.Color) -> int:
    """Orient a square (0..63) to canonical side-to-move perspective."""
    return sq if turn == chess.WHITE else (sq ^ 56)


def orient_bitboard(bb: int, turn: chess.Color) -> int:
    """Orient a 64-bit bitboard to canonical side-to-move perspective."""
    return bb if turn == chess.WHITE else chess.flip_vertical(bb)


def bitboard_to_plane(bb: int, turn: chess.Color, out_plane: np.ndarray) -> None:
    """Write an oriented 64-bit bitboard into a float32 (8, 8) array in-place."""
    if bb == 0:
        out_plane.fill(0.0)
        return
    oriented = orient_bitboard(bb, turn)
    raw_bytes = np.frombuffer(oriented.to_bytes(8, "little"), dtype=np.uint8)
    bits = np.unpackbits(raw_bytes, bitorder="little").reshape(8, 8)
    out_plane[:] = bits


def encode_base_pieces(board: chess.Board, out_12x8x8: np.ndarray) -> None:
    """Encode the 12 canonical piece planes (0..5: us, 6..11: opponent) in-place."""
    us = board.turn
    them = not us
    us_occ = board.occupied_co[us]
    them_occ = board.occupied_co[them]

    type_masks = (
        board.pawns,
        board.knights,
        board.bishops,
        board.rooks,
        board.queens,
        board.kings,
    )
    for idx, mask in enumerate(type_masks):
        bitboard_to_plane(mask & us_occ, us, out_12x8x8[idx])
        bitboard_to_plane(mask & them_occ, us, out_12x8x8[idx + 6])


@dataclasses.dataclass
class FeatureContext:
    """Optional game-level context (e.g. exact Lichess Division from PGN)."""

    game_phase: GamePhase | None = None
    ply_index: int | None = None


def _validate_plane_8x8(value: Any) -> np.ndarray:
    """Pydantic validator ensuring each feature channel is a finite `(8, 8)` float32 plane."""
    if isinstance(value, (int, float)):
        return np.full((8, 8), float(value), dtype=np.float32)
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape != (8, 8):
        raise ValueError(f"Expected plane of shape (8, 8), got {arr.shape}.")
    return arr


Plane8x8 = Annotated[np.ndarray, BeforeValidator(_validate_plane_8x8)]


class FeatureSchema(BaseModel):
    """Pydantic schema declaring every `(8, 8)` channel of a `BoardFeature` by name.

    Each field defined on a subclass automatically defines one output channel, eliminating
    manual synchronization between channel counts, channel names, and `extract()` indices.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    @classmethod
    def channel_field_names(cls) -> tuple[str, ...]:
        return tuple(cls.model_fields.keys())

    @classmethod
    def num_channels(cls) -> int:
        return len(cls.model_fields)

    @classmethod
    def wrap_buffer(cls, out: np.ndarray) -> Self:
        """Create a zero-copy typed view over `out` of shape `(num_channels, 8, 8)`."""
        fields = cls.model_fields
        if out.shape != (len(fields), 8, 8):
            raise ValueError(
                f"{cls.__name__} expected buffer shape ({len(fields)}, 8, 8), got {out.shape}."
            )
        return cls.model_construct(**{name: out[idx] for idx, name in enumerate(fields)})

    def to_array(self) -> np.ndarray:
        """Stack all validated channel fields into a `(num_channels, 8, 8)` float32 array."""
        return np.stack([getattr(self, name) for name in self.__class__.model_fields], axis=0)


TSchema = TypeVar("TSchema", bound=FeatureSchema)


class BoardFeature(abc.ABC, Generic[TSchema]):
    """Abstract base class for plug-and-play spatial/global board features.

    Subclasses only need to define `name`, a Pydantic `schema` (`FeatureSchema` subclass),
    and `extract(board, planes, ctx)` — `num_channels` and `feat:{ClassName}:{field}` names
    are derived automatically from the Pydantic schema.
    """

    name: str = ""
    schema: type[TSchema]

    @property
    def num_channels(self) -> int:
        return self.schema.num_channels()

    @property
    def channel_names(self) -> list[str]:
        cls_name = self.__class__.__name__
        return [f"feat:{cls_name}:{field}" for field in self.schema.model_fields]

    @abc.abstractmethod
    def extract(
        self,
        board: chess.Board,
        planes: TSchema,
        ctx: FeatureContext | None = None,
    ) -> None:
        """Populate fields of `planes` in-place (each field is a zero-initialized `(8, 8)` plane)."""

    def encode_into(
        self,
        board: chess.Board,
        out: np.ndarray,
        ctx: FeatureContext | None = None,
    ) -> None:
        """Zero-copy fast path: wrap `out` into `self.schema` and invoke `extract()`."""
        planes = self.schema.wrap_buffer(out)
        self.extract(board, planes, ctx=ctx)

    def extract_validated(
        self,
        board: chess.Board,
        ctx: FeatureContext | None = None,
    ) -> TSchema:
        """Run `extract()` and return a strictly Pydantic-validated `TSchema` instance."""
        buf = np.zeros((self.num_channels, 8, 8), dtype=np.float32)
        self.encode_into(board, buf, ctx=ctx)
        data = {name: buf[idx] for idx, name in enumerate(self.schema.model_fields)}
        return self.schema.model_validate(data)


FEATURE_REGISTRY: dict[str, type[BoardFeature[Any]]] = {}


def register_feature(cls: type[BoardFeature[Any]]) -> type[BoardFeature[Any]]:
    """Class decorator registering a `BoardFeature` and validating its Pydantic `schema`."""
    if not cls.name:
        raise ValueError(f"Feature class {cls.__name__} must define a non-empty `name`.")
    schema_cls = getattr(cls, "schema", None)
    if (
        not isinstance(schema_cls, type)
        or not issubclass(schema_cls, FeatureSchema)
        or schema_cls is FeatureSchema
    ):
        raise TypeError(
            f"Feature class {cls.__name__} must define `schema` as a subclass of `FeatureSchema`."
        )
    if schema_cls.num_channels() <= 0:
        raise ValueError(
            f"Feature schema {schema_cls.__name__} on {cls.__name__} must declare at least 1 Plane8x8 field."
        )
    FEATURE_REGISTRY[cls.name] = cls
    return cls
