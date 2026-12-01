"""En-passant target square feature in canonical side-to-move orientation."""

from __future__ import annotations

import chess

from features.base import (
    BoardFeature,
    FeatureContext,
    FeatureSchema,
    Plane8x8,
    orient_square,
    register_feature,
)


class EnPassantSchema(FeatureSchema):
    """Pydantic schema for the en-passant target square channel."""

    target: Plane8x8


@register_feature
class EnPassantFeature(BoardFeature[EnPassantSchema]):
    """Binary 8x8 plane marking the oriented en-passant target square."""

    name = "en_passant"
    schema = EnPassantSchema

    def extract(
        self,
        board: chess.Board,
        planes: EnPassantSchema,
        ctx: FeatureContext | None = None,
    ) -> None:
        if board.ep_square is not None:
            sq = orient_square(board.ep_square, board.turn)
            planes.target[sq >> 3, sq & 7] = 1.0
