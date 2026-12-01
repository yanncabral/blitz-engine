"""Side-to-move color indicator feature (1.0 when original side-to-move is Black)."""

from __future__ import annotations

import chess

from features.base import (
    BoardFeature,
    FeatureContext,
    FeatureSchema,
    Plane8x8,
    register_feature,
)


class IsBlackSchema(FeatureSchema):
    """Pydantic schema for the side-to-move color indicator channel."""

    is_black: Plane8x8


@register_feature
class IsBlackFeature(BoardFeature[IsBlackSchema]):
    """Constant plane indicating whether the original side-to-move is Black (1.0) or White (0.0)."""

    name = "is_black"
    schema = IsBlackSchema

    def extract(
        self,
        board: chess.Board,
        planes: IsBlackSchema,
        ctx: FeatureContext | None = None,
    ) -> None:
        if board.turn == chess.BLACK:
            planes.is_black.fill(1.0)
