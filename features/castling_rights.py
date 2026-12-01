"""Castling rights feature relative to the current side-to-move."""

from __future__ import annotations

import chess

from features.base import (
    BoardFeature,
    FeatureContext,
    FeatureSchema,
    Plane8x8,
    register_feature,
)


class CastlingRightsSchema(FeatureSchema):
    """Pydantic schema declaring all 4 castling right channels."""

    us_kingside: Plane8x8
    us_queenside: Plane8x8
    them_kingside: Plane8x8
    them_queenside: Plane8x8


@register_feature
class CastlingRightsFeature(BoardFeature[CastlingRightsSchema]):
    """Castling rights relative to side-to-move."""

    name = "castling_rights"
    schema = CastlingRightsSchema

    def extract(
        self,
        board: chess.Board,
        planes: CastlingRightsSchema,
        ctx: FeatureContext | None = None,
    ) -> None:
        us = board.turn
        them = not us
        if board.has_kingside_castling_rights(us):
            planes.us_kingside.fill(1.0)
        if board.has_queenside_castling_rights(us):
            planes.us_queenside.fill(1.0)
        if board.has_kingside_castling_rights(them):
            planes.them_kingside.fill(1.0)
        if board.has_queenside_castling_rights(them):
            planes.them_queenside.fill(1.0)
