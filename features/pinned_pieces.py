"""Spatial map of absolutely pinned pieces for both sides."""

from __future__ import annotations

import chess

from features.base import (
    BoardFeature,
    FeatureContext,
    FeatureSchema,
    Plane8x8,
    bitboard_to_plane,
    register_feature,
)


class PinnedPiecesSchema(FeatureSchema):
    """Pydantic schema for pinned piece planes."""

    us: Plane8x8
    them: Plane8x8


@register_feature
class PinnedPiecesFeature(BoardFeature[PinnedPiecesSchema]):
    """Spatial maps of absolutely pinned pieces: [our_pinned_pieces, opponent_pinned_pieces]."""

    name = "pinned_pieces"
    schema = PinnedPiecesSchema

    def extract(
        self,
        board: chess.Board,
        planes: PinnedPiecesSchema,
        ctx: FeatureContext | None = None,
    ) -> None:
        us = board.turn
        for color, target_plane in ((us, planes.us), (not us, planes.them)):
            pinned_bb = 0
            for sq in chess.scan_reversed(board.occupied_co[color] & ~board.kings):
                if board.is_pinned(color, sq):
                    pinned_bb |= chess.BB_SQUARES[sq]
            if pinned_bb:
                bitboard_to_plane(pinned_bb, us, target_plane)
