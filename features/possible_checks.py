"""Spatial map of legal checking target squares for both us and opponent."""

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


class PossibleChecksSchema(FeatureSchema):
    """Pydantic schema for possible checking destination squares."""

    us_targets: Plane8x8
    them_targets: Plane8x8


@register_feature
class PossibleChecksFeature(BoardFeature[PossibleChecksSchema]):
    """Spatial maps of destination squares where [us, opponent] can deliver check."""

    name = "possible_checks"
    schema = PossibleChecksSchema

    def extract(
        self,
        board: chess.Board,
        planes: PossibleChecksSchema,
        ctx: FeatureContext | None = None,
    ) -> None:
        us = board.turn
        us_checks_bb = 0
        for move in board.legal_moves:
            if board.gives_check(move):
                us_checks_bb |= chess.BB_SQUARES[move.to_square]
        if us_checks_bb:
            bitboard_to_plane(us_checks_bb, us, planes.us_targets)

        opp_board = board.copy(stack=False)
        opp_board.turn = not us
        opp_board.ep_square = None
        them_checks_bb = 0
        if opp_board.king(opp_board.turn) is not None and opp_board.king(us) is not None:
            for move in opp_board.legal_moves:
                if opp_board.gives_check(move):
                    them_checks_bb |= chess.BB_SQUARES[move.to_square]
        if them_checks_bb:
            bitboard_to_plane(them_checks_bb, us, planes.them_targets)
