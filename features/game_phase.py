"""Game phase feature (Opening / Middlegame / Endgame) using Lichess `Divider.scala`."""

from __future__ import annotations

import chess

from features.base import (
    BoardFeature,
    FeatureContext,
    FeatureSchema,
    Plane8x8,
    register_feature,
)
from features.divider import GamePhase, LichessDivider


class GamePhaseSchema(FeatureSchema):
    """Pydantic schema for one-hot game phase channels."""

    opening: Plane8x8
    middlegame: Plane8x8
    endgame: Plane8x8


@register_feature
class GamePhaseFeature(BoardFeature[GamePhaseSchema]):
    """One-hot [opening, middlegame, endgame] planes computed via Lichess `Divider.scala`."""

    name = "game_phase"
    schema = GamePhaseSchema

    def extract(
        self,
        board: chess.Board,
        planes: GamePhaseSchema,
        ctx: FeatureContext | None = None,
    ) -> None:
        phase = (
            ctx.game_phase
            if (ctx is not None and ctx.game_phase is not None)
            else LichessDivider.classify_board(board)
        )
        if phase == GamePhase.OPENING:
            planes.opening.fill(1.0)
        elif phase == GamePhase.MIDDLEGAME:
            planes.middlegame.fill(1.0)
        else:
            planes.endgame.fill(1.0)
