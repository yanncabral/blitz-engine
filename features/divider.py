"""Exact Python port of Lichess scalachess `Divider.scala`.

Source: https://github.com/lichess-org/scalachess/blob/master/core/src/main/scala/Divider.scala
"""

from __future__ import annotations

import dataclasses
import enum
from typing import Sequence

import chess


class GamePhase(enum.IntEnum):
    """Canonical chess game phase matching Lichess Divider."""

    OPENING = 0
    MIDDLEGAME = 1
    ENDGAME = 2


@dataclasses.dataclass(frozen=True)
class Division:
    """Port of `chess.Division` from Lichess `Divider.scala`."""

    middle: int | None
    end: int | None
    plies: int

    @property
    def opening_size(self) -> int:
        return self.middle if self.middle is not None else self.plies

    @property
    def middle_size(self) -> int | None:
        if self.middle is None:
            return None
        end_ply = self.end if self.end is not None else self.plies
        return end_ply - self.middle

    @property
    def end_size(self) -> int | None:
        if self.end is None:
            return None
        return self.plies - self.end

    @property
    def opening_bounds(self) -> tuple[int, int] | None:
        return (0, self.middle) if self.middle is not None else None

    @property
    def middle_bounds(self) -> tuple[int, int] | None:
        if self.middle is not None and self.end is not None:
            return (self.middle, self.end)
        return None

    @property
    def end_bounds(self) -> tuple[int, int] | None:
        return (self.end, self.plies) if self.end is not None else None

    def phase_at(self, ply_index: int) -> GamePhase:
        """Return the GamePhase for a 0-based board index in `boards`."""
        if self.end is not None and ply_index >= self.end:
            return GamePhase.ENDGAME
        if self.middle is not None and ply_index >= self.middle:
            return GamePhase.MIDDLEGAME
        return GamePhase.OPENING


def _lichess_region_score(y: int, white: int, black: int) -> int:
    """Exact port of `Divider.score(y: Int, white: Int, black: Int): Int`."""
    if white == 0:
        if black == 1:
            return 1 + y
        if black == 2:
            return 2 + (6 - y) if y < 6 else 0
        if black in (3, 4):
            return 3 + (7 - y) if y < 7 else 0
        return 0
    if white == 1:
        if black == 0:
            return 1 + (8 - y)
        if black == 1:
            return 5 + abs(4 - y)
        if black == 2:
            return 4 + (7 - y)
        if black == 3:
            return 5 + (7 - y)
        return 0
    if white == 2:
        if black == 0:
            return 2 + (y - 2) if y > 2 else 0
        if black == 1:
            return 4 + (y - 1)
        if black == 2:
            return 7
        return 0
    if white == 3:
        if black == 0:
            return 3 + (y - 1) if y > 1 else 0
        if black == 1:
            return 5 + (y - 1)
        return 0
    if white == 4:
        if black == 0:
            return 3 + (y - 1) if y > 1 else 0
        return 0
    return 0


# Precompute the 49 2x2 bitboard regions and score lookup table for O(1) evaluation
_SMALL_SQUARE_BB = 0x0303
_MIXEDNESS_REGIONS: tuple[tuple[int, int], ...] = tuple(
    (_SMALL_SQUARE_BB << (x + 8 * y), y + 1)
    for y in range(7)
    for x in range(7)
)
_SCORE_LUT: tuple[tuple[tuple[int, ...], ...], ...] = tuple(
    tuple(
        tuple(_lichess_region_score(y, w, b) for b in range(5))
        for w in range(5)
    )
    for y in range(8)  # index y = 1..7 used
)


class LichessDivider:
    """Exact port of `object Divider` from Lichess `scalachess/Divider.scala`."""

    @staticmethod
    def majors_and_minors(board: chess.Board) -> int:
        return (board.occupied & ~(board.kings | board.pawns)).bit_count()

    @staticmethod
    def backrank_sparse(board: chess.Board) -> bool:
        white_back = (chess.BB_RANK_1 & board.occupied_co[chess.WHITE]).bit_count()
        black_back = (chess.BB_RANK_8 & board.occupied_co[chess.BLACK]).bit_count()
        return white_back < 4 or black_back < 4

    @staticmethod
    def mixedness(board: chess.Board) -> int:
        white_bb = board.occupied_co[chess.WHITE]
        black_bb = board.occupied_co[chess.BLACK]
        acc = 0
        lut = _SCORE_LUT
        for region, y in _MIXEDNESS_REGIONS:
            w_cnt = (white_bb & region).bit_count()
            b_cnt = (black_bb & region).bit_count()
            acc += lut[y][w_cnt][b_cnt]
        return acc

    @classmethod
    def divide(cls, boards: Sequence[chess.Board]) -> Division:
        """Divide a full sequence of game boards into Opening / Middlegame / Endgame."""
        mid_game: int | None = None
        for idx, board in enumerate(boards):
            if (
                cls.majors_and_minors(board) <= 10
                or cls.backrank_sparse(board)
                or cls.mixedness(board) > 150
            ):
                mid_game = idx
                break

        end_game: int | None = None
        if mid_game is not None:
            for idx, board in enumerate(boards):
                if cls.majors_and_minors(board) <= 6:
                    end_game = idx
                    break

        filtered_mid = (
            mid_game
            if mid_game is not None and (end_game is None or mid_game < end_game)
            else None
        )
        return Division(middle=filtered_mid, end=end_game, plies=len(boards))

    @classmethod
    def classify_board(cls, board: chess.Board) -> GamePhase:
        """Classify a standalone single FEN position using Lichess Divider rules."""
        mm = cls.majors_and_minors(board)
        if mm <= 6:
            return GamePhase.ENDGAME
        if mm <= 10 or cls.backrank_sparse(board) or cls.mixedness(board) > 150:
            return GamePhase.MIDDLEGAME
        return GamePhase.OPENING
