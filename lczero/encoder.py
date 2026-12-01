"""Canonical 112-plane Lc0 input encoder (single FEN or up to 8-ply board history)."""

from __future__ import annotations

from typing import Sequence

import chess
import numpy as np

from lczero.policy_map import orient_square

LC0_INPUT_CLASSICAL_112 = 1
LC0_INPUT_CASTLING_PLANE = 2
LC0_INPUT_CANONICAL = 3
LC0_INPUT_CANONICAL_HECTOPLIES = 4
LC0_INPUT_CANONICAL_V2 = 5


def _bitboard_to_plane(bb: int, turn: chess.Color, out_plane: np.ndarray) -> None:
    if bb == 0:
        out_plane.fill(0.0)
        return
    oriented = bb if turn == chess.WHITE else chess.flip_vertical(bb)
    raw_bytes = np.frombuffer(oriented.to_bytes(8, "little"), dtype=np.uint8)
    out_plane[:] = np.unpackbits(raw_bytes, bitorder="little").reshape(8, 8)


def encode_lc0_112_planes(
    board_or_history: chess.Board | Sequence[chess.Board],
    *,
    input_format: int = LC0_INPUT_CLASSICAL_112,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Encode a board (or up to 8-ply board history ending at current board) into Lc0 `(112, 8, 8)`.

    Matches `EncodePositionForNN` in `lc0/src/neural/encoder.cc`:
    - Planes `0..103`: 8 history steps (newest first), 13 planes each:
      `[us_P, us_N, us_B, us_R, us_Q, us_K, them_P, them_N, them_B, them_R, them_Q, them_K, rep>=1]`
      All history planes are oriented relative to the CURRENT side-to-move.
    - Planes `104..107`: Castling rights (`[us_OOO, us_OO, them_OOO, them_OO]` for Classical 112).
    - Plane `108`: `1.0` if current side-to-move is Black (Classical 112) or oriented EP square.
    - Plane `109`: Rule-50 halfmove clock (raw for Classical, `/ 100.0` for Hectoplies).
    - Plane `110`: All zeros.
    - Plane `111`: All ones (edge reference plane).
    """
    if isinstance(board_or_history, chess.Board):
        history: Sequence[chess.Board] = (board_or_history,)
    else:
        if len(board_or_history) == 0:
            raise ValueError("`board_or_history` must contain at least one `chess.Board`.")
        history = board_or_history

    arr = np.zeros((112, 8, 8), dtype=np.float32) if out is None else out
    if out is not None:
        arr.fill(0.0)

    cur = history[-1]
    us = cur.turn
    them = not us

    key_counts: dict[object, int] = {}
    rep_flags: list[bool] = []
    for hist_board in history:
        key = hist_board._transposition_key()
        prev = key_counts.get(key, 0)
        rep_flags.append(prev >= 1)
        key_counts[key] = prev + 1

    num_hist = min(8, len(history))
    for i in range(num_hist):
        h_idx = len(history) - 1 - i
        b = history[h_idx]
        base = i * 13
        us_occ = b.occupied_co[us]
        them_occ = b.occupied_co[them]
        masks = (b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings)
        for p_idx, p_mask in enumerate(masks):
            _bitboard_to_plane(p_mask & us_occ, us, arr[base + p_idx])
            _bitboard_to_plane(p_mask & them_occ, us, arr[base + 6 + p_idx])
        if rep_flags[h_idx]:
            arr[base + 12].fill(1.0)

    if input_format == LC0_INPUT_CLASSICAL_112:
        if cur.has_queenside_castling_rights(us):
            arr[104].fill(1.0)
        if cur.has_kingside_castling_rights(us):
            arr[105].fill(1.0)
        if cur.has_queenside_castling_rights(them):
            arr[106].fill(1.0)
        if cur.has_kingside_castling_rights(them):
            arr[107].fill(1.0)
        if us == chess.BLACK:
            arr[108].fill(1.0)
    else:
        if cur.has_queenside_castling_rights(us):
            arr[104, 0, 0] = 1.0
        if cur.has_queenside_castling_rights(them):
            arr[104, 7, 0] = 1.0
        if cur.has_kingside_castling_rights(us):
            arr[105, 0, 7] = 1.0
        if cur.has_kingside_castling_rights(them):
            arr[105, 7, 7] = 1.0
        if input_format >= LC0_INPUT_CANONICAL:
            if cur.ep_square is not None:
                ep_sq = orient_square(cur.ep_square, us)
                arr[108, ep_sq >> 3, ep_sq & 7] = 1.0
        elif us == chess.BLACK:
            arr[108].fill(1.0)

    is_hectoplies = input_format in (
        LC0_INPUT_CANONICAL_HECTOPLIES,
        LC0_INPUT_CANONICAL_V2,
        132,
        133,
    )
    arr[109].fill(
        float(cur.halfmove_clock) / 100.0 if is_hectoplies else float(cur.halfmove_clock)
    )
    arr[111].fill(1.0)
    return arr
