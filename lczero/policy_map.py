"""Official Leela Chess Zero (Lc0) 1,858 `POLICY_INDEX`, gather tables, and legal move masking."""

from __future__ import annotations

import chess
import torch

_FILES = "abcdefgh"
_RANKS = "12345678"
_PROMO_CHARS = {
    chess.QUEEN: "q",
    chess.ROOK: "r",
    chess.BISHOP: "b",
}
_CHAR_TO_PROMO = {
    "q": chess.QUEEN,
    "r": chess.ROOK,
    "b": chess.BISHOP,
}


def orient_square(sq: int, turn: chess.Color) -> int:
    """Orient a square (0..63) to Lc0's canonical side-to-move perspective."""
    return sq if turn == chess.WHITE else (sq ^ 56)


def _build_lc0_policy_index() -> tuple[str, ...]:
    """Generate the exact 1,858 move strings of `LeelaChessZero/lczero-training/tf/policy_index.py`."""
    moves: list[str] = []
    # 0..1791: Queen rays + Knight jumps ordered by (from_sq 0..63, to_sq 0..63)
    for r0 in range(8):
        for c0 in range(8):
            for r1 in range(8):
                for c1 in range(8):
                    if (r0, c0) == (r1, c1):
                        continue
                    dr, dc = abs(r1 - r0), abs(c1 - c0)
                    if dr == 0 or dc == 0 or dr == dc or (dr, dc) in ((1, 2), (2, 1)):
                        moves.append(f"{_FILES[c0]}{_RANKS[r0]}{_FILES[c1]}{_RANKS[r1]}")
    # 1792..1857: Explicit promotions to ('q', 'r', 'b') on rank 7 -> 8 (Knight uses 4-char move)
    for c0 in range(8):
        for c1 in (c0 - 1, c0, c0 + 1):
            if 0 <= c1 < 8:
                for p in ("q", "r", "b"):
                    moves.append(f"{_FILES[c0]}7{_FILES[c1]}8{p}")
    assert len(moves) == 1858
    return tuple(moves)


POLICY_INDEX: tuple[str, ...] = _build_lc0_policy_index()
NUM_POLICY_MOVES: int = len(POLICY_INDEX)  # 1858
MOVE_TO_INDEX: dict[str, int] = {uci: idx for idx, uci in enumerate(POLICY_INDEX)}


def _build_conv_policy_gather_index() -> torch.Tensor:
    """Build index mapping from Lc0's 73x8x8 AZ conv policy planes to the 1,858 `POLICY_INDEX`."""
    queen_dirs = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
    knight_dirs = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
    promo_dirs = [(-1, 1), (0, 1), (1, 1)]

    flat_to_lc0: list[int] = []
    for dc, dr in queen_dirs:
        for steps in range(1, 8):
            for r0 in range(8):
                for c0 in range(8):
                    c1, r1 = c0 + dc * steps, r0 + dr * steps
                    if 0 <= c1 < 8 and 0 <= r1 < 8:
                        uci = f"{_FILES[c0]}{_RANKS[r0]}{_FILES[c1]}{_RANKS[r1]}"
                        flat_to_lc0.append(MOVE_TO_INDEX[uci])
                    else:
                        flat_to_lc0.append(-1)
    for dc, dr in knight_dirs:
        for r0 in range(8):
            for c0 in range(8):
                c1, r1 = c0 + dc, r0 + dr
                if 0 <= c1 < 8 and 0 <= r1 < 8:
                    uci = f"{_FILES[c0]}{_RANKS[r0]}{_FILES[c1]}{_RANKS[r1]}"
                    flat_to_lc0.append(MOVE_TO_INDEX[uci])
                else:
                    flat_to_lc0.append(-1)
    for dc, dr in promo_dirs:
        for promo in ("r", "b", "q"):
            for r0 in range(8):
                for c0 in range(8):
                    if r0 != 6:
                        flat_to_lc0.append(-1)
                        continue
                    c1, r1 = c0 + dc, r0 + dr
                    if 0 <= c1 < 8 and 0 <= r1 < 8:
                        uci = f"{_FILES[c0]}{_RANKS[r0]}{_FILES[c1]}{_RANKS[r1]}{promo}"
                        flat_to_lc0.append(MOVE_TO_INDEX[uci])
                    else:
                        flat_to_lc0.append(-1)

    gather_idx = torch.zeros(NUM_POLICY_MOVES, dtype=torch.long)
    found = 0
    for flat_pos, lc0_idx in enumerate(flat_to_lc0):
        if lc0_idx >= 0:
            gather_idx[lc0_idx] = flat_pos
            found += 1
    assert found == NUM_POLICY_MOVES
    return gather_idx


def _build_attn_policy_gather_index() -> torch.Tensor:
    """Build index mapping from Lc0's `(64*64 + 8*24)` attention buffer to `1,858` logits."""
    gather_idx = torch.zeros(NUM_POLICY_MOVES, dtype=torch.long)
    for lc0_idx in range(1792):
        uci = POLICY_INDEX[lc0_idx]
        from_sq = chess.parse_square(uci[:2])
        to_sq = chess.parse_square(uci[2:4])
        gather_idx[lc0_idx] = from_sq * 64 + to_sq

    promo_rank_map = {"q": 0, "r": 1, "b": 2}
    for lc0_idx in range(1792, NUM_POLICY_MOVES):
        uci = POLICY_INDEX[lc0_idx]
        pickup_file = _FILES.index(uci[0])
        promo_file = _FILES.index(uci[2])
        promo_offset = promo_rank_map[uci[4]]
        gather_idx[lc0_idx] = 4096 + pickup_file * 24 + promo_file * 3 + promo_offset

    return gather_idx


def _build_lc0_pos_encoding() -> torch.Tensor:
    """Build exact `kPosEncoding[64][64]` from `lc0/src/neural/tables/attention_policy_map.h`."""
    pe = torch.zeros((64, 64), dtype=torch.float32)
    for s0 in range(64):
        r0, c0 = divmod(s0, 8)
        for s1 in range(64):
            if s0 == s1:
                pe[s0, s1] = -1.0
            else:
                r1, c1 = divmod(s1, 8)
                dr, dc = abs(r1 - r0), abs(c1 - c0)
                if dr == 0 or dc == 0 or dr == dc or (dr, dc) in ((1, 2), (2, 1)):
                    pe[s0, s1] = 1.0
    return pe


CONV_POLICY_GATHER_INDEX: torch.Tensor = _build_conv_policy_gather_index()
ATTN_POLICY_GATHER_INDEX: torch.Tensor = _build_attn_policy_gather_index()
LC0_POS_ENCODING: torch.Tensor = _build_lc0_pos_encoding()


def move_to_lc0_index(
    move: chess.Move,
    turn: chess.Color,
    *,
    castling_king_to_rook: bool = False,
    board: chess.Board | None = None,
) -> int:
    """Map a `python-chess` Move to its canonical `[0..1857]` index in `POLICY_INDEX`."""
    from_sq = move.from_square
    to_sq = move.to_square

    if castling_king_to_rook and board is not None and board.is_castling(move):
        rook_file = 7 if chess.square_file(to_sq) > chess.square_file(from_sq) else 0
        to_sq = chess.square(rook_file, chess.square_rank(from_sq))

    c_from = orient_square(from_sq, turn)
    c_to = orient_square(to_sq, turn)
    uci = f"{chess.square_name(c_from)}{chess.square_name(c_to)}"

    if move.promotion is not None and move.promotion != chess.KNIGHT:
        uci += _PROMO_CHARS[move.promotion]

    return MOVE_TO_INDEX[uci]


def lc0_index_to_move(idx: int, board: chess.Board) -> chess.Move:
    """Convert a `[0..1857]` policy index back into a legal/pseudo-legal `chess.Move` on `board`."""
    uci = POLICY_INDEX[idx]
    c_from = chess.parse_square(uci[:2])
    c_to = chess.parse_square(uci[2:4])
    from_sq = orient_square(c_from, board.turn)
    to_sq = orient_square(c_to, board.turn)

    if len(uci) == 5:
        return chess.Move(from_sq, to_sq, promotion=_CHAR_TO_PROMO[uci[4]])

    piece = board.piece_type_at(from_sq)
    if piece == chess.PAWN and chess.square_rank(to_sq) in (0, 7):
        return chess.Move(from_sq, to_sq, promotion=chess.KNIGHT)

    return chess.Move(from_sq, to_sq)


def legal_move_mask(
    board: chess.Board,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return a boolean mask of shape `(1858,)` with `True` at all legal moves of `board`."""
    mask = torch.zeros(NUM_POLICY_MOVES, dtype=torch.bool)
    turn = board.turn
    for move in board.legal_moves:
        mask[move_to_lc0_index(move, turn)] = True
    return mask.to(device) if device is not None else mask
