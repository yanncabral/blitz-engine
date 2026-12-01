"""Leela Chess Zero (Lc0) integration package: policy mapping, 112-plane encoder, pb.gz reader, and teacher."""

from lczero.encoder import (
    LC0_INPUT_CANONICAL,
    LC0_INPUT_CANONICAL_HECTOPLIES,
    LC0_INPUT_CANONICAL_V2,
    LC0_INPUT_CASTLING_PLANE,
    LC0_INPUT_CLASSICAL_112,
    encode_lc0_112_planes,
)
from lczero.pb_reader import parse_lc0_pb_gz
from lczero.policy_map import (
    ATTN_POLICY_GATHER_INDEX,
    CONV_POLICY_GATHER_INDEX,
    LC0_POS_ENCODING,
    MOVE_TO_INDEX,
    NUM_POLICY_MOVES,
    POLICY_INDEX,
    lc0_index_to_move,
    legal_move_mask,
    move_to_lc0_index,
)
from lczero.teacher import (
    DEFAULT_LC0_TEACHER_URL,
    LIGHTWEIGHT_LC0_TEACHER_URL,
    Lc0TeacherNet,
    ensure_lc0_weights,
    load_lc0_teacher,
)

__all__ = [
    "ATTN_POLICY_GATHER_INDEX",
    "CONV_POLICY_GATHER_INDEX",
    "DEFAULT_LC0_TEACHER_URL",
    "LC0_INPUT_CANONICAL",
    "LC0_INPUT_CANONICAL_HECTOPLIES",
    "LC0_INPUT_CANONICAL_V2",
    "LC0_INPUT_CASTLING_PLANE",
    "LC0_INPUT_CLASSICAL_112",
    "LC0_POS_ENCODING",
    "LIGHTWEIGHT_LC0_TEACHER_URL",
    "MOVE_TO_INDEX",
    "NUM_POLICY_MOVES",
    "POLICY_INDEX",
    "Lc0TeacherNet",
    "encode_lc0_112_planes",
    "ensure_lc0_weights",
    "lc0_index_to_move",
    "legal_move_mask",
    "load_lc0_teacher",
    "move_to_lc0_index",
    "parse_lc0_pb_gz",
]
