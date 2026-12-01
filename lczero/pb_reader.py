"""Zero-dependency protobuf wire parser for official Lc0 `.pb.gz` / `.pb` weights."""

from __future__ import annotations

import gzip
import os
import struct
from pathlib import Path

import numpy as np

from lczero.encoder import LC0_INPUT_CLASSICAL_112


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _iter_pb_fields(buf: memoryview) -> list[tuple[int, int, int | bytes]]:
    fields: list[tuple[int, int, int | bytes]] = []
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, val))
        elif wire_type == 1:
            fields.append((field_num, wire_type, bytes(buf[pos : pos + 8])))
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, bytes(buf[pos : pos + length])))
            pos += length
        elif wire_type == 5:
            fields.append((field_num, wire_type, bytes(buf[pos : pos + 4])))
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire_type={wire_type} at byte {pos}")
    return fields


def _decode_layer(raw: bytes, default_encoding: int = 1) -> np.ndarray:
    """Decode `pblczero.Weights.Layer` (`LINEAR16`, `FLOAT16`, or `BFLOAT16`) to float32."""
    min_val = 0.0
    max_val = 0.0
    params = b""
    encoding = default_encoding

    for fnum, wtype, val in _iter_pb_fields(memoryview(raw)):
        if fnum == 1 and wtype == 5:
            min_val = struct.unpack("<f", val)[0]  # type: ignore[arg-type]
        elif fnum == 2 and wtype == 5:
            max_val = struct.unpack("<f", val)[0]  # type: ignore[arg-type]
        elif fnum == 3 and wtype == 2:
            params = val  # type: ignore[assignment]
        elif fnum == 4 and wtype == 0 and int(val) != 0:  # type: ignore[arg-type]
            encoding = int(val)  # type: ignore[arg-type]

    if not params:
        return np.zeros(0, dtype=np.float32)

    if encoding == 1:  # LINEAR16
        arr = np.frombuffer(params, dtype="<u2").astype(np.float32)
        arr /= 65535.0
        return arr * (max_val - min_val) + min_val
    if encoding == 2:  # FLOAT16
        return np.frombuffer(params, dtype="<f2").astype(np.float32).copy()
    if encoding == 3:  # BFLOAT16
        u16 = np.frombuffer(params, dtype="<u2").astype(np.uint32) << 16
        return u16.view(np.float32).copy()
    raise ValueError(f"Unsupported Lc0 Layer encoding: {encoding}")


def _decode_conv_block(raw: bytes, default_encoding: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Decode `ConvBlock` and fold BatchNorm directly into `(weights, biases)` like `lc0`."""
    layers: dict[int, np.ndarray] = {}
    for fnum, wtype, val in _iter_pb_fields(memoryview(raw)):
        if wtype == 2 and fnum in (1, 2, 3, 4, 5, 6):
            layers[fnum] = _decode_layer(val, default_encoding)  # type: ignore[arg-type]

    weights = layers.get(1, np.zeros(0, dtype=np.float32)).copy()
    biases = layers.get(2, np.zeros(0, dtype=np.float32)).copy()
    bn_means = layers.get(3, np.zeros(0, dtype=np.float32)).copy()
    bn_stddivs = layers.get(4, np.zeros(0, dtype=np.float32)).copy()
    bn_gammas = layers.get(5, np.zeros(0, dtype=np.float32)).copy()
    bn_betas = layers.get(6, np.zeros(0, dtype=np.float32)).copy()

    if weights.size == 0:
        return weights, biases

    if bn_means.size == 0:
        if biases.size == 0:
            raise ValueError("ConvBlock missing both `biases` and `bn_means`.")
        return weights, biases

    outputs = bn_means.size
    if bn_gammas.size == 0:
        bn_gammas = np.ones(outputs, dtype=np.float32)
        bn_betas = np.zeros(outputs, dtype=np.float32)
    if biases.size == 0:
        biases = np.zeros(outputs, dtype=np.float32)

    scale = bn_gammas / np.sqrt(bn_stddivs + 1e-5)
    shifted_mean = bn_means - biases
    weights = (weights.reshape(outputs, -1) * scale[:, None]).reshape(-1)
    folded_biases = -scale * shifted_mean + bn_betas
    return weights.astype(np.float32), folded_biases.astype(np.float32)


def _decode_se_unit(raw: bytes, default_encoding: int = 1) -> dict[str, np.ndarray]:
    mapping = {1: "w1", 2: "b1", 3: "w2", 4: "b2"}
    out: dict[str, np.ndarray] = {}
    for fnum, wtype, val in _iter_pb_fields(memoryview(raw)):
        if wtype == 2 and fnum in mapping:
            out[mapping[fnum]] = _decode_layer(val, default_encoding)  # type: ignore[arg-type]
    return out


def _decode_smolgen(raw: bytes, default_encoding: int = 1) -> dict[str, np.ndarray]:
    smol_map = {
        1: "compress",
        2: "dense1_w",
        3: "dense1_b",
        4: "ln1_gammas",
        5: "ln1_betas",
        6: "dense2_w",
        7: "dense2_b",
        8: "ln2_gammas",
        9: "ln2_betas",
    }
    out: dict[str, np.ndarray] = {}
    for fnum, wtype, val in _iter_pb_fields(memoryview(raw)):
        if wtype == 2 and fnum in smol_map:
            out[smol_map[fnum]] = _decode_layer(val, default_encoding)  # type: ignore[arg-type]
    return out


def _decode_ffn(raw: bytes, default_encoding: int = 1) -> dict[str, np.ndarray]:
    ffn_map = {1: "dense1_w", 2: "dense1_b", 3: "dense2_w", 4: "dense2_b"}
    ffn: dict[str, np.ndarray] = {}
    for ff, fw, fv in _iter_pb_fields(memoryview(raw)):
        if fw == 2 and ff in ffn_map:
            ffn[ffn_map[ff]] = _decode_layer(fv, default_encoding)  # type: ignore[arg-type]
    return ffn


def _decode_encoder_layer(raw: bytes, default_encoding: int = 1) -> dict[str, object]:
    """Decode `Weights.EncoderLayer` used inside `AttentionBody` and `POLICY_ATTENTION`."""
    enc: dict[str, object] = {}
    for fnum, wtype, val in _iter_pb_fields(memoryview(raw)):
        if wtype != 2:
            continue
        bval = val  # type: ignore[assignment]
        if fnum == 1:  # MHA
            mha_map = {
                1: "q_w",
                2: "q_b",
                3: "k_w",
                4: "k_b",
                5: "v_w",
                6: "v_b",
                7: "dense_w",
                8: "dense_b",
            }
            mha: dict[str, object] = {}
            for mf, mw, mv in _iter_pb_fields(memoryview(bval)):
                if mw == 2 and mf in mha_map:
                    mha[mha_map[mf]] = _decode_layer(mv, default_encoding)  # type: ignore[arg-type]
                elif mw == 2 and mf == 9:
                    mha["smolgen"] = _decode_smolgen(mv, default_encoding)  # type: ignore[arg-type]
            enc["mha"] = mha
        elif fnum == 2:
            enc["ln1_gammas"] = _decode_layer(bval, default_encoding)
        elif fnum == 3:
            enc["ln1_betas"] = _decode_layer(bval, default_encoding)
        elif fnum == 4:
            enc["ffn"] = _decode_ffn(bval, default_encoding)
        elif fnum == 5:
            enc["ln2_gammas"] = _decode_layer(bval, default_encoding)
        elif fnum == 6:
            enc["ln2_betas"] = _decode_layer(bval, default_encoding)
    return enc


def parse_lc0_pb_gz(path: str | os.PathLike[str]) -> dict[str, object]:
    """Parse an official Lc0 `.pb.gz` (or `.pb`) weights file into numpy arrays + format metadata."""
    p = Path(path)
    file_bytes = p.read_bytes()
    raw = gzip.decompress(file_bytes) if file_bytes[:2] == b"\x1f\x8b" else file_bytes

    weights_encoding = 1
    net_fmt = {
        "input": LC0_INPUT_CLASSICAL_112,
        "output": 1,
        "network": 1,
        "policy": 1,
        "value": 1,
        "moves_left": 0,
        "default_activation": 0,
        "smolgen_activation": 0,
        "ffn_activation": 0,
        "input_embedding": 0,
    }
    weights_blob = b""

    for fnum, wtype, val in _iter_pb_fields(memoryview(raw)):
        if fnum == 1 and wtype == 5:
            magic = struct.unpack("<I", val)[0]  # type: ignore[arg-type]
            if magic != 0x1C0:
                raise ValueError(f"Invalid Lc0 weights magic header: {hex(magic)}")
        elif fnum == 4 and wtype == 2:
            for ff, fw, fv in _iter_pb_fields(memoryview(val)):  # type: ignore[arg-type]
                if ff == 1 and fw == 0 and int(fv) != 0:  # type: ignore[arg-type]
                    weights_encoding = int(fv)  # type: ignore[arg-type]
                elif ff == 2 and fw == 2:
                    nf_keys = {
                        1: "input",
                        2: "output",
                        3: "network",
                        4: "policy",
                        5: "value",
                        6: "moves_left",
                        7: "default_activation",
                        8: "smolgen_activation",
                        9: "ffn_activation",
                        10: "input_embedding",
                    }
                    for nff, nfw, nfv in _iter_pb_fields(memoryview(fv)):  # type: ignore[arg-type]
                        if nfw == 0 and nff in nf_keys:
                            net_fmt[nf_keys[nff]] = int(nfv)  # type: ignore[arg-type]
        elif fnum == 10 and wtype == 2:
            weights_blob = val  # type: ignore[assignment]

    if not weights_blob:
        raise ValueError(f"No `weights` message found inside {p} (ONNX wrapper not supported).")

    parsed_weights: dict[str, object] = {
        "residual": [],
        "encoder": [],
        "headcount": 1,
        "pol_encoder": [],
        "pol_headcount": 1,
    }
    layer_fields = {
        4: "ip_pol_w",
        5: "ip_pol_b",
        7: "ip1_val_w",
        8: "ip1_val_b",
        9: "ip2_val_w",
        10: "ip2_val_b",
        17: "ip2_pol_w",
        18: "ip2_pol_b",
        19: "ip3_pol_w",
        20: "ip3_pol_b",
        22: "ip4_pol_w",
        25: "ip_emb_w",
        26: "ip_emb_b",
        29: "ip_val_w",
        30: "ip_val_b",
        33: "ip_mult_gate",
        34: "ip_add_gate",
        35: "smolgen_w",
        37: "ip_emb_preproc_w",
        38: "ip_emb_preproc_b",
        39: "ip_emb_ln_gammas",
        40: "ip_emb_ln_betas",
        42: "ip_emb_ffn_ln_gammas",
        43: "ip_emb_ffn_ln_betas",
    }
    conv_fields = {1: "input", 3: "policy", 6: "value", 11: "policy1"}

    for fnum, wtype, val in _iter_pb_fields(memoryview(weights_blob)):
        if wtype == 2 and fnum in conv_fields:
            parsed_weights[conv_fields[fnum]] = _decode_conv_block(val, weights_encoding)  # type: ignore[arg-type]
        elif wtype == 2 and fnum == 2:
            res: dict[str, object] = {}
            for rf, rw, rv in _iter_pb_fields(memoryview(val)):  # type: ignore[arg-type]
                if rw != 2:
                    continue
                if rf == 1:
                    res["conv1"] = _decode_conv_block(rv, weights_encoding)  # type: ignore[arg-type]
                elif rf == 2:
                    res["conv2"] = _decode_conv_block(rv, weights_encoding)  # type: ignore[arg-type]
                elif rf == 3:
                    res["se"] = _decode_se_unit(rv, weights_encoding)  # type: ignore[arg-type]
            parsed_weights["residual"].append(res)  # type: ignore[attr-defined]
        elif wtype == 2 and fnum in layer_fields:
            parsed_weights[layer_fields[fnum]] = _decode_layer(val, weights_encoding)  # type: ignore[arg-type]
        elif wtype == 2 and fnum == 21:
            parsed_weights["pol_encoder"].append(  # type: ignore[attr-defined]
                _decode_encoder_layer(val, weights_encoding)  # type: ignore[arg-type]
            )
        elif wtype == 0 and fnum == 24:
            parsed_weights["pol_headcount"] = int(val)  # type: ignore[arg-type]
        elif wtype == 2 and fnum == 27:
            parsed_weights["encoder"].append(  # type: ignore[attr-defined]
                _decode_encoder_layer(val, weights_encoding)  # type: ignore[arg-type]
            )
        elif wtype == 0 and fnum == 28:
            parsed_weights["headcount"] = int(val)  # type: ignore[arg-type]
        elif wtype == 2 and fnum == 41:
            parsed_weights["ip_emb_ffn"] = _decode_ffn(val, weights_encoding)  # type: ignore[arg-type]
        elif wtype == 2 and fnum == 44:
            for vf, vw, vv in _iter_pb_fields(memoryview(val)):  # type: ignore[arg-type]
                if vf == 1 and vw == 2:
                    vh_map = {
                        1: "ip_val_w",
                        2: "ip_val_b",
                        3: "ip1_val_w",
                        4: "ip1_val_b",
                        5: "ip2_val_w",
                        6: "ip2_val_b",
                    }
                    for vhf, vhw, vhv in _iter_pb_fields(memoryview(vv)):  # type: ignore[arg-type]
                        if vhw == 2 and vhf in vh_map:
                            parsed_weights[vh_map[vhf]] = _decode_layer(vhv, weights_encoding)  # type: ignore[arg-type]
                        elif vhw == 2 and vhf == 11:
                            parsed_weights["value"] = _decode_conv_block(vhv, weights_encoding)  # type: ignore[arg-type]
        elif wtype == 2 and fnum == 45:
            for pf, pw, pv in _iter_pb_fields(memoryview(val)):  # type: ignore[arg-type]
                if pw == 2 and pf == 1:
                    parsed_weights["ip_pol_w"] = _decode_layer(pv, weights_encoding)  # type: ignore[arg-type]
                elif pw == 2 and pf == 2:
                    parsed_weights["ip_pol_b"] = _decode_layer(pv, weights_encoding)  # type: ignore[arg-type]
                elif pw == 2 and pf == 4:
                    ph_map = {
                        1: "ip_pol_w",
                        2: "ip_pol_b",
                        3: "ip2_pol_w",
                        4: "ip2_pol_b",
                        5: "ip3_pol_w",
                        6: "ip3_pol_b",
                        7: "ip4_pol_w",
                    }
                    for phf, phw, phv in _iter_pb_fields(memoryview(pv)):  # type: ignore[arg-type]
                        if phw == 2 and phf in ph_map and (
                            phf not in (1, 2) or ph_map[phf] not in parsed_weights
                        ):
                            parsed_weights[ph_map[phf]] = _decode_layer(phv, weights_encoding)  # type: ignore[arg-type]
                        elif phw == 2 and phf == 8:
                            parsed_weights["pol_encoder"].append(  # type: ignore[attr-defined]
                                _decode_encoder_layer(phv, weights_encoding)  # type: ignore[arg-type]
                            )
                        elif phw == 0 and phf == 9:
                            parsed_weights["pol_headcount"] = int(phv)  # type: ignore[arg-type]

    # Exact `FixOlderWeightsFile` upgrade rules from `lc0/src/neural/loader.cc`
    if net_fmt["network"] in (1, 2):
        net_fmt["policy"] = 1
        net_fmt["value"] = 2 if net_fmt["output"] == 2 else 1
    elif net_fmt["network"] == 4 and len(parsed_weights["encoder"]) > 0:  # type: ignore[arg-type]
        net_fmt["network"] = 6
        if "smolgen_w" in parsed_weights:
            net_fmt["ffn_activation"] = 8
            net_fmt["smolgen_activation"] = 7
    elif net_fmt["network"] == 134:
        net_fmt["network"] = 7

    if net_fmt["network"] in (6, 7) and net_fmt["input_embedding"] == 0:
        net_fmt["input_embedding"] = 2 if "ip_emb_preproc_w" in parsed_weights else 1

    if net_fmt["network"] not in (1, 2, 3, 4, 6, 7):
        raise ValueError(f"Unsupported Lc0 body type {net_fmt['network']}.")

    return {"format": net_fmt, "weights": parsed_weights}
