"""Pure-PyTorch Lc0 Teacher Network (`Lc0TeacherNet`) supporting SE-ResNet & Smolgen Transformers."""

from __future__ import annotations

import math
import os
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lczero.pb_reader import parse_lc0_pb_gz
from lczero.policy_map import (
    ATTN_POLICY_GATHER_INDEX,
    CONV_POLICY_GATHER_INDEX,
    LC0_POS_ENCODING,
    NUM_POLICY_MOVES,
)

DEFAULT_LC0_TEACHER_URL = (
    "https://storage.lczero.org/files/networks-contrib/t1-256x10-distilled-swa-2432500.pb.gz"
)
LIGHTWEIGHT_LC0_TEACHER_URL = (
    "https://github.com/CSSLab/maia-chess/raw/master/maia_weights/maia-1900.pb.gz"
)


def _apply_lc0_act_fn(x: torch.Tensor, act_fn: int) -> torch.Tensor:
    """Apply `pblczero.NetworkFormat.ActivationFunction`."""
    if act_fn == 1:
        return F.mish(x)
    if act_fn == 2:
        return F.relu(x)
    if act_fn == 3:
        return x
    if act_fn == 4:
        return torch.tanh(x)
    if act_fn == 5:
        return torch.sigmoid(x)
    if act_fn == 6:
        return F.selu(x)
    if act_fn == 7:
        return F.silu(x)
    if act_fn == 8:
        return F.relu(x).square()
    if act_fn == 9:
        return F.softmax(x, dim=-1)
    return F.relu(x)


class _Lc0ResBlock(nn.Module):
    """Exact Lc0 Residual Block with folded BatchNorm and Squeeze-and-Excitation (`scale + bias`)."""

    def __init__(
        self,
        channels: int,
        conv1_wb: tuple[np.ndarray, np.ndarray],
        conv2_wb: tuple[np.ndarray, np.ndarray],
        se_dict: dict[str, np.ndarray] | None,
        act_fn: int,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.act_fn = act_fn

        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        with torch.no_grad():
            self.conv1.weight.copy_(
                torch.from_numpy(conv1_wb[0].reshape(channels, channels, 3, 3))
            )
            self.conv1.bias.copy_(torch.from_numpy(conv1_wb[1]))
            self.conv2.weight.copy_(
                torch.from_numpy(conv2_wb[0].reshape(channels, channels, 3, 3))
            )
            self.conv2.bias.copy_(torch.from_numpy(conv2_wb[1]))

        self.has_se = se_dict is not None and "w1" in se_dict
        if self.has_se and se_dict is not None:
            se_ch = se_dict["b1"].size
            self.se_fc1 = nn.Linear(channels, se_ch)
            self.se_fc2 = nn.Linear(se_ch, 2 * channels)
            with torch.no_grad():
                self.se_fc1.weight.copy_(torch.from_numpy(se_dict["w1"].reshape(se_ch, channels)))
                self.se_fc1.bias.copy_(torch.from_numpy(se_dict["b1"]))
                self.se_fc2.weight.copy_(
                    torch.from_numpy(se_dict["w2"].reshape(2 * channels, se_ch))
                )
                self.se_fc2.bias.copy_(torch.from_numpy(se_dict["b2"]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = _apply_lc0_act_fn(self.conv1(x), self.act_fn)
        out = self.conv2(out)
        if self.has_se:
            pooled = out.mean(dim=(-2, -1))
            se = _apply_lc0_act_fn(self.se_fc1(pooled), self.act_fn)
            se = self.se_fc2(se)
            gamma, beta = se.chunk(2, dim=-1)
            out = torch.sigmoid(gamma)[:, :, None, None] * out + beta[:, :, None, None]
        return _apply_lc0_act_fn(out + x, self.act_fn)


class _Lc0EncoderLayer(nn.Module):
    """Exact Lc0 Transformer EncoderLayer supporting Smolgen + DeepNorm `alpha` scaling."""

    def __init__(
        self,
        enc_data: dict[str, object],
        embed_dim: int,
        num_heads: int,
        *,
        smolgen_act: int = 3,
        ffn_act: int = 6,
        alpha: float = 1.0,
        ln_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        mha: dict[str, Any] = enc_data["mha"]  # type: ignore[assignment]
        ffn: dict[str, np.ndarray] = enc_data["ffn"]  # type: ignore[assignment]
        d_model = mha["q_b"].size
        dff = ffn["dense1_b"].size

        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.smolgen_act = smolgen_act
        self.ffn_act = ffn_act
        self.alpha = float(alpha)

        self.q_proj = nn.Linear(embed_dim, d_model)
        self.k_proj = nn.Linear(embed_dim, d_model)
        self.v_proj = nn.Linear(embed_dim, d_model)
        self.out_proj = nn.Linear(d_model, embed_dim)

        self.ln1 = nn.LayerNorm(embed_dim, eps=ln_eps)
        self.ffn1 = nn.Linear(embed_dim, dff)
        self.ffn2 = nn.Linear(dff, embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim, eps=ln_eps)

        smol = mha.get("smolgen")
        self.has_smolgen = isinstance(smol, dict) and "compress" in smol
        if self.has_smolgen:
            hidden_ch = smol["compress"].size // embed_dim
            hidden_sz = smol["dense1_b"].size
            gen_sz = smol["dense2_b"].size
            self.smol_compress = nn.Linear(embed_dim, hidden_ch, bias=False)
            self.smol_fc1 = nn.Linear(64 * hidden_ch, hidden_sz)
            self.smol_ln1 = nn.LayerNorm(hidden_sz, eps=1e-3)
            self.smol_fc2 = nn.Linear(hidden_sz, gen_sz)
            self.smol_ln2 = nn.LayerNorm(gen_sz, eps=1e-3)
            with torch.no_grad():
                self.smol_compress.weight.copy_(
                    torch.from_numpy(smol["compress"].reshape(hidden_ch, embed_dim))
                )
                self.smol_fc1.weight.copy_(
                    torch.from_numpy(smol["dense1_w"].reshape(hidden_sz, 64 * hidden_ch))
                )
                self.smol_fc1.bias.copy_(torch.from_numpy(smol["dense1_b"]))
                self.smol_ln1.weight.copy_(torch.from_numpy(smol["ln1_gammas"]))
                self.smol_ln1.bias.copy_(torch.from_numpy(smol["ln1_betas"]))
                self.smol_fc2.weight.copy_(
                    torch.from_numpy(smol["dense2_w"].reshape(gen_sz, hidden_sz))
                )
                self.smol_fc2.bias.copy_(torch.from_numpy(smol["dense2_b"]))
                self.smol_ln2.weight.copy_(torch.from_numpy(smol["ln2_gammas"]))
                self.smol_ln2.bias.copy_(torch.from_numpy(smol["ln2_betas"]))

        with torch.no_grad():
            self.q_proj.weight.copy_(torch.from_numpy(mha["q_w"].reshape(d_model, embed_dim)))
            self.q_proj.bias.copy_(torch.from_numpy(mha["q_b"]))
            self.k_proj.weight.copy_(torch.from_numpy(mha["k_w"].reshape(d_model, embed_dim)))
            self.k_proj.bias.copy_(torch.from_numpy(mha["k_b"]))
            self.v_proj.weight.copy_(torch.from_numpy(mha["v_w"].reshape(d_model, embed_dim)))
            self.v_proj.bias.copy_(torch.from_numpy(mha["v_b"]))
            self.out_proj.weight.copy_(torch.from_numpy(mha["dense_w"].reshape(embed_dim, d_model)))
            self.out_proj.bias.copy_(torch.from_numpy(mha["dense_b"]))

            self.ln1.weight.copy_(torch.from_numpy(enc_data["ln1_gammas"]))  # type: ignore[arg-type]
            self.ln1.bias.copy_(torch.from_numpy(enc_data["ln1_betas"]))  # type: ignore[arg-type]
            self.ffn1.weight.copy_(torch.from_numpy(ffn["dense1_w"].reshape(dff, embed_dim)))
            self.ffn1.bias.copy_(torch.from_numpy(ffn["dense1_b"]))
            self.ffn2.weight.copy_(torch.from_numpy(ffn["dense2_w"].reshape(embed_dim, dff)))
            self.ffn2.bias.copy_(torch.from_numpy(ffn["dense2_b"]))
            self.ln2.weight.copy_(torch.from_numpy(enc_data["ln2_gammas"]))  # type: ignore[arg-type]
            self.ln2.bias.copy_(torch.from_numpy(enc_data["ln2_betas"]))  # type: ignore[arg-type]

    def forward(
        self, x: torch.Tensor, global_smolgen_w: torch.Tensor | None = None
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if self.has_smolgen and global_smolgen_w is not None:
            s = self.smol_compress(x).reshape(bsz, -1)
            s = self.smol_ln1(_apply_lc0_act_fn(self.smol_fc1(s), self.smolgen_act))
            s = self.smol_ln2(_apply_lc0_act_fn(self.smol_fc2(s), self.smolgen_act))
            s = s.view(bsz, self.num_heads, -1)
            scores = scores + F.linear(s, global_smolgen_w).view(bsz, self.num_heads, 64, 64)

        attn = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        x = self.ln1(x + self.alpha * self.out_proj(attn_out))
        ffn_out = self.ffn2(_apply_lc0_act_fn(self.ffn1(x), self.ffn_act))
        x = self.ln2(x + self.alpha * ffn_out)
        return x


class Lc0TeacherNet(nn.Module):
    """Pure-PyTorch Lc0 Teacher supporting both SE-ResNet and AttentionBody/Smolgen `.pb.gz` nets."""

    def __init__(self, parsed_pb: dict[str, object]) -> None:
        super().__init__()
        fmt: dict[str, int] = parsed_pb["format"]  # type: ignore[assignment]
        w: dict[str, Any] = parsed_pb["weights"]  # type: ignore[assignment]

        self.input_format: int = fmt["input"]
        self.network_format: int = fmt["network"]
        self.policy_format: int = fmt["policy"]
        self.value_format: int = fmt["value"]
        self.default_act_fn: int = 1 if fmt["default_activation"] == 1 else 2
        self.attn_body: bool = self.network_format in (6, 7)
        self.is_pe_dense: bool = fmt.get("input_embedding", 0) == 2

        residuals: list[dict[str, object]] = w["residual"]
        self.num_res_blocks = len(residuals)

        if self.num_res_blocks > 0:
            in_w, in_b = w["input"]
            res_ch = in_b.size
            self.input_conv = nn.Conv2d(112, res_ch, kernel_size=3, padding=1, bias=True)
            with torch.no_grad():
                self.input_conv.weight.copy_(torch.from_numpy(in_w.reshape(res_ch, 112, 3, 3)))
                self.input_conv.bias.copy_(torch.from_numpy(in_b))
            self.tower = nn.ModuleList(
                [
                    _Lc0ResBlock(
                        channels=res_ch,
                        conv1_wb=r["conv1"],  # type: ignore[arg-type]
                        conv2_wb=r["conv2"],  # type: ignore[arg-type]
                        se_dict=r.get("se"),  # type: ignore[arg-type]
                        act_fn=self.default_act_fn,
                    )
                    for r in residuals
                ]
            )
            trunk_channels = res_ch
        else:
            self.tower = nn.ModuleList()
            trunk_channels = 0

        if self.attn_body:
            emb_b: np.ndarray = w["ip_emb_b"]
            emb_w: np.ndarray = w["ip_emb_w"]
            emb_dim = emb_b.size
            trunk_channels = emb_dim
            if self.num_res_blocks == 0:
                if self.is_pe_dense:
                    pre_b: np.ndarray = w["ip_emb_preproc_b"]
                    pre_w: np.ndarray = w["ip_emb_preproc_w"]
                    self.pe_enc_ch = pre_b.size // 64
                    self.pe_preproc = nn.Linear(64 * 12, pre_b.size)
                    with torch.no_grad():
                        self.pe_preproc.weight.copy_(
                            torch.from_numpy(pre_w.reshape(pre_b.size, 64 * 12))
                        )
                        self.pe_preproc.bias.copy_(torch.from_numpy(pre_b))
                    emb_in_dim = 112 + self.pe_enc_ch
                else:
                    self.register_buffer("pos_encoding", LC0_POS_ENCODING.clone(), persistent=False)
                    emb_in_dim = 112 + 64
            else:
                emb_in_dim = w["input"][1].size

            self.ip_emb = nn.Linear(emb_in_dim, emb_dim)
            with torch.no_grad():
                self.ip_emb.weight.copy_(torch.from_numpy(emb_w.reshape(emb_dim, emb_in_dim)))
                self.ip_emb.bias.copy_(torch.from_numpy(emb_b))

            if self.is_pe_dense and "ip_emb_ln_gammas" in w:
                self.ip_emb_ln = nn.LayerNorm(emb_dim, eps=1e-3)
                with torch.no_grad():
                    self.ip_emb_ln.weight.copy_(torch.from_numpy(w["ip_emb_ln_gammas"]))
                    self.ip_emb_ln.bias.copy_(torch.from_numpy(w["ip_emb_ln_betas"]))
            else:
                self.ip_emb_ln = None

            if "ip_mult_gate" in w and "ip_add_gate" in w:
                self.register_buffer(
                    "mult_gate",
                    torch.from_numpy(w["ip_mult_gate"].reshape(emb_dim, 64).T.copy()),
                    persistent=False,
                )
                self.register_buffer(
                    "add_gate",
                    torch.from_numpy(w["ip_add_gate"].reshape(emb_dim, 64).T.copy()),
                    persistent=False,
                )
            else:
                self.mult_gate = None
                self.add_gate = None

            encs: list[dict[str, object]] = w["encoder"]
            self.num_blocks = len(encs)
            body_alpha = float((2.0 * max(1, len(encs))) ** (-0.25))
            smol_act = fmt["smolgen_activation"] or self.default_act_fn
            ffn_act = fmt["ffn_activation"] or self.default_act_fn

            if self.is_pe_dense and "ip_emb_ffn" in w:
                ef = w["ip_emb_ffn"]
                ef_dff = ef["dense1_b"].size
                self.emb_ffn1 = nn.Linear(emb_dim, ef_dff)
                self.emb_ffn2 = nn.Linear(ef_dff, emb_dim)
                self.emb_ffn_ln = nn.LayerNorm(emb_dim, eps=1e-3)
                self.emb_ffn_act = ffn_act
                self.emb_ffn_alpha = body_alpha
                with torch.no_grad():
                    self.emb_ffn1.weight.copy_(
                        torch.from_numpy(ef["dense1_w"].reshape(ef_dff, emb_dim))
                    )
                    self.emb_ffn1.bias.copy_(torch.from_numpy(ef["dense1_b"]))
                    self.emb_ffn2.weight.copy_(
                        torch.from_numpy(ef["dense2_w"].reshape(emb_dim, ef_dff))
                    )
                    self.emb_ffn2.bias.copy_(torch.from_numpy(ef["dense2_b"]))
                    self.emb_ffn_ln.weight.copy_(torch.from_numpy(w["ip_emb_ffn_ln_gammas"]))
                    self.emb_ffn_ln.bias.copy_(torch.from_numpy(w["ip_emb_ffn_ln_betas"]))
            else:
                self.emb_ffn1 = None

            if "smolgen_w" in w:
                smol_w: np.ndarray = w["smolgen_w"]
                self.register_buffer(
                    "global_smolgen_w",
                    torch.from_numpy(smol_w.reshape(4096, -1).copy()),
                    persistent=False,
                )
            else:
                self.global_smolgen_w = None

            body_heads = max(1, int(w.get("headcount", 1)))
            body_eps = 1e-3 if self.is_pe_dense else 1e-6
            self.body_encoders = nn.ModuleList(
                [
                    _Lc0EncoderLayer(
                        enc,
                        emb_dim,
                        body_heads,
                        smolgen_act=smol_act,
                        ffn_act=ffn_act,
                        alpha=body_alpha,
                        ln_eps=body_eps,
                    )
                    for enc in encs
                ]
            )
        else:
            self.num_blocks = self.num_res_blocks

        self.channels = trunk_channels

        # Policy Head
        if self.policy_format == 1:
            pol_w, pol_b = w["policy"]
            pol_planes = pol_b.size
            k_sz = int(round(math.sqrt(pol_w.size // (pol_planes * trunk_channels))))
            self.pol_conv = nn.Conv2d(
                trunk_channels, pol_planes, kernel_size=k_sz, padding=k_sz // 2, bias=True
            )
            self.pol_fc = nn.Linear(pol_planes * 64, NUM_POLICY_MOVES)
            with torch.no_grad():
                self.pol_conv.weight.copy_(
                    torch.from_numpy(pol_w.reshape(pol_planes, trunk_channels, k_sz, k_sz))
                )
                self.pol_conv.bias.copy_(torch.from_numpy(pol_b))
                self.pol_fc.weight.copy_(
                    torch.from_numpy(w["ip_pol_w"].reshape(NUM_POLICY_MOVES, pol_planes * 64))
                )
                self.pol_fc.bias.copy_(torch.from_numpy(w["ip_pol_b"]))

        elif self.policy_format == 2:
            p1_w, p1_b = w["policy1"]
            p2_w, p2_b = w["policy"]
            pol_planes = p2_b.size
            self.pol_conv1 = nn.Conv2d(
                trunk_channels, trunk_channels, kernel_size=3, padding=1, bias=True
            )
            self.pol_conv2 = nn.Conv2d(
                trunk_channels, pol_planes, kernel_size=3, padding=1, bias=True
            )
            self.register_buffer(
                "conv_policy_gather", CONV_POLICY_GATHER_INDEX.clone(), persistent=False
            )
            with torch.no_grad():
                self.pol_conv1.weight.copy_(
                    torch.from_numpy(p1_w.reshape(trunk_channels, trunk_channels, 3, 3))
                )
                self.pol_conv1.bias.copy_(torch.from_numpy(p1_b))
                self.pol_conv2.weight.copy_(
                    torch.from_numpy(p2_w.reshape(pol_planes, trunk_channels, 3, 3))
                )
                self.pol_conv2.bias.copy_(torch.from_numpy(p2_b))

        elif self.policy_format == 3:
            ip_pol_w = w["ip_pol_w"]
            ip_pol_b = w["ip_pol_b"]
            ip2_pol_w = w["ip2_pol_w"]
            ip2_pol_b = w["ip2_pol_b"]
            ip3_pol_w = w["ip3_pol_w"]
            ip3_pol_b = w["ip3_pol_b"]
            ip4_pol_w = w["ip4_pol_w"]

            pol_embed = ip_pol_b.size
            pol_d_model = ip2_pol_b.size
            self.pol_scale = 1.0 / math.sqrt(pol_d_model)
            self.pol_embed_act = self.default_act_fn if self.attn_body else 6
            pol_ffn_act = (fmt["ffn_activation"] or self.default_act_fn) if self.attn_body else 6
            pol_smol_act = (fmt["smolgen_activation"] or self.default_act_fn) if self.attn_body else 3

            self.pol_embed_fc = nn.Linear(trunk_channels, pol_embed)
            pol_encs: list[dict[str, object]] = w["pol_encoder"]
            pol_heads = max(1, int(w.get("pol_headcount", 1)))
            self.pol_encoders = nn.ModuleList(
                [
                    _Lc0EncoderLayer(
                        enc,
                        pol_embed,
                        pol_heads,
                        smolgen_act=pol_smol_act,
                        ffn_act=pol_ffn_act,
                        alpha=1.0,
                        ln_eps=1e-6,
                    )
                    for enc in pol_encs
                ]
            )
            self.pol_wq = nn.Linear(pol_embed, pol_d_model)
            self.pol_wk = nn.Linear(pol_embed, pol_d_model)
            self.register_buffer(
                "pol_ppo_w",
                torch.from_numpy(ip4_pol_w.reshape(4, pol_d_model).copy()),
                persistent=False,
            )
            self.register_buffer(
                "attn_policy_gather", ATTN_POLICY_GATHER_INDEX.clone(), persistent=False
            )
            with torch.no_grad():
                self.pol_embed_fc.weight.copy_(
                    torch.from_numpy(ip_pol_w.reshape(pol_embed, trunk_channels))
                )
                self.pol_embed_fc.bias.copy_(torch.from_numpy(ip_pol_b))
                self.pol_wq.weight.copy_(
                    torch.from_numpy(ip2_pol_w.reshape(pol_d_model, pol_embed))
                )
                self.pol_wq.bias.copy_(torch.from_numpy(ip2_pol_b))
                self.pol_wk.weight.copy_(
                    torch.from_numpy(ip3_pol_w.reshape(pol_d_model, pol_embed))
                )
                self.pol_wk.bias.copy_(torch.from_numpy(ip3_pol_b))
        else:
            raise ValueError(f"Unsupported Lc0 policy head format: {self.policy_format}")

        # Value Head
        val_hidden = w["ip1_val_b"].size
        val_out = 3 if self.value_format == 2 else 1
        if self.attn_body:
            val_planes = w["ip_val_b"].size
            self.val_proj = nn.Linear(trunk_channels, val_planes)
            with torch.no_grad():
                self.val_proj.weight.copy_(
                    torch.from_numpy(w["ip_val_w"].reshape(val_planes, trunk_channels))
                )
                self.val_proj.bias.copy_(torch.from_numpy(w["ip_val_b"]))
        else:
            val_w, val_b = w["value"]
            val_planes = val_b.size
            self.val_conv = nn.Conv2d(trunk_channels, val_planes, kernel_size=1, bias=True)
            with torch.no_grad():
                self.val_conv.weight.copy_(
                    torch.from_numpy(val_w.reshape(val_planes, trunk_channels, 1, 1))
                )
                self.val_conv.bias.copy_(torch.from_numpy(val_b))

        self.val_fc1 = nn.Linear(val_planes * 64, val_hidden)
        self.val_fc2 = nn.Linear(val_hidden, val_out)
        with torch.no_grad():
            self.val_fc1.weight.copy_(
                torch.from_numpy(w["ip1_val_w"].reshape(val_hidden, val_planes * 64))
            )
            self.val_fc1.bias.copy_(torch.from_numpy(w["ip1_val_b"]))
            self.val_fc2.weight.copy_(
                torch.from_numpy(w["ip2_val_w"].reshape(val_out, val_hidden))
            )
            self.val_fc2.bias.copy_(torch.from_numpy(w["ip2_val_b"]))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward `(B, 112, 8, 8)` -> `(policy_logits_Bx1858, wdl_logits_Bx3)`."""
        bsz = x.shape[0]
        h_spatial: torch.Tensor | None = None
        tokens_nhwc: torch.Tensor | None = None

        if self.num_res_blocks > 0:
            h_spatial = _apply_lc0_act_fn(self.input_conv(x), self.default_act_fn)
            for block in self.tower:
                h_spatial = block(h_spatial)

        if self.attn_body:
            if h_spatial is None:
                nhwc_in = x.flatten(2).transpose(1, 2).contiguous()
                if self.is_pe_dense:
                    pe_in = nhwc_in[:, :, :12].reshape(bsz, 64 * 12)
                    pe_feat = self.pe_preproc(pe_in).view(bsz, 64, self.pe_enc_ch)
                else:
                    pe_feat = self.pos_encoding.unsqueeze(0).expand(bsz, -1, -1)  # type: ignore[union-attr]
                emb_in = torch.cat([nhwc_in, pe_feat], dim=-1)
            else:
                emb_in = h_spatial.flatten(2).transpose(1, 2).contiguous()

            tokens = _apply_lc0_act_fn(self.ip_emb(emb_in), self.default_act_fn)
            if self.ip_emb_ln is not None:
                tokens = self.ip_emb_ln(tokens)
            if self.mult_gate is not None and self.add_gate is not None:
                tokens = tokens * self.mult_gate.unsqueeze(0) + self.add_gate.unsqueeze(0)
            if self.emb_ffn1 is not None:
                ef_out = self.emb_ffn2(
                    _apply_lc0_act_fn(self.emb_ffn1(tokens), self.emb_ffn_act)
                )
                tokens = self.emb_ffn_ln(tokens + self.emb_ffn_alpha * ef_out)

            for enc in self.body_encoders:
                tokens = enc(tokens, global_smolgen_w=self.global_smolgen_w)
            tokens_nhwc = tokens

        if self.policy_format == 1:
            assert h_spatial is not None
            p = _apply_lc0_act_fn(self.pol_conv(h_spatial), self.default_act_fn)
            policy_logits = self.pol_fc(p.flatten(1))
        elif self.policy_format == 2:
            assert h_spatial is not None
            p = _apply_lc0_act_fn(self.pol_conv1(h_spatial), self.default_act_fn)
            p = self.pol_conv2(p).flatten(1)
            policy_logits = p.index_select(1, self.conv_policy_gather)  # type: ignore[arg-type]
        else:
            if tokens_nhwc is not None:
                pol_tok = tokens_nhwc
            else:
                assert h_spatial is not None
                pol_tok = h_spatial.flatten(2).transpose(1, 2).contiguous()
            pol_tok = _apply_lc0_act_fn(self.pol_embed_fc(pol_tok), self.pol_embed_act)
            for enc in self.pol_encoders:
                pol_tok = enc(pol_tok, global_smolgen_w=self.global_smolgen_w)
            q = self.pol_wq(pol_tok)
            k = self.pol_wk(pol_tok)
            qk = torch.matmul(q, k.transpose(-2, -1)) * self.pol_scale

            k_rank8 = k[:, 56:64, :]
            promo_raw = torch.matmul(k_rank8, self.pol_ppo_w.t())  # type: ignore[union-attr]
            promo_offsets = promo_raw[:, :, :3] + promo_raw[:, :, 3:4]
            promo_logits = qk[:, 48:56, 56:64].unsqueeze(-1) + promo_offsets.unsqueeze(1)
            full_buf = torch.cat([qk.reshape(bsz, 4096), promo_logits.reshape(bsz, 192)], dim=1)
            policy_logits = full_buf.index_select(1, self.attn_policy_gather)  # type: ignore[arg-type]

        if self.attn_body:
            assert tokens_nhwc is not None
            v_feat = _apply_lc0_act_fn(self.val_proj(tokens_nhwc), self.default_act_fn).reshape(
                bsz, -1
            )
        else:
            assert h_spatial is not None
            v_feat = _apply_lc0_act_fn(self.val_conv(h_spatial), self.default_act_fn).flatten(1)

        v = _apply_lc0_act_fn(self.val_fc1(v_feat), self.default_act_fn)
        val_raw = self.val_fc2(v)
        if self.value_format == 2:
            wdl_logits = val_raw
        else:
            q_val = torch.tanh(val_raw)
            win_p = (0.5 * (1.0 + q_val)).clamp(1e-5, 1.0 - 1e-5)
            loss_p = (0.5 * (1.0 - q_val)).clamp(1e-5, 1.0 - 1e-5)
            draw_p = torch.full_like(win_p, 1e-5)
            wdl_logits = torch.cat([win_p.log(), draw_p.log(), loss_p.log()], dim=-1)

        return policy_logits, wdl_logits


def ensure_lc0_weights(
    weights_path_or_url: str | None = None,
    cache_dir: str | os.PathLike[str] = "./weights",
) -> Path:
    """Resolve a local `.pb.gz` path or download official Lc0 weights with caching."""
    target = weights_path_or_url or os.environ.get("LC0_WEIGHTS_PATH") or DEFAULT_LC0_TEACHER_URL
    if os.path.exists(target):
        return Path(target)

    if not target.startswith(("http://", "https://")):
        raise FileNotFoundError(f"Lc0 teacher weights file not found: {target}")

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    filename = target.rstrip("/").split("/")[-1]
    dest = cache_root / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(target, headers={"User-Agent": "BlitzEngine/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_dest, "wb") as out_f:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out_f.write(chunk)
    tmp_dest.replace(dest)
    return dest


def load_lc0_teacher(
    weights_path_or_url: str | None = None,
    *,
    device: torch.device | str = "cpu",
    cache_dir: str | os.PathLike[str] = "./weights",
    channels_last: bool = False,
) -> Lc0TeacherNet:
    """Load, freeze, and move an official Lc0 `.pb.gz` network onto `device`."""
    pb_path = ensure_lc0_weights(weights_path_or_url, cache_dir=cache_dir)
    parsed = parse_lc0_pb_gz(pb_path)
    teacher = Lc0TeacherNet(parsed)
    teacher.eval()
    teacher.requires_grad_(False)
    if channels_last:
        teacher = teacher.to(device=device, memory_format=torch.channels_last)
    else:
        teacher = teacher.to(device=device)
    return teacher
