"""BlitzEngine (`ZeroLoop`) — NVIDIA Dory-Inspired Latent-Recurrent Chess Neural Network.

Spatial Tripartite Architecture (< 2ms GPU inference, elastic `num_loops` in {1..4}):
1. Input Block (Encoder):
   `Conv 3x3 (in_channels -> 128)` + `2x SEResidualBlock(128)` -> initial latent anchor `h_0`.
2. Recurrent Loop Block (Core):
   Shared `4x SEResidualBlock(128)` executed for `k` iterations with Dory Input Re-injection:
   `h_t = recurrent_block(h_{t-1} + h_0)` (with `h_init = 0`, so `h_1 = recurrent_block(h_0)`).
3. Output Block (Decoder + Heads):
   `2x SEResidualBlock(128)` followed by:
   - `policy_head`: `Conv 1x1 (128 -> 32)` -> Flatten -> `Linear(2048 -> 1858)`
   - `value_head`:  `Conv 1x1 (128 -> 32)` -> Flatten -> `Linear(2048 -> 128)` -> `Linear(128 -> 3)` (WDL)

Includes automatic first-layer *Weight Surgery* so new plug-and-play features can be added to
an already-trained checkpoint without losing previously learned weights.
"""

from __future__ import annotations

import dataclasses
from typing import Sequence

import torch
import torch.nn as nn

from features import DEFAULT_FEATURES, FeaturePipeline
from lczero.policy_map import NUM_POLICY_MOVES


def supports_native_bf16(device: torch.device | int | None = None) -> bool:
    """Return True only when the CUDA/ROCm GPU supports bfloat16 natively (Ampere sm_80+ / ROCm)."""
    if not torch.cuda.is_available():
        return False
    if torch.version.hip:
        return True
    idx = (
        device.index if isinstance(device, torch.device) and device.index is not None
        else (device if isinstance(device, int) else torch.cuda.current_device())
    )
    props = torch.cuda.get_device_properties(idx)
    if getattr(props, "major", 0) < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def strip_compiled_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip `_orig_mod.` (`torch.compile`) and `module.` (`DDP`) prefixes cleanly."""
    cleaned: dict[str, torch.Tensor] = {}
    for key, val in state_dict.items():
        k = key
        while True:
            if k.startswith("_orig_mod."):
                k = k[len("_orig_mod.") :]
            elif k.startswith("module."):
                k = k[len("module.") :]
            else:
                break
        cleaned[k] = val
    return cleaned


class SqueezeExcitation(nn.Module):
    """Channel-wise Squeeze-and-Excitation with scale + bias modulation (Lc0 / Dory style)."""

    def __init__(self, channels: int, se_ratio: int = 4) -> None:
        super().__init__()
        hidden = max(16, channels // se_ratio)
        self.fc1 = nn.Linear(channels, hidden)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Linear(hidden, 2 * channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=(-2, -1))
        se = self.fc2(self.act(self.fc1(pooled)))
        scale, bias = se.chunk(2, dim=-1)
        return torch.sigmoid(scale).unsqueeze(-1).unsqueeze(-1) * x + bias.unsqueeze(-1).unsqueeze(-1)


class SEResidualBlock(nn.Module):
    """Spatial 3x3 Residual Block with Squeeze-and-Excitation and GroupNorm stability."""

    def __init__(self, channels: int = 128, se_ratio: int = 4, num_groups: int = 16) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(num_groups=num_groups, num_channels=channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups=num_groups, num_channels=channels)
        self.se = SqueezeExcitation(channels=channels, se_ratio=se_ratio)
        # Residual scale keeps recurrent FP16 activations well-conditioned on T4 GPUs
        self.res_scale = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = self.se(out)
        return self.act(x + self.res_scale * out)


class InputEncoderBlock(nn.Module):
    """Dory Stage 1: Projects variable plug-and-play `in_channels` -> latent anchor `h_0`."""

    def __init__(
        self,
        in_channels: int,
        channels: int = 128,
        num_blocks: int = 2,
        se_ratio: int = 4,
        num_groups: int = 16,
    ) -> None:
        super().__init__()
        self.stem_conv = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False)
        self.stem_norm = nn.GroupNorm(num_groups=num_groups, num_channels=channels)
        self.stem_act = nn.SiLU(inplace=True)
        self.blocks = nn.Sequential(
            *[
                SEResidualBlock(channels=channels, se_ratio=se_ratio, num_groups=num_groups)
                for _ in range(num_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.stem_act(self.stem_norm(self.stem_conv(x)))
        return self.blocks(h0)


class RecurrentLoopBlock(nn.Module):
    """Dory Stage 2: Shared 4x SE-ResBlock core applied iteratively with Input Re-injection."""

    def __init__(
        self,
        channels: int = 128,
        num_blocks: int = 4,
        se_ratio: int = 4,
        num_groups: int = 16,
    ) -> None:
        super().__init__()
        self.inject_norm = nn.GroupNorm(num_groups=num_groups, num_channels=channels)
        self.blocks = nn.Sequential(
            *[
                SEResidualBlock(channels=channels, se_ratio=se_ratio, num_groups=num_groups)
                for _ in range(num_blocks)
            ]
        )

    def forward_step(self, h_prev: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        """Single Dory recurrent iteration: `h_t = recurrent_block(norm(h_{t-1} + h_0))`."""
        injected = self.inject_norm(h_prev + h0)
        return self.blocks(injected)

    def forward(self, h0: torch.Tensor, num_loops: int = 1) -> torch.Tensor:
        if num_loops < 1:
            raise ValueError(f"`num_loops` must be >= 1, got {num_loops}.")
        # Iteration 1 starts with h_prev = 0 -> h_1 = recurrent_block(0 + h_0)
        h = self.forward_step(torch.zeros_like(h0), h0)
        for _ in range(1, num_loops):
            h = self.forward_step(h, h0)
        return h


class OutputDecoderHeads(nn.Module):
    """Dory Stage 3: 2x SE-ResBlocks + 1,858-logit Policy Head & 3-logit WDL Value Head."""

    def __init__(
        self,
        channels: int = 128,
        num_blocks: int = 2,
        head_channels: int = 32,
        value_hidden: int = 128,
        policy_outputs: int = NUM_POLICY_MOVES,
        se_ratio: int = 4,
        num_groups: int = 16,
    ) -> None:
        super().__init__()
        head_groups = min(8, head_channels)
        self.decoder_blocks = nn.Sequential(
            *[
                SEResidualBlock(channels=channels, se_ratio=se_ratio, num_groups=num_groups)
                for _ in range(num_blocks)
            ]
        )

        # Policy Head: Conv 1x1 (32) -> Flatten -> Linear(2048 -> 1858)
        self.policy_conv = nn.Conv2d(channels, head_channels, kernel_size=1, bias=False)
        self.policy_norm = nn.GroupNorm(num_groups=head_groups, num_channels=head_channels)
        self.policy_act = nn.SiLU(inplace=True)
        self.policy_fc = nn.Linear(head_channels * 64, policy_outputs)

        # Value Head: Conv 1x1 (32) -> Flatten -> Linear(2048 -> 128) -> Linear(128 -> 3)
        self.value_conv = nn.Conv2d(channels, head_channels, kernel_size=1, bias=False)
        self.value_norm = nn.GroupNorm(num_groups=head_groups, num_channels=head_channels)
        self.value_act = nn.SiLU(inplace=True)
        self.value_fc1 = nn.Linear(head_channels * 64, value_hidden)
        self.value_fc2 = nn.Linear(value_hidden, 3)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        decoded = self.decoder_blocks(h)

        pol = self.policy_act(self.policy_norm(self.policy_conv(decoded)))
        policy_logits = self.policy_fc(pol.flatten(1))

        val = self.value_act(self.value_norm(self.value_conv(decoded)))
        val = self.value_act(self.value_fc1(val.flatten(1)))
        wdl_logits = self.value_fc2(val)

        return policy_logits, wdl_logits


@dataclasses.dataclass
class BlitzEngineConfig:
    """Serializable configuration for `BlitzEngine` + its `FeaturePipeline`."""

    feature_names: list[str] = dataclasses.field(
        default_factory=lambda: list(DEFAULT_FEATURES)
    )
    channels: int = 128
    encoder_blocks: int = 2
    recurrent_blocks: int = 4
    decoder_blocks: int = 2
    head_channels: int = 32
    value_hidden: int = 128
    se_ratio: int = 4
    default_loops: int = 2
    max_loops: int = 4

    def build_pipeline(self) -> FeaturePipeline:
        return FeaturePipeline(self.feature_names)

    @property
    def in_channels(self) -> int:
        return self.build_pipeline().num_channels

    @property
    def channel_manifest(self) -> list[str]:
        return self.build_pipeline().channel_manifest

    def to_dict(self) -> dict[str, object]:
        pipe = self.build_pipeline()
        return {
            "feature_names": list(self.feature_names),
            "in_channels": pipe.num_channels,
            "channel_manifest": pipe.channel_manifest,
            "channels": self.channels,
            "encoder_blocks": self.encoder_blocks,
            "recurrent_blocks": self.recurrent_blocks,
            "decoder_blocks": self.decoder_blocks,
            "head_channels": self.head_channels,
            "value_hidden": self.value_hidden,
            "se_ratio": self.se_ratio,
            "default_loops": self.default_loops,
            "max_loops": self.max_loops,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "BlitzEngineConfig":
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "feature_names" in filtered:
            filtered["feature_names"] = [str(x) for x in filtered["feature_names"]]  # type: ignore[index]
        return cls(**filtered)  # type: ignore[arg-type]


class BlitzEngine(nn.Module):
    """NVIDIA Dory-style Latent-Recurrent Chess Engine (`< 2ms` GPU inference)."""

    def __init__(
        self,
        config: BlitzEngineConfig | None = None,
        *,
        feature_names: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            config = BlitzEngineConfig(
                feature_names=list(DEFAULT_FEATURES if feature_names is None else feature_names)
            )
        elif feature_names is not None:
            config = dataclasses.replace(config, feature_names=list(feature_names))

        self.config = config
        self.pipeline = config.build_pipeline()
        self.in_channels = self.pipeline.num_channels
        num_groups = min(16, config.channels)

        self.input_block = InputEncoderBlock(
            in_channels=self.in_channels,
            channels=config.channels,
            num_blocks=config.encoder_blocks,
            se_ratio=config.se_ratio,
            num_groups=num_groups,
        )
        self.recurrent_block = RecurrentLoopBlock(
            channels=config.channels,
            num_blocks=config.recurrent_blocks,
            se_ratio=config.se_ratio,
            num_groups=num_groups,
        )
        self.output_block = OutputDecoderHeads(
            channels=config.channels,
            num_blocks=config.decoder_blocks,
            head_channels=config.head_channels,
            value_hidden=config.value_hidden,
            policy_outputs=NUM_POLICY_MOVES,
            se_ratio=config.se_ratio,
            num_groups=num_groups,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=5**0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Small init on output head projections for balanced initial distillation KL
        nn.init.normal_(self.output_block.policy_fc.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.output_block.value_fc2.weight, mean=0.0, std=0.01)

    def forward(
        self,
        x: torch.Tensor,
        num_loops: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run BlitzEngine with elastic loop depth `num_loops` (1..4).

        Args:
            x: Spatial board + features tensor of shape `(Batch, in_channels, 8, 8)`.
            num_loops: Number of recurrent iterations (`1..4`). Defaults to `config.default_loops`.

        Returns:
            `(policy_logits, wdl_logits)` with shapes `(Batch, 1858)` and `(Batch, 3)`.
        """
        loops = self.config.default_loops if num_loops is None else int(num_loops)
        h0 = self.input_block(x)
        hk = self.recurrent_block(h0, num_loops=loops)
        return self.output_block(hk)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def load_compatible_state_dict(
        self,
        raw_state_dict: dict[str, torch.Tensor],
        old_channel_manifest: Sequence[str] | None = None,
    ) -> dict[str, object]:
        """Load state_dict cleanly, performing first-layer Weight Surgery if features changed.

        - Strips `_orig_mod.` (`torch.compile`) and `module.` (`DDP`) prefixes automatically.
        - If new plug-and-play features were added/removed/reordered relative to the checkpoint,
          preserves trained weights for all shared channels by name and zero-initializes new ones.
        """
        cleaned = strip_compiled_prefix(raw_state_dict)
        stem_key = "input_block.stem_conv.weight"
        surgery_report: dict[str, object] = {
            "performed_surgery": False,
            "preserved_channels": self.in_channels,
            "new_zero_init_channels": [],
        }

        if stem_key in cleaned:
            old_w = cleaned[stem_key]
            new_manifest = self.pipeline.channel_manifest
            old_in = old_w.shape[1]
            manifest_changed = (
                old_channel_manifest is not None
                and list(old_channel_manifest) != list(new_manifest)
            )

            if old_in != self.in_channels or manifest_changed:
                new_w = torch.zeros(
                    (old_w.shape[0], self.in_channels, old_w.shape[2], old_w.shape[3]),
                    dtype=old_w.dtype,
                    device=old_w.device,
                )
                preserved = 0
                added: list[str] = []

                if old_channel_manifest is not None and len(old_channel_manifest) == old_in:
                    old_index_map = {ch_name: idx for idx, ch_name in enumerate(old_channel_manifest)}
                    for new_idx, ch_name in enumerate(new_manifest):
                        if ch_name in old_index_map:
                            new_w[:, new_idx] = old_w[:, old_index_map[ch_name]]
                            preserved += 1
                        else:
                            added.append(ch_name)
                else:
                    # Fallback prefix copy when legacy checkpoint lacks a manifest
                    common = min(old_in, self.in_channels)
                    new_w[:, :common] = old_w[:, :common]
                    preserved = common
                    added = list(new_manifest[common:])

                cleaned[stem_key] = new_w
                surgery_report = {
                    "performed_surgery": True,
                    "preserved_channels": preserved,
                    "new_zero_init_channels": added,
                }

        self.load_state_dict(cleaned, strict=True)
        return surgery_report


# Alias matching prompt references (`ZeroLoop` / `BlitzEngine`)
ZeroLoop = BlitzEngine
ZeroLoopConfig = BlitzEngineConfig
