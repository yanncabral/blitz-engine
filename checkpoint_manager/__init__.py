"""Modular Checkpoint Manager package (`BaseCheckpointManager` + Hugging Face implementation)."""

from checkpoint_manager.base import (
    STEP_PATTERN,
    BaseCheckpointManager,
    LocalCheckpointManager,
    ResumeState,
    unwrap_model,
)
from checkpoint_manager.huggingface import (
    HuggingFaceCheckpointManager,
    download_inference_artifacts,
)

# Backwards-compatible default alias
CheckpointManager = HuggingFaceCheckpointManager

__all__ = [
    "STEP_PATTERN",
    "BaseCheckpointManager",
    "CheckpointManager",
    "HuggingFaceCheckpointManager",
    "LocalCheckpointManager",
    "ResumeState",
    "download_inference_artifacts",
    "unwrap_model",
]
