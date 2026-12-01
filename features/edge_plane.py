"""Board edge reference plane (all ones) for zero-padded 3x3 convolutions."""

from __future__ import annotations

import chess

from features.base import (
    BoardFeature,
    FeatureContext,
    FeatureSchema,
    Plane8x8,
    register_feature,
)


class EdgePlaneSchema(FeatureSchema):
    """Pydantic schema for the constant all-ones edge reference channel."""

    ones: Plane8x8


@register_feature
class EdgePlaneFeature(BoardFeature[EdgePlaneSchema]):
    """All-ones plane aiding zero-padded 3x3 convolutions in detecting board edges."""

    name = "edge_plane"
    schema = EdgePlaneSchema

    def extract(
        self,
        board: chess.Board,
        planes: EdgePlaneSchema,
        ctx: FeatureContext | None = None,
    ) -> None:
        planes.ones.fill(1.0)
