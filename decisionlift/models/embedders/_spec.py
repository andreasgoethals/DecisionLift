"""The frozen-embedder plug-in record shared by the modules in `decisionlift/models/embedders/`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar


@dataclass(frozen=True)
class EmbedderPlugin:
    """A frozen text embedder; the study's embedding settings stay in `embedding_models.yaml`.

    The plug-in names the encoder and its pinned checkpoint; the conformance tests require
    these fields to equal the configuration the embedding stores were built from. An external
    embedder without a catalogue entry declares its embedding and long-text `settings` here
    (`text_embeddings.encoder_config` reads them); they never enter equality or hashing.
    """

    name: str
    model: str
    revision: str
    dimension: int
    pooling: str
    order: int
    settings: dict | None = field(default=None, compare=False)
    #: Capability flags (`decisionlift.core.capabilities`): local weights, no label training.
    access: ClassVar[str] = "open_weight"
    training: ClassVar[str] = "zero_shot"


    def open_encoder(self, settings: dict):
        from decisionlift.features.extraction.text_embeddings import E5Encoder

        return E5Encoder(settings)

