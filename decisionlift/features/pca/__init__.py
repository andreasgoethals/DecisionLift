"""Training-partition PCA of frozen text embeddings, with a content-keyed parameter cache."""

from decisionlift.core.utils.config import load_yaml


def pca_grid() -> list[tuple[str, int]]:
    """The two reviewed width and field-scope combinations used for both encoder families."""
    grid = load_yaml("B2")["pca_grid"]
    expected = {"per_column": [32], "joint": [64]}
    if grid != expected:
        raise ValueError("PCA grid differs from the reviewed per-column PCA32 and joint PCA64 design")
    return [(scope, k) for scope, dimensions in grid.items() for k in dimensions]
