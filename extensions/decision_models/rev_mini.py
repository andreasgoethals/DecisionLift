"""Rev gen1 mini. Each option is scored independently before temperature scaling."""

from ._rev import Rev

# The config bounds a single path. The shared vocabulary caps a decision at 255 options.
MODEL = Rev.pinned("rev_mini", 255 * 262144, per_sequence_tokens=262144, confidence_source="max_probability")
