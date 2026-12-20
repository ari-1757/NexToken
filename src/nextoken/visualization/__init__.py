"""Visualization and segmentation inspection utilities for NexToken."""

from nextoken.visualization.charts import (
    plot_compression_comparison,
    plot_domain_heatmap,
    plot_speed_vs_compression,
)
from nextoken.visualization.segmentation import (
    SegmentationReport,
    TokenSpanView,
    format_segmentation_ansi,
    inspect_segmentation,
    render_segmentation_html,
)

__all__ = [
    "SegmentationReport",
    "TokenSpanView",
    "format_segmentation_ansi",
    "inspect_segmentation",
    "plot_compression_comparison",
    "plot_domain_heatmap",
    "plot_speed_vs_compression",
    "render_segmentation_html",
]
