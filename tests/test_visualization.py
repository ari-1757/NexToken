"""Unit tests for nextoken.visualization."""

from __future__ import annotations

from nextoken.algorithms import NAMTokenizer
from nextoken.evaluation import evaluate_tokenizer, save_benchmark_reports
from nextoken.visualization import (
    format_segmentation_ansi,
    inspect_segmentation,
    plot_compression_comparison,
    plot_domain_heatmap,
    plot_speed_vs_compression,
    render_segmentation_html,
)


def test_inspect_and_render_segmentation() -> None:
    tok = NAMTokenizer(vocab_size=320, min_pair_frequency=2).train(
        ["Tokenization is fascinating! Hello NexToken 🚀."] * 10
    )
    report = inspect_segmentation(tok, "Tokenization 🚀!")
    assert report.round_trip_ok is True
    assert report.unknown_tokens == 0
    assert report.total_tokens == len(report.spans)

    ansi = format_segmentation_ansi(report, use_color=False)
    assert "Algorithm:  nam" in ansi
    assert "Round-trip: OK" in ansi

    html_out = render_segmentation_html(report)
    assert "<span" in html_out
    assert "Round-trip: OK" in html_out


def test_plot_charts_from_benchmark_report(tmp_path) -> None:
    tok = NAMTokenizer(vocab_size=320, min_pair_frequency=2).train(
        ["Tokenization is fascinating! Hello NexToken."] * 10
    )
    res = evaluate_tokenizer(tok, name="nam(320)", unseen_texts=["Tokenization is fast."])
    paths = save_benchmark_reports([res], tmp_path, run_label="vis_test")

    c1 = plot_compression_comparison(paths["json"], tmp_path / "comp.png")
    c2 = plot_domain_heatmap(paths["json"], tmp_path / "heat.png")
    c3 = plot_speed_vs_compression(paths["json"], tmp_path / "scatter.png")

    for chart in (c1, c2, c3):
        assert chart.exists()
        assert chart.stat().st_size > 1000
