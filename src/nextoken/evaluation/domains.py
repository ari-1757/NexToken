"""Built-in multi-domain probe corpus matching the NexToken evaluation blueprint."""

from __future__ import annotations


def default_domain_probes() -> dict[str, list[str]]:
    """Return fixed probe texts across all benchmark domains."""
    return {
        "english": [
            "Tokenization converts raw text into compact integer sequences for language models.",
            "The researchers compared subword vocabularies across identical training corpora and hardware.",
            "Measuring compression alone can hide regressions in speed, memory, or unknown-token rates.",
        ],
        "unicode": [
            "Mathematical symbols: ∀x ∈ ℝ, ∑ᵢ₌₁ⁿ xᵢ² ≥ 0, α + β ≈ γ ≠ δ.",
            "Emoji and box drawing: 🚀✨🔥 ╔═══╗ ║ok ║ ╚═══╝ — café naïve résumé.",
            "Currency & typographic marks: €120, £85, ¥9,500, ₹2,499, “quoted” ‘text’…",
        ],
        "code": [
            "def encode(text: str, add_bos: bool = False) -> list[int]:\n    return [vocab[t] for t in tokenize(text)]",
            "const result = items.filter((x) => x.score >= 0.75).map((x) => x.id ?? -1);",
            "SELECT algorithm, AVG(tokens_per_word) AS avg_tpw FROM experiments GROUP BY algorithm ORDER BY avg_tpw ASC;",
        ],
        "numbers": [
            "Measurements: 3.1415926535, 2.718281828, 1,000,000, 0xDEADBEEF, 1.23e-10.",
            "Timestamps: 2026-12-19T11:36:01+05:30 | IDs: 9876543210-42-001.",
            "Ratios: 99.98%, 0.17%, 16,384 / 32,768 = 0.5000.",
        ],
        "punctuation": [
            "Wait—what?! Are you *sure* about that... (really?!); [yes], {maybe}: no!",
            "Paths & URLs: D:\\tokenizer\\NexToken/src/nextoken/__init__.py & https://example.org/a?b=1&c=2#top",
            "Separators: --- === *** ~~~ ::: ;;; \"'\"' <>/\\|@#$%^&*()+=-_",
        ],
        "multilingual": [
            "Español: La tokenización eficiente mejora el rendimiento de los modelos de lenguaje.",
            "Français & Deutsch: L'évaluation reproductible est essentielle. Größe, Übung, Straße.",
            "日本語・한국어・العربية・हिन्दी: 自然言語処理은 중요합니다. معالجة اللغة الطبيعية. टोकनाइज़ेशन।",
        ],
    }
