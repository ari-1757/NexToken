"""Special token definitions for NexToken tokenizers."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_UNK = "[UNK]"
DEFAULT_PAD = "[PAD]"
DEFAULT_BOS = "[BOS]"
DEFAULT_EOS = "[EOS]"
DEFAULT_MASK = "[MASK]"


@dataclass(frozen=True, slots=True)
class SpecialTokens:
    """Canonical special tokens and their ordered registration list."""

    unk: str = DEFAULT_UNK
    pad: str = DEFAULT_PAD
    bos: str = DEFAULT_BOS
    eos: str = DEFAULT_EOS
    mask: str = DEFAULT_MASK

    def as_list(self) -> list[str]:
        """Return unique special tokens in deterministic ID order."""
        ordered = [self.unk, self.pad, self.bos, self.eos, self.mask]
        seen: set[str] = set()
        result: list[str] = []
        for token in ordered:
            if token and token not in seen:
                seen.add(token)
                result.append(token)
        return result

    def to_dict(self) -> dict[str, str]:
        return {
            "unk": self.unk,
            "pad": self.pad,
            "bos": self.bos,
            "eos": self.eos,
            "mask": self.mask,
        }

    @classmethod
    def from_dict(cls, data: dict[str, str]) -> SpecialTokens:
        return cls(
            unk=data.get("unk", DEFAULT_UNK),
            pad=data.get("pad", DEFAULT_PAD),
            bos=data.get("bos", DEFAULT_BOS),
            eos=data.get("eos", DEFAULT_EOS),
            mask=data.get("mask", DEFAULT_MASK),
        )
