"""Core Vocabulary class managing token-to-ID and ID-to-token mappings."""

from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path

from nextoken.vocabulary.special_tokens import SpecialTokens


class Vocabulary:
    """Bidirectional mapping between string tokens and contiguous integer IDs."""

    def __init__(
        self,
        tokens: Iterable[str] | None = None,
        *,
        special_tokens: SpecialTokens | None = None,
        frequencies: dict[str, int] | None = None,
    ) -> None:
        self.special_tokens = special_tokens or SpecialTokens()
        self._token_to_id: dict[str, int] = {}
        self._id_to_token: list[str] = []
        self._frequencies: dict[str, int] = dict(frequencies) if frequencies else {}

        for special in self.special_tokens.as_list():
            self.add_token(special)

        if tokens is not None:
            for token in tokens:
                self.add_token(token)

    def add_token(self, token: str, *, frequency: int | None = None) -> int:
        """Add a token if absent and return its integer ID."""
        if token in self._token_to_id:
            if frequency is not None:
                self._frequencies[token] = frequency
            return self._token_to_id[token]
        idx = len(self._id_to_token)
        self._token_to_id[token] = idx
        self._id_to_token.append(token)
        if frequency is not None:
            self._frequencies[token] = frequency
        return idx

    def token_to_id(self, token: str) -> int:
        """Return token ID, falling back to `[UNK]` if unknown."""
        if token in self._token_to_id:
            return self._token_to_id[token]
        return self.unk_id

    def id_to_token(self, token_id: int) -> str:
        """Return token string for a valid integer ID."""
        if token_id < 0 or token_id >= len(self._id_to_token):
            raise IndexError(f"Token ID {token_id} out of range [0, {len(self._id_to_token)}).")
        return self._id_to_token[token_id]

    def has_token(self, token: str) -> bool:
        return token in self._token_to_id

    def frequency(self, token: str) -> int:
        return self._frequencies.get(token, 0)

    def set_frequency(self, token: str, freq: int) -> None:
        if token in self._token_to_id:
            self._frequencies[token] = freq

    @property
    def tokens(self) -> list[str]:
        return list(self._id_to_token)

    @property
    def mapping(self) -> dict[str, int]:
        return dict(self._token_to_id)

    @property
    def frequencies(self) -> dict[str, int]:
        return dict(self._frequencies)

    @property
    def unk_id(self) -> int:
        return self._token_to_id[self.special_tokens.unk]

    @property
    def pad_id(self) -> int:
        return self._token_to_id[self.special_tokens.pad]

    @property
    def bos_id(self) -> int:
        return self._token_to_id[self.special_tokens.bos]

    @property
    def eos_id(self) -> int:
        return self._token_to_id[self.special_tokens.eos]

    @property
    def mask_id(self) -> int:
        return self._token_to_id[self.special_tokens.mask]

    @property
    def special_ids(self) -> frozenset[int]:
        return frozenset(self._token_to_id[t] for t in self.special_tokens.as_list())

    def __len__(self) -> int:
        return len(self._id_to_token)

    def __contains__(self, token: object) -> bool:
        return token in self._token_to_id

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vocabulary):
            return NotImplemented
        return (
            self.special_tokens == other.special_tokens
            and self._id_to_token == other._id_to_token
        )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "special_tokens": self.special_tokens.to_dict(),
            "token_to_id": self._token_to_id,
        }
        if self._frequencies:
            payload["frequencies"] = self._frequencies
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Vocabulary:
        special_raw = data.get("special_tokens", {})
        special = SpecialTokens.from_dict(special_raw) if isinstance(special_raw, dict) else SpecialTokens()
        token_to_id = data["token_to_id"]
        if not isinstance(token_to_id, dict):
            raise ValueError("Vocabulary 'token_to_id' must be a dict.")

        ordered_tokens = [tok for tok, _ in sorted(token_to_id.items(), key=lambda item: item[1])]
        expected_ids = list(range(len(ordered_tokens)))
        actual_ids = sorted(token_to_id.values())
        if actual_ids != expected_ids:
            raise ValueError("Vocabulary token IDs must be contiguous starting at 0.")

        freqs_raw = data.get("frequencies")
        freqs = (
            {str(k): int(v) for k, v in freqs_raw.items()}
            if isinstance(freqs_raw, dict)
            else None
        )
        return cls(ordered_tokens, special_tokens=special, frequencies=freqs)

    def save(self, path: Path | str) -> Path:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return file_path

    @classmethod
    def load(cls, path: Path | str) -> Vocabulary:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
