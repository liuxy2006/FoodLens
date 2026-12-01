"""Text normalization, tokenization, and vocabulary utilities."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")


@dataclass(frozen=True)
class TextTokenizer:
    """A deterministic tokenizer for English or Chinese food captions."""

    mode: str = "auto"
    lowercase: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {"auto", "whitespace", "character"}:
            raise ValueError("mode must be one of: auto, whitespace, character")

    def normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", str(text))
        text = re.sub(r"\s+", " ", text).strip()
        return text.lower() if self.lowercase else text

    def tokenize(self, text: str) -> list[str]:
        text = self.normalize(text)
        if not text:
            return []
        if self.mode == "character":
            return [char for char in text if not char.isspace()]
        if self.mode == "whitespace":
            return text.split()
        return re.findall(
            r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[\u3400-\u9fff]|[^\w\s]",
            text,
        )


class Vocabulary:
    """Vocabulary with fixed ids: pad=0, unk=1, bos=2, eos=3."""

    def __init__(
        self,
        token_to_id: dict[str, int],
        tokenizer: TextTokenizer | None = None,
    ) -> None:
        self.token_to_id = dict(token_to_id)
        self.tokenizer = tokenizer or TextTokenizer()
        for expected_id, token in enumerate(SPECIAL_TOKENS):
            if self.token_to_id.get(token) != expected_id:
                raise ValueError(f"{token} must have id {expected_id}")
        ids = sorted(self.token_to_id.values())
        if ids != list(range(len(ids))):
            raise ValueError("vocabulary ids must be contiguous from zero")
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}

    @classmethod
    def build(
        cls,
        captions: Iterable[str | Sequence[str]],
        tokenizer: TextTokenizer | None = None,
        min_frequency: int = 2,
        max_size: int | None = None,
    ) -> "Vocabulary":
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")
        tokenizer = tokenizer or TextTokenizer()
        counter: Counter[str] = Counter()
        for caption in captions:
            tokens = list(caption) if not isinstance(caption, str) else tokenizer.tokenize(caption)
            counter.update(token for token in tokens if token)
        candidates = [
            (token, count)
            for token, count in counter.items()
            if count >= min_frequency and token not in SPECIAL_TOKENS
        ]
        candidates.sort(key=lambda item: (-item[1], item[0]))
        if max_size is not None:
            if max_size < len(SPECIAL_TOKENS):
                raise ValueError("max_size is smaller than the special-token set")
            candidates = candidates[: max_size - len(SPECIAL_TOKENS)]
        mapping = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}
        for token, _ in candidates:
            mapping[token] = len(mapping)
        return cls(mapping, tokenizer=tokenizer)

    def __len__(self) -> int:
        return len(self.token_to_id)

    def __contains__(self, token: str) -> bool:
        return token in self.token_to_id

    def __getitem__(self, token: str) -> int:
        return self.token_to_id[token]

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    def tokens(self, caption: str | Sequence[str]) -> list[str]:
        return list(caption) if not isinstance(caption, str) else self.tokenizer.tokenize(caption)

    def encode(
        self,
        caption: str | Sequence[str],
        max_length: int | None = None,
        add_special_tokens: bool = True,
    ) -> list[int]:
        tokens = self.tokens(caption)
        reserved = 2 if add_special_tokens else 0
        if max_length is not None:
            if max_length < reserved:
                raise ValueError("max_length is too small for special tokens")
            tokens = tokens[: max_length - reserved]
        ids = [self.token_to_id.get(token, self.unk_id) for token in tokens]
        return [self.bos_id, *ids, self.eos_id] if add_special_tokens else ids

    def decode(
        self,
        token_ids: Iterable[int],
        skip_special_tokens: bool = True,
        stop_at_eos: bool = True,
    ) -> list[str]:
        result: list[str] = []
        special_ids = {self.pad_id, self.bos_id, self.eos_id}
        for token_id in token_ids:
            token_id = int(token_id)
            if stop_at_eos and token_id == self.eos_id:
                break
            if skip_special_tokens and token_id in special_ids:
                continue
            result.append(self.id_to_token.get(token_id, "<unk>"))
        return result

    def decode_text(self, token_ids: Iterable[int]) -> str:
        tokens = self.decode(token_ids)
        if not tokens:
            return ""
        cjk_count = sum(bool(re.fullmatch(r"[\u3400-\u9fff]", token)) for token in tokens)
        if cjk_count >= max(1, len(tokens) // 2):
            return "".join(tokens)
        return re.sub(r"\s+([,.;:!?%])", r"\1", " ".join(tokens))

    def to_dict(self) -> dict:
        return {
            "token_to_id": self.token_to_id,
            "tokenizer": {
                "mode": self.tokenizer.mode,
                "lowercase": self.tokenizer.lowercase,
            },
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if "token_to_id" not in payload:
            legacy = dict(payload)
            legacy_specials = {"<pad>", "<unk>", "<start>", "<end>", "<bos>", "<eos>"}
            ordered_tokens = [
                token
                for token, _ in sorted(legacy.items(), key=lambda item: int(item[1]))
                if token not in legacy_specials
            ]
            mapping = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}
            for token in ordered_tokens:
                mapping[token] = len(mapping)
            return cls(mapping)
        tokenizer = TextTokenizer(**payload.get("tokenizer", {}))
        return cls(payload["token_to_id"], tokenizer=tokenizer)
