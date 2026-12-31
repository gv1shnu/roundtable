"""Shared conversation transcript that every participant reads from."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Turn:
    speaker: str
    content: str
    label: str | None = None  # shown in the chat instead of speaker, e.g. "Sol"
    model: str | None = None  # the model id the website reported


@dataclass
class Transcript:
    turns: list[Turn] = field(default_factory=list)

    def add(self, speaker: str, content: str, label: str | None = None, model: str | None = None) -> None:
        self.turns.append(Turn(speaker, content.strip(), label, model))

    def tail(self, n: int) -> list[Turn]:
        return self.turns[-n:] if n > 0 else list(self.turns)

    def as_text(self, n: int = 0) -> str:
        turns = self.tail(n) if n else self.turns
        return "\n".join(f"{t.speaker}: {t.content}" for t in turns)

    def is_empty(self) -> bool:
        return not self.turns
