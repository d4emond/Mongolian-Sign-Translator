"""The recognized words so far."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Transcript:
    words: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.words)

    def add(self, word: str) -> int:
        """Append a word and return its position, so it can be corrected later."""
        self.words.append(word)
        return len(self.words) - 1

    def replace(self, index: int | None, word: str) -> int:
        """Correct the word at `index`, or append it if there is nothing there."""
        if index is not None and 0 <= index < len(self.words):
            self.words[index] = word
            return index
        return self.add(word)

    def undo(self) -> str | None:
        return self.words.pop() if self.words else None

    def clear(self) -> None:
        self.words.clear()
