"""Adapters define teacher-forcing labels. Patching is independent of the dataset."""

from dataclasses import dataclass, field

IGNORE_INDEX = -100


@dataclass
class Example:
    index: int
    question: str
    prompt: str
    reference: str
    input_ids: list[int]
    labels: list[int]
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.input_ids) != len(self.labels) or not self.labels:
            raise ValueError(f"Invalid input/label lengths at index {self.index}")
        if self.labels[0] != IGNORE_INDEX or all(x == IGNORE_INDEX for x in self.labels):
            raise ValueError(f"Missing predictable target at index {self.index}")
        for token, target in zip(self.input_ids, self.labels):
            if target != IGNORE_INDEX and target != token:
                raise ValueError(f"Labels must be unshifted at index {self.index}")
