"""Pre-committed feature set: encodes the 'no fishing' discipline in code."""
from __future__ import annotations

from dataclasses import dataclass


class HonestInferenceError(Exception):
    """Raised when the honest-inference discipline is violated (e.g. fishing outside a pre-commitment)."""


@dataclass(frozen=True)
class PreCommitment:
    """A feature set fixed BEFORE looking, each with an a-priori rationale."""

    features: tuple[str, ...]
    rationale: dict[str, str]

    def validate(self, available) -> None:
        """Every pre-committed feature must be present in ``available`` and carry a rationale."""
        avail = set(available)
        missing = [f for f in self.features if f not in avail]
        if missing:
            raise HonestInferenceError(f"pre-committed features absent from data: {missing}")
        undocumented = [f for f in self.features if not self.rationale.get(f)]
        if undocumented:
            raise HonestInferenceError(f"pre-committed features lack an a-priori rationale: {undocumented}")

    def guard(self, used) -> None:
        """Reject any feature used in analysis that was not pre-committed (silent fishing)."""
        committed = set(self.features)
        extra = [f for f in used if f not in committed]
        if extra:
            raise HonestInferenceError(f"analysis touched non-pre-committed features (fishing): {extra}")
