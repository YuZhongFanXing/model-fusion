"""Named llama.cpp slot snapshots used as the Phase3 state primitive."""
from __future__ import annotations

from dataclasses import dataclass, field

from .worker import LlamaCppWorker


@dataclass
class BranchStateStore:
    worker: LlamaCppWorker
    snapshots: set[str] = field(default_factory=set)

    def save(self, slot: int, branch: str) -> dict:
        filename = self._filename(branch)
        result = self.worker.save_state(slot, filename)
        self.snapshots.add(branch)
        return result

    def fork(self, slot: int, parent: str, child: str) -> dict:
        if parent not in self.snapshots:
            raise KeyError(f"unknown parent branch: {parent}")
        result = self.worker.restore_state(slot, self._filename(parent))
        self.save(slot, child)
        result["branch"] = child
        return result

    def restore(self, slot: int, branch: str) -> dict:
        if branch not in self.snapshots:
            raise KeyError(f"unknown branch: {branch}")
        return self.worker.restore_state(slot, self._filename(branch))

    def erase(self, slot: int, branch: str) -> dict:
        result = self.worker.erase_state(slot)
        self.snapshots.discard(branch)
        return result

    @staticmethod
    def _filename(branch: str) -> str:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in branch)
        if not safe:
            raise ValueError("branch name must contain a safe character")
        return f"phase3-{safe}.bin"
