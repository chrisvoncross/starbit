"""Die Zählung. Ein Blick auf die mittleren Stunden hebt die Hürde. Die letzten Stunden öffnen sich einmal."""

from __future__ import annotations

import json
from pathlib import Path


class Looks:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.middle = 0
        self.last: list[str] = []
        self.opened: list[tuple[str, str]] = []
        if path.exists():
            body = json.loads(path.read_text(encoding="utf-8"))
            self.middle = int(body["middle"])
            self.last = list(body["last"])
            self.opened = [tuple(item) for item in body.get("opened", [])]

    def charge(self, stand: str, where: str) -> int:
        if where == "last":
            if stand in self.last:
                raise ValueError("the last hours are opened once")
            self.last.append(stand)
            self._save()
            return self.middle
        if where != "middle":
            raise ValueError("a look is on the middle hours")
        self.middle += 1
        self._save()
        return self.middle

    def note_open(self, stand: str, result: str) -> None:
        """The last hours were opened. The result chooses nothing."""
        self.opened.append((stand, result))
        self._save()

    def _save(self) -> None:
        self.path.write_text(json.dumps({"middle": self.middle, "last": self.last, "opened": self.opened}), encoding="utf-8")
