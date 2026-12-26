import json
import tempfile
from pathlib import Path

import orion.models.cosmo.run.log as log


def test_log_writes_one_turn_line_and_one_json_event():
    with tempfile.TemporaryDirectory() as folder:
        keep = Path(folder)
        old_keep = log.KEEP
        old_log = log.LOG
        log.KEEP = keep
        log.LOG = keep / "events.jsonl"
        try:
            row = log.write(
                "turn",
                where="train",
                symbol=805,
                stamp=100,
                chose="sit",
                reading="book",
                kept_now=None,
                action="name",
                entry=10.0,
                stop=11.0,
                hit=False,
                side=True,
                rest=0.5,
            )
            assert row["chose"] == "sit" and row["action"] == "name"
            lines = (keep / "events.jsonl").read_text(encoding="utf-8").splitlines()
            assert len(lines) == 1
            saved = json.loads(lines[0])
            assert saved["kind"] == "turn" and saved["symbol"] == 805 and saved["reading"] == "book"
        finally:
            log.KEEP = old_keep
            log.LOG = old_log
