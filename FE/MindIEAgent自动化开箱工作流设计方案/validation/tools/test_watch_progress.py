"""Offline checks for the optional Codex progress watcher."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

WATCHER = Path(__file__).with_name("watch_progress.py")


class ProgressTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_progress_review_across_compaction_and_receipts(self):
        """Rereads across compaction count; new trial evidence starts a fresh window."""
        watcher = runpy.run_path(str(WATCHER))
        window = watcher["WINDOW"]
        receipt = self.root / "submission.json"
        source = "\n".join(f"private-source-fragment-do-not-report-{i}" for i in range(16))
        result = dict(type="command_execution", aggregated_output=source)
        entry = dict(type="item.completed", item=result)
        rollout = dict(
            type="response_item", payload=dict(type="function_call_output", output=source)
        )

        def events():
            yield from [entry] * (window - 1)
            yield dict(type="compacted")
            yield rollout
            yield from [entry] * window
            receipt.write_text('{"job_id":"first"}')
            yield from [entry] * (window - 1)
            receipt.write_text('{"job_id":"second"}')
            yield from [entry] * window

        reviews = list(watcher["alerts"](events(), [receipt]))
        self.assertEqual([r["command"] for r in reviews], [window, 4 * window - 1])
        self.assertNotIn("private-source", json.dumps(reviews))
        self.assertEqual(json.loads(receipt.read_text())["job_id"], "second")

    def test_progress_review_ignores_short_or_distinct_results(self):
        watcher = runpy.run_path(str(WATCHER))

        def events():
            for i in range(2 * watcher["HISTORY"]):
                text = "\n".join(f"new observed input at trial {i}, sample {j}" for j in range(16))
                for output in (text, "running", ""):
                    item = dict(type="command_execution", aggregated_output=output)
                    yield dict(type="item.completed", item=item)
                    yield dict(type="item.completed", item=dict(type="agent_message", text=text))

        self.assertEqual(list(watcher["alerts"](events(), [])), [])


if __name__ == "__main__":
    unittest.main()
