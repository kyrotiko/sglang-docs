"""Exercise the local verdict script and synthetic receipts, never a live run."""

import argparse
import io
import json
import re
import runpy
import subprocess
import sys
import tempfile
from contextlib import closing, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
CHECK = TestCase()


def check_grading(root: Path, skill: Path) -> None:
    source = (skill / "assets/eval/eval_gpqa.sh").read_text(encoding="utf-8")
    bash = runpy.run_path(str(skill / "scripts/e0/e0_bootstrap.py"))[
        "coordinator_bash"
    ]()
    subprocess.run([bash, "-n"], input=source.encode(), check=True)
    validator = re.findall(r"<<'PY'\n(.*?)\nPY\n", source, re.S)[-1]
    block = validator.replace("from evalscope.report.report import Report", "")
    threshold = re.search(r"^MIN_ACCURACY=([0-9.]+)$", source, re.M)[1]
    CHECK.assertEqual(float(threshold), 0.80)
    receipt = root / "input.json"
    receipt.write_text(
        json.dumps({"evidence": {"accuracy": {"samples": 198}}}), encoding="utf-8"
    )
    report_file = root / "reports/sample/gpqa_diamond.json"
    report_file.parent.mkdir(parents=True)
    report_file.touch()
    metric = SimpleNamespace(
        identity=SimpleNamespace(name="accuracy", aggregation="mean"), num=198
    )
    run = SimpleNamespace(requested=198, succeeded=198, errored=0, incomplete=0)
    report = SimpleNamespace(
        dataset_name="gpqa_diamond", primary_metric=metric, execution_summary=run
    )

    def verify(score, expected, *, producer=0, floor=threshold):
        metric.score = score
        stdout = io.StringIO()
        args = ["-", str(root), str(floor), str(producer), str(receipt)]
        with (
            patch.object(sys, "argv", args),
            redirect_stdout(stdout),
            CHECK.assertRaises(SystemExit) as stop,
        ):
            exec(block, {"Report": SimpleNamespace(from_json=lambda path: report)})
        code = stop.exception.code
        if expected in (0, 10):
            CHECK.assertEqual(code, expected)
            CHECK.assertIn("G2=pass" if expected == 0 else "G2=fail", stdout.getvalue())
            CHECK.assertIn(f"accuracy={score:.2%} n={metric.num}", stdout.getvalue())
        else:
            CHECK.assertIsInstance(code, str)
            CHECK.assertNotIn("G2=pass", stdout.getvalue())
            CHECK.assertEqual("G2=invalid" in code, expected == "invalid")

    # No prediction text or per-question stop metadata is needed for a native pass.
    verify(0.80, 0)
    verify(173 / 198, 0)
    verify(159 / 198, 0)
    verify(158 / 198, 10)
    verify(0.79999, 10)
    verify(0.81, 10, floor=0.85)
    verify(0.79, 0, floor=0.75)
    run.errored = 1
    run.succeeded = metric.num = 197
    verify(0.84, 0, producer=1)
    verify(0.75, "invalid", producer=1)
    verify(0.75, "invalid")
    report.execution_summary = None
    verify(0.81, 0)
    verify(0.75, "invalid")
    verify(None, "missing")
    verify(float("nan"), "missing")
    verify(1.1, "missing")
    metric.identity.name = "other"
    verify(0.92, "missing")
    report_file.unlink()
    verify(0.95, "missing")


def check_receipts(root: Path, skill: Path) -> None:
    run_type = runpy.run_path(str(HERE / "trial_records.py"))["ExampleRun"]
    snapshot = runpy.run_path(str(skill / "scripts/dashboard.py"))["snapshot"]
    private = dict(owner="privateworker", deployment="privatedeployment", phase="D")
    service = dict(trial="start", job="serve")
    a = dict(trial="trial-a", job="job-a")
    b = dict(trial="trial-b", job="job-b")
    for enabled in (False, True):
        directory = root / ("enabled" if enabled else "disabled")
        with closing(run_type(directory, dashboard=enabled)) as run:
            with CHECK.assertRaises(ValueError):
                run.prepare(
                    trial="con", job="reserved", stage="S2", kind="service", **private
                )
            run.prepare(**service, **private, stage="S2", kind="service")
            run.receive(**service, state="submitted", revision=1)
            run.receive(**service, state="running", revision=2)
            run.prepare(
                trial="inspect",
                job="analyze",
                **private,
                stage="S3.5",
                kind="profile",
                role="analysis",
            )
            run.receive(trial="inspect", job="analyze", state="submitted", revision=1)
            run.receive(
                trial="inspect",
                job="analyze",
                state="finished",
                revision=2,
                exit_code=0,
            )
            run.receive(trial="inspect", job="analyze", state="released", revision=3)
            if enabled:
                events = snapshot(directory)["events"]
                CHECK.assertEqual(events[-1]["role"], "analysis")
                CHECK.assertEqual(events[-1]["agent"], events[0]["agent"])
            run.prepare(**a, **private, stage="S6", kind="evaluation")
            run.receive(**a, state="submitted", revision=1)
            run.receive(**a, state="running", revision=2, completed=195)
            run.receive(**a, state="unknown", revision=3)
            with CHECK.assertRaises(ValueError):
                run.prepare(
                    **b, **private, stage="S6", kind="evaluation", retry_of=a["trial"]
                )
            with CHECK.assertRaises(ValueError):
                run.prepare(
                    **b, **(private | {"phase": "P"}), stage="S6", kind="evaluation"
                )
            with CHECK.assertRaises(ValueError):
                run.receive(**a, state="running", revision=4, completed=100)
            run.receive(**a, state="running", revision=4, completed=195)
            run.receive(**a, state="finished", revision=5, exit_code=1)
            run.receive(**a, state="released", revision=6)
            run.prepare(
                **b, **private, stage="S6", kind="evaluation", retry_of=a["trial"]
            )
            run.receive(**b, state="submitted", revision=1)
            run.receive(**b, state="running", revision=2, completed=12)
            with CHECK.assertRaises(ValueError):
                run.receive(
                    trial=b["trial"],
                    job=a["job"],
                    state="running",
                    revision=2,
                    completed=195,
                )
            with CHECK.assertRaises(ValueError):
                run.receive(**a, state="running", revision=2, completed=196)
            before = snapshot(directory)
            run.receive(**a, state="running", revision=2, completed=195)
            run.render()
            CHECK.assertEqual(snapshot(directory), before)
            state = (directory / "STATE.md").read_text(encoding="utf-8")
            CHECK.assertIn("current_trial: trial-b", state)
            CHECK.assertIn("serve=running", state)
            CHECK.assertNotIn("job-a=", state)
            CHECK.assertEqual(
                json.loads((directory / "trials/trial-a/meta.json").read_bytes())[
                    "exit_code"
                ],
                1,
            )
            CHECK.assertEqual((directory / "dashboard.jsonl").exists(), enabled)
            CHECK.assertNotIn("private", json.dumps(before))
            if enabled:
                CHECK.assertEqual(before["skipped"], 0)
                CHECK.assertEqual(before["events"][-1]["completed"], 12)
                CHECK.assertEqual(before["events"][-3]["completed"], 0)
                waiting = [e for e in before["events"] if e["result"] == "waiting"]
                CHECK.assertEqual([e["completed"] for e in waiting], [195])
                CHECK.assertEqual(before["events"][-1]["role"], "service")
            if enabled:
                feed = directory / "dashboard.jsonl"
                feed.rename(directory / "prior.jsonl")
                feed.mkdir()
                with CHECK.assertWarnsRegex(UserWarning, "Dashboard projection failed"):
                    run.receive(
                        **b, state="finished", revision=3, exit_code=0, completed=198
                    )
                feed.rmdir()
                run.render()
                CHECK.assertEqual(snapshot(directory)["events"][-1]["completed"], 198)
            else:
                run.receive(
                    **b, state="finished", revision=3, exit_code=0, completed=198
                )
            CHECK.assertEqual(snapshot(directory)["state"]["gates"]["G2"], "pending")
            run.receive(**b, state="released", revision=4)
            run.receive(**service, state="finished", revision=3, exit_code=0)
            run.receive(**service, state="released", revision=4)
            CHECK.assertIn(
                "in_flight: none", (directory / "STATE.md").read_text(encoding="utf-8")
            )
        with CHECK.assertRaises(FileExistsError):
            run_type(directory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="bringup review ") as folder:
        root = Path(folder)
        check_grading(root, args.skill.resolve())
        print("PASS: score-first GPQA gate (synthetic report metadata)")
        check_receipts(root, args.skill.resolve())
        print(
            "PASS: disconnect, retry, replay, isolation, cleanup and dashboard snapshots"
        )


if __name__ == "__main__":
    main()
