"""Offline review prototype. Only creates a new, private example run."""

import json
import os
import re
import sqlite3
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path

# A receipt describes one observation, not permission to control a process.
TRANSITIONS = {
    "prepared": {"submitted"},
    "submitted": {"running", "unknown", "finished"},
    "running": {"running", "unknown", "finished"},
    "unknown": {"running", "finished"},
    "finished": {"released"},
    "released": set(),
}
TITLES = {
    "prepared": "Prepared",
    "submitted": "Submitted",
    "running": "Running",
    "unknown": "Connection lost; reconcile",
    "finished": "Received exit status for",
    "released": "Confirmed release of",
}
KINDS = {
    "service": "model service",
    "warmup": "warmup",
    "formal": "measurement",
    "profile": "diagnostic capture",
    "evaluation": "evaluation",
}
STAGES = ("S1", "S2", "S3", "S3.5", "S4", "S5", "S6")


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def replace_view(path: Path, text: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(text.encode("utf-8"))
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def check_identifier(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch("[a-z][a-z0-9_-]{0,47}", value):
        raise ValueError("Use a short local identifier")
    if value in {"aux", "nul", "con", "prn"} or re.fullmatch("(?:com|lpt)[1-9]", value):
        raise ValueError("Reserved Windows device name")


def public_event(row: sqlite3.Row) -> dict:
    # No free-form receipt fields or private IDs cross this boundary.
    label = KINDS[row["kind"]]
    event = {
        "at": row["at"],
        "stage": row["stage"],
        "phase": row["phase"],
        "role": row["role"],
        "agent": f"Worker{row['alias_id']}",
        "title": f"#{row['attempt']} {TITLES[row['state']]} {label}",
        "result": {"submitted": "started", "unknown": "waiting"}.get(
            row["state"], "progress"
        ),
    }
    if row["kind"] == "evaluation":
        event["completed"] = row["completed"]
    if row["exit_code"] is not None:
        event["note"] = f"Process exit {row['exit_code']}. Gate review is separate."
    return event


class ExampleRun:
    def __init__(self, root: Path, *, dashboard: bool = False):
        self.root = root
        root.mkdir(mode=0o700, exist_ok=False)
        self.dashboard = dashboard
        self.db = sqlite3.connect(root / "receipts.sqlite", isolation_level="IMMEDIATE")
        self.db.row_factory = sqlite3.Row
        try:
            self.db.executescript("""
                PRAGMA foreign_keys = ON;
                CREATE TABLE jobs (
                    attempt INTEGER PRIMARY KEY, trial TEXT UNIQUE, job TEXT UNIQUE,
                    stage TEXT, phase TEXT, kind TEXT, owner TEXT, role TEXT, deployment TEXT,
                    retry_of TEXT REFERENCES jobs(trial)
                );
                CREATE TABLE receipts (
                    seq INTEGER PRIMARY KEY, job TEXT REFERENCES jobs(job), revision INTEGER,
                    state TEXT, completed INTEGER, exit_code INTEGER, at TEXT,
                    UNIQUE(job, revision)
                );
                CREATE VIEW history AS SELECT * FROM jobs JOIN receipts USING(job);
                CREATE VIEW latest AS SELECT * FROM history WHERE seq IN
                    (SELECT MAX(seq) FROM receipts GROUP BY job);
            """)
        except sqlite3.Error:
            self.db.close()
            raise

    def close(self) -> None:
        self.db.close()

    def prepare(
        self,
        *,
        trial: str,
        job: str,
        stage: str,
        phase: str,
        kind: str,
        owner: str,
        deployment: str,
        role: str = "service",
        retry_of: str | None = None,
    ) -> None:
        for name in (trial, job, owner, deployment):
            check_identifier(name)
        if stage not in STAGES or phase not in ("P", "D") or kind not in KINDS:
            raise ValueError("Unknown stage, phase or job kind")
        if role not in ("service", "analysis", "architecture", "operator", "delivery"):
            raise ValueError("Unknown assignment role")
        if kind == "evaluation" and stage != "S6":
            raise ValueError("Evaluation belongs to S6")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            prior = self.db.execute(
                """SELECT trial, state FROM latest
                WHERE deployment=? AND kind=? AND (phase=? OR kind IN ('service','evaluation'))
                ORDER BY attempt DESC LIMIT 1""",
                (deployment, kind, phase),
            ).fetchone()
            if prior and prior["state"] != "released":
                raise ValueError("Reconcile the existing job before resubmission")
            if retry_of is not None and (not prior or prior["trial"] != retry_of):
                raise ValueError("Retry must reference the previous attempt")
            self.db.execute(
                """INSERT INTO jobs(trial,job,stage,phase,kind,owner,role,deployment,retry_of)
                VALUES(?,?,?,?,?,?,?,?,?)""",
                (trial, job, stage, phase, kind, owner, role, deployment, retry_of),
            )
            self.db.execute(
                """INSERT INTO receipts(job,revision,state,completed,at)
                VALUES(?,0,'prepared',0,?)""",
                (job, utc()),
            )
        self.render()

    def receive(
        self,
        *,
        trial: str,
        job: str,
        revision: int,
        state: str,
        completed: int | None = None,
        exit_code: int | None = None,
    ) -> None:
        if type(revision) is not int or revision < 1:
            raise ValueError("Expected a positive receipt revision")
        if completed is not None and (
            type(completed) is not int or not 0 <= completed <= 198
        ):
            raise ValueError("Invalid prediction count")
        if exit_code is not None and type(exit_code) is not int:
            raise ValueError("Invalid producer exit code")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            current = self.db.execute(
                "SELECT * FROM latest WHERE trial=? AND job=?", (trial, job)
            ).fetchone()
            if not current:
                raise ValueError("Receipt does not belong to this attempt")
            if completed is not None and current["kind"] != "evaluation":
                raise ValueError("Prediction count belongs to evaluation only")
            earlier = self.db.execute(
                "SELECT * FROM receipts WHERE job=? AND revision=?", (job, revision - 1)
            ).fetchone()
            if not earlier or state not in TRANSITIONS[earlier["state"]]:
                raise ValueError("Missing receipt or invalid job transition")
            if (state == "finished") != (exit_code is not None):
                raise ValueError("Only a finish receipt supplies the producer exit")
            count = earlier["completed"] if completed is None else completed
            if count < earlier["completed"] or (
                count != earlier["completed"] and state not in ("running", "finished")
            ):
                raise ValueError("Progress must advance within the same observed job")
            result = earlier["exit_code"] if state == "released" else exit_code
            existing = self.db.execute(
                "SELECT state,completed,exit_code FROM receipts WHERE job=? AND revision=?",
                (job, revision),
            ).fetchone()
            if existing and tuple(existing) != (state, count, result):
                raise ValueError("Conflicting duplicate receipt")
            if not existing:
                self.db.execute(
                    """INSERT INTO receipts(job,revision,state,completed,exit_code,at)
                    VALUES(?,?,?,?,?,?)""",
                    (job, revision, state, count, result, utc()),
                )
        self.render()

    def render(self) -> None:
        # A failed projection can be retried without resubmitting the job.
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            jobs = self.db.execute("SELECT * FROM latest ORDER BY attempt").fetchall()
            if not jobs:
                return
            current = jobs[-1]
            active = [
                f"{j['job']}={j['state']}" for j in jobs if j["state"] != "released"
            ]
            facts = ["# Trial receipts (synthetic)", ""]
            for row in jobs:
                trial = row["trial"]
                meta = dict(row)
                meta["trial_id"] = meta.pop("trial")
                meta["job_id"] = meta.pop("job")
                meta["deployment_id"] = meta.pop("deployment")
                meta["run_id"] = self.root.name
                replace_view(
                    self.root / "trials" / trial / "meta.json",
                    json.dumps(meta, indent=2) + "\n",
                )
                facts.append(
                    f"- {trial} · {row['kind']} · {row['state']} · exit={row['exit_code']}"
                )
            replace_view(
                self.root / "reports" / "trial-facts.md", "\n".join(facts) + "\n"
            )
            last = max(jobs, key=lambda row: row["seq"])
            checkpoint = (
                f"# Example run\n- stage: {current['stage']}\n- status: in_progress\n"
                f"- updated_at: {last['at']}\n- revision: {last['seq']}\n"
                f"- current_trial: {current['trial']}\n- in_flight: {', '.join(active) or 'none'}\n"
                "- gates: G1=pending, G2=pending, G3=pending, G4=pending\n"
            )
            replace_view(self.root / "STATE.md", checkpoint)
            if self.dashboard:
                events = self.db.execute(
                    """SELECT *, min(attempt) OVER (PARTITION BY owner) AS alias_id
                       FROM history ORDER BY seq"""
                )
                feed = "".join(json.dumps(public_event(e)) + "\n" for e in events)
                try:
                    replace_view(self.root / "dashboard.jsonl", feed)
                except OSError as exc:
                    warnings.warn(
                        f"Dashboard projection failed ({type(exc).__name__}); rebuild from receipts",
                        stacklevel=2,
                    )
