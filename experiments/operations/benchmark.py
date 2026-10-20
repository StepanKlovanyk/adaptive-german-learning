"""Offline operational measurements using authored controls and real HTTP/SQLite.

Run from the checkout root; see docs/operations-benchmark.md. Internal worker
modes deliberately share this file so fresh-process recovery is reproducible.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import sqlite3
import subprocess
import sys
import time

# No endpoint or provider is constructed by this experiment, even if the caller
# has a live inference configuration. Children inherit only the offline mode.
os.environ["APP_LLM_MODE"] = "off"
for name in list(os.environ):
    if any(word in name.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
        os.environ.pop(name)

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
os.environ["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT)))
SCRIPT = Path(__file__).resolve()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def command(*args):
    return [sys.executable, str(SCRIPT), *map(str, args)]


def checked(args):
    return subprocess.run(args, check=True, capture_output=True, timeout=60)


def ms(start):
    return (time.perf_counter_ns() - start) / 1e6


def quantiles(values):
    """Linear empirical percentiles, not confidence intervals."""
    import numpy as np

    return {
        "n": len(values),
        "min": min(values),
        "p50": float(np.quantile(values, .50, method="linear")),
        "p95": float(np.quantile(values, .95, method="linear")),
        "max": max(values),
    }


def machine():
    import psutil

    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                           r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return {
        "cpu": cpu,
        "logical_cpus": psutil.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "ram_bytes": psutil.virtual_memory().total,
        "os": f"{platform.system()} {platform.release()} {platform.version()}",
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name)
                     for name in ("fastapi", "uvicorn", "httpx", "numpy", "psutil")},
        "sqlite": sqlite3.sqlite_version,
    }


def provenance():
    def git(*args):
        return checked(["git", "-C", str(ROOT), *args]).stdout.decode().strip()

    # Hash the exact recipe, fixture inputs and runtime sources, including new
    # untracked experiment files in a development smoke. No local paths persist.
    files = [ROOT / "uv.lock", ROOT / "pyproject.toml", SCRIPT,
             ROOT / "tests/diagnosis_cases.py", ROOT / "tests/e2e/support.py",
             ROOT / "tests/e2e/crash_worker.py"]
    files += sorted((ROOT / "src/delearn").rglob("*.py"))
    files += sorted((ROOT / "src/delearn").rglob("*.sql"))
    # Fixture construction imports additional authored test helpers.
    files = sorted(set(files) | set((ROOT / "tests").rglob("*.py")))
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=normal")),
        "sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in files},
    }


def serve(db, host, port):
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    import uvicorn
    from delearn.api.http import create_app
    from delearn.api.service import Application
    from tests.e2e.support import SECRET, bundle

    _, predictor, _ = bundle()
    app = create_app(Application(db, predictor), SECRET)
    # Test-only host admission; the production HTTP contract is unchanged.
    for middleware in app.user_middleware:
        if middleware.cls is TrustedHostMiddleware:
            middleware.kwargs["allowed_hosts"].append(host)
    uvicorn.run(app, host=host, port=port, access_log=False, log_level="error")


@contextmanager
def server(db, host, port, log):
    import httpx
    from tests.e2e.support import SECRET

    import socket

    # Never accidentally time a previously running fixture on the same port.
    with socket.socket() as probe:
        probe.settimeout(.2)
        if probe.connect_ex((host, port)) == 0:
            raise RuntimeError("Benchmark port is already serving another process")
    with log.open("wb") as output:
        start = time.perf_counter_ns()
        proc = subprocess.Popen(command("_serve", db, host, port), stdout=output, stderr=output)
        try:
            with httpx.Client(base_url=f"http://{host}:{port}", trust_env=False,
                              timeout=30, headers={"Authorization": "Bearer " + SECRET}) as client:
                deadline = time.monotonic() + 45
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError("Fixture server exited; inspect server.log")
                    try:
                        response = client.get("/readiness")
                        if response.status_code == 200:
                            break
                    except httpx.ConnectError:
                        pass
                    if time.monotonic() > deadline:
                        raise TimeoutError("Fixture readiness deadline exceeded")
                    time.sleep(.01)
                cold_ms = ms(start)
                yield client, cold_ms
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)


def expect(response, status=200):
    if response.status_code != status:
        raise RuntimeError(f"Unexpected HTTP status {response.status_code}: {response.text}")
    return response.json()


def parallel_phase(work, values, workers):
    # Worker startup is excluded; release every worker together. Queueing after
    # release is included in phase throughput but not per-request HTTP latency.
    from threading import Barrier

    barrier = Barrier(workers + 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ready = [pool.submit(barrier.wait, 30) for _ in range(workers)]
        barrier.wait(timeout=30)
        for task in ready:
            task.result()
        start = time.perf_counter_ns()
        rows = list(pool.map(work, values))
        elapsed_ms = ms(start)
    return rows, elapsed_ms


def answer_content(public, good, bad, correct):
    if public["format"] == "multiple_choice":
        # The typed-error fixture need not be among the certified distractors.
        # Sort by text, not randomized presentation order/aliases, to keep the
        # chosen wrong surface identical across repetitions and concurrency.
        options = sorted(public["options"], key=lambda option: option["text"])
        selected = next(option for option in options if (option["text"] == good) == correct)
        return None, selected["id"]
    return good if correct else bad, None


def http_trial(directory, repetition, workers, cycles, seed, host, port):
    from delearn.api.models import SessionInput
    from delearn.api.service import Application
    from tests.e2e.support import bundle

    directory.mkdir()
    bank, predictor, surfaces = bundle()
    application = Application(directory / "app.sqlite", predictor)
    application.import_bank(bank)
    # All sessions start from the same empty single-learner checkpoint. Reserve
    # every exercise before any answer, avoiding fabricated due-time jumps.
    specs = [(skill, fmt) for _ in range(cycles // 14)
             for skill in sorted(surfaces) for fmt in ("type_form", "multiple_choice")]
    random.Random(seed).shuffle(specs)
    sessions = [(application.create_session(SessionInput(skills=[skill], format=fmt))["id"],
                 skill, fmt) for skill, fmt in specs]
    with server(application.path, host, port, directory / "server.log") as (client, cold):
        expect(client.get("/health"))  # Untimed connection/route warmup.

        def select(spec):
            sid, skill, fmt = spec
            start = time.perf_counter_ns()
            public = expect(client.get(f"/sessions/{sid}/next"))
            latency = ms(start)
            assert public["format"] == fmt and public["skill"]["id"] == skill
            return {"session": sid, "skill": skill, "format": fmt,
                    "public": public, "next_ms": latency}

        selected, next_wall = parallel_phase(select, sessions, workers)

        def answer(spec):
            public, skill = spec["public"], spec["skill"]
            good, bad = surfaces[skill]
            # Fixed seeded order; balance correct and incorrect responses.
            correct = sessions.index((spec["session"], skill, spec["format"])) % 2 == 0
            raw, choice = answer_content(public, good, bad, correct)
            body = {
                "presentation_id": public["presentation_id"],
                "exercise_id": public["exercise_id"], "exercise_revision": public["revision"],
                "kind": "choice" if spec["format"] == "multiple_choice" else "text",
                "raw_text": raw,
                "choice_id": choice, "submitted_at_ms": time.time_ns() // 1_000_000,
                "elapsed_ms": 0,
            }
            start = time.perf_counter_ns()
            result = expect(client.post("/answers", json=body,
                                        headers={"Idempotency-Key": spec["session"]}))
            answer_ms = ms(start)
            assert result["verdict"] == ("correct" if correct else "incorrect")
            start = time.perf_counter_ns()
            ack = expect(client.post(f"/feedback/{result['answer_id']}/ack", json={
                "received_at_ms": time.time_ns() // 1_000_000, "elapsed_ms": 0,
            }))
            ack_ms = ms(start)
            assert ack["feedback_acknowledged"]
            return {"skill": skill, "format": spec["format"], "verdict": result["verdict"],
                    "next_ms": spec["next_ms"], "answer_ms": answer_ms, "ack_ms": ack_ms}

        rows, answer_wall = parallel_phase(answer, selected, workers)
        assert expect(client.post("/state/replay"))["equal"]
    with application.store().connection() as db:
        counts = {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                  for table in ("answers", "diagnoses", "events", "app_checkpoints")}
    assert counts == {"answers": cycles, "diagnoses": cycles,
                      "events": cycles * 2, "app_checkpoints": cycles * 2}
    return {
        "repetition": repetition, "concurrency": workers, "cold_readiness_ms": cold,
        "samples": rows, "counts": counts, "replay_equal": True,
        "next_wall_ms": next_wall, "answer_ack_wall_ms": answer_wall,
        "next_requests_s": cycles * 1000 / next_wall,
        "answer_ack_actions_s": cycles * 1000 / answer_wall,
        "answer_ack_requests_s": cycles * 2000 / answer_wall,
        "latency_ms": {name: quantiles([row[name] for row in rows])
                       for name in ("next_ms", "answer_ms", "ack_ms")},
    }


def storage_trial(directory, samples):
    from delearn.storage.probes import initialize

    directory.mkdir()
    latencies = []
    for number in range(samples):
        store, item, answer, diagnosis = initialize(directory / f"sample-{number}.sqlite")
        start = time.perf_counter_ns()
        store.submit(answer, diagnosis,
                     expected_contract_hash=item.answer_key.contract_sha256,
                     model_policy_version="v1", recorded_at_ms=2001)
        latencies.append(ms(start))
        assert len(store.events()) == 1
    return {"samples_ms": latencies, "latency_ms": quantiles(latencies)}


def backup(source, destination):
    with sqlite3.connect(source) as db, sqlite3.connect(destination) as target:
        db.backup(target)


def resume(db, context, output):
    from delearn.api.models import AckInput, AnswerInput, FlagInput
    from delearn.api.service import Application
    from tests.e2e.support import Clock, bundle

    _, predictor, _ = bundle()
    start = time.perf_counter_ns()
    app = Application(db, predictor, clock=Clock(context["now"]))
    init_ms = ms(start)
    start = time.perf_counter_ns()
    action = context["action"]
    if action == "session":
        # Session creation has no idempotency key. Do not invent exactly-once
        # semantics: observe whether the original session committed, never retry.
        with app.store().connection() as conn:
            sessions = conn.execute("SELECT COUNT(*) FROM app_sessions").fetchone()[0]
        assert sessions in {1, 2}
    elif action == "next":
        public = app.next(context["session_id"])
        assert public[0] == 200 and app.next(context["session_id"]) == public
        with app.store().connection() as conn:
            assert conn.execute("SELECT COUNT(*) FROM presentations").fetchone()[0] == 1
    elif action == "answer":
        result = app.submit(AnswerInput.model_validate(context["request"]), "crash-request")
        assert app.submit(AnswerInput.model_validate(context["request"]), "crash-request") == result
        assert len(app.store().events()) == 1
    elif action == "ack":
        for _ in range(2):
            app.acknowledge(context["answer_id"], AckInput(received_at_ms=context["now"], elapsed_ms=2000))
        assert len(app.store().events()) == 2
        assert app.session_status(context["session_id"])["items_done"] == 1
    elif action == "flag":
        with app.store().connection() as conn:
            status = conn.execute("SELECT status FROM active_items WHERE item_id=?",
                                  (context["item_id"],)).fetchone()[0]
        if status == "ready":
            app.flag(context["item_id"], FlagInput(revision=1, reason="Authored crash control", void_evidence=True))
        assert len(app.store().events()) == 2
    retry_ms = ms(start)
    start = time.perf_counter_ns()
    assert app.store().verify_replay()["equal"]
    save(output, {"initialization_ms": init_ms, "retry_ms": retry_ms,
                  "verification_ms": ms(start), "replay_equal": True})


def recovery_trials(directory, repetitions):
    from delearn.api.models import AnswerInput
    from tests.e2e.support import setup, session

    directory.mkdir()
    rows = []
    for action in ("session", "next", "answer", "ack", "flag"):
        target = directory / action
        target.mkdir()
        app, client, clock, _ = setup(target / "source.sqlite")
        sid = session(client, "partizip_ii")
        context = {"action": action, "session_id": sid}
        if action in {"answer", "ack", "flag"}:
            public = expect(client.get(f"/sessions/{sid}/next"))
            context["item_id"] = public["exercise_id"]
            context["request"] = {
                "presentation_id": public["presentation_id"], "exercise_id": public["exercise_id"],
                "exercise_revision": 1, "kind": "text", "raw_text": "gemacht",
                "submitted_at_ms": clock.advance(), "elapsed_ms": 1000,
            }
            if action in {"ack", "flag"}:
                context["answer_id"] = app.submit(AnswerInput.model_validate(context["request"]),
                                                 "crash-request")["answer_id"]
                clock.advance()
        context["now"] = clock()
        client.close()
        context_path = target / "operation.json"
        save(context_path, context)
        control, trace = target / "control.sqlite", target / "control-trace.txt"
        backup(app.path, control)
        worker = [sys.executable, "-m", "tests.e2e.crash_worker"]
        checked([*worker, str(control), str(context_path), "-1", str(trace)])
        labels = trace.read_text(encoding="utf-8").splitlines()
        for repetition in range(repetitions):
            for position, label in enumerate(labels, 1):
                trial = target / f"rep-{repetition}-boundary-{position}"
                trial.mkdir()
                killed = trial / "app.sqlite"
                backup(app.path, killed)
                result = subprocess.run([*worker, str(killed), str(context_path), str(position),
                                         str(trial / "trace.txt")], capture_output=True, timeout=60)
                if result.returncode != 87:
                    raise RuntimeError(f"Crash worker did not reach {action}/{position}")
                start = time.perf_counter_ns()
                checked(command("_resume", killed, context_path, trial / "recovered.json"))
                total_ms = ms(start)
                recovered = json.loads((trial / "recovered.json").read_text(encoding="utf-8"))
                rows.append({"action": action, "repetition": repetition, "boundary": position,
                             "label": label, "fresh_process_recovery_ms": total_ms, **recovered})
        print(f"Recovery: {action}, {len(labels)} boundaries x {repetitions}", flush=True)
    return rows


def summary(result):
    """Report pooled quantiles plus independent repetition-level spread."""
    lines = ["# Local operational measurements", "",
             f"Source commit: `{result['provenance']['commit']}`; "
             f"dirty: `{result['provenance']['dirty']}`.", "",
             f"Repetitions: {result['config']['repetitions']}; seed: {result['config']['seed']}.", "",
             "## HTTP (one server, shared database)", "",
             "Latency p50/p95 pools samples within a load level. Brackets give the",
             "min–max of the corresponding statistic across repetitions, not a CI.", "",
             "| Clients | Metric | N | p50 [rep range] | p95 [rep range] |",
             "|--:|:--|--:|:--|:--|"]
    for workers in result["config"]["concurrency"]:
        trials = [r for r in result["http"] if r["concurrency"] == workers]
        for name in ("next_ms", "answer_ms", "ack_ms"):
            pooled = quantiles([s[name] for r in trials for s in r["samples"]])
            medians = [r["latency_ms"][name]["p50"] for r in trials]
            tails = [r["latency_ms"][name]["p95"] for r in trials]
            lines.append(f"| {workers} | {name} | {pooled['n']} | {pooled['p50']:.3f} "
                         f"[{min(medians):.3f}–{max(medians):.3f}] | {pooled['p95']:.3f} "
                         f"[{min(tails):.3f}–{max(tails):.3f}] |")
    lines += ["", "| Clients | Metric | Repetitions | Median | Min–max |",
              "|--:|:--|--:|--:|:--|"]
    for workers in result["config"]["concurrency"]:
        trials = [r for r in result["http"] if r["concurrency"] == workers]
        for name in ("cold_readiness_ms", "next_requests_s", "answer_ack_actions_s", "answer_ack_requests_s"):
            stats = quantiles([r[name] for r in trials])
            lines.append(f"| {workers} | {name} | {stats['n']} | {stats['p50']:.3f} | "
                         f"{stats['min']:.3f}–{stats['max']:.3f} |")
    values = [v for r in result["storage"] for v in r["samples_ms"]]
    stats = quantiles(values)
    lines += ["", "## Isolated storage submission", "",
              f"N={stats['n']}; p50={stats['p50']:.3f} ms; p95={stats['p95']:.3f} ms; "
              f"sample range={stats['min']:.3f}–{stats['max']:.3f} ms.", "",
              "Per-repetition p50/p95 (ms): " + "; ".join(
                  f"{r['latency_ms']['p50']:.3f}/{r['latency_ms']['p95']:.3f}" for r in result["storage"]),
              "", "## Fresh-process recovery through verification", "",
              "| Operation | Positions per repetition | Successful trials | p50 ms | p95 ms | Sample min–max ms |",
              "|:--|--:|--:|--:|--:|:--|"]
    for action in ("session", "next", "answer", "ack", "flag"):
        rows = [r for r in result["recovery"] if r["action"] == action]
        stats = quantiles([r["fresh_process_recovery_ms"] for r in rows])
        positions = len({r["boundary"] for r in rows})
        lines.append(f"| {action} | {positions} | {len(rows)} | {stats['p50']:.3f} | "
                     f"{stats['p95']:.3f} | {stats['min']:.3f}–{stats['max']:.3f} |")
    lines += ["", "All recorded checks passed. See result.json for per-position/per-repetition",
              "samples and docs/operations-benchmark.md for timing boundaries and limitations.", ""]
    return "\n".join(lines)


def plots(output, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, label in (("next_requests_s", "Next requests/s"),
                       ("answer_ack_actions_s", "Answer + ack actions/s")):
        xs = result["config"]["concurrency"]
        values = [[r[key] for r in result["http"] if r["concurrency"] == x] for x in xs]
        medians = [quantiles(v)["p50"] for v in values]
        axes[0].errorbar(xs, medians, yerr=[[m - min(v) for m, v in zip(medians, values)],
                                         [max(v) - m for m, v in zip(medians, values)]],
                         marker="o", capsize=3, label=label)
    axes[0].set(xlabel="Concurrent clients (one server, one database)", ylabel="Throughput")
    axes[0].legend()
    for name in ("next_ms", "answer_ms", "ack_ms"):
        values = sorted(s[name] for r in result["http"] for s in r["samples"])
        axes[1].plot(values, [(i + 1) / len(values) for i in range(len(values))], label=name)
    axes[1].set(xlabel="Warm HTTP latency (ms), pooled over load levels", ylabel="Empirical CDF")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "backend-scaling.png", dpi=150)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 4))
    actions = ["session", "next", "answer", "ack", "flag"]
    axis.boxplot([[r["fresh_process_recovery_ms"] for r in result["recovery"] if r["action"] == a]
                  for a in actions], tick_labels=actions)
    axis.set(xlabel="Interrupted operation (all observed SQL boundaries)",
             ylabel="Fresh-process recovery + verification (ms)")
    fig.tight_layout()
    fig.savefig(output / "recovery.png", dpi=150)
    plt.close(fig)


def run(args):
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    before = provenance()
    config = {"seed": args.seed, "repetitions": args.repetitions, "cycles": args.cycles,
              "concurrency": args.concurrency, "storage_samples_per_repetition": args.storage_samples,
              "llm_mode": "off", "host": args.host, "port": args.port}
    result = {"schema_version": 1, "started_utc": datetime.now(timezone.utc).isoformat(),
              "provenance": before, "machine": machine(), "config": config,
              "http": [], "storage": [], "recovery": [],
              "limitations": [
                  "Authored seven-skill bank and predictor, not production-bank or linguistic quality evidence.",
                  "Single learner, one uvicorn process, shared SQLite database; concurrency is overlapping tabs/sessions.",
                  "Warm HTTP timings include local TCP, serialization and real transactions, exclude human think time.",
                  "Cold means a fresh Python process, not an evicted OS disk cache; readiness polling resolution is 10 ms.",
                  "Recovery uses hard process exit before each observed SQL write/commit and after response; not power loss.",
                  "Recovery clock excludes outage detection/operator delay and includes fresh-process imports and verification.",
                  "Provider latency/throughput, external LanguageTool, paid generation and production/large-bank scaling are not measured.",
                  "Session creation has no idempotency key; recovery observes zero-or-one additional committed session, not exactly-once retry.",
                  "Empirical p50/p95 and repetition min/max are descriptive spread, not population confidence intervals.",
              ]}
    save(output / "result.json", result)
    for repetition in range(args.repetitions):
        for workers in args.concurrency:
            row = http_trial(output / f"http-{repetition}-{workers}", repetition, workers,
                             args.cycles, args.seed, args.host, args.port)
            result["http"].append(row)
            save(output / "result.json", result)
            print(f"HTTP rep {repetition + 1}, clients {workers}: "
                  f"{row['answer_ack_actions_s']:.2f} answer+ack actions/s", flush=True)
        result["storage"].append(storage_trial(output / f"storage-{repetition}", args.storage_samples))
    result["recovery"] = recovery_trials(output / "recovery", args.repetitions)
    save(output / "result.json", result)
    after = provenance()
    if before != after:
        raise RuntimeError("Source changed during measurement; results are not a fixed snapshot")
    save(output / "result.json", result)
    plots(output, result)
    (output / "summary.md").write_text(summary(result), encoding="utf-8")
    result["completed_utc"] = datetime.now(timezone.utc).isoformat()
    result["complete"] = True
    save(output / "result.json", result)
    files = [p for p in output.rglob("*") if p.is_file()]
    save(output / "manifest.json", {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in files})
    print("Complete: result.json, summary.md, manifest.json, backend-scaling.png, recovery.png", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_serve":
        serve(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "_resume":
        resume(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")), Path(sys.argv[4]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New ignored/external result directory")
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--cycles", type=int, default=28, help="Actions per load level; multiple of 14")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--storage-samples", type=int, default=20)
    parser.add_argument("--host", default="127.0.170.1")
    parser.add_argument("--port", type=int, default=21401)
    args = parser.parse_args()
    import ipaddress
    host = ipaddress.ip_address(args.host)
    if not (ipaddress.ip_address("127.0.170.1") <= host <= ipaddress.ip_address("127.0.179.254")):
        parser.error("Host must be in the dedicated loopback benchmark range")
    if not 21401 <= args.port <= 21450:
        parser.error("Port must be in 21401..21450")
    if args.repetitions < 1 or args.storage_samples < 1 or args.cycles < 14 or args.cycles % 14:
        parser.error("Positive repetitions/samples and cycles divisible by 14 are required")
    if any(c < 1 or c > args.cycles for c in args.concurrency) or len(set(args.concurrency)) != len(args.concurrency):
        parser.error("Concurrency levels must be distinct and between 1 and cycles")
    run(args)


if __name__ == "__main__":
    main()
