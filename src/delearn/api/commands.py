"""Local startup, resource admission and reproducible offline application checks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from delearn.repro import ROOT, Run, save_json, verify_run


def add_parsers(sub):
    app = sub.add_parser("app").add_subparsers(dest="operation", required=True)
    from delearn.app_setup.bank import add_bank_parser

    add_bank_parser(app)
    recertify = app.add_parser(
        "recertify-bank", help="Recompute saved distractor certificates without inference"
    )
    recertify.add_argument("--from-file", type=Path, required=True)
    recertify.add_argument("--expected-sha256", required=True)
    recertify.add_argument("--output", type=Path, required=True)
    recertify.add_argument("--manifest", type=Path, required=True)
    model = app.add_parser(
        "setup-model",
        help="Install frozen history model and validation temperature map",
    )
    model.add_argument("--model-dir", type=Path, required=True)
    model.add_argument("--calibrators", type=Path, required=True)
    model.add_argument("--bank", type=Path, required=True)
    model.add_argument("--output", type=Path, default=Path("data/models/app"))
    model.add_argument("--encodings", type=Path)
    model.add_argument(
        "--stacked",
        action="store_true",
        help="Write credit policy v2 for the database of this setup, so it can serve stacked lexical tasks",
    )
    model.add_argument(
        "--dose-shares",
        type=Path,
        help="Data file with the shares of introduction time per family of units (stacked setups only)",
    )
    monotone = app.add_parser(
        "fit-monotone-model",
        help="Fit the sign-bounded history model and its validation temperature on the frozen E1 features",
    )
    monotone.add_argument("--data-dir", type=Path, required=True)
    monotone.add_argument("--output", type=Path, default=Path("data/models/hlr_history_monotone"))
    init = app.add_parser("init")
    init.add_argument("--db", type=Path, required=True)
    serve = app.add_parser("serve")
    serve.add_argument("--port", type=int, default=8000)
    for name in ("import-bank", "replay", "work-content"):
        command = app.add_parser(name)
        if name == "import-bank":
            command.add_argument("--from-file", type=Path, required=True)
        if name == "work-content":
            command.add_argument("--config", type=Path, required=True)
            command.add_argument(
                "--mode",
                choices=["off", "live", "record", "replay_only"],
                default="off",
            )
            command.add_argument("--cache", type=Path)
    tasks = app.add_parser(
        "import-tasks", help="Import externally written tasks as unjudged items; the deterministic checks run, the judge does not"
    )
    tasks.add_argument("--from-jsonl", type=Path, required=True)
    tasks.add_argument("--languagetool-policy", type=Path, default=Path("configs/languagetool-6.6.json"))
    tasks.add_argument("--languagetool-url", default="http://127.0.0.1:8081")
    app.add_parser("permission-report", help="Serving permission of every entry of each packaged bank")
    report = app.add_parser("serving-report", help="Count what a learner database served, by serving permission")
    report.add_argument("--db", type=Path, required=True)
    check = app.add_parser("self-test")
    check.add_argument("--restart-at-each-boundary", action="store_true", required=True)
    check.add_argument("--run", required=True)
    live = app.add_parser("live-smoke")
    live.add_argument("--answer-id", required=True)
    live.add_argument("--confirm-live", action="store_true", required=True)


def execute(args):
    if args.command == "verify":
        path = ROOT / "runs" / args.run
        verify_run(path)
        checks = json.loads((path / "checks.json").read_text(encoding="utf-8"))
        if not checks["passed"]:
            raise ValueError("Application self-test failed")
        print(json.dumps(checks, sort_keys=True))
        return
    if args.operation == "build-bank":
        from delearn.app_setup.bank import build_from_args

        build_from_args(args)
    elif args.operation == "recertify-bank":
        from delearn.app_setup.bank_recertify import from_args

        from_args(args)
    elif args.operation == "setup-model":
        from delearn.app_setup.model import setup_model

        result = setup_model(
            args.model_dir,
            args.calibrators,
            args.bank,
            args.output,
            encodings_file=args.encodings,
            stacked=args.stacked,
            dose_shares_file=args.dose_shares,
        )
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    elif args.operation == "fit-monotone-model":
        from delearn.experiments.runtime import configure_threads

        configure_threads()  # before the numerical libraries load
        from delearn.experiments.monotone import fit_app_model

        print(json.dumps(fit_app_model(args.data_dir, args.output), ensure_ascii=False, sort_keys=True))
    elif args.operation == "permission-report":
        from delearn.trust.report import PACKAGED_BANKS, bank_report

        print(json.dumps({name: bank_report(name) for name in PACKAGED_BANKS}, ensure_ascii=False, sort_keys=True))
    elif args.operation == "serving-report":
        from delearn.trust.report import serving_report

        print(json.dumps(serving_report(args.db), ensure_ascii=False, sort_keys=True))
    elif args.operation == "init":
        from delearn.storage.database import migrate

        migrate(args.db)
        print(
            "Application database initialized; configure predictor and bank before serving."
        )
    elif args.operation == "serve":
        import uvicorn

        if not 1 <= args.port <= 65535:
            raise ValueError("Invalid port")
        uvicorn.run(
            "delearn.api.http:from_environment",
            factory=True,
            host="127.0.0.1",
            port=args.port,
            workers=1,
            access_log=False,
        )
    elif args.operation == "self-test":
        with Run(
            args.run,
            "app",
            [
                "dlab",
                "app",
                "self-test",
                "--restart-at-each-boundary",
                "--run",
                args.run,
            ],
        ) as run:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "tests/e2e",
                    "-q",
                    "--basetemp=" + str(run.path / "test-work"),
                    "--junitxml=" + str(run.path / "junit.xml"),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=1200,
                check=False,
            )
            (run.path / "pytest.stdout.txt").write_text(result.stdout, encoding="utf-8")
            (run.path / "pytest.stderr.txt").write_text(result.stderr, encoding="utf-8")
            tree = ET.parse(run.path / "junit.xml")
            suites = list(tree.getroot().iter("testsuite"))
            totals = {
                name: sum(int(s.get(name, 0)) for s in suites)
                for name in ("tests", "failures", "errors", "skipped")
            }
            boundaries = [
                json.loads(p.read_text(encoding="utf-8"))
                for p in sorted((run.path / "test-work").rglob("boundaries.json"))
            ]
            save_json(
                run.path / "checks.json",
                {
                    "passed": result.returncode == 0,
                    **totals,
                    "crash_boundaries": boundaries,
                    "llm_evidence": "authored protocol record/replay; no live-provider evidence",
                    "network": "ASGI in memory; Windows event-loop private wakeup pairs only",
                },
            )
            if result.returncode:
                raise RuntimeError(
                    "Application self-test failed; inspect saved pytest output"
                )
            print(result.stdout)
    else:
        from delearn.api.http import from_environment

        application = from_environment().state.application
        if args.operation == "import-bank":
            from delearn.api.models import BankBundle

            result = application.import_bank(
                BankBundle.model_validate_json(
                    args.from_file.read_text(encoding="utf-8")
                )
            )
        elif args.operation == "import-tasks":
            from delearn.generation.checks import LanguageToolCheck, RulePolicy, SpacyAnalyzer
            from delearn.trust.importer import import_tasks

            policy = RulePolicy(**{k: frozenset(v) if k != "server_version" else v
                                   for k, v in json.loads(args.languagetool_policy.read_text(encoding="utf-8")).items()})
            result = import_tasks(
                application, args.from_jsonl.read_text(encoding="utf-8").splitlines(),
                SpacyAnalyzer(), LanguageToolCheck(policy, args.languagetool_url),
            )
        elif args.operation == "replay":
            result = application.store().verify_replay()
        elif args.operation == "work-content":
            from delearn.api.content import configured_worker

            result = configured_worker(
                application, args.config, mode=args.mode, cache=args.cache
            )
        else:
            if (
                os.environ.get("APP_LLM_MODE") not in {"live", "record"}
                or application.explanation is None
            ):
                raise ValueError(
                    "Live smoke needs explicitly enabled inference and an explanation route"
                )
            result = application.explanation.explain(
                application.store().result(args.answer_id)
            )
            if result["source"] != "llm":
                raise RuntimeError(
                    "Live explanation did not complete; inspect durable call ledger"
                )
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
