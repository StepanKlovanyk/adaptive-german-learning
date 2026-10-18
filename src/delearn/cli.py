"""Offline by default; network activity belongs only to explicit acquisition."""
from __future__ import annotations

import argparse
import importlib.metadata
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from delearn.repro import ROOT, Run, save_json, verify_run


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="dlab")
    sub = cli.add_subparsers(dest="command", required=True)
    from delearn.evaluation_data.cli import register as register_eval_data
    register_eval_data(sub)
    from delearn.evaluation.cli import register as register_evaluation
    register_evaluation(sub)
    doctor = sub.add_parser("doctor")
    doctor.add_argument("--offline", action="store_true", required=True)
    doctor.add_argument("--run", default="doctor")
    verify = sub.add_parser("verify")
    verify.add_argument("kind", choices=["bootstrap", "e1-environment", "e1-audit", "e1-reference", "e1-audit-resolution", "e1-fit", "storage", "resources", "learning", "diagnosis", "distractors", "app"])
    verify.add_argument("--run", required=True)
    verify.add_argument("--source", help="Git snapshot for the explicit frozen E1 environment check")
    resources = sub.add_parser("resources").add_subparsers(dest="operation", required=True)
    freeze = resources.add_parser("freeze")
    freeze.add_argument("--only", required=True)
    freeze.add_argument("--from-file", type=Path)
    freeze.add_argument("--run", required=True)
    linguistics = sub.add_parser("linguistics").add_subparsers(dest="operation", required=True)
    build = linguistics.add_parser("build")
    build.add_argument("--run", required=True)
    languagetool = sub.add_parser("languagetool").add_subparsers(dest="operation", required=True)
    serve = languagetool.add_parser("serve")
    serve.add_argument("--java")
    serve.add_argument("--port", type=int, default=8081)
    smoke = languagetool.add_parser("smoke")
    smoke.add_argument("--base-url", default="http://127.0.0.1:8081")
    smoke.add_argument("--run", required=True)
    e1 = sub.add_parser("e1").add_subparsers(dest="operation", required=True)
    audit = e1.add_parser("audit")
    audit.add_argument("--run", required=True)
    resolution = e1.add_parser("resolve-audit")
    resolution.add_argument("--audit-run", default="e1-audit")
    resolution.add_argument("--run", required=True)
    parity = e1.add_parser("reference-parity")
    parity.add_argument("--rows", type=int, default=10000)
    parity.add_argument("--seed", type=int, default=1729)
    parity.add_argument("--run", required=True)
    reference = e1.add_parser("reference")
    reference.add_argument("--full", action="store_true", required=True)
    reference.add_argument("--seeds", default="1729,2718,31415")
    reference.add_argument("--parity-run", default="e1-reference-parity")
    reference.add_argument("--run", required=True)
    prepare = e1.add_parser("prepare")
    prepare.add_argument("--seed", type=int, choices=[1729], default=1729)
    prepare.add_argument("--audit-run", default="e1-audit")
    prepare.add_argument("--resolution-run", default="e1-audit-resolution")
    prepare.add_argument("--run", required=True)
    fit = e1.add_parser("fit")
    fit.add_argument("--data-run", default="e1-german-data")
    fit.add_argument("--config", choices=["configs/e1.yaml"], default="configs/e1.yaml")
    fit.add_argument("--run", required=True)
    evaluate = e1.add_parser("evaluate")
    evaluate.add_argument("--fit-run", required=True)
    evaluate.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    evaluate.add_argument("--raw-file", type=Path, required=True)
    evaluate.add_argument("--fit-source", required=True)
    evaluate.add_argument("--fit-check-run", required=True)
    evaluate.add_argument("--reference-run", default="e1-reference-full")
    evaluate.add_argument("--run", required=True)
    calibrate = e1.add_parser("calibrate", help="Exploratory post hoc calibration analysis; frozen E1 decision unchanged")
    calibrate.add_argument("--fit-dir", type=Path, required=True)
    calibrate.add_argument("--test-dir", type=Path, required=True)
    calibrate.add_argument("--package-dir", type=Path, required=True)
    calibrate.add_argument("--salt-file", type=Path, required=True)
    calibrate.add_argument("--run", required=True)
    for component, operation in (("diagnosis", "evaluate-dev"), ("distractors", "audit")):
        component_parser = sub.add_parser(component).add_subparsers(dest="operation", required=True)
        action = component_parser.add_parser(operation)
        action.add_argument("--from-file", type=Path, required=True)
        action.add_argument("--dataset")
        action.add_argument("--run", required=True)
    schemas = sub.add_parser("schemas").add_subparsers(dest="operation", required=True)
    export = schemas.add_parser("export")
    export.add_argument("--out", type=Path, required=True)
    database = sub.add_parser("db").add_subparsers(dest="operation", required=True)
    migration = database.add_parser("migrate")
    migration.add_argument("--db", type=Path, required=True)
    from delearn.learning.commands import add_parsers
    add_parsers(sub)
    from delearn.api.commands import add_parsers as add_app_parsers
    add_app_parsers(sub)
    return cli


def run_operation(args: argparse.Namespace, run: Run) -> None:
    if args.command == "doctor":
        from delearn.verify import public_scan
        versions = {name: importlib.metadata.version(name) for name in ("fastapi", "pydantic", "numpy", "scipy", "polars", "pytest", "hypothesis", "matplotlib", "pyyaml")}
        if sys.version_info[:2] != (3, 12):
            raise ValueError("Python 3.12 required")
        checks = {"offline": True, "dependencies": versions, "public_scan": public_scan(), "network_calls": 0}
        save_json(run.path / "checks.json", checks)
        run.log(f"Offline doctor passed: {checks}")
    elif args.command == "resources":
        from delearn.data.fetch import freeze
        freeze(run, args.only.split(","), args.from_file)
    elif args.command == "linguistics":
        from delearn.linguistics.paradigms import build
        build(run)
    elif args.command == "languagetool" and args.operation == "smoke":
        from delearn.linguistics.languagetool import smoke
        result = smoke(args.base_url)
        save_json(run.path / "smoke.json", result)
        run.log(f"LanguageTool HTTP smoke passed: {result}")
    elif args.command in {"diagnosis", "distractors"}:
        from delearn.diagnosis.evaluation import run_development
        run_development(run, args.from_file, args.dataset, audit=args.command == "distractors")
    elif args.operation == "audit":
        from delearn.data.audit import audit
        audit(run)
    elif args.operation == "resolve-audit":
        from delearn.data.resolution import resolve_audit
        resolve_audit(run, args.audit_run)
    elif args.operation == "reference-parity":
        from delearn.reference.runner import parity
        parity(run, args.rows, args.seed)
    elif args.operation == "prepare":
        from delearn.experiments.features import prepare
        prepare(run, args.seed, args.audit_run, args.resolution_run)
    elif args.operation == "fit":
        from delearn.experiments.fit import fit
        fit(run, args.data_run, args.config)
    elif args.operation == "evaluate":
        from delearn.experiments.evaluate import evaluate
        evaluate(run, runs_root=args.runs_root, fit_run=args.fit_run, raw_file=args.raw_file, fit_source=args.fit_source, fit_check_run=args.fit_check_run, reference_run=args.reference_run)
    else:
        from delearn.reference.runner import full_reference
        full_reference(run, [int(seed) for seed in args.seeds.split(",")], args.parity_run)


def main() -> None:
    args = parser().parse_args()
    if args.command in {'e2', 'e3', 'evaluation'}:
        from delearn.evaluation.cli import execute as execute_evaluation
        execute_evaluation(args)
        return
    if args.command == 'eval-data':
        from delearn.evaluation_data.cli import execute as execute_eval_data
        execute_eval_data(args)
        return
    if args.command == 'app' or (args.command == 'verify' and args.kind == 'app'):
        from delearn.api.commands import execute as execute_app
        execute_app(args)
        return
    if args.command in {'state', 'scheduler'} or (args.command == 'verify' and args.kind == 'learning'):
        from delearn.learning.commands import execute
        execute(args)
        return
    if (args.command == "e1" and args.operation in {"prepare", "fit", "evaluate", "calibrate"}) or (args.command == "verify" and args.kind == "e1-fit"):
        from delearn.experiments.runtime import configure_threads
        configure_threads()
    if args.command == "e1" and args.operation == "calibrate":
        from delearn.experiments.calibration_run import execute
        execute(run_id=args.run, fit=args.fit_dir, test_run=args.test_dir, package=args.package_dir, salt_file=args.salt_file)
        return
    if args.command == "schemas":
        from delearn.domain.schemas import export
        names = export(args.out)
        print(f"Exported {len(names)} strict schemas: {', '.join(names)}")
        return
    if args.command == "db":
        from delearn.storage.verification import migrate_run
        migrate_run(args.db)
        return
    if args.command == "languagetool" and args.operation == "serve":
        from delearn.linguistics.languagetool import serve
        serve(args.java, args.port)
        return
    if args.command == "verify":
        from delearn.verify import bootstrap, verify_audit, verify_e1_environment
        if args.kind == "e1-environment":
            if not args.source:
                raise ValueError("Frozen E1 environment verification requires --source")
            with Run(args.run, "e1-environment", ["dlab", "verify", args.kind, "--source", args.source, "--run", args.run]) as run:
                result = verify_e1_environment(run, args.source)
                run.log(f"Frozen E1 environment verified: {result}")
            return
        if args.source:
            raise ValueError("--source is only valid for e1-environment")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,59}", args.run):
            raise ValueError("Invalid run ID")
        path = ROOT / "runs" / args.run
        if args.kind == "bootstrap" and not path.exists():
            with Run(args.run, "bootstrap", ["dlab", "verify", args.kind, "--run", args.run]) as run:
                bootstrap(run)
        verification_id = args.run + "-verify-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        with Run(verification_id, "verification", ["dlab", "verify", args.kind, "--run", args.run]) as run:
            if args.kind == "bootstrap":
                manifest = verify_run(path)
                if manifest.experiment != "bootstrap":
                    raise ValueError("Not a bootstrap run")
                result = {"artifact_kind": "bootstrap", "verified": args.run, "checks": ["artifact inventory", "source", "environment", "configuration", "seeds", "preregistration"]}
            elif args.kind == "storage":
                from delearn.storage.verification import verify_storage
                result = verify_storage(path, run)
            elif args.kind == "e1-audit":
                result = verify_audit(path)
            elif args.kind == "e1-reference":
                from delearn.reference.verification import verify_reference
                result = verify_reference(path)
            elif args.kind == "e1-fit":
                from delearn.experiments.verification import verify_fit
                result = verify_fit(path)
            elif args.kind in {"diagnosis", "distractors"}:
                from delearn.diagnosis.evaluation import verify_development
                result = verify_development(path)
            elif args.kind == "resources":
                from delearn.linguistics.paradigms import verify_build_run
                result = verify_build_run(path)
            else:
                from delearn.reference.verification import verify_resolution
                result = verify_resolution(path)
            save_json(run.path / "verification.json", result)
            if args.kind == "e1-fit":
                run.log(f"e1-fit diagnostics: status={result['status']}; validation loss discrepancy={result.get('independent_loss_max_absolute_error')}; training audits={result.get('training_audits')}; test scores unopened")
            else:
                run.log(f"{args.kind} verified: {result}")
            if args.kind == "e1-fit" and result["status"] in {"blocked_nonconvergence", "blocked_fit_acceptance"}:
                raise RuntimeError("Fit diagnostics verified; nonconvergence or failed fit acceptance blocks test scoring")
        return
    kind = {"audit": "e1-audit", "resolve-audit": "e1-audit-resolution", "reference-parity": "e1-reference-parity", "reference": "e1-reference", "prepare": "e1-german-data", "fit": "e1-fit", "evaluate": "e1-test"}[args.operation] if args.command == "e1" else args.command
    # Never persist the import source's machine-local path.
    command = ["dlab", args.command]
    if args.command in {"resources", "e1", "linguistics", "languagetool", "diagnosis", "distractors"}:
        command += [args.operation]
    command += ["--run", args.run]
    if args.command == "doctor":
        command += ["--offline"]
    if args.command == "resources":
        command += ["--only", args.only]
        if args.from_file:
            command += ["--from-file", "<external-file>"]
    if args.command == "languagetool" and args.operation == "smoke":
        command += ["--base-url", args.base_url]
    if args.command == "e1" and args.operation == "resolve-audit":
        command += ["--audit-run", args.audit_run]
    elif args.command == "e1" and args.operation == "reference-parity":
        command += ["--rows", str(args.rows), "--seed", str(args.seed)]
    elif args.command == "e1" and args.operation == "reference":
        command += ["--full", "--seeds", args.seeds, "--parity-run", args.parity_run]
    elif args.command == "e1" and args.operation == "prepare":
        command += ["--seed", str(args.seed), "--audit-run", args.audit_run, "--resolution-run", args.resolution_run]
    elif args.command == "e1" and args.operation == "fit":
        command += ["--data-run", args.data_run, "--config", args.config]
    elif args.command == "e1" and args.operation == "evaluate":
        command += ["--fit-run", args.fit_run, "--runs-root", "<input-runs>", "--raw-file", "<external-file>", "--fit-source", args.fit_source, "--fit-check-run", args.fit_check_run, "--reference-run", args.reference_run]
        if (ROOT / "runs" / args.run).resolve() == (args.runs_root / args.fit_run).resolve():
            raise ValueError("Evaluator cannot overwrite its frozen input")
    with Run(args.run, kind, command) as run:
        run_operation(args, run)


if __name__ == "__main__":
    main()
