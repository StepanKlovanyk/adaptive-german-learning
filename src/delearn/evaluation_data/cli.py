"""Portable, explicitly offline evaluation-data commands."""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import canonical, seal, verify_seal


def register(sub):
    commands = sub.add_parser('eval-data').add_subparsers(dest='operation', required=True)
    synthetic = commands.add_parser('build-synthetic')
    synthetic.add_argument('--tatoeba', type=Path, required=True)
    synthetic.add_argument('--kaikki', type=Path, required=True)
    synthetic.add_argument('--output', type=Path, required=True)
    merlin = commands.add_parser('build-merlin')
    merlin.add_argument('--relannis', type=Path, required=True)
    merlin.add_argument('--metadata', type=Path, required=True)
    merlin.add_argument('--text-archive', type=Path, required=True)
    merlin.add_argument('--kaikki', type=Path, required=True)
    merlin.add_argument('--output', type=Path, required=True)
    for builder in (synthetic, merlin):
        builder.add_argument('--review-verdicts', type=Path, help='Freeze non-accepted source records from an independent JSONL review')
    for name in ('seal', 'verify'):
        command = commands.add_parser(name)
        command.add_argument('--data', type=Path, required=True)
    gold_export = commands.add_parser('export-gold')
    gold_export.add_argument('--data', type=Path, required=True)
    schemas = commands.add_parser('schemas')
    schemas.add_argument('--out', type=Path, required=True)


def execute(args):
    if args.operation == 'build-synthetic':
        from .synthetic import build
        result = build(args.tatoeba, args.kaikki, args.output, args.review_verdicts)
    elif args.operation == 'build-merlin':
        from .merlin import build
        result = build(args.relannis, args.metadata, args.text_archive, args.kaikki, args.output, args.review_verdicts)
    elif args.operation == 'seal':
        result = seal(args.data).model_dump(mode='json')
    elif args.operation == 'verify':
        result = verify_seal(args.data).model_dump(mode='json')
    elif args.operation == 'export-gold':
        from .gold_export import export
        result = export(args.data)
    else:
        from .common import save
        from .records import Certificate, Label, ModelInput, Seal
        args.out.mkdir(parents=True, exist_ok=True)
        for record in (Certificate, Label, ModelInput, Seal):
            save(args.out / (record.__name__ + '.schema.json'), record.model_json_schema())
        result = {'schemas': 4}
    print(canonical(result))


def main():
    parser = argparse.ArgumentParser()
    register(parser.add_subparsers(dest='command', required=True))
    execute(parser.parse_args())


if __name__ == '__main__':
    main()
