"""Deterministic data operations independent of production linguistic decisions."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import unicodedata
import pydantic
from collections import Counter, defaultdict
from pathlib import Path

from .records import Artifact, Certificate, Label, ModelInput, Seal

TOKEN = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*|\d+|[^\w\s]", re.UNICODE)
SKILLS = ('noun_gender', 'prep_case', 'perfekt_aux', 'partizip_ii', 'praeteritum_strong', 'praesens_form', 'passive_aux')


def canonical(value) -> str:
    if hasattr(value, 'model_dump'):
        value = value.model_dump(mode='json')
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def order(namespace: str, *ids, seed: int = 1729) -> str:
    return digest([seed, namespace, *ids])


def save(path: Path, value) -> None:
    path.write_text(canonical(value) + '\n', encoding='utf-8', newline='\n')


def jsonl(path: Path, values) -> None:
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for v in values:
            f.write(canonical(v) + '\n')


def rows(path: Path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def nfc_offsets(raw: str) -> list[int]:
    # Prefix lengths retain a raw->NFC boundary map, including combining marks.
    return [len(unicodedata.normalize('NFC', raw[:i])) for i in range(len(raw) + 1)]


def normalized_sentence(text: str) -> str:
    return ' '.join(unicodedata.normalize('NFC', text).split())


def grams(text: str) -> frozenset[str]:
    tokens = TOKEN.findall(normalized_sentence(text))
    return frozenset('\x1f'.join(tokens[i:i + 5]) for i in range(len(tokens) - 4))


def cluster_sentences(records: list[tuple[str, str]]) -> dict[str, str]:
    """Exact NFC/space matches + token 5-gram Jaccard >= .9 components.

    Prefix-filtered all-pairs join uses one global lexicographic gram ordering.
    A set of size n needs n-ceil(.9*n)+1 prefix entries: a qualifying pair
    must share at least one prefix gram. Exact integer comparison avoids floats.
    Short sentences with no 5-gram are grouped only by exact normalization.
    """
    parent = list(range(len(records)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)
    exact, source, index, sets = {}, {}, defaultdict(list), []
    for i, (sid, sentence) in enumerate(records):
        text = normalized_sentence(sentence)
        if sid in source:
            union(i, source[sid])
        source[sid] = i
        if text in exact:
            union(i, exact[text])
            sets.append(frozenset())
            continue
        exact[text] = i
        g = grams(text)
        sets.append(g)
        if not g:
            continue
        prefix = sorted(g)[:len(g) - (9 * len(g) + 9) // 10 + 1]
        possible = {j for gram in prefix for j in index[gram]}
        for j in sorted(possible):
            other = sets[j]
            if 10 * min(len(g), len(other)) < 9 * max(len(g), len(other)):
                continue
            common = len(g & other)
            if 10 * common >= 9 * (len(g) + len(other) - common):
                union(i, j)
        for gram in prefix:
            index[gram].append(i)
    members = defaultdict(list)
    for i, (sid, _) in enumerate(records):
        members[root(i)].append(sid)
    names = {i: digest(sorted(set(ids))) for i, ids in members.items()}
    return {sid: names[root(i)] for i, (sid, _) in enumerate(records)}


def builder_hash() -> str:
    package = Path(__file__).parent
    return digest({'modules': {p.name: file_hash(p) for p in sorted(package.glob('*.py'))}, 'domain_contract_sha256': file_hash(package.parent / 'domain' / 'contracts.py'), 'python': sys.version, 'pydantic': pydantic.__version__})


def new_output(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=False)
    (path / 'gold').mkdir()
    (path / 'inputs').mkdir()


def write_dataset(path: Path, labels: list[Label], certificates: list[Certificate], report: dict) -> None:
    if len({x.example_id for x in labels}) != len(labels):
        raise ValueError('Duplicate example IDs')
    cert_hashes = {digest(c) for c in certificates}
    if any(x.certificate_hash not in cert_hashes for x in labels):
        raise ValueError('Missing certificate')
    # model_copy does not validate updates; round-trip at the artifact boundary.
    labels = [Label.model_validate(x.model_dump(mode='json')) for x in labels]
    certificates = [Certificate.model_validate(x.model_dump(mode='json')) for x in certificates]
    jsonl(path / 'gold' / 'labels.jsonl', labels)
    jsonl(path / 'gold' / 'certificates.jsonl', certificates)
    for split in ('development', 'test', 'lemma_template_stress'):
        subset = [x for x in labels if x.split == split]
        subset = sorted(subset, key=lambda x: order('blind_input_order', x.example_id))
        inputs = [ModelInput(**{k: getattr(x, k) for k in ('example_id', 'candidate_sentence', 'key_span', 'candidate_span', 'key_surface', 'candidate_surface', 'lemma_id', 'required_construction', 'expected_form', 'fixed_context_facts')}, canonical_sentence=x.clean_sentence) for x in subset]
        jsonl(path / 'inputs' / (split + '.jsonl'), inputs)
        save(path / (split + '_manifest.json'), {'split': split, 'example_ids': [x.example_id for x in subset], 'clusters': sorted({x.source_cluster_id for x in subset})})
    save(path / 'e3_manifest.json', {'source': 'Same independent candidates as diagnosis evaluation; no validator preselection', 'test_inputs': 'inputs/test.jsonl', 'axes': ['task_validity', 'grammaticality'], 'gold': 'gold/e3_axes.jsonl', 'test_example_ids': sorted(x.example_id for x in labels if x.split == 'test'), 'shadow_rule': 'Every stage receives candidate_sentence, not canonical_sentence; preserve original key.'})
    jsonl(path / 'gold' / 'e3_axes.jsonl', ({'example_id': x.example_id, 'task_validity': x.task_validity, 'grammaticality': x.grammaticality, 'grammar_label_strength': x.grammar_label_strength, 'source_cluster_id': x.source_cluster_id, 'variant': x.variant} for x in labels if x.split == 'test'))
    save(path / 'support.json', {'examples_by_split': dict(Counter(x.split for x in labels)), 'variants_by_split': {s: dict(Counter(x.variant for x in labels if x.split == s)) for s in ('development', 'test', 'lemma_template_stress')}, 'test_axis_joint_counts': dict(Counter('|'.join([x.task_validity, x.grammaticality, x.grammar_label_strength, x.variant]) for x in labels if x.split == 'test')), 'examples': len(labels), 'primary_pairs': len({x.pair_id for x in labels if x.variant == 'corrupted'}), 'clusters_by_split': {s: len({x.source_cluster_id for x in labels if x.split == s}) for s in ('development', 'test', 'lemma_template_stress')}})
    save(path / 'attrition.json', report)


def validate_dataset(path: Path) -> list[Label]:
    labels = [Label.model_validate(x) for x in rows(path / 'gold' / 'labels.jsonl')]
    certs = [Certificate.model_validate(x) for x in rows(path / 'gold' / 'certificates.jsonl')]
    hashes = {digest(c): c for c in certs}
    if any(x.certificate_hash in hashes and hashes[x.certificate_hash].pair_id != x.pair_id for x in labels):
        raise ValueError('Certificate belongs to a different pair')
    if len({x.example_id for x in labels}) != len(labels) or any(x.certificate_hash not in hashes for x in labels):
        raise ValueError('Duplicate IDs or missing certificates')
    groups = defaultdict(set)
    pairs = defaultdict(list)
    for x in labels:
        groups[x.source_cluster_id].add(x.split)
        if x.writer_id is not None:
            groups['writer:' + x.writer_id].add(x.split)
        pairs[x.pair_id].append(x)
    if any(len(s) != 1 for s in groups.values()):
        raise ValueError('Cluster/writer leakage')
    for pair in pairs.values():
        if any(x.variant == 'corrupted' for x in pair) and not any(x.variant == 'clean' for x in pair):
            raise ValueError('Missing clean control')
    inputs = []
    for split in ('development', 'test', 'lemma_template_stress'):
        subset = [x for x in labels if x.split == split]
        raw = [ModelInput.model_validate(x) for x in rows(path / 'inputs' / (split + '.jsonl'))]
        expected = {x.example_id: x for x in subset}
        if len(raw) != len(expected) or {x.example_id for x in raw} != set(expected):
            raise ValueError('Input/label join mismatch')
        for x in raw:
            label = expected[x.example_id]
            if x.canonical_sentence != label.clean_sentence:
                raise ValueError('Canonical sentence changed')
            for field in ModelInput.model_fields.keys() - {'instruction', 'canonical_sentence'}:
                if getattr(x, field) != getattr(label, field):
                    raise ValueError('Input facts differ from sealed label record')
        inputs.extend(raw)
    if (path / 'holdout.json').exists():
        heldout = set(json.loads((path / 'holdout.json').read_text(encoding='utf-8'))['heldout_lemmas'])
        if any(x.lemma_id.split(':', 2)[-1] in heldout and x.split != 'lemma_template_stress' for x in labels):
            raise ValueError('Held-out lemma leaked into development/test')
    axes = list(rows(path / 'gold' / 'e3_axes.jsonl'))
    expected_axes = {x.example_id: x for x in labels if x.split == 'test'}
    if len(axes) != len(expected_axes) or {x['example_id'] for x in axes} != set(expected_axes):
        raise ValueError('E3 candidate panel differs')
    for row in axes:
        gold = expected_axes[row['example_id']]
        if any(row[k] != getattr(gold, k) for k in ('task_validity', 'grammaticality', 'grammar_label_strength', 'source_cluster_id', 'variant')):
            raise ValueError('E3 axes changed')
    return labels


def seal(path: Path) -> Seal:
    if (path / 'sealed_manifest.json').exists():
        raise FileExistsError('Already sealed; verify instead')
    labels = validate_dataset(path)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).parent, text=True).strip()
    clean = not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=normal'], cwd=Path(__file__).parent, text=True).strip()
    result = Seal(source_commit=commit, source_tree_clean=clean, builder_sha256=builder_hash(), python_version=sys.version, pydantic_version=pydantic.__version__, domain_contract_sha256=file_hash(Path(__file__).parent.parent / 'domain' / 'contracts.py'), artifacts=[Artifact(name=p.relative_to(path).as_posix(), sha256=file_hash(p), bytes=p.stat().st_size) for p in sorted(path.rglob('*')) if p.is_file()], examples=len(labels), limitations=['Synthetic labels share dictionary assumptions with dictionary-based methods.', 'Corpus-silver clean sentences are not independently certified whole-sentence grammatical gold.', 'MERLIN isolated errors use TH1-corrected background, not untouched learner text.', 'Independent construction review is required before scientific use.'])
    save(path / 'sealed_manifest.json', result)
    return result


def _verified_gold_exports(path: Path, seal: Seal, labels: list[Label]) -> set[str]:
    export_root = path / 'gold_exports'
    if not export_root.exists() and not export_root.is_symlink():
        return set()
    if export_root.is_symlink() or not export_root.is_dir():
        raise ValueError('Supplemental export inventory differs')
    directories = list(export_root.iterdir())
    if not directories:
        raise ValueError('Supplemental export inventory differs')

    source_artifacts = {artifact.name: artifact for artifact in seal.artifacts}
    source_hashes = {}
    for name in ('gold/labels.jsonl', 'development_manifest.json', 'test_manifest.json'):
        artifact = source_artifacts.get(name)
        if artifact is None:
            raise ValueError('Supplemental export source is absent from seal')
        source_hashes[name] = artifact.sha256
    source_hashes['sealed_manifest.json'] = file_hash(path / 'sealed_manifest.json')
    labels_by_id = {label.example_id: label for label in labels}
    allowed_names = {'manifest.json', 'development.jsonl', 'test.jsonl'}
    registered = set()

    for directory in directories:
        if (directory.is_symlink() or not directory.is_dir() or
                re.fullmatch(r'[a-f0-9]{64}', directory.name) is None):
            raise ValueError('Supplemental export inventory differs')
        entries = list(directory.iterdir())
        if ({entry.name for entry in entries} != allowed_names or
                any(entry.is_symlink() or not entry.is_file() for entry in entries)):
            raise ValueError('Supplemental export inventory differs')

        manifest_path = directory / 'manifest.json'
        manifest_bytes = manifest_path.read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != directory.name:
            raise ValueError('Supplemental export content address differs')
        try:
            record = json.loads(manifest_bytes)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ValueError('Supplemental export manifest is invalid') from None
        if (not isinstance(record, dict) or set(record) != {'schema_version', 'source_sha256', 'exports'} or
                record.get('schema_version') != '1.0' or
                (canonical(record) + '\n').encode('utf-8') != manifest_bytes):
            raise ValueError('Supplemental export manifest is invalid')
        if record.get('source_sha256') != source_hashes:
            raise ValueError('Supplemental export sources differ from seal')
        exports = record.get('exports')
        if not isinstance(exports, dict) or set(exports) != {'development', 'test'}:
            raise ValueError('Supplemental export manifest is invalid')

        for split in ('development', 'test'):
            item = exports[split]
            if (not isinstance(item, dict) or set(item) != {'file', 'rows', 'sha256', 'bytes'} or
                    item.get('file') != f'{split}.jsonl' or type(item.get('rows')) is not int or item['rows'] <= 0 or
                    type(item.get('bytes')) is not int or item['bytes'] < 0 or
                    not isinstance(item.get('sha256'), str) or re.fullmatch(r'[a-f0-9]{64}', item['sha256']) is None):
                raise ValueError('Supplemental export manifest is invalid')
            target = directory / item['file']
            contents = target.read_bytes()
            if (len(contents) != item['bytes'] or hashlib.sha256(contents).hexdigest() != item['sha256'] or
                    not contents.endswith(b'\n')):
                raise ValueError('Supplemental export file changed')

            try:
                split_manifest = json.loads((path / f'{split}_manifest.json').read_bytes())
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise ValueError('Supplemental export split manifest is invalid') from None
            ids = split_manifest.get('example_ids') if isinstance(split_manifest, dict) else None
            if not isinstance(split_manifest, dict) or split_manifest.get('split') != split:
                raise ValueError('Supplemental export split manifest is invalid')
            if (not isinstance(ids, list) or any(not isinstance(value, str) or not value for value in ids) or
                    len(ids) != len(set(ids)) or len(ids) != item['rows']):
                raise ValueError('Supplemental export split IDs differ from sealed labels')
            expected_ids = [label.example_id for label in labels if label.split == split]
            if set(ids) != set(expected_ids):
                raise ValueError('Supplemental export split IDs differ from sealed labels')

            lines = contents[:-1].split(b'\n')
            if len(lines) != item['rows']:
                raise ValueError('Supplemental export row count differs')
            for example_id, line in zip(ids, lines, strict=True):
                try:
                    exported = Label.model_validate_json(line)
                except (pydantic.ValidationError, ValueError):
                    raise ValueError('Supplemental export row is invalid') from None
                source = labels_by_id.get(example_id)
                if (exported.split != split or exported.example_id != example_id or source is None or
                        line != canonical(source).encode('utf-8')):
                    raise ValueError('Supplemental export differs from sealed labels')

            registered.update({
                f'gold_exports/{directory.name}/manifest.json',
                f'gold_exports/{directory.name}/{split}.jsonl',
            })
    return registered


def verify_seal(path: Path) -> Seal:
    path = path.resolve()
    manifest = Seal.model_validate_json((path / 'sealed_manifest.json').read_text(encoding='utf-8'))
    actual = {p.relative_to(path).as_posix() for p in path.rglob('*') if p.is_file()} - {'sealed_manifest.json'}
    original = {x.name for x in manifest.artifacts}
    extras = actual - original
    if any(not name.startswith('gold_exports/') for name in extras):
        raise ValueError('Sealed inventory differs')
    for a in manifest.artifacts:
        target = path / a.name
        if target.resolve().is_relative_to(path) is False or file_hash(target) != a.sha256 or target.stat().st_size != a.bytes:
            raise ValueError('Sealed artifact changed')
    labels = validate_dataset(path)
    if len(labels) != manifest.examples:
        raise ValueError('Sealed example count differs')
    supplemental = _verified_gold_exports(path, manifest, labels)
    if extras != supplemental:
        raise ValueError('Sealed inventory differs')
    return manifest
