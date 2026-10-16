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


def verify_seal(path: Path) -> Seal:
    manifest = Seal.model_validate_json((path / 'sealed_manifest.json').read_text(encoding='utf-8'))
    actual = {p.relative_to(path).as_posix() for p in path.rglob('*') if p.is_file()} - {'sealed_manifest.json'}
    if actual != {x.name for x in manifest.artifacts}:
        raise ValueError('Sealed inventory differs')
    for a in manifest.artifacts:
        target = path / a.name
        if target.resolve().is_relative_to(path.resolve()) is False or file_hash(target) != a.sha256 or target.stat().st_size != a.bytes:
            raise ValueError('Sealed artifact changed')
    if len(validate_dataset(path)) != manifest.examples:
        raise ValueError('Sealed example count differs')
    return manifest
