"""Construction-only dependency evidence; never calls the evaluated adapters.

Parser evidence restricts coverage, not whole-reference grammaticality. The
pinned parser is shared with a baseline, so this conditioning is disclosed.
"""
from functools import lru_cache
import hashlib
import importlib.metadata
from pathlib import Path

@lru_cache(maxsize=1)
def parser():
    import spacy
    return spacy.load('de_core_news_md', disable=['ner'])


@lru_cache(maxsize=4096)
def parse(text):
    return parser()(text)


def provenance():
    nlp = parser()
    root = Path(nlp.path)
    h = hashlib.sha256()
    for path in sorted(root.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts:
            h.update(path.relative_to(root).as_posix().encode())
            h.update(path.read_bytes())
    return {'model': 'de_core_news_md', 'version': nlp.meta['version'],
            'spacy_version': importlib.metadata.version('spacy'), 'model_sha256': h.hexdigest(),
            'use': 'construction dependency evidence only; shared parser conditioning, not independent grammar approval'}


def at(doc, start):
    return next((t for t in doc if t.idx == start), None)


def verbal_complement(aux, part):
    """Only a direct verbal-complement edge licenses this verbal complex.

    In particular, do not climb through a coordinated finite predicate. This
    also excludes copulas without their own participial/infinitival complement.
    """
    return (aux is not None and part is not None and aux.pos_ == 'AUX'
            and part.head == aux and part.dep_ == 'oc'
            and part.tag_ in {'VVPP', 'VAPP', 'VVINF', 'VAINF', 'VMINF'})


def object_evidence(doc, predicate):
    for token in doc:
        if token.head == predicate and token.dep_ == 'oa' and 'Acc' in token.morph.get('Case'):
            return [('object_span', f'{token.idx}:{token.idx + len(token)}'),
                    ('object_governor_span', f'{predicate.idx}:{predicate.idx + len(predicate)}'),
                    ('object_dependency', 'oa'), ('object_case', 'Acc')]
    return []


def lexical_host(doc, start, base):
    """Full predicate lemma plus the sourced separated particle evidence."""
    verb = at(doc, start)
    particles = [t for t in doc if t.head == verb and t.dep_ == 'svp']
    if not particles:
        return base, []
    if len(particles) != 1:
        return None, []
    particle = particles[0]
    return particle.text.lower() + base, [
        ('inflection_base_lemma', base), ('particle_surface', particle.text),
        ('particle_span', f'{particle.idx}:{particle.idx + len(particle)}'),
        ('particle_dependency', 'svp')]
