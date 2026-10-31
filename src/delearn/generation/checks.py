"""Production linguistic adapters: conservative local checks, never always-pass."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

from delearn.diagnosis.articles import ARTICLE_LEMMA_ID
from delearn.domain.contracts import AnswerKey, require
from delearn.generation.models import CheckResult, Target
from delearn.generation.lexicon import LocalParadigms
from delearn.repro import digest

FEATURES = {'case': 'Case', 'gender': 'Gender', 'number': 'Number', 'person': 'Person',
            'tense': 'Tense', 'mood': 'Mood', 'verb_form': 'VerbForm'}

# These particles need contextual disambiguation even without a local dictionary.
# Membership alone never establishes a compound lemma or licenses its acceptance.
SEPARABLE_PARTICLES = frozenset('ab an auf aus bei durch ein entgegen entlang fest fort her hin los mit nach vor weg weiter wieder zu zurück zusammen über um unter'.split())


def _particle_candidates(token):
    """Inspect the finite verb's clause, including particles before a trailing PP.

    Nominal complements must belong directly to the preposition: the noun in
    "mit ins Büro" belongs to "ins" and cannot license prepositional "mit".
    The nearest finite governor separates clauses, including coordination and
    parenthetical clauses; a comma alone cannot establish a clause boundary.
    """
    for other in token.sent:
        owner = next((ancestor for ancestor in other.ancestors
                      if 'Fin' in ancestor.morph.get('VerbForm')), None)
        if owner is not None and owner != token:
            continue
        if other.dep_ == 'svp' and other.head != token:
            continue
        if other.dep_ == 'svp':
            yield other
            continue
        # Infinitival "zu" belongs to its infinitive, not the finite ancestor.
        if (other.text.casefold() == 'zu' and other.dep_ == 'pm'
                and 'Inf' in other.head.morph.get('VerbForm')):
            continue
        if other.pos_ not in {'ADP', 'ADV', 'PART'}:
            continue
        if other.pos_ == 'ADP' and other.dep_ != 'svp' and any(
                child.dep_ in {'nk', 'pobj'} and child.pos_ in {'NOUN', 'PROPN', 'PRON'}
                and (other.text.casefold() != 'mit' or child.morph.get('Case') == ['Dat'])
                for child in other.children):
            continue
        yield other


class SpacyAnalyzer:
    revision = 'spacy-de-core-news-md-3.8.0-local-v6'

    def __init__(self, nlp=None, *, paradigms: LocalParadigms | None = None):
        if nlp is None:
            import spacy
            nlp = spacy.load('de_core_news_md')
        require(nlp.meta.get('version') == '3.8.0' and nlp.meta.get('lang') == 'de', 'Analyzer model must be pinned German 3.8.0')
        require({'parser', 'morphologizer', 'lemmatizer'} <= set(nlp.pipe_names), 'Required analyzer components missing')
        self.nlp = nlp
        self.paradigms = paradigms
        if paradigms is not None:
            self.revision += '-' + digest([paradigms.database_sha256, paradigms.manifest_sha256])

    def _lexical_conflict(self, token, particle):
        if token.pos_ not in {'VERB', 'AUX'} or 'Fin' not in token.morph.get('VerbForm'):
            return None
        for other in _particle_candidates(token):
            prefix = other.text.casefold()
            if prefix == particle and other.dep_ == 'svp' and other.head == token:
                continue
            compound = prefix + token.lemma_
            cells = ([] if self.paradigms is None else
                     [cell for cell in self.paradigms.cells('de:VERB:' + compound, token.text + ' ' + prefix)
                      if cell.morph.verb_form == 'Fin'])
            if cells or prefix in SEPARABLE_PARTICLES or (other.dep_ == 'svp' and other.head == token):
                return {'particle': other.text, 'dependency': other.dep_, 'possible_lemma': compound,
                        'dictionary_cells': [cell.cell_id for cell in cells],
                        'dictionary_database_sha256': self.paradigms.database_sha256 if self.paradigms else None,
                        'dictionary_manifest_sha256': self.paradigms.manifest_sha256 if self.paradigms else None}
        return None

    def __call__(self, target: Target, key: AnswerKey) -> CheckResult:
        return self.evaluate(target, key)

    def evaluate(self, target: Target, key: AnswerKey, *, candidate_sentence=None, candidate_span=None) -> CheckResult:
        evidence = []
        if candidate_sentence is None:
            contexts = [(surface, key.canonical_sentence[:key.gap_span.start] + surface + key.canonical_sentence[key.gap_span.end:],
                         key.gap_span.start, key.gap_span.start + len(surface)) for surface in key.accepted_answers]
        else:
            require(candidate_span is not None and candidate_span.end <= len(candidate_sentence), 'Shadow candidate needs its actual span')
            contexts = [(candidate_sentence[candidate_span.start:candidate_span.end], candidate_sentence, candidate_span.start, candidate_span.end)]
        for surface, sentence, start, end in contexts:
            doc = self.nlp(sentence)
            span = doc.char_span(start, end, alignment_mode='strict')
            if span is None or len(span) != 1:
                return CheckResult(result='abstain', reason_codes=['unsupported_target_span'], evidence={'variants': evidence})
            token = span[0]
            constraint = target.constraint
            # The closed article paradigm has a canonical virtual identity;
            # spaCy names that same definite-article paradigm by its citation
            # form "der". This is an explicit resource mapping, not casefolding
            # or an inferred lemma for an arbitrary target.
            lemmas = {'der' if cell.lemma_id == ARTICLE_LEMMA_ID
                      else cell.lemma_id.split(':', 2)[2] for cell in target.cells}
            lemma = token.lemma_
            # Explicit positive particle evidence is still required to accept a
            # declared compound. Unresolved particles may only prevent acceptance.
            particle = target.fixed_argument_facts.get('separable_particle')
            if particle:
                particles = [t for t in token.children if t.dep_ == 'svp' and t.text == particle]
                if len(particles) != 1:
                    return CheckResult(result='abstain', reason_codes=['separable_particle_unconfirmed'])
                if lemma not in lemmas:
                    lemma = particle + lemma
            row = {'surface': surface, 'lemma': lemma, 'pos': token.pos_, 'morph': token.morph.to_dict(), 'dep': token.dep_}
            evidence.append(row)
            conflict = self._lexical_conflict(token, particle)
            if conflict is not None:
                row['separable_reading'] = conflict
                return CheckResult(result='abstain', reason_codes=['separable_lexical_identity_unconfirmed'], evidence={'variants': evidence})
            if lemma not in lemmas:
                return CheckResult(result='abstain', reason_codes=['dictionary_analyzer_contradiction'], evidence={'variants': evidence})
            subject = target.fixed_argument_facts.get('subject')
            if subject is not None and constraint.construction in {'present', 'preterite'}:
                witnesses = [t for t in token.children if t.dep_ in {'sb', 'nsubj'}]
                if len(witnesses) != 1 or witnesses[0].text.casefold() != subject.casefold():
                    return CheckResult(result='abstain', reason_codes=['fixed_subject_unconfirmed'], evidence={'variants': evidence})
            for name in constraint.assessed_feature_names:
                if name == 'separable' and not particle:
                    return CheckResult(result='abstain', reason_codes=['separability_unconfirmed'], evidence={'variants': evidence})
                if name in {'auxiliary', 'separable', 'licensed_form'}:
                    continue
                values = token.morph.get(FEATURES.get(name, name))
                expected = str(getattr(constraint.expected_morph, name))
                if expected not in values:
                    return CheckResult(result='abstain', reason_codes=['dictionary_analyzer_contradiction' if values else 'analyzer_feature_unknown'], evidence={'variants': evidence})
            # Certificates may rely on unassessed fixed context. Those facts
            # need the same positive contextual evidence as assessed features.
            for label, morph in [('hard_context', constraint.hard_context_morph),
                                 ('expected_morph', constraint.expected_morph)]:
                if morph is None:
                    continue
                for name, value in morph.model_dump(exclude_none=True).items():
                    # A confirmed dependency particle is positive separability
                    # evidence. Its absence cannot establish inseparability.
                    values = (([True] if particle else []) if name == 'separable' else
                              [token.pos_] if name == 'pos' else
                              [token.lemma_] if name == 'auxiliary' else
                              token.morph.get(FEATURES.get(name, name)))
                    observed = {str(v) for v in values}
                    if observed != {str(value)}:
                        reason = ('feature_unknown' if not observed else
                                  'ambiguous' if str(value) in observed else 'contradiction')
                        return CheckResult(result='abstain', reason_codes=[label + '_' + reason],
                            evidence={'variants': evidence, 'feature': name, 'expected': value, 'observed': values})
            # A nominative article analysis contradicts an accusative-object
            # dependency. Require a positive subject/predicative role rather
            # than certifying a syncretic surface from morphology alone.
            if (constraint.construction == 'nominal' and constraint.expected_morph.case == 'Nom'
                    and token.head.dep_ not in {'sb', 'nsubj', 'pd'}):
                return CheckResult(result='abstain', reason_codes=['hard_context_contradiction'],
                    evidence={'variants': evidence, 'host_dependency': token.head.dep_})
            neighbors = list(token.children) + ([token.head] if token.head != token else [])
            construction = constraint.construction
            supported = False
            if construction == 'nominal':
                supported = token.pos_ == 'DET' and token.head.lemma_ == target.unit.lemma
            elif construction == 'prepositional':
                prep = target.fixed_argument_facts.get('preposition')
                governor = token.head.head
                supported = (token.pos_ == 'DET' and token.head.lemma_ == target.unit.lemma
                             and governor.pos_ == 'ADP' and isinstance(prep, str)
                             and governor.text.casefold() == prep.casefold())
            elif construction in {'present', 'preterite'}:
                supported = token.pos_ in {'VERB', 'AUX'} and 'Fin' in token.morph.get('VerbForm') and any(t.dep_ in {'sb', 'nsubj'} for t in token.children)
            elif construction in {'perfect', 'process_passive'}:
                if constraint.skill in {'perfekt_aux', 'passive_aux'}:
                    supported = any(t.lemma_ == target.unit.lemma and 'Part' in t.morph.get('VerbForm') for t in neighbors)
                    expected_aux = target.fixed_argument_facts.get('auxiliary')
                    supported = supported and token.lemma_ == expected_aux
                else:
                    supported = any(t.lemma_ == target.fixed_argument_facts.get('auxiliary') and t.pos_ in {'AUX', 'VERB'} for t in neighbors)
            if not supported:
                return CheckResult(result='abstain', reason_codes=['local_construction_unconfirmed'], evidence={'variants': evidence})
        return CheckResult(result='pass', reason_codes=[], evidence={'variants': evidence})


@dataclass(frozen=True)
class RulePolicy:
    blocking_rules: frozenset[str]
    blocking_categories: frozenset[str]
    nonblocking_rules: frozenset[str]
    nonblocking_categories: frozenset[str]
    server_version: str = '6.6'

    def __post_init__(self):
        require(bool(self.blocking_rules or self.blocking_categories), 'Freeze an explicit blocking policy on development data')
        require(not self.blocking_rules & self.nonblocking_rules and not self.blocking_categories & self.nonblocking_categories, 'Conflicting rule policy')

    @property
    def revision(self):
        return digest({k: sorted(v) if isinstance(v, frozenset) else v for k, v in vars(self).items()})


class LanguageToolCheck:
    def __init__(self, policy: RulePolicy, base_url='http://127.0.0.1:8081', *, transport=None, timeout=30):
        parsed = urllib.parse.urlparse(base_url)
        require(parsed.scheme == 'http' and parsed.hostname in {'127.0.0.1', 'localhost', '::1'}, 'LanguageTool must be local')
        self.policy, self.base_url, self.transport, self.timeout = policy, base_url, transport, timeout
        self.revision = 'languagetool-' + policy.server_version + '-' + policy.revision

    def _request(self, text):
        fields = {'text': text, 'language': 'de-DE', 'enabledOnly': 'false'}
        if self.transport:
            return self.transport(fields)
        request = urllib.request.Request(self.base_url.rstrip('/') + '/v2/check',
            data=urllib.parse.urlencode(fields).encode(), headers={'Content-Type': 'application/x-www-form-urlencoded'}, method='POST')
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            raw = response.read(2_000_001)
            require(len(raw) <= 2_000_000, 'LanguageTool response exceeds bound')
            return json.loads(raw)

    def __call__(self, target: Target, key: AnswerKey) -> CheckResult:
        return self.evaluate(target, key)

    def evaluate(self, target: Target, key: AnswerKey, *, candidate_sentence=None, candidate_span=None) -> CheckResult:
        evidence, blocking, unknown = [], [], []
        contexts = [(surface, key.canonical_sentence[:key.gap_span.start] + surface + key.canonical_sentence[key.gap_span.end:])
                    for surface in key.accepted_answers] if candidate_sentence is None else [('actual_candidate', candidate_sentence)]
        for surface, sentence in contexts:
            body = self._request(sentence)
            require(body['language']['code'] == 'de-DE', 'LanguageTool language mismatch')
            require(body['software']['version'] == self.policy.server_version, 'LanguageTool version changed')
            require(isinstance(body['matches'], list), 'LanguageTool matches missing')
            for match in body['matches']:
                rule = match['rule']['id']
                category = match['rule']['category']['id']
                evidence.append({'surface': surface, 'rule': rule, 'category': category, 'offset': match['offset'], 'length': match['length']})
                if rule in self.policy.nonblocking_rules:
                    continue
                if rule in self.policy.blocking_rules or category in self.policy.blocking_categories:
                    blocking.append(rule)
                elif category not in self.policy.nonblocking_categories:
                    unknown.append(rule)
        return CheckResult(result='fail' if blocking else 'abstain' if unknown else 'pass',
            reason_codes=['blocking_language_match'] if blocking else ['unclassified_language_match'] if unknown else [],
            evidence={'matches': evidence, 'blocking': blocking, 'unclassified': unknown, 'policy_sha256': self.policy.revision})


FIXED_GOVERNMENT = 'fixed_verb_government'
GOVERNMENT_FILE = 'data/verb-government.json'
PREPOSITION_CELL = re.compile(r'^de:OTHER:([^|]+)\|rule\.prep\.(?:acc|dat)\.v1$')


@lru_cache(maxsize=1)
def verb_government() -> tuple[frozenset[str], dict[tuple[str, str], dict], str, dict[str, frozenset[str]]]:
    """The packaged verb + preposition pairs: the prepositions whose case a cell decides, the pairs, the file digest and the
    verb each single-word form belongs to."""
    raw = files('delearn').joinpath(GOVERNMENT_FILE).read_bytes()
    data = json.loads(raw)
    require(data.get('schema_version') == '1.0', 'Unsupported verb government schema')
    cells = frozenset(data['cell_prepositions'])
    pairs = {}
    for pair in data['pairs']:
        require(set(pair) == {'verb', 'preposition', 'case', 'source_url', 'evidence'}, 'Verb government pair has the wrong fields')
        require(pair['preposition'] in cells and pair['case'] in {None, 'Acc', 'Dat'}, 'Verb government pair is outside the cell prepositions')
        require(pair['source_url'] == 'https://de.wiktionary.org/wiki/' + pair['verb'], 'Verb government pair needs its own Wiktionary entry as source')
        require((pair['verb'], pair['preposition']) not in pairs, 'Duplicate verb government pair')
        pairs[(pair['verb'], pair['preposition'])] = pair
    require({v for v, _ in pairs} <= set(data['verb_forms']), 'Every verb government pair needs its verb forms')
    forms: dict[str, set[str]] = {}
    for verb, surfaces in data['verb_forms'].items():
        for surface in surfaces:
            forms.setdefault(surface.casefold(), set()).add(verb)
    return cells, pairs, digest(data), {surface: frozenset(verbs) for surface, verbs in forms.items()}


def _verb_lemmas(token) -> set[str]:
    lemmas = {token.lemma_.casefold()} | set(verb_government()[3].get(token.text.casefold(), ()))
    lemmas |= {child.text.casefold() + token.lemma_.casefold() for child in token.children if child.dep_ == 'svp'}
    return lemmas


class GovernmentCheck:
    """Refuses a candidate for a preposition cell whose case the cell's rule decides when the verb the preposition belongs to
    governs that preposition (``denken an``, ``warten auf``): the case then comes from the verb, so the cell's rule would be
    taught on a sentence it does not decide. Deterministic: the pinned analyzer's parse and the packaged pair list."""
    def __init__(self, analyzer: SpacyAnalyzer | None = None):
        self.analyzer = analyzer or SpacyAnalyzer()
        self.revision = 'verb-government-v1-' + verb_government()[2][:16] + '-' + self.analyzer.revision

    def __call__(self, target: Target, key: AnswerKey) -> CheckResult:
        return self.evaluate(key)

    def evaluate(self, key: AnswerKey) -> CheckResult:
        return self.evaluate_sentence(key.target_units[0].unit_id, key.canonical_sentence, key.gap_span.start, key.gap_span.end)

    def evaluate_sentence(self, unit: str, sentence: str, start: int, end: int) -> CheckResult:
        """``unit`` is the cell's unit id, ``sentence`` the full sentence and ``start:end`` the span of the gap in it."""
        cells, pairs, _, _ = verb_government()
        cell = PREPOSITION_CELL.match(unit)
        if cell is None or cell.group(1) not in cells:
            return CheckResult(result='pass', reason_codes=[], evidence={'applicable': False})
        preposition = cell.group(1)
        doc = self.analyzer.nlp(sentence)
        gap = doc.char_span(start, end, alignment_mode='expand')
        require(gap is not None, 'Gap must be a token span')
        before = [t for t in doc[:gap.start] if t.text.casefold() == preposition]
        require(bool(before), 'Preposition cell sentence has no preposition before the gap')
        token, found = before[-1], []
        node = token.head
        for _ in range(3):
            if node.pos_ in {'VERB', 'AUX'}:
                governing = [node] + ([node.head] if node.dep_ == 'conj' and node.head.pos_ in {'VERB', 'AUX'} else [])
                for verb in governing:
                    found += [pairs[(lemma, preposition)] for lemma in sorted(_verb_lemmas(verb)) if (lemma, preposition) in pairs]
                break
            if node.head == node:
                break
            node = node.head
        evidence = {'preposition': preposition, 'pairs': [{'verb': p['verb'], 'preposition': p['preposition'], 'source_url': p['source_url']} for p in found]}
        return CheckResult(result='fail' if found else 'pass', reason_codes=[FIXED_GOVERNMENT] if found else [], evidence=evidence)
