"""Production linguistic adapters: conservative local checks, never always-pass."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass

from delearn.diagnosis.articles import ARTICLE_LEMMA_ID
from delearn.domain.contracts import AnswerKey, require
from delearn.generation.models import CheckResult, Target
from delearn.repro import digest

FEATURES = {'case': 'Case', 'gender': 'Gender', 'number': 'Number', 'person': 'Person',
            'tense': 'Tense', 'mood': 'Mood', 'verb_form': 'VerbForm'}


class SpacyAnalyzer:
    revision = 'spacy-de-core-news-md-3.8.0-local-v4'

    def __init__(self, nlp=None):
        if nlp is None:
            import spacy
            nlp = spacy.load('de_core_news_md')
        require(nlp.meta.get('version') == '3.8.0' and nlp.meta.get('lang') == 'de', 'Analyzer model must be pinned German 3.8.0')
        require({'parser', 'morphologizer', 'lemmatizer'} <= set(nlp.pipe_names), 'Required analyzer components missing')
        self.nlp = nlp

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
            # Explicit particle annotation is required; never guess a missing prefix.
            particle = target.fixed_argument_facts.get('separable_particle')
            if particle:
                particles = [t for t in token.children if t.dep_ == 'svp' and t.text == particle]
                if len(particles) != 1:
                    return CheckResult(result='abstain', reason_codes=['separable_particle_unconfirmed'])
                if lemma not in lemmas:
                    lemma = particle + lemma
            row = {'surface': surface, 'lemma': lemma, 'pos': token.pos_, 'morph': token.morph.to_dict(), 'dep': token.dep_}
            evidence.append(row)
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
