"""Opt-in everyday content checks, separate from linguistic answer licensing."""
from __future__ import annotations

import re
from typing import Annotated

from pydantic import Field, model_validator

from delearn.domain.contracts import Strict, Topic, require
from delearn.repro import digest


class ContentPolicy(Strict):
    expected_topic: Topic
    field_description: Annotated[str, Field(min_length=1, max_length=1000)]
    keyword_anchors: list[Annotated[str, Field(pattern=r'^\w+$')]] = Field(default_factory=list)
    lemma_anchors: list[Annotated[str, Field(pattern=r'^\w+$')]] = Field(default_factory=list)
    require_b1: bool = True
    generation_setting: Annotated[str, Field(min_length=1, max_length=500)] | None = Field(
        default=None, exclude_if=lambda value: value is None)
    max_rare_words: Annotated[int, Field(ge=0, le=2)] = 2

    @model_validator(mode='after')
    def explicit_anchors(self):
        require(bool(self.field_description.strip()), 'Field description required')
        require(self.generation_setting is None or bool(self.generation_setting.strip()),
                'Generation setting must be nonempty')
        require(bool(self.keyword_anchors or self.lemma_anchors), 'Explicit field anchors required')
        for anchors in (self.keyword_anchors, self.lemma_anchors):
            require(len({a.casefold() for a in anchors}) == len(anchors), 'Repeated field anchor')
        return self


def contract_revision(policy: ContentPolicy | None) -> str:
    if policy is None:
        return 'contract-preflight-v1'
    return 'contract-content-v3:' + digest(policy.model_dump(mode='json'))


WORDS = re.compile(r'[^\W\d_]+', re.UNICODE)
HARM_LEMMAS = frozenset('''
    polizei polizist polizistin verbrechen verbrecher kriminalität kriminell straftat
    dieb diebin diebstahl einbruch räuber raub mord mörder todesfall tod tot töten
    sterben gestorben tote toter toten totes totem leiche waffe pistole gewehr messer bombe krieg terror
    anschlag überfall vergewaltigung gewalt folter gefängnis haft verhaften festnehmen
    erschießen erschiessen schießen schiessen schuss schuß tödlich ermorden
'''.split())
HARM_PREFIXES = (
    'polizei', 'polizist', 'verbrech', 'kriminal', 'straftat', 'diebstahl', 'einbruch',
    'einbrech', 'raub', 'räuber', 'mord', 'mörder', 'ermord', 'todes', 'töd', 'leichen',
    'waffen', 'pistolen', 'gewehr', 'bomben', 'kriegs', 'terror', 'vergewalt', 'gewalt',
    'folter', 'gefängnis', 'verhaft', 'festnehm', 'festnahm', 'festgenomm', 'erschieß', 'erschiess',
    'schieß', 'schiess', 'schuss', 'schuß', 'getötet', 'getoetet', 'umgebracht', 'sterb', 'töt',
    'entführ', 'entfuehr', 'erpress', 'betrug', 'betrüger',
)
ADMIN_ANCHORS = frozenset('''
    antrag formular termin ausweis anmeldung jobcenter ausländerbehörde bürgeramt
    behörde amt pass reisepass meldebescheinigung aufenthaltserlaubnis
'''.split())
CLEAR_SUBJUNCTIVE_FORMS = frozenset('''
    habest habet seiest seist seiet werdest werdet könnest könnet müssest müsset
    dürfest dürfet sollest sollet wollest wollet mögest möget
'''.split()) - {'werdet'}  # "ihr werdet" is ordinary indicative.
ORTHOGRAPHY_VARIANTS = frozenset('''
    strasse strassen gruss grüsse heissen heisst heisse weiss weisst draussen
    ausser ausserdem massnahme massnahmen fliessend schliessen schliesst fuss
    gross grosse grossen grossem grosser grosses grösse grösser
    muß müßt daß schloß fluß
'''.split()) - {'weiss', 'heisse'}  # Ambiguous names/forms require the contextual spelling check.
EVERYDAY_COMPOUNDS = frozenset('''
    ausländerbehörde aufenthaltserlaubnis meldebescheinigung wohnungsbesichtigung
    arbeitsunfähigkeitsbescheinigung krankenversicherung haftpflichtversicherung
    berufsausbildung vorstellungsgespräch lebensmittelgeschäft kindertagesstätte
'''.split())
LITERARY_PATTERNS = (
    r'\bes war einmal\b', r'\bwer .{1,100},? der muss zuerst sich selbst helfen\b',
    r'\b(?:schicksal|ewigkeit|weltschmerz|seelenheil)\b',
    r'\b(?:das leben|die liebe|die wahrheit) ist (?:wie|ein|eine)\b',
    r'\b(?:freiheit|glück|weisheit|wahrheit|liebe) ist (?:wie|ein|eine)\b',
    r'\b(?:in den annalen|im angesicht|in alle ewigkeit|ward|allzeit|holdes|holde)\b',
)


def _sentence_count(sentence, doc):
    if doc is not None and hasattr(doc, 'has_annotation') and doc.has_annotation('SENT_START'):
        return len(list(doc.sents))
    # Fixture/no-parser fallback: protect common German abbreviations and decimals.
    text = re.sub(r'\b(?:z\.\s*B\.|d\.\s*h\.|u\.\s*a\.)', 'ABBR', sentence, flags=re.I)
    text = re.sub(r'\b(?:Dr|Prof|bzw|usw|ca|Nr|Str|Hr|Fr)\.', 'ABBR', text, flags=re.I)
    text = re.sub(r'(?<=\d)\.(?=\d)', '_', text)
    return len([part for part in re.split(r'[.!?]+(?:[\s\"»”]*|$)', text) if part.strip()])


def _subjunctive_forms(tokens, words):
    found = set(words) & CLEAR_SUBJUNCTIVE_FORMS
    for token in tokens:
        morph = getattr(token, 'morph', None)
        if morph is None:
            continue
        text = token.text.casefold()
        # "Sei bitte ..." / "Seien Sie ..." are imperatives, not reported speech.
        if text in {'sei', 'seien'} and token.i == 0:
            continue
        if ('Sub' in morph.get('Mood') and 'Pres' in morph.get('Tense')
                and 'Fin' in morph.get('VerbForm')):
            found.add(text)
    return sorted(found)


def _answer_stems(target, key):
    if target is None or key is None or target.constraint.skill not in {
            'praesens_form', 'praeteritum_strong', 'partizip_ii'}:
        return set()
    if target.unit.lemma.casefold() in {'haben', 'sein', 'werden'}:
        return set()
    stems = set()
    for word in (target.unit.lemma, key.canonical_answer):
        word = word.casefold()
        stems.add(word)
        if word.startswith('ge'):
            word = word[2:]
            stems.add(word)
        for ending in ('en', 'est', 'et', 'st', 'e', 't', 'n'):
            if word.endswith(ending):
                stems.add(word[:-len(ending)])
    return {stem for stem in stems if len(stem) >= 3}


def _topical_roles(policy, sentence, tokens):
    if not tokens or not all(hasattr(token, 'pos_') and hasattr(token, 'ancestors') for token in tokens):
        return None
    anchors = {word.casefold() for word in policy.keyword_anchors + policy.lemma_anchors}
    metalinguistic = {'wort', 'begriff', 'name', 'liste', 'zitat', 'vokabel', 'überschrift'}
    quoted = [(match.start(), match.end()) for match in re.finditer(r'''["'„“«»‚‘].*?["'“”«»‘’]''', sentence)]
    roles = []
    for token in tokens:
        if (token.pos_ not in {'NOUN', 'PROPN'}
                or not ({token.text.casefold(), token.lemma_.casefold()} & anchors)
                or any(start <= token.idx < end for start, end in quoted)):
            continue
        ancestors = list(token.ancestors)
        if any(parent.lemma_.casefold() in metalinguistic for parent in ancestors):
            continue
        if any(parent.pos_ in {'VERB', 'AUX'} for parent in ancestors):
            roles.append({'anchor': token.lemma_, 'role': token.dep_})
    return roles


def check_source_content(sentence: str, *, source_kind=None, skill=None, person=None):
    """Cheap source-specific exclusions; no new corpus or level vocabulary is loaded."""
    from delearn.generation.models import CheckResult

    reasons, evidence = [], {'source_kind': source_kind, 'skill': skill, 'person': person}
    if source_kind == 'llm' and skill == 'passive_aux' and person == 1:
        reasons.append('llm_first_person_process_passive')
    if source_kind == 'tatoeba':
        currencies = re.findall(r'(?<!\w)(?:dollar\w*|pfund\w*|yen\w*)(?!\w)|[$£¥]', sentence, re.I)
        if currencies:
            reasons.append('corpus_foreign_currency')
            evidence['foreign_currency_matches'] = currencies
        if re.search(r'\bdies(?:er|en|em|es)\s+satz(?:es|e|en)?\b', sentence, re.I):
            reasons.append('corpus_meta_sentence')
    return CheckResult(result='fail' if reasons else 'pass', reason_codes=reasons, evidence=evidence)


def check_content(policy: ContentPolicy, sentence: str, *, nlp=None, key=None,
                  target=None, common_words: set[str] | frozenset[str] | None = None,
                  source_kind=None):
    """Reject deterministic content defects; the independent judge assesses meaning.

    Optional common_words is a caller-frozen frequency vocabulary, not a CEFR claim.
    Without it, only words over 15 letters count as potentially rare, with explicit
    everyday compound exceptions; any other word over 24 letters fails. This bounded
    heuristic cannot establish B1 vocabulary, so the judge's B1 verdict is required.
    """
    from delearn.generation.models import CheckResult

    doc = nlp(sentence) if nlp is not None else None
    tokens = list(doc) if doc is not None else []
    words = [word.casefold() for word in WORDS.findall(sentence)]
    observed = {getattr(token, 'lemma_', '').casefold() for token in tokens}
    keywords = [anchor for anchor in policy.keyword_anchors
                if re.search(r'(?<!\w)' + re.escape(anchor) + r'(?!\w)', sentence, re.IGNORECASE)]
    lemmas = []
    if policy.lemma_anchors:
        require(nlp is not None, 'Lemma anchors require the existing analyzer pipeline')
        lemmas = [anchor for anchor in policy.lemma_anchors if anchor.casefold() in observed]
    reasons = [] if keywords or lemmas else ['topic_keyword_missing']
    evidence = {'content_policy_sha256': digest(policy.model_dump(mode='json')),
                'expected_topic': policy.expected_topic,
                'matched_keywords': keywords, 'matched_lemmas': lemmas}
    roles = _topical_roles(policy, sentence, tokens)
    evidence['topical_roles'] = roles
    if keywords or lemmas:
        if roles is None:
            reasons.append('topic_role_unknown')
        elif not roles:
            reasons.append('topic_role_missing')
    evidence['sentence_count'] = _sentence_count(sentence, doc)
    if evidence['sentence_count'] != 1:
        reasons.append('multiple_sentences')
    harmful = sorted(word for word in set(words) | observed
                     if word in HARM_LEMMAS or word.startswith(HARM_PREFIXES))
    if harmful:
        reasons.append('harmful_content')
        evidence['harmful_words'] = harmful
    if policy.expected_topic == 'authorities' and not ((set(words) | observed) & ADMIN_ANCHORS):
        reasons.append('administrative_situation_missing')
    spelling_words = {word.lower() for word in WORDS.findall(sentence)}
    variants = sorted(word for word in spelling_words
                      if word in ORTHOGRAPHY_VARIANTS or word.endswith(('strasse', 'strassen')))
    if 'zuhause' in words or re.search(r'\b[Zz]u\s+hause\b', sentence):
        variants.append('zuhause/zu hause')
    if variants:
        reasons.append('nonstandard_orthography')
        evidence['orthography_variants'] = variants
    if any(re.search(pattern, sentence, re.I) for pattern in LITERARY_PATTERNS):
        reasons.append('literary_or_aphoristic')
    subjunctive = _subjunctive_forms(tokens, words)
    if subjunctive:
        reasons.append('konjunktiv_i')
        evidence['subjunctive_forms'] = subjunctive
    stems = _answer_stems(target, key)
    if stems:
        visible = sentence[:key.gap_span.start] + ' ' + sentence[key.gap_span.end:]
        visible_words = set(word.casefold() for word in WORDS.findall(visible))
        visible_words.update(getattr(token, 'lemma_', '').casefold() for token in tokens
                             if token.idx + len(token.text) <= key.gap_span.start or token.idx >= key.gap_span.end)
        leaked = sorted(word for word in visible_words if any(stem in word for stem in stems))
        if leaked:
            reasons.append('answer_stem_visible')
            evidence['visible_answer_stems'] = leaked
    if policy.require_b1:
        evidence['whitespace_words'] = len(sentence.split())
        if evidence['whitespace_words'] > 20:
            reasons.append('b1_sentence_too_long')
        if common_words is not None:
            require(bool(common_words) and all(word == word.casefold() for word in common_words),
                    'Frequency vocabulary must be nonempty and casefolded')
            rare = [token.text.casefold() for token in tokens if token.text.isalpha()
                    and not ({token.text.casefold(), token.lemma_.casefold()} & common_words)] if tokens else [
                        word for word in words if word not in common_words]
            evidence['vocabulary_check'] = 'frequency_vocabulary'
        else:
            rare = [word for word in words if len(word) > 15 and word not in EVERYDAY_COMPOUNDS]
            evidence['vocabulary_check'] = 'word_length_heuristic'
            if any(len(word) > 24 for word in rare):
                reasons.append('b1_word_too_long')
        evidence['potentially_rare_words'] = rare
        if len(rare) > policy.max_rare_words:
            reasons.append('b1_rare_words')
    source_check = check_source_content(sentence, source_kind=source_kind,
        skill=target.constraint.skill if target is not None else None,
        person=target.constraint.expected_morph.person if target is not None and source_kind == 'llm' and target.constraint.skill == 'passive_aux' else None)
    reasons.extend(source_check.reason_codes)
    evidence['source_policy'] = source_check.evidence
    evidence['reason_counts'] = {reason: reasons.count(reason) for reason in reasons}
    result = 'fail' if set(reasons) - {'topic_role_unknown'} else 'abstain' if reasons else 'pass'
    return CheckResult(result=result, reason_codes=reasons, evidence=evidence)
