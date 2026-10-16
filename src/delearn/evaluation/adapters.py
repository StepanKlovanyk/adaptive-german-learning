"""Production diagnosis/cascade boundaries and a genuinely tag-only baseline."""
from __future__ import annotations

import gzip
import json
import unicodedata
from pathlib import Path
from urllib.parse import quote
from pydantic import Field

from delearn.domain.contracts import Strict, FormCell, Morph, Constraint, UnitRef, SourceRef, require
from delearn.diagnosis.articles import article_cells, ARTICLE_LEMMA_ID
from delearn.diagnosis.resources import FrozenLexicon, SlotLicense, EnumerationCertificate
from delearn.diagnosis.keys import build_key
from delearn.domain.normalization import DEFAULT_POLICY, NormalizationPolicy, normalize_answer
from delearn.diagnosis.engine import diagnose_text
from delearn.generation.models import Target, CheckResult
from delearn.generation.checks import FEATURES
from delearn.linguistics.paradigms import canonical_features
from delearn.repro import digest, sha256, save_json
from .records import Prediction, accepted_answers, safe_facts


class Resources(Strict):
    manifest_sha256: str
    cells: list[FormCell]
    enumeration: list[EnumerationCertificate] = Field(default_factory=list)
    note: str


def import_cells(raw: Path, inputs, out: Path):
    """Project source cells without any evaluator labels or corpus certificates.

    Observed Kaikki inventories stay partial. Only the finite authored article
    table has an explicit enumeration certificate. No dictionary absence oracle.
    """
    wanted = {i.lemma_id.split(':',2)[2] for i in inputs} | {'haben','sein','werden'}
    particles={lemma:set() for lemma in wanted}
    for item in inputs:
        facts={f.name:f.value for f in item.fixed_context_facts}
        particle=facts.get('particle_surface'); base=facts.get('inflection_base_lemma')
        lemma=item.lemma_id.split(':',2)[2]
        if particle and base and lemma==particle+base and facts.get('particle_dependency')=='svp': particles[lemma].add(particle)
    raw_hash = sha256(raw)
    cells = article_cells()
    pronouns = {'ich': (1,'Sing'), 'du': (2,'Sing'), 'er': (3,'Sing'), 'es': (3,'Sing'),
                'wir': (1,'Plur'), 'ihr': (2,'Plur')}
    valid = {k:set(v) for k,v in {'case':['Nom','Acc','Dat','Gen'], 'number':['Sing','Plur'],
             'gender':['Masc','Fem','Neut'], 'tense':['Pres','Past'], 'mood':['Ind','Sub','Imp'],
             'verb_form':['Fin','Inf','Part']}.items()}
    with gzip.open(raw,'rt',encoding='utf8') as stream:
        for line_number,line in enumerate(stream,1):
            record = json.loads(line)
            if record.get('lang_code') != 'de' or record.get('pos') != 'verb' or record.get('word') not in wanted: continue
            lemma = record['word']
            for index, form in enumerate(record.get('forms',[])):
                surface = form.get('form','')
                tags = set(form.get('tags',[]))
                if tags & {'processual-passive','statal-passive'}: continue
                features = canonical_features(list(tags))
                parts=surface.split(' ')
                # The explicit finite Flexion export prefixes an agreeing pronoun.
                # Strip that source wrapper only, never analytical multiword forms.
                if len(parts) in {2,3} and parts[0] in {'ich','du','er/sie/es','wir','ihr','sie','Sie'} and form.get('source','').startswith('Flexion:') and 'person' in features:
                    parts=parts[1:]; surface=' '.join(parts)
                separated=False
                if len(parts)==2 and parts[1] in particles[lemma]:
                    finite=('person' in features or bool(form.get('pronouns')) and bool(tags & {'present','past'}))
                    nonfinite=bool(tags & {'infinitive','participle','participle-1','participle-2','gerund'}) or features.get('verb_form') in {'Infinitive','ParticipleII','Inf','Part'}
                    if finite and not nonfinite and parts[0].isalpha(): surface=parts[0]; separated=True
                if not surface.isalpha(): continue
                translated = {'Subj':'Sub','ParticipleII':'Part','Infinitive':'Inf'}
                values = {k:translated.get(v,v) for k,v in features.items() if isinstance(v,str) and k in valid and translated.get(v,v) in valid[k]}
                if 'subjunctive-i' in tags or 'subjunctive-ii' in tags: values['mood'] = 'Sub'
                if 'person' in features and isinstance(features['person'],str): values['person'] = int(features['person'])
                ps = {pronouns[p] for p in form.get('pronouns',[]) if p in pronouns}
                if len(ps) == 1:
                    person, number = next(iter(ps)); values.setdefault('person',person); values.setdefault('number',number)
                if 'participle' in tags and 'perfect' in tags: values['verb_form'] = 'Part'; values.pop('tense',None)
                if 'participle-2' in tags: values['verb_form'] = 'Part'; values.pop('tense',None)
                if 'person' in values or values.get('mood') in {'Ind','Sub','Imp'}: values.setdefault('verb_form','Fin')
                # Overview present/past + pronouns denotes indicative; subjunctive
                # entries are explicit and never become indicative by this rule.
                if ps and tags & {'present','past'} and not tags & {'subjunctive-i','subjunctive-ii','subjunctive','imperative'}: values.setdefault('mood','Ind')
                if not values: continue
                if separated: values['separable']=True
                src = SourceRef(dataset='kaikki-de',release='supplied-compressed-bytes',record_id=f'{line_number}:{index}',
                        artifact_sha256=raw_hash, license_id='CC-BY-SA-4.0',attribution='German Wiktionary contributors via Kaikki',uri='https://de.wiktionary.org/wiki/'+quote(lemma))
                for pos in (['VERB','AUX'] if lemma in {'haben','sein','werden'} else ['VERB']):
                    extra = {'auxiliary':lemma} if pos == 'AUX' else {}
                    cells.append(FormCell(cell_id=f'raw.{line_number}.{index}.{pos.lower()}.v1',lemma_id='de:'+pos+':'+lemma,
                                          surface=unicodedata.normalize('NFC',surface),morph=Morph(pos=pos,**values,**extra),sources=[src],coverage='partial'))
    manifest = digest({'raw_sha256':raw_hash,'adapter':'source-projection-v2-explicit-separated-heads','cells':[c.model_dump(mode='json') for c in cells]})
    lexicon = FrozenLexicon(cells,manifest)
    enumeration = [EnumerationCertificate(scope_lemma_ids=[ARTICLE_LEMMA_ID], construction=c,
        resource_manifest_sha256=manifest,cells_sha256=lexicon.inventory_hash([ARTICLE_LEMMA_ID]),
        sources=cells[0].sources,rationale='Finite definite-article table including singular and plural syncretism') for c in ('nominal','prepositional')]
    result = Resources(manifest_sha256=manifest,cells=cells,enumeration=enumeration,note='Raw verb inventories are partial; context tuples are supplied blind task facts, not independently adjudicated sentence grammar.')
    save_json(out,result.model_dump(mode='json'))
    return result


def assessed_specs(item):
    """Map all applicable expected comparisons, not a gold focus supplied by data."""
    m = item.expected_form; facts = {f.name:f.value for f in item.fixed_context_facts}
    if m.pos == 'DET':
        if m.gender is not None: yield 'noun_gender','noun_gender',['gender']
        if m.case is not None and 'preposition' in facts: yield 'prep_case','governed_case',['case']
    elif m.pos == 'AUX' and m.auxiliary is not None:
        if item.required_construction == 'process_passive':
            yield 'passive_aux','process_passive_auxiliary',[f for f in ('auxiliary','person','number') if getattr(m,f) is not None]
        else:
            yield 'perfekt_aux','perfect_auxiliary',['auxiliary']
            fs = [f for f in ('person','number','tense','mood') if getattr(m,f) is not None]
            if fs: yield 'praesens_form','paradigm_cell',fs
    elif m.verb_form == 'Part': yield 'partizip_ii','paradigm_cell',['verb_form','licensed_form']
    elif m.tense == 'Past': yield 'praeteritum_strong','paradigm_cell',[f for f in ('tense','person','number','mood','verb_form') if getattr(m,f) is not None]+['licensed_form']
    else: yield 'praesens_form','paradigm_cell',[f for f in ('person','number','tense','mood','verb_form') if getattr(m,f) is not None]+['licensed_form']


def prepare(item, resources: Resources):
    m = item.expected_form
    if m.pos == 'DET': scope = [ARTICLE_LEMMA_ID]
    elif m.pos == 'AUX': scope = ['de:AUX:'+v for v in ('haben','sein','werden')]
    else: scope = [item.lemma_id]
    cells = [c for c in resources.cells if c.lemma_id in scope]
    normalization=DEFAULT_POLICY
    if m.pos=='DET' and item.key_span.start==0 and item.key_surface[:1].isupper():
        normalization=NormalizationPolicy(policy_id='sentence_initial_article_explicit_alias_v1',
            surface_aliases={c.surface:c.surface[:1].upper()+c.surface[1:] for c in cells})
    answers=accepted_answers(item)
    expected = [c for c in cells if normalize_answer(c.surface,normalization)[0] in answers and all(v is None or getattr(c.morph,k) == v for k,v in m.model_dump().items())]
    require(bool(expected) and {normalize_answer(c.surface,normalization)[0] for c in expected}==set(answers), 'No sourced dictionary cell matches the supplied joint key tuple')
    particle=None
    if any(c.morph.separable is True for c in expected):
        facts={f.name:f.value for f in item.fixed_context_facts}
        particle=facts.get('particle_surface'); base=facts.get('inflection_base_lemma')
        require(bool(particle) and bool(base) and item.lemma_id.split(':',2)[2]==particle+base and facts.get('particle_dependency')=='svp',
                'Separated source head requires explicit full-lemma/particle context')
        encoded=facts.get('particle_span','').split(':')
        require(len(encoded)==2 and all(p.isdigit() for p in encoded),'Explicit particle span required')
        start,end=map(int,encoded)
        require(0<=start<end<=len(item.canonical_sentence) and item.canonical_sentence[start:end]==particle and
                (end<=item.key_span.start or start>=item.key_span.end),'Particle span differs or overlaps key')
        delta=(item.candidate_span.end-item.candidate_span.start)-(item.key_span.end-item.key_span.start)
        shifted=start+delta if start>=item.key_span.end else start
        require(item.candidate_sentence[shifted:shifted+len(particle)]==particle,'Candidate particle context changed')
    canonical=next(c for c in expected if normalize_answer(c.surface,normalization)[0]==item.key_surface)
    masked = item.canonical_sentence[:item.key_span.start]+'{gap}'+item.canonical_sentence[item.key_span.end:]
    context_hash=digest({'masked_sentence':masked,'expected':m.model_dump(mode='json'),'facts':safe_facts(item),'answers':answers})
    context_source=SourceRef(dataset='supplied-blind-task-contract',release='task-facts-v1',record_id=context_hash,
        artifact_sha256=context_hash,license_id='task-facts-not-redistributed',
        attribution='Supplied blind task construction facts; not whole-sentence grammatical certification.',uri='urn:delearn:blind-task-facts')
    constraints, licenses = [], []
    for skill,kind,features in assessed_specs(item):
        cid = digest([masked,skill,item.expected_form.model_dump(mode='json'),item.lemma_id])
        kwargs = {'government_rule_id':cid} if kind == 'governed_case' else {'auxiliary_license_id':cid} if kind in {'perfect_auxiliary','process_passive_auxiliary'} else {}
        if m.pos=='DET':
            kwargs.update(hard_context_morph=Morph(pos='DET',number=m.number,case=m.case if item.required_construction=='nominal' else None),
                          hard_context_source_ids=[context_hash])
        constraints.append(Constraint(constraint_id=cid,skill=skill,kind=kind,target_lemma_id=item.lemma_id,lookup_lemma_ids=scope,
            assessed_feature_names=features,expected_cells=[c.cell_id for c in expected],expected_morph=m,fixed_context_spans=[],
            construction=item.required_construction,evidence_sources=[context_source]+expected[0].sources,**kwargs))
        licenses.append(SlotLicense(license_id=cid,target_lemma_id=item.lemma_id,construction=item.required_construction,
                        lookup_lemma_ids=scope,expected_morph=m,context_sha256=digest(masked),sources=[context_source]))
    require(bool(constraints), 'No supported assessment')
    enum = [e for e in resources.enumeration if set(e.scope_lemma_ids) == set(scope) and e.construction == item.required_construction]
    lexicon = FrozenLexicon(cells,resources.manifest_sha256,licenses=licenses,enumeration=enum)
    host_pos = item.lemma_id.split(':')[1]
    unit = UnitRef(unit_id=item.lemma_id+'|evaluation.slot.v1',lemma_id=item.lemma_id,lemma=item.lemma_id.split(':',2)[2],form_id='evaluation.slot.v1',form=Morph(pos=host_pos))
    key = build_key(key_id=item.example_id,exercise_id=item.example_id,revision=1,sentence_with_marker=masked,
                    canonical_cell_id=canonical.cell_id,accepted_cell_ids=[c.cell_id for c in expected],target_unit=unit,constraints=constraints,lexicon=lexicon,normalization=normalization)
    # Cascade's initial one-target contract uses one applicable constraint. The
    # diagnosis receives every applicable comparison above, not a copied focus.
    c = constraints[-1] if item.required_construction == 'prepositional' else constraints[0]
    facts = {f.name:f.value for f in item.fixed_context_facts if f.name in {'subject','preposition'}}
    if particle is not None: facts['separable_particle']=particle
    if c.auxiliary_license_id: facts['auxiliary'] = m.auxiliary
    if m.verb_form == 'Part':
        facts['auxiliary'] = next((f.value for f in item.fixed_context_facts if f.name == 'perfect_auxiliary'), '')
    projected_cells=[cell.model_copy(update={'surface':normalize_answer(cell.surface,normalization)[0]}) for cell in expected]
    target = Target(target_id=item.example_id,unit=unit,constraint=c,cells=projected_cells,required_surface=item.key_surface,
                    dictionary_manifest_sha256=resources.manifest_sha256,fixed_argument_facts=facts)
    return key, lexicon, target


def dictionary_prediction(item, resources):
    key,lexicon,_ = prepare(item,resources)
    result = diagnose_text(key,item.candidate_surface,lexicon,answer_id=item.example_id)
    return Prediction(example_id=item.example_id,method='dictionary',outcome=result.outcome if result.outcome != 'invalid_item' else 'invalid_output',
                      labels=result.certain_skills, features=result.certain_features,
                      terminal_reason='invalid_item' if result.outcome == 'invalid_item' else None,
                      raw_output_ref=digest(result.model_dump(mode='json'))), result.model_dump(mode='json')


class SpacyBaseline:
    def __init__(self,nlp=None):
        if nlp is None:
            import spacy
            nlp=spacy.load('de_core_news_md')
        require(nlp.meta.get('version') == '3.8.0' and nlp.meta.get('lang') == 'de', 'Pinned German baseline required')
        self.nlp=nlp

    def __call__(self,item):
        doc=self.nlp(item.candidate_sentence)
        span=doc.char_span(item.candidate_span.start,item.candidate_span.end,alignment_mode='strict')
        if span is None or len(span)!=1:
            return Prediction(example_id=item.example_id,method='spacy',outcome='unknown'), {'reason':'unaligned_span'}
        t=span[0]; labels=set(); features=set(); missing=False
        expected_lemma=item.expected_form.auxiliary if item.expected_form.pos=='AUX' else item.lemma_id.split(':',2)[2]
        for skill,_,names in assessed_specs(item):
            for name in names:
                if name in {'licensed_form','auxiliary'}: continue
                value=getattr(item.expected_form,name)
                observed=t.morph.get(FEATURES.get(name,name))
                if not observed: missing=True
                elif str(value) not in observed: labels.add(skill); features.add(name)
            if 'auxiliary' in names and t.lemma_ in {'haben','sein','werden'} and t.lemma_ != item.expected_form.auxiliary:
                labels.add(skill); features.add('auxiliary')
        if labels: outcome='incorrect'
        elif missing or (item.expected_form.pos != 'DET' and t.lemma_ != expected_lemma): outcome='unknown'
        else: outcome='correct'
        raw={'lemma':t.lemma_,'pos':t.pos_,'morph':t.morph.to_dict(),'dependency':t.dep_}
        return Prediction(example_id=item.example_id,method='spacy',outcome=outcome,labels=sorted(labels),features=sorted(features)),raw


def copy_heuristic(item):
    # Deliberately bad sanity diagnostic: always repeats a focus implied by task.
    skill=next(assessed_specs(item))[0]
    return Prediction(example_id=item.example_id,method='task_label_copy',outcome='incorrect',labels=[skill])
