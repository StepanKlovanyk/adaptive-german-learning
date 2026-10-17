"""Source projection and no-label-leak boundaries on authored export records."""
import gzip
import json

from delearn.domain.contracts import Morph, Span
from delearn.evaluation.adapters import import_cells, prepare, dictionary_prediction
from delearn.evaluation.records import safe_facts, baseline_input
from delearn.evaluation.transport import prompt
from delearn.evaluation_data.records import ModelInput, Fact
from tests.research.test_evaluation_transport import item


def test_source_projection_finite_pronoun_wrapper_not_analytical_phrase(tmp_path):
    data=tmp_path/'source.jsonl.gz'
    source={'word':'haben','pos':'verb','lang_code':'de','forms':[
        {'form':'ihr habt','tags':['second-person','plural','present','indicative','active'],'source':'Flexion:haben'},
        {'form':'ich hätte','tags':['first-person','singular','past','subjunctive-ii','active'],'source':'Flexion:haben'},
        {'form':'ihr habt gehabt','tags':['second-person','plural','perfect','indicative'],'source':'Flexion:haben'},
        {'form':'habt!','tags':['second-person','plural','imperative'],'source':'Flexion:haben'}]}
    with gzip.open(data,'wt',encoding='utf8') as stream: stream.write(json.dumps(source)+'\n')
    resources=import_cells(data,[item()],tmp_path/'resources.json')
    cells=[c for c in resources.cells if c.lemma_id=='de:AUX:haben']
    assert {c.surface for c in cells}=={'habt','hätte'}
    assert next(c for c in cells if c.surface=='habt').morph==Morph(pos='AUX',person=2,number='Plur',tense='Pres',mood='Ind',verb_form='Fin',auxiliary='haben')
    assert all(c.coverage=='partial' and c.sources[0].record_id.startswith('1:') for c in cells)
    assert next(c for c in cells if c.surface=='hätte').morph.mood=='Sub'


def test_sentence_initial_articles_have_explicit_contract_alias_only(tmp_path):
    data=tmp_path/'source.jsonl.gz'
    with gzip.open(data,'wt',encoding='utf8') as stream: stream.write('{}\n')
    i=ModelInput(example_id='nominal',canonical_sentence='Der Mann wartet.',candidate_sentence='Die Mann wartet.',
        key_span=Span(start=0,end=3),candidate_span=Span(start=0,end=3),key_surface='Der',candidate_surface='Die',lemma_id='de:NOUN:Mann',
        required_construction='nominal',expected_form=Morph(pos='DET',case='Nom',gender='Masc',number='Sing'),fixed_context_facts=[])
    resources=import_cells(data,[i],tmp_path/'resources.json')
    key,lexicon,target=prepare(i,resources)
    assert key.canonical_sentence==i.canonical_sentence and key.normalization_policy.surface_aliases['der']=='Der'
    assert target.required_surface=='Der'
    p,_=dictionary_prediction(i,resources)
    assert p.outcome=='incorrect' and p.labels==['noun_gender']
    assert key.normalization_policy.surface_aliases.get('DER') is None


def test_focus_bookkeeping_removed_from_all_llm_inputs():
    i=item().model_copy(update={'fixed_context_facts':[
        Fact(name='skill_scope',value='hidden_focus',source='builder'),
        Fact(name='subject',value='du',source='context')]})
    assert safe_facts(i)=={'subject':'du'}
    assert baseline_input(i)['fixed_argument_facts']=={'subject':'du'}
    for component in ('diagnosis_baseline','judge'):
        text,_=prompt(component,i)
        assert 'hidden_focus' not in text and 'skill_scope' not in text
