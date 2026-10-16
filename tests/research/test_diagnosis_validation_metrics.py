"""Independent denominator and cluster-resampling regression controls."""
import math
import numpy as np
import pytest

from delearn.domain.contracts import SKILLS
from delearn.evaluation.records import Gold, Prediction, retain_attempted, terminal, BaselineOutput
from delearn.evaluation.metrics import (diagnosis_metrics, diagnosis_bootstrap, stage_metrics,
    acceptance_bootstrap, interval, precision_gate)


def gold(i='a',outcome='incorrect',labels=None,cluster=None,**kwargs):
    return Gold(example_id=i,cluster=cluster or i,dataset='synthetic',outcome=outcome,
                labels=['noun_gender'] if labels is None else labels,variant='corrupted' if outcome=='incorrect' else 'clean',
                task_validity='invalid' if outcome=='incorrect' else 'valid',grammaticality='unknown',grammar_strength='unknown',**kwargs)


def pred(i='a',outcome='incorrect',labels=None,method='dictionary'):
    return Prediction(example_id=i,method=method,outcome=outcome,labels=['noun_gender'] if labels is None else labels)


def test_empty_set_not_correct_outcome():
    g=[gold(outcome='correct',labels=[])]
    p=[pred(outcome='unknown',labels=[])]
    r=diagnosis_metrics(g,p,'dictionary')
    assert r['exact_accuracy']['value']==r['outcome_accuracy']['value']==0
    assert r['decisive_coverage']['value']==0 and r['selective_accuracy']['value'] is None


def test_fixed_macro_list_empty_replicate_and_present_class_zero_predictions():
    g=[gold()]; p=[pred(outcome='unknown',labels=[])]
    r=diagnosis_metrics(g,p,'dictionary')
    assert list(r['classes'])==list(SKILLS)
    assert r['macro_f1']==0 and r['classes']['noun_gender']['f1']==0
    assert r['classes']['noun_gender']['precision']['value'] is None
    assert r['classes']['prep_case']['no_support']
    summary,distributions,weights=diagnosis_bootstrap(g,{'dictionary':p},draws=40)
    assert np.all(distributions['dictionary']['macro_f1']==0)
    assert weights.shape==(40,1)


def test_abstention_control_vs_coverage():
    g=[gold(outcome='unknown',labels=[])]
    r=diagnosis_metrics(g,[pred(outcome='unknown',labels=[])],'dictionary')
    assert r['exact_accuracy']['value']==1 and r['decisive_coverage']['value']==0


def test_common_attempted_panel_failures_retained_and_multilabel_fp():
    g=[gold('a'),gold('b')]
    r=diagnosis_metrics(g,[pred(labels=['noun_gender','prep_case'])],'dictionary')
    assert r['attempted']==2 and r['invalid_output']==1
    assert r['classes']['noun_gender']['tp']==1 and r['classes']['noun_gender']['fn']==1
    assert r['classes']['prep_case']['fp']==1
    assert r['exact_accuracy']['value']==0
    assert r['outcome_accuracy']['value']==.5
    assert r['outcome_confusion']['incorrect']['invalid_output']==1
    with pytest.raises(ValueError,match='Duplicate'): retain_attempted(['a'],[pred(),pred()],'dictionary')
    with pytest.raises(ValueError,match='Unexpected'): retain_attempted(['a'],[pred('b')],'dictionary')


def test_exact_requires_status_and_full_certified_set():
    g=[gold()]
    r=diagnosis_metrics(g,[pred(labels=['noun_gender','prep_case'])],'dictionary')
    assert r['exact_accuracy']['value']==0 and r['outcome_accuracy']['value']==1


def test_shared_cluster_resamples_and_bonferroni_family_quantiles():
    g=[gold('a',cluster='one'),gold('b',cluster='one'),gold('c',cluster='two')]
    ps=[pred(i) for i in ('a','b','c')]
    summary,distributions,weights=diagnosis_bootstrap(g,{'dictionary':ps,'spacy':[p.model_copy(update={'method':'spacy'}) for p in ps]},draws=5000)
    assert np.all(weights.sum(axis=1)==2)
    assert np.all(distributions['dictionary']['macro_f1']==distributions['spacy']['macro_f1'])
    assert all(r['ci97_5']['quantiles']==[.0125,.9875] and r['ci97_5']['low']==0 for r in summary['contrasts'])


@pytest.mark.parametrize('verdict', ['abstain','error'])
def test_validation_always_abstain_or_technical_error(verdict):
    r=stage_metrics(['invalid','valid'],[verdict,verdict],[False,False])
    assert r['detection_recall']['value']==0
    assert r['invalid_admission']['value']==0
    assert r['valid_non_serving']['value']==1
    assert r['detection_precision']['value'] is None
    assert r['decisive_confusion']['denominator']==0
    assert r['accepted']['all']==0


def test_not_run_is_not_a_verdict():
    with pytest.raises(ValueError,match='not_run'): stage_metrics(['invalid'],['not_run'],[False])


def test_axis_denominators_and_unknown_gold_bounds():
    r=stage_metrics(['valid','invalid','unknown','invalid'],['pass','fail','pass','abstain'],[True,False,True,False])
    assert r['detection_recall']['value']==.5
    assert r['accepted']==dict(all=2,valid=1,invalid=0,unknown=1)
    assert r['known_valid_fraction']['value']==.5
    assert r['labeled_subset_precision']['value']==1
    assert r['precision_bounds']==[.5,1]
    assert r['residual_bounds']==[0,.5]
    assert r['decisive_confusion']['denominator']==2


def test_all_unknown_has_no_labeled_precision():
    r=stage_metrics(['unknown'],['pass'],[True])
    assert r['labeled_subset_precision']['value'] is None
    assert r['precision_bounds']==r['residual_bounds']==[0,1]


def test_zero_acceptance_ratio_undefined_no_silent_invalid_draw_drop():
    g=[gold('a'),gold('b',outcome='correct',labels=[])]
    report,dist=acceptance_bootstrap(g,{'none':[False,False],'sparse':[True,False]},'task_validity',draws=5000)
    assert report['methods']['none']['known_valid_fraction']['low'] is None
    assert report['methods']['none']['known_valid_fraction']['undefined_draws']==5000
    assert report['methods']['sparse']['observed_invalid_fraction']['undefined_draws']>0
    assert report['methods']['sparse']['observed_invalid_fraction']['low'] is None
    assert interval([1.,np.nan,1.])['undefined_fraction']==1/3


def test_corpus_silver_is_not_independent_valid_grammar():
    g=[gold('a',outcome='correct',labels=[]).model_copy(update={'grammaticality':'valid','grammar_strength':'corpus_silver'})]
    report,_=acceptance_bootstrap(g,{'pass':[True]},'grammaticality',draws=20)
    assert report['methods']['pass']['valid_non_serving']['low'] is None


def test_precision_gate_post_selection_and_correlated_variants():
    assert precision_gate(59,0,independent_units=True)['supported']
    assert not precision_gate(58,0,independent_units=True)['supported']
    assert precision_gate(0,4,independent_units=True)['lower_bound']==0
    r=precision_gate(10000,0)
    assert r['lower_bound'] is None and not r['supported']
    assert 'post_selection' in r['status']


def test_primitive_features_not_invented_and_single_class_balance_undefined():
    g=[gold(feature_violations={'gender':True})]
    r=diagnosis_metrics(g,[pred()],'dictionary')
    assert r['features']['gender']['balanced_accuracy'] is None
    assert diagnosis_metrics([gold()],[pred()],'dictionary')['features']=={}


@pytest.mark.parametrize('body',[
    dict(outcome='correct',violated_skills=['noun_gender'],task_compatibility='compatible',grammaticality='valid',reason=''),
    dict(outcome='incorrect',violated_skills=[],task_compatibility='incompatible',grammaticality='invalid',reason=''),
    dict(outcome='unknown',violated_skills=[],task_compatibility='compatible',grammaticality='undetermined',reason=''),
])
def test_contract_incompatible_baseline_outputs_invalid(body):
    with pytest.raises(ValueError): BaselineOutput.model_validate(body)
