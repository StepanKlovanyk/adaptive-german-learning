"""Independent arithmetic audit of saved diagnosis rows (no primary scorer import)."""
from __future__ import annotations

import json
from decimal import Decimal
from collections import defaultdict
from pathlib import Path
import polars as pl

from delearn.domain.contracts import SKILLS, require
from .io import verify_artifacts


def recompute(path: Path):
    verify_artifacts(path)
    rows=pl.read_parquet(path/'scored.parquet').to_dicts()
    reports=json.loads((path/'metrics.json').read_text(encoding='utf8'))
    primary=reports['full']['methods']
    common=reports.get('llm_common',{}).get('methods',{})
    grouped=defaultdict(list)
    for row in rows: grouped[row['method']].append((json.loads(row['gold']),json.loads(row['prediction'])))
    comparisons={}
    for method,pairs in grouped.items():
        fixed=('article_case','verb_form','auxiliary') if pairs[0][0]['dataset']=='merlin' else SKILLS
        # Intentionally separate, explicit group mapping and set arithmetic.
        mapping={'noun_gender':'article_case','prep_case':'article_case','perfekt_aux':'auxiliary','passive_aux':'auxiliary',
                 'partizip_ii':'verb_form','praeteritum_strong':'verb_form','praesens_form':'verb_form'}
        states=('correct','incorrect','ambiguous','unknown','invalid_output')
        confusion={s:{t:0 for t in states} for s in states}
        tp={c:0 for c in fixed}; fp=tp.copy(); fn=tp.copy()
        exact=outcome=decisive=selective=invalid=explained=errors=0
        for gold,pred in pairs:
            truth=set(gold['labels'])
            guessed=set(pred['labels'])
            if gold['dataset']=='merlin': guessed={mapping[v] for v in guessed}
            same=gold['outcome']==pred['outcome'] and truth==guessed
            decided=pred['outcome'] in ('correct','incorrect') and pred['parse_status']=='valid'
            confusion[gold['outcome']][pred['outcome']]+=1
            exact+=same; outcome+=gold['outcome']==pred['outcome']; decisive+=decided; selective+=decided and same
            invalid+=pred['outcome']=='invalid_output'
            errors+=gold['outcome']=='incorrect'; explained+=gold['outcome']=='incorrect' and pred['outcome']=='correct'
            for c in fixed:
                if c in truth and c in guessed: tp[c]+=1
                elif c in truth: fn[c]+=1
                elif c in guessed: fp[c]+=1
        n=len(pairs)
        per_class={c:{'tp':tp[c],'fp':fp[c],'fn':fn[c], 'precision':tp[c]/(tp[c]+fp[c]) if tp[c]+fp[c] else None,
                      'recall':tp[c]/(tp[c]+fn[c]) if tp[c]+fn[c] else None,
                      'f1':2*tp[c]/(2*tp[c]+fp[c]+fn[c]) if 2*tp[c]+fp[c]+fn[c] else 0.} for c in fixed}
        result={'attempted':n,'macro_f1':sum(v['f1'] for v in per_class.values())/len(fixed),
                'exact_accuracy':exact/n,'outcome_accuracy':outcome/n,'decisive_coverage':decisive/n,
                'selective_accuracy':selective/decisive if decisive else None,
                'invalid_output':invalid, 'explained_away_rate':explained/errors if errors else None,
                'classes':per_class,'outcome_confusion':confusion}
        expected=primary[method] if method in primary else common[method]
        for key,value in result.items():
            if key=='classes':
                for c,values in value.items():
                    for metric,x in values.items():
                        y=expected['classes'][c][metric]
                        if isinstance(y,dict): y=y['value']
                        require(x==y,'Independent per-class metric differs')
            else:
                y=expected[key]
                if isinstance(y,dict) and 'value' in y: y=y['value']
                require(value==y,'Independent diagnosis metric/confusion differs: '+key)
        comparisons[method]=result
    require(set(grouped)==set(primary)|set(common),'Missing method in independent scored rows')
    return {'status':'exact_agreement','methods':comparisons,'source':'saved_scored_rows','primary_scorer_imported':False,
            'cost':recompute_cost(path)}


def recompute_cost(path: Path):
    calls=path/'llm_calls.parquet'
    if not calls.exists(): return {'status':'not_applicable','reason':'no_physical_attempts'}
    known=Decimal(0); unresolved=0; nonmetered=0; fixture_equivalent=Decimal(0)
    for record in pl.read_parquet(calls).to_dicts():
        raw=record.get('raw_provider_usage')
        raw=json.loads(raw) if isinstance(raw,str) else raw
        components=record.get('billed_components') or []
        components=json.loads(components) if isinstance(components,str) else components
        full=[c for c in components if c['category'].startswith('input_')]
        if raw and full:
            require(sum(c['token_quantity'] for c in full)==raw['prompt_tokens'],'Billed input partition differs from raw usage')
            output=[c for c in components if c['category']=='output_total']
            require(sum(c['token_quantity'] for c in output)==raw['completion_tokens'],'Billed output differs from raw usage')
            reason=(raw.get('completion_tokens_details') or {}).get('reasoning_tokens',0)
            require(reason<=raw['completion_tokens'],'Reasoning is not an extra output quantity')
        amount=sum((Decimal(c['token_quantity'])*Decimal(c['unit_price_decimal'])/Decimal(1_000_000) for c in components),Decimal(0))
        if record.get('source')=='fixture':
            equivalent=record.get('fixture_equivalent_usd')
            if equivalent is not None:
                require(amount==Decimal(equivalent),'Fixture equivalent accrual differs from typed billing'); fixture_equivalent+=amount
            require(record.get('accrued_usd')=='0','Fixture must have no new metered charge')
        elif record.get('billing_kind') in {'included_plan','local'}:
            nonmetered+=1
            require(record.get('accrued_usd') is None,'Nonmetered marginal USD must remain null')
        elif record.get('accrued_usd') is None: unresolved+=1
        else:
            require(amount==Decimal(record['accrued_usd']),'Independent typed accrual differs'); known+=amount
    return {'status':'exact_agreement','known_metered_usd':str(known),'unresolved_attempts':unresolved,
            'fixture_equivalent_usd_not_spend':str(fixture_equivalent),'nonmetered_attempts_with_null_cash':nonmetered}
