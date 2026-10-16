"""Real local LanguageTool development measurement and immutable saved-response replay."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

from delearn.domain.contracts import require
from delearn.generation.checks import LanguageToolCheck, RulePolicy
from delearn.generation.models import CheckResult
from delearn.repro import digest, save_json, sha256
from .adapters import Resources, prepare
from .io import Artifacts, check_gold_path, read_gold, read_inputs, verify_artifacts
from .metrics import stage_metrics
from .runner import PROTOCOL, stage_row
from .uncertainty import stage_intervals


def run(data: Path, resources_path: Path, policy_path: Path, gold_path: Path, out: Path, *, base_url=None, from_run=None, draws=5000):
    """No test option, no LLM client; every development candidate is retained."""
    require((base_url is None)!=(from_run is None),'Choose exactly one real local endpoint or saved response run')
    check_gold_path(gold_path)
    items,source=read_inputs(data)
    resources=Resources.model_validate_json(resources_path.read_text(encoding='utf8'))
    config=json.loads(policy_path.read_text(encoding='utf8'))
    policy=RulePolicy(**{k:frozenset(v) if k!='server_version' else v for k,v in config.items()})
    saved={}
    if from_run is not None:
        previous=verify_artifacts(from_run)
        require(previous['experiment']=='languagetool_development' and previous['source']==source,'Response replay differs from development source')
        saved=json.loads((from_run/'responses.json').read_text(encoding='utf8'))
    artifacts=Artifacts(out,'languagetool_development',source,{'policy':config,'policy_sha256':policy.revision,
        'resources_sha256':sha256(resources_path),'gold_sha256':sha256(gold_path),
        'response_source':'saved_real_endpoint_responses' if from_run else 'live_local_endpoint',
        'replay_index_sha256':sha256(from_run/'artifact_index.json') if from_run else None,
        'draws':draws,'seed':424242},PROTOCOL)
    responses={}; requests=[]; stages=[]
    live=LanguageToolCheck(policy,base_url or 'http://127.0.0.1:8081')
    def transport(fields):
        key=digest(fields)
        started=time.perf_counter_ns()
        try:
            if from_run is not None:
                require(key in saved and saved[key]['input_sha256']==key,'Missing or changed development response')
                body=saved[key]['response']
            else:
                body=live._request(fields['text'])
            responses[key]={'input_sha256':key,'response':body}
            return body
        finally:
            requests.append({'input_sha256':key,'latency_ms':(time.perf_counter_ns()-started)/1e6,
                             'source':'replay' if from_run else 'live_local'})
    checker=LanguageToolCheck(policy,base_url or 'http://127.0.0.1:8081',transport=transport)
    for item in items:
        start=time.perf_counter_ns(); executed=False
        try:
            key,_,target=prepare(item,resources)
            executed=True
            result=checker.evaluate(target,key,candidate_sentence=item.candidate_sentence,candidate_span=item.candidate_span)
        except Exception as exc:
            result=CheckResult(result='error',reason_codes=['technical_'+type(exc).__name__])
        stages.append(stage_row(item,'shadow','languagetool',result,(time.perf_counter_ns()-start)/1e6,executed=executed))
    artifacts.rows('stage_results.parquet',stages)
    save_json(out/'responses.json',responses); save_json(out/'requests.json',requests)
    # Freeze all blind endpoint decisions before opening development gold.
    gold=read_gold(gold_path,[i.example_id for i in items])
    indexed={g.example_id:g for g in gold}
    artifacts.rows('scored_stages.parquet',[{'example_id':s.example_id,'stage_result':s.model_dump(mode='json'),
        'gold':indexed[s.example_id].model_dump(mode='json')} for s in stages])
    rows=[]
    for axis in ('task_validity','grammaticality'):
        strata=['all'] if axis=='task_validity' else ['independent_primary']+sorted({g.grammar_strength for g in gold})
        for strength in strata:
            pairs=[(g,s) for g,s in zip(gold,stages,strict=True) if strength in {'all','independent_primary'} or g.grammar_strength==strength]
            labels=[('unknown' if strength=='independent_primary' and g.grammar_strength=='corpus_silver' else getattr(g,axis)) for g,_ in pairs]
            result=stage_metrics(labels,[s.task_verdict if axis=='task_validity' else s.grammar_verdict for _,s in pairs],[s.verdict=='pass' for _,s in pairs])
            # Primary unknown remapping has no matching legacy bootstrap selector;
            # do not present a differently conditioned interval as its interval.
            if strength!='independent_primary':
                result['uncertainty']=stage_intervals(gold,stages,axis,'local_task_constraint' if axis=='task_validity' else strength,draws=draws)
            rows.append({'axis':axis,'strength':strength,'metrics':result})
    rules=Counter()
    for stage in stages:
        g=indexed[stage.example_id]
        for match in stage.evidence.get('matches',[]):
            rules[(match['rule'],match['category'],g.task_validity,g.grammaticality,g.grammar_strength)]+=1
    rule_rows=[{'rule':r,'category':c,'task_validity':t,'grammaticality':g,'grammar_strength':s,'matches':n} for (r,c,t,g,s),n in sorted(rules.items())]
    metrics={'attempted':len(items),'outcomes':dict(Counter(s.verdict for s in stages)),'policy_sha256':policy.revision,
             'server_version':policy.server_version,'stages':rows,'scientific_evidence':False,'development_only':True}
    artifacts.table('languagetool_development',rows); artifacts.table('languagetool_rule_matches',rule_rows)
    artifacts.finish(metrics,{'scientific_evidence':False,'development_only':True,
        'limitations':['Policy selection and all estimates use development only, not independent scientific evidence.',
                      'A stage pass is not a gold certificate; corpus-silver grammar is unknown in the independent primary population.',
                      'Replay latency is not measured server latency. Rule match counts are not candidate counts.']})
    return metrics
