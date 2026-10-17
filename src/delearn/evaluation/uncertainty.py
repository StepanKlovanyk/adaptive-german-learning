"""Standalone-stage cluster ratio uncertainty on original candidate clusters."""
from __future__ import annotations
import numpy as np
from .metrics import cluster_weights, interval


def stage_intervals(gold,rows,axis,strength,*,draws=5000,seed=424242):
    clusters,weights=cluster_weights(gold,draws,seed)
    index={c:i for i,c in enumerate(clusters)}
    # fail-invalid, fail-valid, invalid, valid, arrived, pass, error, abstain
    counts=np.zeros((len(clusters),8),dtype=np.int64)
    for g,s in zip(gold,rows,strict=True):
        if not s.arrived or (axis=='grammaticality' and g.grammar_strength!=strength): continue
        y=getattr(g,axis); z=s.task_verdict if axis=='task_validity' else s.grammar_verdict
        counts[index[g.cluster]] += [z=='fail' and y=='invalid',z=='fail' and y=='valid',y=='invalid',y=='valid',1,s.verdict=='pass',z=='error',z=='abstain']
    boot=weights@counts
    ci={}
    definitions={'detection_precision':(boot[:,0],boot[:,0]+boot[:,1]),
                 'detection_recall':(boot[:,0],boot[:,2]),'asserted_false_rejection':(boot[:,1],boot[:,3]),
                 'retained_coverage':(boot[:,5],boot[:,4]),'technical_failure_rate':(boot[:,6],boot[:,4]),'abstention_rate':(boot[:,7],boot[:,4])}
    for name,(num,den) in definitions.items():
        values=np.divide(num,den,out=np.full(draws,np.nan),where=den>0)
        ci[name]=interval(values)
    return {'ci95':ci,'draws':draws,'seed':seed,'unit':'original_candidate_clusters','zero_denominators':'withhold_nominal_ratio_interval_if_any_draw_undefined'}
