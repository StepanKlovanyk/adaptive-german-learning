"""Saved-evidence-only figures, exact series and input hashes in sidecars."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from delearn.repro import save_json, sha256
from .io import verify_artifacts


def render(path: Path):
    verify_artifacts(path)
    metrics=json.loads((path/'metrics.json').read_text(encoding='utf8'))
    destination=path.parent/(path.name+'-figures')
    destination.mkdir(parents=True,exist_ok=False)
    sources={'metrics_sha256':sha256(path/'metrics.json'),'manifest_sha256':sha256(path/'manifest.json')}
    def finish(fig,name,series):
        fig.tight_layout(); fig.savefig(destination/(name+'.svg')); plt.close(fig)
        save_json(destination/(name+'.json'),{'source':sources,'series':series,'uncertainty':'saved cluster percentile intervals where available',
                                             'limitations':'Development/fixture data are not scientific evidence. Separate label axes and unknown gold.'})
    if 'full' in metrics:
        methods=metrics['full']['methods']
        for method,r in methods.items():
            names=list(r['outcome_confusion']); counts=np.array([[r['outcome_confusion'][a][b] for b in names] for a in names])
            fig,ax=plt.subplots(figsize=(8,6)); ax.imshow(counts,cmap='Greys')
            totals=counts.sum(axis=1)
            for i in range(len(names)):
                for j in range(len(names)):
                    ax.text(j,i,f'{counts[i,j]}\n'+(f'{counts[i,j]/totals[i]:.2f}' if totals[i] else 'NA'),ha='center',va='center',color='tab:blue')
            ax.set(xticks=range(len(names)),yticks=range(len(names)),xticklabels=names,yticklabels=names,xlabel='Predicted outcome',ylabel='Gold outcome',title=method)
            ax.tick_params(axis='x',rotation=40)
            finish(fig,'diagnosis_confusion_'+method,{'names':names,'counts':counts.tolist(),'row_denominators':totals.tolist()})
        fixed=list(next(iter(methods.values()))['classes']); fig,ax=plt.subplots(figsize=(10,5)); series={}
        for k,(method,r) in enumerate(methods.items()):
            x=np.arange(len(fixed))+.1*k
            y=[r['classes'][c]['f1'] for c in fixed]; ax.plot(x,y,marker=['o','s','^','D'][k%4],linestyle=['-','--',':','-.'][k%4],label=method)
            series[method]=dict(zip(fixed,y))
        ax.set(xticks=np.arange(len(fixed)),xticklabels=fixed,ylabel='Fixed-class F1',ylim=(-.03,1.03)); ax.tick_params(axis='x',rotation=30); ax.legend()
        finish(fig,'diagnosis_per_class',series)
        fig,ax=plt.subplots(); series={}
        for method,r in methods.items():
            x=r['decisive_coverage']['value']; y=r['selective_accuracy']['value']; series[method]={'coverage':x,'selective_accuracy':y}
            if y is not None: ax.scatter([x],[y]); ax.annotate(method,(x,y))
        ax.set(xlabel='Decisive coverage (all attempted)',ylabel='Conditional exact accuracy',xlim=(-.03,1.03),ylim=(-.03,1.03))
        finish(fig,'diagnosis_coverage_accuracy',series)
    if 'residual' in metrics:
        fig,ax=plt.subplots(); series=[]
        for row in metrics['residual']:
            if row['axis']!='task_validity': continue
            x=row['valid_non_serving']['value']; y=row['invalid_admission']['value']
            series.append({'profile':row['profile'],'valid_non_serving':x,'invalid_admission':y})
            if x is not None and y is not None: ax.scatter([x],[y]); ax.annotate(row['profile'],(x,y))
        ax.set(xlabel='Valid non-serving (not asserted false rejection)',ylabel='Invalid admission',xlim=(-.03,1.03),ylim=(-.03,1.03))
        finish(fig,'validation_admission',series)
    return destination
