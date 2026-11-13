"""Verify and merge downloaded ablations, then build source-backed comparison tables."""
import argparse
import json
from pathlib import Path
import zipfile

import pandas as pd

from src.common.results import KEY, merge
from src.common.training import write_json
from src.data.config import ROOT, CORE_LANGS
from src.task2_mt.run_ablations import GROUPS, RUNS, model_name, verify_one


def extract_selected(archive, predicate):
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            if entry.is_dir() or not predicate(entry.filename): continue
            target=(ROOT/entry.filename).resolve()
            if not target.is_relative_to(ROOT.resolve()): raise ValueError('Unsafe archive path')
            content=z.read(entry)
            if target.exists():
                if target.read_bytes()!=content: raise FileExistsError(f'Refusing to overwrite existing {target}')
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(content)


def collect(group, artifacts):
    result_zip=artifacts/f'gado-{group}-results.zip'
    with zipfile.ZipFile(result_zip) as z:
        status=json.loads(z.read(f'results/ablations/{group}-status.json'))
        if status['failures'] or status['completed']!=GROUPS[group]: raise ValueError('Incomplete remote group')
        expected_hashes={}
        for run_id in GROUPS[group]:
            receipt=json.loads(z.read(f'results/ablations/{run_id}-verification.json'))
            if not receipt['verified']: raise ValueError('Missing successful remote audit')
            expected_hashes[run_id]=receipt['model_sha256']
        staging=artifacts/'incoming-results.csv'
        staging.write_bytes(z.read('results/task2_results.csv'))
    current=pd.read_csv(ROOT/'results/task2_results.csv').set_index(KEY).sort_index()
    incoming=pd.read_csv(staging).set_index(KEY).sort_index()
    overlap=current.index.intersection(incoming.index)
    pd.testing.assert_frame_equal(current.loc[overlap],incoming.loc[overlap],check_exact=True,check_dtype=False)
    run_ids=GROUPS[group]
    allowed_models=[f'models/task2/{r}/' for r in run_ids]
    for run_id in run_ids:
        extract_selected(artifacts/f'gado-{run_id}-model.zip',
                         lambda name,r=run_id:name.startswith(f'models/task2/{r}/best/'))
    def wanted(name):
        return (any(name.startswith(p) for p in allowed_models) or
                name.startswith(f'results/task2_preds/{group.upper()}-') or
                name.startswith('results/ablations/') or name=='results/task2_ablation_reference.json')
    extract_selected(result_zip,wanted)
    merge('task2',staging)
    receipts=[verify_one(r) for r in run_ids]
    for receipt in receipts:
        if receipt['model_sha256']!=expected_hashes[receipt['run_id']]: raise ValueError('Downloaded model hash mismatch')
    write_json(ROOT/f'results/ablations/{group}-local-status.json',{'verified':True,'runs':run_ids})
    summarize()


def summarize():
    log=pd.read_csv(ROOT/'results/task2_results.csv')
    rows=[]
    efficiency=[]
    variants=[('B2','full-clean-reference','indobart-multi-indobart-multi','B1',1.,True),
              ('B3','multilingual-reference','indobart-multi-indobart-multi','B1',1.,True),
              ('B5','clean-reference','indobart-multi-indobart-multi','B1',1.,True)]
    variants += [(spec['experiment'],run_id,model_name(run_id),spec['experiment'],spec['fraction'],False)
                 for run_id,spec in RUNS.items()]
    for experiment,variant,model,logged_as,fraction,reused in variants:
        before=len(rows)
        for lang in CORE_LANGS:
            chosen=log[(log.exp_id==logged_as)&(log.model==model)&(log.lang==lang)&
                       (log.config=='nusawrites-test-beam5')]
            if len(chosen)!=2: continue
            metrics=chosen.set_index('metric_name').value.to_dict()
            if set(metrics)!={'bleu','chrf++'}: raise ValueError('Unexpected metric set')
            rows.append({'experiment':experiment,'variant':variant,'lang':lang,'train_fraction':fraction,
                         'train_rows_per_lang':6600 if variant=='b5-leaky-multi' else int(5452*fraction),
                         'bleu':metrics['bleu'],'chrf++':metrics['chrf++'],'reused_B1':reused})
        if len(rows)>before:
            folder=ROOT/'models/task2'/('indobart-multi' if reused else variant)
            settings=json.loads((folder/'run_config.json').read_text())
            history=json.loads((folder/'training_history.json').read_text())
            selection=json.loads((folder/'selection.json').read_text())
            final=next(h for h in reversed(history) if 'train_runtime' in h)
            metas=[json.loads((ROOT/f'results/task2_preds/{logged_as}-{model}-nusawrites-test-beam5/{lang}-evaluation.json').read_text())
                   for lang in settings['langs']]
            seconds=sum(m['elapsed_seconds'] for m in metas)
            sentences=sum(m['count'] for m in metas)
            efficiency.append({'experiment':experiment,'variant':variant,'reused_B1':reused,
                               'trained_languages':','.join(settings['langs']),
                               'total_train_rows':sum(settings['rows']['train'].values()),
                               'train_seconds':final['train_runtime'],'epochs_completed':final['epoch'],
                               'best_valid_macro_chrf':selection['best_metric'],
                               'test_sentences':sentences,'test_seconds':seconds,
                               'test_sentences_per_second':sentences/seconds,
                               'best_weights_bytes':(folder/'best/model.safetensors').stat().st_size,
                               'batch_size':settings['batch_size'],'grad_accum':settings['grad_accum']})
    summary=pd.DataFrame(rows)
    summary.to_csv(ROOT/'results/task2_ablation_summary.csv',index=False)
    pd.DataFrame(efficiency).to_csv(ROOT/'results/task2_ablation_efficiency.csv',index=False)
    b2=summary[summary.experiment=='B2']
    if len(b2)!=9: return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.4))
    colors={'jav':'#30649b','sun':'#a45d0a','min':'#6d7c3e'}
    labels={'jav':'Jawa','sun':'Sunda','min':'Minang'}
    for ax,metric,title in zip(axes,['bleu','chrf++'],['BLEU','chrF++']):
        for lang in CORE_LANGS:
            part=b2[b2.lang==lang].sort_values('train_fraction')
            ax.plot(part.train_fraction*100,part[metric],marker='o',label=labels[lang],color=colors[lang])
        ax.set_xticks([25,50,100]); ax.set_xlabel('Data latih bersih (%)'); ax.set_ylabel(title)
        ax.set_ylim(0,100); ax.grid(axis='y',alpha=.2); ax.spines[['top','right']].set_visible(False)
        ax.legend()
    fig.suptitle('B2 — ukuran data latih dan kualitas MT (test NusaWrites)')
    fig.text(.5,.01,'Seed 42; subset bertingkat; checkpoint dipilih dari validasi. Titik 100% memakai ulang hasil B1.',
             ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.94))
    fig.savefig(ROOT/'results/task2_learning_curve.png',dpi=180)
    fig.savefig(ROOT/'results/task2_learning_curve.svg')
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--group',choices=GROUPS,required=True)
    ap.add_argument('--artifacts',type=Path,required=True)
    args=ap.parse_args(); collect(args.group,args.artifacts)


if __name__=='__main__': main()
