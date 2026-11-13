"""Run B2/B3/B5 jobs in fresh processes; preserve validation-selected artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback
import zipfile

from src.common.training import write_json
from src.data.config import ROOT, CORE_LANGS

RUNS = {
    'b2-p25': {'experiment':'B2', 'langs':CORE_LANGS, 'fraction':.25, 'regime':'clean'},
    'b2-p50': {'experiment':'B2', 'langs':CORE_LANGS, 'fraction':.5, 'regime':'clean'},
    **{f'b3-{l}':{'experiment':'B3', 'langs':[l], 'fraction':1., 'regime':'clean'} for l in CORE_LANGS},
    'b5-leaky-multi': {'experiment':'B5', 'langs':CORE_LANGS, 'fraction':1., 'regime':'b5-leaky'},
}
GROUPS = {'b2':['b2-p25','b2-p50'], 'b3':['b3-jav','b3-sun','b3-min'], 'b5':['b5-leaky-multi']}
REVISION = '7192ee75ba70ca247c7abfb8e7268588145c0bde'


def run_module(module, arguments, log):
    with log.open('w', encoding='utf-8') as handle:
        with subprocess.Popen([sys.executable, '-u', '-m', module, *map(str, arguments)], cwd=ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding='utf-8', errors='replace', bufsize=1) as process:
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                print(line, end='', flush=True)
            code = process.wait()
        if code:
            raise RuntimeError(f'{module} failed with exit {code}; see {log.name}')


def model_name(run_id):
    langs = RUNS[run_id]['langs']
    return f"indobart-{'multi' if len(langs)>1 else langs[0]}-{run_id}"


def verify_one(run_id, root=ROOT):
    import math
    import pandas as pd
    from src.task2_mt.evaluate import score
    from src.task2_mt.prepare_data import load_splits
    from src.task2_mt.ablation_data import load_ablation_splits
    run = RUNS[run_id]
    folder = root / 'models/task2' / run_id
    settings = json.loads((folder/'best/run_config.json').read_text())
    for key,value in {'langs':run['langs'], 'train_fraction':run['fraction'], 'data_regime':run['regime'],
                      'revision':REVISION, 'seed':42, 'epochs':10., 'batch_size':4, 'grad_accum':8,
                      'learning_rate':5e-5, 'max_length':128, 'beam':5, 'patience':3}.items():
        if settings.get(key) != value:
            raise ValueError(f'{run_id}: config mismatch {key}')
    loader = load_ablation_splits if run['regime']=='b5-leaky' else load_splits
    frames, report = loader(run['langs'], train_fraction=run['fraction'])
    counts = {split: frame.groupby('lang').size().to_dict() for split,frame in frames.items()}
    if settings['rows'] != counts:
        raise ValueError('Training population counts differ from verified data')
    # File content hashes must match the actual data used for training.
    if [x['text_sha256'] for x in report['files']] != [x['text_sha256'] for x in settings['data']['files']]:
        raise ValueError('Clean source data hashes differ')
    if report['holdout_text_sha256'] != settings['data']['holdout_text_sha256']:
        raise ValueError('Holdout changed')
    if run['regime']=='b5-leaky':
        for a,b in zip(report['contamination'],settings['data']['contamination']):
            for key in ['lang','text_sha256','raw_train_rows','clean_train_rows','sentiment_holdout_overlap','exposed_ids']:
                if a[key] != b[key]: raise ValueError(f'B5 contamination mismatch: {key}')
    history = json.loads((folder/'training_history.json').read_text())
    selection = json.loads((folder/'selection.json').read_text())
    evaluated = [item for item in history if 'eval_chrf' in item]
    if not evaluated or not math.isclose(selection['best_metric'], max(x['eval_chrf'] for x in evaluated), abs_tol=1e-8):
        raise ValueError('Checkpoint is not the validation-score maximum')
    step = int(Path(selection['best_checkpoint']).name.split('-')[-1])
    selected = [x for x in evaluated if x['step']==step]
    if len(selected)!=1 or not math.isclose(selected[0]['eval_chrf'],selection['best_metric'],abs_tol=1e-8):
        raise ValueError('Selected checkpoint metadata mismatch')
    log = pd.read_csv(root/'results/task2_results.csv')
    model = model_name(run_id)
    config = 'nusawrites-test-beam5'
    predictions = root/'results/task2_preds'/f"{run['experiment']}-{model}-{config}"
    for lang in run['langs']:
        detail = pd.read_csv(predictions/f'{lang}-details.csv',dtype=str,keep_default_na=False)
        expected = pd.read_csv(root/f'data/processed/mt/{lang}-test.csv',dtype=str,keep_default_na=False)
        if len(detail)!=2000 or detail.id.duplicated().any(): raise ValueError('Incomplete test evaluation')
        for col in ['id','tgt_text','ind_text']:
            if detail[col].tolist()!=expected[col].tolist(): raise ValueError('Test alignment mismatch')
        if (predictions/f'{model}-{lang}.txt').read_text(encoding='utf-8').splitlines()!=detail.prediction.tolist():
            raise ValueError('Prediction text/details mismatch')
        meta=json.loads((predictions/f'{lang}-evaluation.json').read_text())
        scores,sigs=score(detail.prediction.tolist(),detail.ind_text.tolist())
        if sigs!=meta['signatures']: raise ValueError('Metric signature mismatch')
        for metric,value in scores.items():
            rows=log[(log.exp_id==run['experiment'])&(log.model==model)&(log.lang==lang)&
                     (log.config==config)&(log.metric_name==metric)]
            if len(rows)!=1 or abs(rows.iloc[0].value-value)>0.000051:
                raise ValueError('Experiment log score mismatch')
            if not math.isclose(meta['metrics'][metric],value,abs_tol=1e-8): raise ValueError('Metadata score mismatch')
    digest=hashlib.sha256((folder/'best/model.safetensors').read_bytes()).hexdigest()
    receipt={'verified':True,'run_id':run_id,'experiment':run['experiment'],'rows':counts,
             'model_sha256':digest,'selected_epoch':selected[0]['epoch'],
             'best_valid_macro_chrf':selection['best_metric'],'test_predictions':2000*len(run['langs']),
             'data_regime':run['regime']}
    write_json(root/f'results/ablations/{run_id}-verification.json',receipt)
    return receipt


def archive_group(group, destination):
    target=destination/f'gado-{group}-results.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for parent in [ROOT/'results',ROOT/'logs']:
            for file in sorted(parent.rglob('*')):
                if file.is_file(): archive.write(file,file.relative_to(ROOT))
        # Small training metadata is in the results ZIP; weights are separate.
        for run_id in GROUPS[group]:
            folder=ROOT/'models/task2'/run_id
            for name in ['run_config.json','training_history.json','selection.json']:
                file=folder/name
                if file.exists(): archive.write(file,file.relative_to(ROOT))
    return target


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--group',choices=GROUPS,required=True)
    ap.add_argument('--archive-dir',type=Path,required=True)
    args=ap.parse_args()
    args.archive_dir.mkdir(parents=True,exist_ok=True)
    logs=ROOT/'logs'; logs.mkdir(exist_ok=True)
    failures=[]
    for run_id in GROUPS[args.group]:
        spec=RUNS[run_id]
        folder=ROOT/'models/task2'/run_id
        print(f'BEGIN {run_id}: {spec}',flush=True)
        try:
            train=['--langs',*spec['langs'],'--output-dir',folder,'--train-fraction',spec['fraction'],
                   '--data-regime',spec['regime'],'--revision',REVISION,'--epochs',10,'--batch-size',4,
                   '--grad-accum',8,'--eval-batch-size',4,'--gradient-checkpointing']
            run_module('src.task2_mt.train',train,logs/f'{run_id}-train.log')
            run_module('src.task2_mt.evaluate',['--model-dir',folder/'best','--exp-id',spec['experiment'],
                       '--batch-size',4,'--beam',5,'--warmup-sentences',4,'--device','cuda'],logs/f'{run_id}-eval.log')
            print('VERIFIED',verify_one(run_id),flush=True)
            weights=args.archive_dir/f'gado-{run_id}-model.zip'
            with zipfile.ZipFile(weights,'w',compression=zipfile.ZIP_STORED) as archive:
                for file in sorted((folder/'best').rglob('*')):
                    if file.is_file(): archive.write(file,file.relative_to(ROOT))
        except Exception:
            text=traceback.format_exc(); print(text,flush=True)
            write_json(ROOT/f'results/ablations/{run_id}-failure.json',{'run_id':run_id,'traceback':text})
            failures.append(run_id)
        finally:
            archive_group(args.group,args.archive_dir)
    write_json(ROOT/f'results/ablations/{args.group}-status.json',{'group':args.group,'failures':failures,
               'completed':[r for r in GROUPS[args.group] if r not in failures]})
    print('RESULTS',archive_group(args.group,args.archive_dir),flush=True)
    if failures:
        raise RuntimeError(f'Failed runs (not automatically retried): {failures}')


if __name__=='__main__': main()
