"""Generate three self-contained private Kaggle training notebooks for B2/B3/B5."""
import hashlib
import json
from pathlib import Path

import nbformat as nbf

from src.data.config import ROOT
from src.task2_mt.run_ablations import GROUPS, REVISION


def main():
    files=['requirements-mt.txt','results/task2_results.csv','src/__init__.py','src/common/__init__.py',
           'src/common/results.py','src/common/training.py','src/data/__init__.py','src/data/config.py',
           'src/task2_mt/__init__.py','src/task2_mt/prepare_data.py','src/task2_mt/ablation_data.py',
           'src/task2_mt/indobart.py','src/task2_mt/train.py','src/task2_mt/evaluate.py',
           'src/task2_mt/predict.py','src/task2_mt/run_ablations.py']
    sources={p:(ROOT/p).read_text(encoding='utf-8') for p in files}
    data=['data/processed/holdout_ids.txt']
    data += [f'data/processed/mt/{lang}-{split}.csv' for lang in ['jav','sun','min'] for split in ['train','valid','test']]
    data += [f'data/raw/nusa_kalimat-mt-{lang}-train.csv' for lang in ['jav','sun','min']]
    hashes={p:hashlib.sha256((ROOT/p).read_text(encoding='utf-8').encode('utf-8')).hexdigest() for p in data}
    digest=hashlib.sha256((ROOT/'models/task2/indobart-multi/best/model.safetensors').read_bytes()).hexdigest()
    reference={'kernel':'tkanigara/gado-indobart-timur','version':2,'model_sha256':digest,
               'run_config':json.loads((ROOT/'models/task2/indobart-multi/run_config.json').read_text()),
               'selection':json.loads((ROOT/'models/task2/indobart-multi/selection.json').read_text()),
               'reuse':'B1 is the clean full-data multilingual reference for B2/B3/B5; not retrained'}
    for group in GROUPS:
        out=ROOT/f'kaggle/mt_{group}'
        md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
        book=nbf.v4.new_notebook(cells=[
            md(f'# GADO {group.upper()} — training ablation\n\n'
               '## Goal\nTrain from the same pinned pretrained IndoBART revision, not from the B1 fine-tuned weights. '
               'B2: 25% and 50% nested clean subsets; B3: three monolingual models; '
               'B5: separately labelled raw-train exposure of sentiment holdout. '
               'Full clean B1 is reused as reference. No results are claimed before execution.\n\n'
               '## Setup\nOne visible T4 GPU, batch 4 × accumulation 8, seed 42, lr 5e-5, max length 128, '
               'up to 10 epochs with patience 3; choose checkpoint by validation macro chrF++ only. '
               'Matching the previous B1 procedure; GPU/runtime versions are recorded.'),
            code("from pathlib import Path\nimport os, sys, subprocess, json, shutil, hashlib\n"
                 "os.environ['CUDA_VISIBLE_DEVICES']='0'\nos.environ['USE_TF']='0'\n"
                 "os.environ['PYTHONUNBUFFERED']='1'\nos.environ['HF_HOME']='/kaggle/working/hf-cache'\n"
                 "ROOT=Path('/kaggle/working/gado-ablations')\nROOT.mkdir(parents=True,exist_ok=True)\n"
                 'SOURCES='+json.dumps(sources,ensure_ascii=True)+'\n'
                 "for relative,source in SOURCES.items():\n"
                 "    p=ROOT/relative\n    p.parent.mkdir(parents=True,exist_ok=True)\n    p.write_text(source,encoding='utf-8')\n"
                 "os.chdir(ROOT)\nsys.path.insert(0,str(ROOT))\n"
                 "subprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements-mt.txt'],check=True)\n"
                 "import torch\nassert torch.cuda.is_available(), 'GPU required'\n"
                 "print('GPU',torch.cuda.get_device_name(0),'Torch',torch.__version__,flush=True)"),
            md('## Steps\n### Verify attached data\nThe attached B1 output supplies the exact data snapshot. '
               'All data hashes are checked against local verified files. B1 weights are checked only to identify '
               'the input version; these fine-tuned weights are never used to initialize ablation training.'),
            code("candidates=[p.parent for p in Path('/kaggle/input').rglob('run_config.json')\n"
                 "            if p.parent.name=='best' and p.parent.parent.name=='indobart-multi']\n"
                 "assert len(candidates)==1, candidates\nBASE=candidates[0]\nSOURCE=BASE.parents[3]\n"
                 f"assert hashlib.sha256((BASE/'model.safetensors').read_bytes()).hexdigest()=='{digest}'\n"
                 'DATA_HASHES='+json.dumps(hashes)+'\n'
                 "for relative,digest in DATA_HASHES.items():\n"
                 "    source=SOURCE/relative\n    assert source.is_file(), source\n"
                 "    assert hashlib.sha256(source.read_text(encoding='utf-8').encode('utf-8')).hexdigest()==digest, relative\n"
                 "    target=ROOT/relative\n    target.parent.mkdir(parents=True,exist_ok=True)\n    shutil.copyfile(source,target)\n"
                 'REFERENCE=json.loads('+repr(json.dumps(reference,ensure_ascii=True))+')\n'
                 "(ROOT/'results/task2_ablation_reference.json').write_text(json.dumps(REFERENCE,indent=2),encoding='utf-8')\n"
                 "print('Verified attached data snapshot; pretrained revision: '+"+repr(REVISION)+",flush=True)"),
            md('### Train, select, evaluate, audit\nEach training/evaluation is a fresh process to release GPU memory. '
               'No automatic retries of failed training. Successful models and partial failure logs are retained. '
               'B5 weights are blocked from demo inference and cannot be logged under another experiment. '
               'B5 preserves MT valid/test isolation; its intentional overlap concerns sentiment holdout.'),
            code(f"subprocess.run([sys.executable,'-u','-m','src.task2_mt.run_ablations',"
                 f"'--group','{group}','--archive-dir','/kaggle/working'],check=True)"),
            md('## Checks\nA per-run verification receipt covers data identity, training counts, checkpoint selection, '
               'and all saved test predictions/scores. Weights have individual ZIPs; results/logs have a smaller group ZIP. '
               '## Next Steps\nDownload, repeat the audit locally, merge results while preserving previous experiments, '
               'and then build comparison tables and the B2 learning curve. Human ratings remain a separate team task.')])
        book.metadata['kernelspec']={'name':'python3','language':'python','display_name':'Python 3'}
        book.cells[1].metadata['jupyter']={'source_hidden':True}
        nbf.validate(book)
        for cell in book.cells:
            if cell.cell_type=='code': compile(cell.source,'<ablation cell>','exec')
        out.mkdir(parents=True,exist_ok=True)
        nbf.write(book,out/f'gado-mt-{group}.ipynb')
        metadata={'id':f'tkanigara/gado-mt-{group}','title':f'GADO MT {group.upper()}',
                  'code_file':f'gado-mt-{group}.ipynb','language':'python','kernel_type':'notebook',
                  'is_private':True,'enable_gpu':True,'enable_tpu':False,'enable_internet':True,
                  'dataset_sources':[],'kernel_sources':['tkanigara/gado-indobart-timur'],
                  'competition_sources':[],'model_sources':[]}
        (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
        print(f'Generated {out}; notebook schema and code syntax valid')


if __name__=='__main__': main()
