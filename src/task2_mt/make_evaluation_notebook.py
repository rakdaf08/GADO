"""Build private B4/B6 Kaggle notebook reusing the existing trained checkpoint."""

import hashlib
import json
from pathlib import Path

import nbformat as nbf

from src.data.config import ROOT

OUT = ROOT / "kaggle/mt_b4_b6"


def main():
    files = ["requirements-mt.txt", "results/task2_results.csv", "src/__init__.py", "src/common/__init__.py",
             "src/common/results.py", "src/common/training.py", "src/data/__init__.py", "src/data/config.py",
             "src/task2_mt/__init__.py", "src/task2_mt/indobart.py", "src/task2_mt/prepare_data.py",
             "src/task2_mt/predict.py", "src/task2_mt/evaluate.py", "src/task2_mt/verify_b4_b6.py"]
    sources = {f: (ROOT / f).read_text(encoding="utf-8") for f in files}
    digest = hashlib.sha256((ROOT / "models/task2/indobart-multi/best/model.safetensors").read_bytes()).hexdigest()
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [md("# GADO MT: B4 dan B6\n\nEvaluasi saja, **tanpa training ulang**. "
                "B4: empat beam pada seluruh 2.000 test per bahasa. B6: beam 5 pada seluruh "
                "400 test NusaX per bahasa. Bobot berasal dari run training versi 2 dan diverifikasi SHA-256. "
                "Semua timing memakai satu T4, batch 4, FP32, dan empat kalimat warmup yang tidak dihitung waktunya. "
                "Waktu mencakup tokenisasi, generation, dan decoding; loading model tidak dihitung. "
                "Jangan gunakan test B4 untuk mengklaim pemilihan hyperparameter berbasis validasi."),
             code("from pathlib import Path\nimport os, sys, json, hashlib, shutil, subprocess\n"
                  "os.environ['CUDA_VISIBLE_DEVICES'] = '0'\nos.environ['USE_TF'] = '0'\n"
                  "os.environ['PYTHONUNBUFFERED'] = '1'\n"
                  "ROOT = Path('/kaggle/working/gado-eval')\nROOT.mkdir(parents=True, exist_ok=True)\n"
                  "SOURCES = " + json.dumps(sources, ensure_ascii=True) + "\n"
                  "for relative, source in SOURCES.items():\n"
                  "    destination = ROOT / relative\n    destination.parent.mkdir(parents=True, exist_ok=True)\n"
                  "    destination.write_text(source, encoding='utf-8')\n"
                  "os.chdir(ROOT)\nsys.path.insert(0, str(ROOT))\n"
                  "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements-mt.txt'], check=True)"),
             md("## Temukan model dan data dari output notebook training\n"
                "Output notebook training dilampirkan sebagai kernel source. Model dibaca langsung "
                "dari input read-only. Tidak mengunduh dataset ulang atau menyalin optimizer/checkpoint."),
             code("import torch\nassert torch.cuda.is_available(), 'GPU required'\n"
                  "candidates = [p.parent for p in Path('/kaggle/input').rglob('run_config.json')\n"
                  "              if p.parent.name == 'best' and p.parent.parent.name == 'indobart-multi']\n"
                  "assert len(candidates) == 1, f'Expected one trained model, found {candidates}'\n"
                  "MODEL_DIR = candidates[0]\nSOURCE_ROOT = MODEL_DIR.parents[3]\n"
                  "actual_hash = hashlib.sha256((MODEL_DIR / 'model.safetensors').read_bytes()).hexdigest()\n"
                  f"assert actual_hash == '{digest}', 'Model differs from verified training v2'\n"
                  "for relative in ['nusax-mt-test.csv'] + [f'mt/{lang}-test.csv' for lang in ['jav','sun','min']]:\n"
                  "    target = ROOT / 'data/processed' / relative\n    target.parent.mkdir(parents=True, exist_ok=True)\n"
                  "    shutil.copyfile(SOURCE_ROOT / 'data/processed' / relative, target)\n"
                  "manifest = {'source_kernel':'tkanigara/gado-indobart-timur', 'source_version':2,\n"
                  "            'model_sha256':actual_hash, 'gpu':torch.cuda.get_device_name(0),\n"
                  "            'torch':torch.__version__, 'batch_size':4, 'warmup_sentences':4}\n"
                  "(ROOT/'results/task2_b4_b6_manifest.json').write_text(json.dumps(manifest,indent=2))\nprint(manifest)"),
             md("## B4: beam 1, 4, 5, 8\nCheckpoint, batch, precision, data, dan perangkat sama untuk seluruh beam. "
                "Beam 5 dijalankan ulang agar timing konsisten dengan beam lain."),
             code("from src.task2_mt.evaluate import main as evaluate\n"
                  "for beam in [1, 4, 5, 8]:\n"
                  "    print(f'B4 beam={beam}', flush=True)\n"
                  "    evaluate(['--model-dir',str(MODEL_DIR),'--exp-id','B4','--beam',str(beam),\n"
                  "              '--batch-size','4','--warmup-sentences','4','--device','cuda'])"),
             md("## B6: uji lintas dataset\nBeam 5 ditetapkan sebelum hasil B4 dilihat. "
                "NusaX hanya dipakai untuk test, tanpa adaptasi/fine-tuning pada dataset tersebut."),
             code("evaluate(['--model-dir',str(MODEL_DIR),'--exp-id','B6','--dataset','nusax',\n"
                  "          '--beam','5','--batch-size','4','--warmup-sentences','4','--device','cuda'])"),
             md("## Audit dan arsip hasil\nSkor dihitung ulang dari semua prediksi; ID, referensi, jumlah data, "
                "signature, dan CSV log dicocokkan. Arsip hanya berisi hasil evaluasi, bukan bobot besar."),
             code("from src.task2_mt.verify_b4_b6 import main as verify\nverify()\n"
                  "shutil.make_archive('/kaggle/working/gado-b4-b6-results','zip',ROOT,'results')\n"
                  "print('DONE: /kaggle/working/gado-b4-b6-results.zip')")]
    cells[1].metadata["jupyter"] = {"source_hidden": True}
    book = nbf.v4.new_notebook(cells=cells)
    book.metadata["kernelspec"] = {"display_name": "Python 3", "name": "python3", "language": "python"}
    nbf.validate(book)
    for cell in cells:
        if cell.cell_type == "code":
            compile(cell.source, "<B4/B6 cell>", "exec")
    OUT.mkdir(parents=True, exist_ok=True)
    nbf.write(book, OUT / "gado-mt-b4-b6.ipynb")
    metadata = {"id": "tkanigara/gado-mt-b4-b6", "title": "GADO MT B4 B6", "code_file": "gado-mt-b4-b6.ipynb",
                "language": "python", "kernel_type": "notebook", "is_private": True,
                "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
                "dataset_sources": [], "kernel_sources": ["tkanigara/gado-indobart-timur"],
                "competition_sources": [], "model_sources": []}
    (OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}; schema and syntax valid. No training commands included.")


if __name__ == "__main__":
    main()
