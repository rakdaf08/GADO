"""Build a self-contained local Kaggle notebook, without uploading/executing it.

Regenerate after editing src/: python -m src.task2_mt.make_training_notebook
"""

import argparse
import json

import nbformat as nbf

from src.data.config import ROOT

OUTPUT = ROOT / "kaggle/indobart_finetune/gado-indobart-finetune.ipynb"
EMBED = [
    "requirements-mt.txt", "docs/task2-training.md", "results/task2_results.csv",
    "src/__init__.py", "src/common/__init__.py", "src/common/results.py", "src/common/training.py",
    "src/data/__init__.py", "src/data/config.py", "src/data/download.py", "src/data/verify.py",
    "src/data/clean.py", "src/data/build_splits.py",
    "src/task2_mt/__init__.py", "src/task2_mt/prepare_data.py", "src/task2_mt/indobart.py",
    "src/task2_mt/ablation_data.py",
    "src/task2_mt/train.py", "src/task2_mt/evaluate.py", "src/task2_mt/predict.py", "src/task2_mt/verify_run.py",
]


def build(full_training=False):
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    sources = {rel: (ROOT / rel).read_text(encoding="utf-8") for rel in EMBED}
    cells = [
        md("# GADO - IndoBART multilingual (Timur)\n\n## Goal\n"
           "Fine-tune Jawa/Sunda/Minang ke Indonesia pada split NusaWrites bersih. "
           "Kode tertanam; tidak memerlukan akses repo private.\n\n"
           "**Status run:** lihat keluaran sel dan Kaggle Versions. Pengujian lokal "
           "dengan model mini acak bukan hasil riset; skor final berasal dari evaluasi model terlatih.\n\n"
           "Dibuat oleh `python -m src.task2_mt.make_training_notebook`. Perbarui `src/` "
           "lalu generate ulang jika kode berubah.\n\n## Setup\n"
           "Saat nanti diimpor: pilih GPU dan aktifkan Internet. Mulai dengan satu GPU. "
           "Default hanya smoke test; `RUN_FULL_TRAINING` mengatur training penuh."),
        code("from pathlib import Path\nimport os, sys, subprocess, json\n"
             "os.environ['CUDA_VISIBLE_DEVICES'] = '0'\nos.environ['USE_TF'] = '0'\nimport torch\n\n"
             "assert Path('/kaggle/working').is_dir(), 'Gunakan Kaggle; untuk lokal gunakan CLI.'\n"
             "assert torch.cuda.is_available(), 'Aktifkan Accelerator GPU terlebih dahulu.'\n"
             "print('PyTorch:', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))\n"
             "ROOT = Path('/kaggle/working/gado')\nROOT.mkdir(parents=True, exist_ok=True)\n"
             "os.environ['USE_TF'] = '0'\nos.environ['HF_HOME'] = '/kaggle/working/hf-cache'\n"
             "RUN_FULL_TRAINING = False\nRUN_SMOKE_TEST = True\nLANGS = ['jav', 'sun', 'min']\n"
             "BATCH_SIZE = 4\nGRAD_ACCUM = 8  # effective batch 32 on one GPU\nEVAL_BATCH_SIZE = 4\n"
             "EPOCHS = 10\nBEAM = 5\nTRAIN_FRACTION = 1.0\nREVISION = 'main'\n"
             "RUN_DIR = ROOT / 'models/task2/indobart-multi'\n"
             "RESUME_CHECKPOINT = None  # optional: absolute path to existing checkpoint-N"),
        md("### 1. Materialisasi kode\nMenulis modul proyek ke direktori kerja. "
           "Kode dapat diperiksa pada file `src/` yang dihasilkan. Sel sumber dilipat agar alur mudah dibaca."),
        code("SOURCES = " + json.dumps(sources, ensure_ascii=True, indent=2) + "\n\n"
             "for relative, source in SOURCES.items():\n"
             "    destination = ROOT / relative\n    destination.parent.mkdir(parents=True, exist_ok=True)\n"
             "    if relative.startswith('results/') and destination.exists():\n        continue\n"
             "    destination.write_text(source, encoding='utf-8')\n"
             "os.chdir(ROOT)\nprint('Project files:', len(SOURCES))"),
        md("### 2. Instalasi dependensi\nVersi mengikuti pengujian lokal. Subprocess "
           "menghentikan alur jika ada error. PyTorch platform dipertahankan bila memenuhi requirement."),
        code("subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements-mt.txt', 'openpyxl'], check=True)\n"
             "def run_module(module, *args):\n"
             "    subprocess.run([sys.executable, '-m', module, *map(str, args)], cwd=ROOT, check=True)"),
        md("## Steps\n### 3. Unduh, bersihkan, dan audit data\n"
           "Sumber mengikuti `src/data/download.py`: NusaWrites/NusaX dari repo IndoNLP, "
           "code-mixed Google Sheets, dan identifikasi_bahasa. Data dibaca dengan pandas. "
           "Train wajib bebas 1.648 ID holdout sentimen."),
        code("for module in ['src.data.download', 'src.data.verify', 'src.data.clean', 'src.data.build_splits']:\n"
             "    run_module(module)\nrun_module('src.task2_mt.prepare_data')\n"
             "run_module('src.task2_mt.train', '--dry-run', '--langs', *LANGS)"),
        md("### 4. Smoke test model pretrained\nDua optimizer steps, 16 train dan 4 valid per bahasa. "
           "Disimpan pada subfolder `smoke/`; tidak menulis skor riset. Smoke yang sudah selesai "
           "dilewati pada run directory yang sama. Gunakan run directory baru untuk mengulang."),
        code("if RUN_SMOKE_TEST and not (RUN_DIR / 'smoke/best/run_config.json').is_file():\n"
             "    run_module('src.task2_mt.train', '--smoke-test', '--langs', *LANGS,\n"
             "               '--output-dir', RUN_DIR, '--batch-size', 2, '--grad-accum', 1,\n"
             "               '--eval-batch-size', 2, '--revision', REVISION)\n"
             "else:\n    print('Smoke test dilewati: dinonaktifkan atau sudah selesai pada run ini.')"),
        md("### 5. Training penuh\nModel dipilih berdasarkan macro chrF++ validasi; test tidak "
           "dipakai untuk pemilihan. Default batch 4 × accumulation 8 untuk satu GPU. "
           "Resume memerlukan direktori run asli beserta `run_config.json` dan checkpoint optimizer."),
        code("if RUN_FULL_TRAINING:\n"
             "    arguments = ['--langs', *LANGS, '--output-dir', RUN_DIR, '--batch-size', BATCH_SIZE,\n"
             "                 '--grad-accum', GRAD_ACCUM, '--eval-batch-size', EVAL_BATCH_SIZE,\n"
             "                 '--epochs', EPOCHS, '--beam', BEAM, '--train-fraction', TRAIN_FRACTION,\n"
             "                 '--revision', REVISION, '--gradient-checkpointing']\n"
             "    if RESUME_CHECKPOINT:\n        arguments += ['--resume-from-checkpoint', RESUME_CHECKPOINT]\n"
             "    run_module('src.task2_mt.train', *arguments)\n"
             "else:\n    print('Training penuh belum dijalankan. RUN_FULL_TRAINING = False.')"),
        md("## Checks\n### 6. Evaluasi final per bahasa\n"
           "Setelah training penuh berhasil, skor ditambahkan ke baseline tertanam. Prediksi disimpan "
           "beserta ID dan referensi. Belum ada angka fine-tuning sampai sel ini dijalankan."),
        code("if RUN_FULL_TRAINING:\n"
             "    run_module('src.task2_mt.evaluate', '--model-dir', RUN_DIR / 'best',\n"
             "               '--beam', BEAM, '--batch-size', EVAL_BATCH_SIZE)\n"
             "    run_module('src.common.results', 'task2', '--exp', 'B1')\n"
             "    run_module('src.task2_mt.verify_run')\n"
             "else:\n    print('Evaluasi final dilewati karena training penuh belum dijalankan.')"),
        md("## Next Steps\n### 7. Siapkan hasil untuk diunduh\n"
           "ZIP berisi kode, hasil, metadata, dan `best/` setelah training penuh. Checkpoint optimizer "
           "tetap di direktori kerja; simpan seluruh run dari Output Kaggle jika ingin resume. "
           "ZIP ini tidak mengunggah ke layanan lain. Arsip smoke diberi nama terpisah."),
        code("import zipfile\n"
             "archive = Path('/kaggle/working') / ('gado-indobart-results.zip' if RUN_FULL_TRAINING else 'gado-indobart-smoke.zip')\n"
             "paths = [ROOT / 'src', ROOT / 'results', ROOT / 'docs', ROOT / 'requirements-mt.txt']\n"
             "if RUN_FULL_TRAINING:\n"
             "    paths += [RUN_DIR / 'best', RUN_DIR / 'run_config.json', RUN_DIR / 'training_history.json', RUN_DIR / 'selection.json']\n"
             "with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED) as output:\n"
             "    for path in paths:\n"
             "        files = sorted(path.rglob('*')) if path.is_dir() else [path]\n"
             "        for file in files:\n"
             "            if file.is_file() and '__pycache__' not in file.parts:\n"
             "                output.write(file, file.relative_to(ROOT))\n"
             "print('Unduh dari panel Output:', archive)"),
    ]
    if full_training:
        cells[1].source = cells[1].source.replace("RUN_FULL_TRAINING = False", "RUN_FULL_TRAINING = True")
    cells[3].metadata["jupyter"] = {"source_hidden": True}
    book = nbf.v4.new_notebook(cells=cells)
    book.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    book.metadata["language_info"] = {"name": "python", "version": "3.11"}
    nbf.validate(book)
    for cell in cells:
        if cell.cell_type == "code":
            compile(cell.source, "<generated notebook cell>", "exec")
    return book


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full-training", action="store_true", help="run smoke test followed by full training and final evaluation")
    ap.add_argument("--kernel", help="write CLI metadata for owner/slug; private notebook")
    args = ap.parse_args()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build(full_training=args.full_training), OUTPUT)
    if args.kernel:
        if args.kernel.count("/") != 1 or not all(args.kernel.split("/")):
            ap.error("--kernel must be owner/slug")
        metadata = {"id": args.kernel, "title": "GADO IndoBART Timur", "code_file": OUTPUT.name,
                    "language": "python", "kernel_type": "notebook", "is_private": True,
                    "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
                    "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": []}
        (OUTPUT.parent / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}; notebook schema and code syntax validated. Not uploaded or executed.")


if __name__ == "__main__":
    main()
