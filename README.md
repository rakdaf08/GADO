# GADO

**G**uess language, tr**A**nslate, **D**etect **O**pinion — pipeline pemahaman teks bahasa daerah dan teks campuran ("bahasa gado-gado") di Indonesia.

Tugas besar IF5153 Advanced NLP, ITB — Kelompok 10.

```
kalimat mentah ──► [1] Language ID ──► [2] MT daerah→ind ──► [3] Sentiment ──► label
                         │ ind ──────────────────────────────────▲
                         │ bahasa tak didukung MT ── langsung (C-local) ──┘
```

| Task | Modul | PIC | Metrik |
|---|---|---|---|
| 1. Language Identification (12 kelas + token) | `src/task1_lid/` | Kefas Kurnia Jonathan (13523113) | Accuracy, macro-F1 |
| 2. Machine Translation jav/sun/min → ind | `src/task2_mt/` | Muhammad Timur Kanigara (13523055) | BLEU, chrF++ |
| 3. Sentiment Analysis (2 & 3 kelas) | `src/task3_sentiment/` | Raka Daffa Iftikhaar (13523018) | Accuracy, macro-F1 |

Spesifikasi lengkap: [docs/project-spec.md](docs/project-spec.md).

## Quickstart

```bash
pip install -r requirements.txt
python demo.py --text "tapi ujunge ngilang yo podo wae min"
python demo.py --text "tapi ujunge ngilang yo podo wae min" --compare
python demo.py --file contoh.txt --out hasil.csv
```

Selama modul masih stub (`IS_STUB = True`), demo mencetak peringatan `[stub]` dan hasilnya belum bermakna.

## Menyiapkan data

Jalankan sekali setelah clone, berurutan:

```bash
python -m src.data.download       # 94 file ke data/raw/ (~34 MB)
python -m src.data.verify         # cek ulang 28 angka di spec, harus 28/28 PASS
python -m src.data.clean          # codemix, identifikasi_bahasa, NusaX-MT -> data/processed/
python -m src.data.build_splits   # holdout_ids.txt + data/processed/mt/ bebas kebocoran
```

| Keluaran | Isi |
|---|---|
| `data/processed/holdout_ids.txt` | 1.648 id senti valid+test (jav/sun/min/mad/btk). **Di-commit.** |
| `data/processed/mt/{lang}-{split}.csv` | NusaWrites MT 11 bahasa. Train sudah dibuang id holdout (jav: 6.600 → 5.452) |
| `data/processed/codemix_jv_id.csv` | `jav_text, ind_text, label` (negative/neutral/positive) + kolom `_raw` untuk A9 |
| `data/processed/identifikasi_bahasa.csv` | label dipetakan ke `jav/ind/abs` (Ambon = abs), duplikat dibuang |
| `data/processed/nusax-mt-{split}.csv` | 2 sel `#ERROR!` dikosongkan |
| `data/processed/*_report.csv` | jumlah baris dibuang per tahap, untuk slide. **Di-commit.** |

**Aturan:** model yang belajar dari teks NusaWrites MT (MT **dan** LID) wajib memakai `data/processed/mt/`, bukan `data/raw/`. Eksperimen B5 (dengan kebocoran) satu-satunya pengecualian.

Pembersihan teks: `from src.data.clean import clean_text`, level `raw` / `encoding` / `full` (lihat docstring).

## Baseline (tahap 2)

```bash
python -m src.task1_lid.build_dataset        # data/processed/lid/{split}.csv, 12 kelas
python -m src.task1_lid.baselines            # A1: majority, char TF-IDF + LinearSVC / NB
python -m src.task2_mt.baselines             # B1: copy-input, kamus NusaX
python -m src.task3_sentiment.prepare_data   # triplet NusaWrites (2 kelas) + NusaX (3 kelas)
python -m src.task3_sentiment.baselines      # C1-C3: majority, TF-IDF + LogReg
python -m src.common.results task3           # tabel hasil siap tempel ke slide
```

Versi notebook dengan keluaran tersimpan: [00_data_exploration](notebooks/00_data_exploration.ipynb), [01_data_pipeline](notebooks/01_data_pipeline.ipynb), [02_baselines](notebooks/02_baselines.ipynb).

## Task 1: LID

```bash
python -m src.task1_lid.train --model all --select             # A1: LinearSVC, NB, fastText
python -m src.task1_lid.build_token_dataset synthetic
python -m src.task1_lid.train_token --model all-cpu --select   # A7: kamus, CRF
python -m src.task1_lid.evaluate all                           # A2-A9, error analysis
python -m src.task1_lid.predict "tapi ujunge ngilang yo podo wae min"
```

`predict.py` butuh `models/task1/` (tidak di-commit), jadi jalankan dua perintah `train` dulu (sekitar 3 menit di CPU). Ambang `is_mixed` dan confidence ada di `results/task1_thresholds.json`.

NusaBERT butuh GPU: `python -m src.task1_lid.nusabert` (kalimat) dan `python -m src.task1_lid.train_token --model nusabert` (token).

Label token 150 kalimat ada di `data/processed/codemix_token_annotated.csv`, dibangun dari `data/annotation/` dengan `build_token_dataset compile`. Panduan anotasi: [docs/annotation_guideline.md](docs/annotation_guideline.md).

### Butuh GPU: NLLB-600M zero-shot di Kaggle

Repo GitHub private, jadi notebook Kaggle membawa modul yang dibutuhkan di dalamnya (tidak `git clone`). Butuh Kaggle CLI yang sudah login.

```bash
python -m src.task2_mt.make_kaggle_notebook                               # buat ulang notebook dari src/
kaggle kernels push -p kaggle/nllb_zeroshot --accelerator NvidiaTeslaT4  # jalankan di GPU T4
kaggle kernels status rakadaffa/gado-nllb-zero-shot
kaggle kernels output rakadaffa/gado-nllb-zero-shot -p kaggle/nllb_zeroshot/output
python -m src.common.results task2 --merge kaggle/nllb_zeroshot/output/kaggle_out/task2_results.csv
cp kaggle/nllb_zeroshot/output/kaggle_out/task2_preds/nllb-* results/task2_preds/
```

### Task 3: IndoBERT / NusaBERT, eksperimen C1–C9 di Kaggle

Satu notebook menjalankan 145 run: fase 1 berisi 37 model dengan data penuh, dan fase 2 berisi 108 run few-shot C9. Kalau ada 2 GPU T4, run dibagi ke keduanya. Waktunya sekitar 2 jam.

```bash
python -m src.task3_sentiment.experiments --list                         # daftar run
python -m src.task3_sentiment.make_kaggle_notebook
kaggle kernels push -p kaggle/sentiment --accelerator NvidiaTeslaT4
kaggle kernels output rakadaffa/gado-sentiment -p kaggle/sentiment/output
cp -r kaggle/sentiment/output/kaggle_out/{task3_runs,task3_preds} results/
cp -r kaggle/sentiment/output/kaggle_out/models/task3 models/            # ~1,1 GB, bobot fp16
python -m src.task3_sentiment.experiments --collect                      # task3_runs -> task3_results.csv
python -m src.task3_sentiment.evaluate                                   # grafik dan tabel analisis
```

Uji sensitivitas C2 (fase 3) melatih ulang NusaX 3 kelas selama 20 epoch dengan lr 2e-5 dan 5e-5 untuk kedua encoder. Alasannya, 5 epoch belum cukup bagi NusaBERT untuk konvergen. Fase ini tidak bergantung pada fase 1–2:

```bash
python -m src.task3_sentiment.make_kaggle_notebook --phases 3
kaggle kernels push -p kaggle/sentiment --accelerator NvidiaTeslaT4
```

`predict.classify()` memilih model dengan macro-F1 validasi tertinggi:
- C-ind (`cind-*`): untuk teks Indonesia, termasuk keluaran MT.
- C-local (`multi5-nusabert`): untuk teks jav/sun/min/mad/btk tanpa terjemahan.
- 3 kelas (`nx-*-ind`): dipakai dengan `classes=3`.

## Evaluasi end-to-end E1–E4

Butuh ketiga model (LID, MT, sentimen). Evaluasi berjalan di senti-test jav/sun/min/mad/btk (1.200 kalimat per bahasa).

```bash
python -m src.pipeline.evaluate_e2e --limit 40   # smoke test
python -m src.pipeline.evaluate_e2e              # sekitar 1,5 jam di CPU saat pertama kali, karena menerjemahkan 3.600 kalimat
```

Terjemahan disimpan di `results/e2e_translations.csv`, jadi run berikutnya cukup beberapa menit. Kalau terputus, run berikutnya melanjutkan dari kalimat terakhir yang sudah diterjemahkan.

| Keluaran | Isi |
|---|---|
| `results/e2e_results.csv` | akurasi dan macro-F1 E1–E4 per bahasa |
| `results/e2e_summary.csv` | macro-F1 per bahasa, biaya MT (E1−E2), biaya LID (E2−E4), untung pipeline (E2−E3) |
| `results/e2e_preds.csv` | prediksi per kalimat untuk keempat konfigurasi, beserta tebakan LID dan chrF++ |
| `results/e2e_error_cases.csv` | kalimat yang benar di E1 tapi salah di E2. Kolom `hint` diisi otomatis, kolom `category` dan `note` diisi manual dan tetap dipertahankan saat skrip dijalankan ulang |
| `results/e2e_lid_errors.csv` | jumlah error E4 yang disebabkan LID salah tebak |
| `results/e2e_chrf_vs_prob.png` | chrF++ terjemahan vs probabilitas label benar |

mad dan btk tidak didukung MT. Karena itu E2 dan E4 untuk kedua bahasa ini memakai C-local, sesuai spec 7.3.

## Kontrak modul

Jangan ubah nama fungsi atau key keluaran tanpa sepakat bersama. `demo.py` dan `src/pipeline/` bergantung padanya.

| Modul | Fungsi | Keluaran |
|---|---|---|
| `src.task1_lid.predict` | `predict(text)` | `lang, confidence, top3, is_mixed, token_langs, mix_ratio` |
| `src.task2_mt.predict` | `translate(text, src_lang)` | `translation, model` |
| `src.task3_sentiment.predict` | `classify(text, lang="ind")` | `label, confidence, probs` |

## Struktur

```
demo.py                 CLI demo (Orang A)
docs/                   spesifikasi, panduan anotasi
reports/                laporan dan slide yang sudah dikumpulkan
diagrams/               diagram BEAM
data/raw/               hasil unduhan, jangan diedit (tidak di-commit)
data/processed/         holdout_ids.txt dan dataset per task
src/data/               download, build_splits, clean (Orang A)
src/common/             utilitas latih bersama (Orang B)
src/task1_lid/          Orang A
src/task2_mt/           Orang B
src/task3_sentiment/    Orang C
src/pipeline/           integrasi dan evaluasi E1-E4 (Orang C)
models/                 bobot model (tidak di-commit)
results/                {task}_results.csv dan grafik
```

## Konvensi

- Seed `42` di semua tempat.
- Setiap eksperimen menulis satu baris ke `results/{task}_results.csv` dengan kolom `exp_id, model, lang, config, metric_name, value, timestamp, seed`.
- Setiap skrip latih menyimpan `config.json` di samping model.
- Data latih MT **wajib** membuang id di `data/processed/holdout_ids.txt` (lihat spec Bagian 3).
- Baca CSV dengan pandas. Jangan pakai `datasets.load_dataset`.

## Dataset

NusaWrites (Cahyawijaya et al., 2023), NusaX (Winata et al., 2022), code_mixed_jv_id, identifikasi_bahasa. Detail lisensi dan ukuran ada di spec Bagian 2.
