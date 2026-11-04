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
