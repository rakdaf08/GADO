# GADO IndoBART - Kaggle CLI

Notebook private: https://www.kaggle.com/code/tkanigara/gado-indobart-timur

Pengerjaan dan pemantauan memakai CLI. Tidak memerlukan kontrol browser/laptop.
Login CLI menggunakan akun Kaggle `tkanigara`; kredensial tidak disimpan di repo.

## Run pada 12 November 2026

- Versi 1: smoke test GPU berhasil, dua langkah training dan dua validasi.
- Versi 2: training penuh, 16.356 pasangan train, 2.547 validasi, tiga bahasa.
  Maksimal 10 epoch / 5.120 optimizer steps, early stopping pada macro chrF++.
- Hasil versi 2 **COMPLETE**: berhenti pada epoch 6 (3.072 langkah), memilih
  checkpoint epoch 3 (`checkpoint-1536`), chrF++ validasi 55,828.
- Arsip hasil sudah diunduh; model terbaik terpasang pada
  `models/task2/indobart-multi/best/`. Prediksi dan skor sudah digabung ke `results/`.
- GPU Tesla T4; satu GPU diekspos ke proses training. Batch 4, accumulation 8.
- Perbaikan: dependensi Python 3.13 dan adapter tokenizer kompatibel dengan
  Transformers 4.57.6. Fixture memastikan ID token asli tetap sama.
- Status run bersifat dinamis: gunakan perintah di bawah untuk status terbaru.

| Bahasa | BLEU test | chrF++ test | BLEU NLLB zero-shot |
|---|---:|---:|---:|
| Jawa | 30,56 | 53,00 | 28,68 |
| Sunda | 33,34 | 55,88 | 28,34 |
| Minang | 38,88 | 60,97 | 35,97 |

Per bahasa: 2.000 kalimat test. Semua skor dihitung ulang dari prediksi yang
diunduh dan cocok dengan metadata Kaggle (SacreBLEU 2.6.0). Early stopping pada
epoch 6 adalah perilaku normal; epoch terbaik dipilih dari validasi, bukan test.
Peringatan missing keys pada embedding checkpoint berasal dari bobot yang
dibagi: encoder, decoder, dan LM head sudah diperiksa menunjuk bobot yang sama.

## Verifikasi dan inference lokal

```powershell
.venv/Scripts/python.exe -m src.task2_mt.verify_run
.venv/Scripts/python.exe -m src.task2_mt.predict --lang jav --text "aku ora seneng karo layanan iki"
```

Contoh tersebut menghasilkan `saya tidak suka dengan layanan ini`. Pemeriksaan
CPU pada enam kalimat test menghasilkan teks yang sama dengan hasil GPU.
Audit tersimpan pada `results/task2_run_verification.json` dan
`results/task2_local_inference_verification.json`.

## Status dan log

```powershell
$env:PYTHONIOENCODING = 'utf-8'
kaggle kernels status tkanigara/gado-indobart-timur/2
kaggle kernels logs tkanigara/gado-indobart-timur/2 --follow
```

Encoding UTF-8 menghindari error progress bar Unicode pada terminal Windows.
Log tanpa `--follow` dapat kosong selama run masih berjalan; gunakan mode
follow untuk log live. Berhenti mengikuti log tidak menghentikan training server.

## Ambil hasil setelah selesai

```powershell
kaggle kernels output tkanigara/gado-indobart-timur/2 -p kaggle/indobart_finetune/output/full-v2 --file-pattern 'gado-indobart-results\.zip$'
```

Arsip berisi `best/`, konfigurasi, history training, dan hasil evaluasi. Untuk
resume, unduh juga direktori run dengan checkpoint optimizer dari Output Kaggle.
Evaluasi otomatis dilakukan setelah training penuh selesai. Status RUNNING
belum berarti skor final atau bobot final tersedia.

## Buat run berikutnya

```powershell
python -m src.task2_mt.make_training_notebook --full-training --kernel tkanigara/gado-indobart-timur
kaggle kernels push -p kaggle/indobart_finetune --accelerator NvidiaTeslaT4 --timeout 43200
```

`push` membuat versi baru dan memulai run baru. Untuk hanya memantau run yang
sedang berjalan, gunakan `status`/`logs`, jangan mengulang `push`.
