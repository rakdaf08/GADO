# GADO B4 dan B6 - evaluasi saja

Notebook private: https://www.kaggle.com/code/tkanigara/gado-mt-b4-b6

Versi 1 **COMPLETE**. Hasil sudah diunduh dan digabungkan ke
`results/task2_results.csv`; seluruh 32 baris sebelumnya dipertahankan,
ditambah 30 baris skor B4/B6.

- Model: checkpoint terbaik dari `tkanigara/gado-indobart-timur`, versi 2.
- SHA-256 bobot: `452ac46263150a6bd97728cae0dfdbfa902a5ae69d14b3fd19568905e5346fde`.
- B4: beam 1, 4, 5, 8; masing-masing 2.000 test × tiga bahasa.
- B6: beam 5; 400 test NusaX × tiga bahasa, tanpa adaptasi/training NusaX.
- Timing: satu Tesla T4, FP32, batch 4, empat warmup per bahasa/beam.
  Waktu mencakup tokenisasi, generation, dan decoding; tidak mencakup loading model/warmup.
- Beam 5 dijalankan ulang agar kondisi pengukuran sama dengan beam lain.
- Test B4 adalah evaluasi ablation, bukan dasar klaim tuning hyperparameter pada validasi.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
kaggle kernels status tkanigara/gado-mt-b4-b6/1
kaggle kernels logs tkanigara/gado-mt-b4-b6/1 --follow
```

Unduh ulang hasil:

```powershell
kaggle kernels output tkanigara/gado-mt-b4-b6/1 -p kaggle/mt_b4_b6/output --file-pattern 'gado-b4-b6-results\.zip$'
```

Arsip berisi skor, prediksi, metadata timing, manifest model, tabel ringkasan,
dan audit. Jumlah keseluruhan: 25.200 prediksi (24.000 B4 + 1.200 B6).
Audit di Kaggle dan audit ulang lokal sama-sama lulus (`verified: true`):
25.200 prediksi cocok dengan ID, sumber, dan referensi test; penghitungan ulang
BLEU/chrF++ cocok dengan skor dan signature yang tersimpan. Perintah audit:
`python -m src.task2_mt.verify_b4_b6`.

## Hasil B4

Rata-rata aritmetika tiga bahasa untuk skor; throughput dihitung sebagai
6.000 kalimat dibagi total waktu tiga bahasa, bukan rata-rata throughput.

| Beam | BLEU macro | chrF++ macro | Kalimat/detik |
| --- | ---: | ---: | ---: |
| 1 | 33.81 | 56.06 | 11.78 |
| 4 | 34.21 | 56.58 | 9.44 |
| 5 | 34.26 | 56.62 | 9.60 |
| 8 | 34.33 | 56.69 | 8.97 |

Beam 8 mendapat skor tertinggi, dengan kenaikan kecil terhadap beam 5
(+0,064 BLEU dan +0,072 chrF++ macro). Beam 1 paling cepat pada pengukuran
ini. Timing hanya satu pengulangan per konfigurasi: perbedaan kecil, seperti
beam 4 versus 5, tidak cukup untuk menyimpulkan keunggulan kecepatan umum.
Default beam 5 tetap dipertahankan; test set tidak dipakai untuk memilih
hyperparameter baru. Skor beam 5 cocok dengan B1 sebelumnya.

## Hasil B6

Evaluasi lintas dataset pada NusaX test, 400 kalimat per bahasa.

| Bahasa | BLEU | chrF++ |
| --- | ---: | ---: |
| Jawa | 35.94 | 62.91 |
| Sunda | 35.20 | 62.20 |
| Minang | 46.49 | 70.69 |

Angka ini memakai referensi dan distribusi NusaX; selisih terhadap B1 pada
NusaWrites tidak membuktikan peningkatan model. Tidak ada training atau
adaptasi NusaX dalam run ini.

Artefak lokal:

- `results/task2_b4_b6_summary.csv`: 15 evaluasi beserta skor dan timing.
- `results/task2_b4_beam_summary.csv`: agregat B4 di atas.
- `results/task2_b4_b6_manifest.json`: asal checkpoint, hash, GPU, versi Torch.
- `results/task2_b4_b6_verification.json`: hasil pemeriksaan 25.200 prediksi.
- `results/task2_preds/B4-*` dan `B6-*`: prediksi, ID, sumber, referensi,
  konfigurasi, serta signature SacreBLEU.
