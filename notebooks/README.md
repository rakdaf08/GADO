# Notebook

Urutannya mengikuti pipeline: data, baseline, lalu Task 1 (LID), Task 2 (MT), dan Task 3 (sentimen).

| Berkas | Isinya | Dijalankan di | Keluaran tersimpan? |
| --- | --- | --- | --- |
| `00_data_exploration.ipynb` | penelusuran awal keempat sumber data | lokal | ya |
| `01_data_pipeline.ipynb` | unduh, verifikasi, bersihkan, bagi split | lokal | ya |
| `02_baselines_all_tasks.ipynb` | baseline sederhana untuk ketiga task | lokal | ya |
| `03_lid_train_and_experiments.ipynb` | LID kalimat dan token di CPU, eksperimen A1-A9 | lokal | ya |
| `04_lid_nusabert_sentence_a1.ipynb` | NusaBERT-base untuk LID kalimat (A1) | Kaggle | ya |
| `05_lid_nusabert_token_a7.ipynb` | NusaBERT-base untuk LID token (A7) | Kaggle | ya |
| `06_mt_nllb_zero_shot_baseline.ipynb` | NLLB-600M tanpa latihan tambahan, sebagai pembanding | Kaggle | ya |
| `07_mt_indobart_finetune_main_model.ipynb` | fine-tune IndoBART-v2, penerjemah yang dipakai sistem | Kaggle | tidak |
| `08_mt_training_data_size_ablation.ipynb` | data latih dipangkas jadi 25% dan 50% (B2) | Kaggle | tidak |
| `09_mt_per_language_models.ipynb` | model terpisah per bahasa (B3) | Kaggle | tidak |
| `10_mt_beam_width_and_nusax_test.ipynb` | lebar beam (B4) dan uji di NusaX (B6) | Kaggle | tidak |
| `11_mt_b5_training_data_variant.ipynb` | varian data latih B5 | Kaggle | tidak |
| `12_sentiment_145_runs_c1_c9.ipynb` | 145 run sentimen, eksperimen C1-C9 | Kaggle | ya |
| `13_sentiment_cind_10_epochs_and_3class_export.ipynb` | C-ind 10 epoch, ekspor model 3 kelas untuk Madura dan Batak | Kaggle | ya |
| `14_sentiment_cind_mt_mix.ipynb` | C-ind dilatih pada terjemahan manusia dan keluaran MT | Kaggle | ya |

Notebook 00-03 dijalankan di komputer lokal. Notebook 03 membaca hasil yang sudah tersimpan di `results/` dan tidak melatih ulang, karena fastText tidak menghasilkan angka yang persis sama di setiap run.

Notebook 04-14 butuh GPU sehingga dijalankan di Kaggle. Sebagian sudah diunduh kembali beserta keluarannya; sisanya masih versi yang dikirim ke Kaggle, jadi sel keluarannya kosong. Angka hasilnya tidak hilang: semuanya sudah digabungkan ke `results/`.

Notebook Kaggle bersifat mandiri. Modul yang diperlukan ditulis ulang ke dalam sel memakai `%%writefile`, karena repositori GitHub proyek ini privat sehingga `git clone` tidak bisa dipakai dari Kaggle. Salinan yang dikirim ke Kaggle juga tersimpan di `kaggle/<nama>/` bersama `kernel-metadata.json`.

## Versi yang sudah dijalankan

| Notebook | Kernel |
| --- | --- |
| 04 | <https://www.kaggle.com/code/kefaskurniajonathan/gado-lid-nusabert> |
| 05 | <https://www.kaggle.com/code/kefaskurniajonathan/gado-lid-token-nusabert> |
| 06 | <https://www.kaggle.com/code/rakadaffa/gado-nllb-zero-shot> |
| 07 | <https://www.kaggle.com/code/tkanigara/gado-indobart-timur> |
| 08 | <https://www.kaggle.com/code/tkanigara/gado-mt-b2> |
| 09 | <https://www.kaggle.com/code/tkanigara/gado-mt-b3> |
| 10 | <https://www.kaggle.com/code/tkanigara/gado-mt-b4-b6> |
| 11 | <https://www.kaggle.com/code/tkanigara/gado-mt-b5> |
| 12 | <https://www.kaggle.com/code/rakadaffa/gado-sentiment> |
| 13 | <https://www.kaggle.com/code/rakadaffa/gado-sentiment-phase4> |
| 14 | <https://www.kaggle.com/code/rakadaffa/gado-sentiment-phase5> |

Kernel `kefaskurniajonathan/*` milik Kefas Kurnia Jonathan, `tkanigara/*` milik Muhammad Timur Kanigara, sisanya milik Raka Daffa Iftikhaar. Kernel privat hanya bisa diunduh oleh pemiliknya.
