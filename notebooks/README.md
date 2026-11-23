# Notebook

| Berkas | Isinya | Keluaran tersimpan? |
| --- | --- | --- |
| `00_data_exploration.ipynb` | penelusuran awal keempat sumber data | ya |
| `01_data_pipeline.ipynb` | unduh, verifikasi, bersihkan, bagi split | ya |
| `02_baselines_all_tasks.ipynb` | baseline sederhana untuk ketiga task | ya |
| `03_mt_nllb_zero_shot_baseline.ipynb` | NLLB-600M tanpa latihan tambahan, sebagai pembanding | ya |
| `04_mt_indobart_finetune_main_model.ipynb` | fine-tune IndoBART-v2, penerjemah yang dipakai sistem | tidak |
| `05_mt_training_data_size_ablation.ipynb` | pengaruh memangkas data latih jadi 25% dan 50% | tidak |
| `06_mt_per_language_models.ipynb` | model terpisah per bahasa, dibanding satu model gabungan | tidak |
| `07_mt_beam_width_and_nusax_test.ipynb` | pengaruh lebar beam, dan pengujian di sumber kalimat lain | tidak |
| `08_mt_b5_training_data_variant.ipynb` | varian data latih B5 | tidak |
| `09_sentiment_145_runs_c1_c9.ipynb` | 145 run penilaian nada, eksperimen C1 sampai C9 | ya |
| `10_sentiment_cind_10_epochs_and_3class_export.ipynb` | C-ind 10 epoch, dan menyimpan model 3 kelas untuk Madura dan Batak | ya |
| `11_sentiment_cind_mt_mix.ipynb` | C-ind dilatih pada terjemahan manusia sekaligus keluaran mesin | tidak |

## Kenapa sebagian tidak menyimpan keluaran

Notebook 00-02 dijalankan di komputer lokal, jadi hasilnya tersimpan di dalam
berkas dan bisa dibaca langsung.

Notebook 03-11 butuh GPU sehingga dijalankan di Kaggle. Sebagiannya sudah
diunduh kembali dari Kaggle sehingga keluarannya ikut tersimpan; sisanya masih
berupa versi yang dikirim ke Kaggle, jadi sel keluarannya kosong. Kolom ketiga
pada tabel di atas menandai yang mana. Angka hasilnya tidak hilang: semuanya
sudah digabungkan ke `results/`.

Notebook ini mandiri. Modul yang diperlukan ditulis ulang ke dalam sel memakai
`%%writefile`, karena repositori GitHub proyek ini privat sehingga `git clone`
tidak bisa dipakai dari Kaggle.

## Versi yang sudah dijalankan

Untuk mendapatkan notebook lengkap dengan keluaran, unduh dari Kaggle lewat
tombol **Download code** di halaman kernel:

| Notebook | Kernel |
| --- | --- |
| 03 | <https://www.kaggle.com/code/rakadaffa/gado-nllb-zero-shot> |
| 04 | <https://www.kaggle.com/code/tkanigara/gado-indobart-timur> |
| 05 | <https://www.kaggle.com/code/tkanigara/gado-mt-b2> |
| 06 | <https://www.kaggle.com/code/tkanigara/gado-mt-b3> |
| 07 | <https://www.kaggle.com/code/tkanigara/gado-mt-b4-b6> |
| 08 | <https://www.kaggle.com/code/tkanigara/gado-mt-b5> |
| 09 | <https://www.kaggle.com/code/rakadaffa/gado-sentiment> |
| 10 | <https://www.kaggle.com/code/rakadaffa/gado-sentiment-phase4> |
| 11 | <https://www.kaggle.com/code/rakadaffa/gado-sentiment-phase5> |

Kernel `tkanigara/*` milik Muhammad Timur Kanigara, sisanya milik Raka Daffa
Iftikhaar. Kernel privat hanya bisa diunduh oleh pemiliknya.

Salinan yang sama juga tersimpan di `kaggle/<nama>/` bersama
`kernel-metadata.json`, yaitu bentuk yang dipakai `kaggle kernels push`.
