# Notebook

Dua jenis notebook ada di sini.

**00–02 dijalankan lokal** dan keluarannya tersimpan di dalam berkas, jadi bisa
dibaca langsung tanpa menjalankan ulang.

**03–11 dijalankan di Kaggle** karena butuh GPU. Notebook ini mandiri: modul yang
diperlukan ditulis ulang ke dalam sel memakai `%%writefile`, sebab repositori
GitHub proyek ini privat sehingga `git clone` tidak bisa dipakai dari Kaggle.
Keluarannya tidak disimpan di dalam berkas; hasilnya diunduh terpisah dan sudah
digabungkan ke `results/`.

| Berkas | Isinya |
| --- | --- |
| `00_eksplorasi_data.ipynb` | penelusuran awal keempat sumber data |
| `01_pipeline_penyiapan_data.ipynb` | unduh, verifikasi, bersihkan, bagi split |
| `02_baseline_ketiga_task.ipynb` | baseline sederhana untuk ketiga task |
| `03_mt_baseline_nllb_tanpa_latihan.ipynb` | NLLB-600M tanpa latihan tambahan, sebagai pembanding |
| `04_mt_latih_indobart_model_utama.ipynb` | fine-tune IndoBART-v2, penerjemah yang dipakai sistem |
| `05_mt_ablasi_ukuran_data_latih.ipynb` | pengaruh memangkas data latih jadi 25% dan 50% |
| `06_mt_satu_model_per_bahasa.ipynb` | model terpisah per bahasa, dibanding satu model gabungan |
| `07_mt_ablasi_lebar_beam_dan_uji_nusax.ipynb` | pengaruh lebar beam, dan pengujian di sumber kalimat lain |
| `08_mt_varian_data_latih_b5.ipynb` | varian data latih B5 |
| `09_sentimen_145_run_c1_c9.ipynb` | 145 run penilaian nada, eksperimen C1 sampai C9 |
| `10_sentimen_cind_10_epoch_dan_ekspor_3kelas.ipynb` | melatih C-ind lebih lama, dan menyimpan model 3 kelas untuk Madura dan Batak |
| `11_sentimen_cind_campur_terjemahan_mesin.ipynb` | melatih C-ind pada terjemahan manusia sekaligus keluaran mesin |

Berkas yang sama juga tersimpan di `kaggle/<nama>/` bersama
`kernel-metadata.json`, yaitu bentuk yang dipakai `kaggle kernels push`. Salinan
di folder ini untuk dibaca; salinan di `kaggle/` untuk dijalankan.
