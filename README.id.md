# GADO

**G**uess language, tr**A**nslate, **D**etect **O**pinion.

*[English](README.md) · Bahasa Indonesia*

GADO membaca satu kalimat berbahasa daerah Indonesia — atau kalimat campuran
"bahasa gado-gado" — lalu menebak bahasanya, menerjemahkannya ke bahasa
Indonesia bila perlu, dan menyimpulkan apakah isinya bernada negatif, netral,
atau positif.

```text
"tapi ujunge ngilang yo podo wae min"
        |
        v
  [1] bahasa apa?        -> jawa (yakin 97%)
  [2] terjemahkan        -> "tapi ujungnya hilang ya sama saja min"
  [3] nada kalimatnya    -> negatif (yakin 91%)
```

## Masalah yang ingin dijawab

Indonesia punya lebih dari 700 bahasa daerah, tetapi hampir semua alat analisis
teks hanya bekerja untuk bahasa Indonesia baku. Akibatnya opini yang ditulis
dalam bahasa Jawa, Sunda, Minangkabau, atau campuran keduanya dengan bahasa
Indonesia tidak terbaca oleh alat apa pun.

GADO mencoba satu pendekatan sederhana untuk itu: daripada melatih satu model
analisis sentimen baru untuk setiap bahasa daerah — yang butuh data berlabel
dalam jumlah besar untuk tiap bahasa — terjemahkan dulu ke bahasa Indonesia,
lalu pakai model sentimen bahasa Indonesia yang sudah jauh lebih baik.

## Apa yang bisa dilakukan

| Kemampuan | Cakupan |
| --- | --- |
| Mengenali bahasa satu kalimat | 12 bahasa daerah Indonesia |
| Mengenali bahasa tiap kata | menandai kalimat campuran, misalnya Jawa-Indonesia |
| Menerjemahkan ke bahasa Indonesia | Jawa, Sunda, Minangkabau |
| Menilai nada kalimat | 6 bahasa: Indonesia, Jawa, Sunda, Minangkabau, Madura, Batak Toba |

Tiga tingkat cakupan, dan GADO menyatakannya terus terang untuk tiap kalimat:

| Bahasa | Yang didapat |
| --- | --- |
| Indonesia, Jawa, Sunda, Minangkabau | nada **negatif, netral, atau positif** |
| Madura, Batak Toba | nada **negatif atau positif** saja, dengan peringatan bahwa netral belum tersedia |
| Betawi, Makassar, Melayu Ambon, Bima, Musi, Rejang | bahasanya dikenali, tetapi **nadanya tidak dinilai** |

Enam bahasa terakhir memang dikenali dengan baik, tetapi belum ada model nada
yang dilatih untuk bahasa tersebut. Daripada menjawab dengan yakin memakai model
yang tidak mengenalnya, GADO memilih mengatakan bahwa jawabannya belum tersedia.

## Mencobanya

Butuh Python 3.10 atau lebih baru.

```bash
pip install -r requirements.txt
```

Bobot model tidak disertakan di repositori ini karena ukurannya besar. Unduh
dari Hugging Face Hub ke dalam folder `models/`:

```bash
pip install -U huggingface_hub

hf download rakdaf08/gado-lid           --local-dir models/task1
hf download rakdaf08/gado-mt-indobart   --local-dir models/task2
hf download rakdaf08/gado-sentiment     --local-dir models/task3
```

Hasilnya susunan folder yang diharapkan kode:

```text
models/
  task1/sentence/              pengenal bahasa per kalimat
  task1/token/                 pengenal bahasa per kata
  task2/indobart-multi/best/   penerjemah ke bahasa Indonesia
  task3/                       model sentimen
```

Setelah bobot lengkap, GADO berjalan sepenuhnya di komputer sendiri tanpa
koneksi internet dan tanpa mengirim teks ke mana pun.

### Lewat terminal

```bash
python demo.py
```

Ketik kalimat pada prompt `Teks>`, tekan Enter, lanjutkan dengan kalimat
berikutnya. Ketik `:q` untuk selesai. Setiap kalimat menghasilkan tebakan
bahasa, terjemahan bila tersedia, nada kalimat, skor tiap label, dan waktu
proses. Model dimuat saat kalimat pertama, jadi hasil pertama paling lambat.

Satu kalimat saja, tanpa masuk ke mode interaktif:

```bash
python demo.py --text "tapi ujunge ngilang yo podo wae min"
```

Sekumpulan kalimat dari berkas, hasilnya disimpan sebagai CSV:

```bash
python demo.py --file demo_examples.txt --out hasil.csv
```

Baik lewat terminal maupun peramban, nada bisa dinilai dengan **tiga pilihan**
(negatif, netral, positif) atau **dua pilihan** (negatif, positif). Di terminal
gunakan `--classes 2`; di peramban pilih modenya di atas kotak teks. Keduanya
memakai model yang berbeda, dan hasilnya menyebutkan model mana yang dipakai.

`demo_examples.txt` berisi sepuluh contoh bawaan: kalimat netral, positif,
negatif, beberapa bahasa daerah, satu kalimat campuran, dan kalimat pendek.

### Lewat halaman web

```bash
python web_demo.py
```

Buka <http://127.0.0.1:5000>, masukkan kalimat atau pilih salah satu contoh,
pilih tiga atau dua pilihan nada, lalu tekan **Proses teks**. Halaman menampilkan bahasa, terjemahan bila
diperlukan, nada kalimat, tingkat keyakinan, dan peringatan bila ada. Server
berjalan lokal; tekan `Ctrl+C` di terminal untuk menghentikannya.

Kalau bobot disimpan di tempat lain, arahkan lewat variabel lingkungan
`GADO_LID_MODEL_DIR`, `GADO_LID_TOKEN_DIR`, `GADO_MT_MODEL_DIR`, dan
`GADO_SENTI_MODEL_DIR`. Contoh:

```powershell
$env:GADO_MT_MODEL_DIR = "D:/bobot/indobart-multi/best"
python web_demo.py
```

## Seberapa baik hasilnya

Semua angka di bawah diukur pada data uji yang tidak pernah dilihat saat
pelatihan.

| Tahap | Ukuran | Hasil |
| --- | --- | --- |
| Mengenali bahasa | akurasi | 97% |
| Menerjemahkan | BLEU / chrF++ | 34,3 / 56,6 |
| Menilai nada kalimat (tiga pilihan) | macro-F1 | 0,91 |
| **Seluruh rangkaian, lima bahasa** | macro-F1 | **0,86** |

Angka penerjemahan adalah rerata Jawa, Sunda, dan Minangkabau; sebagai
pembanding, menyalin kalimat asli tanpa menerjemahkan memberi BLEU 25,5. Baris
terakhir diukur pada 1.200 kalimat untuk tiap bahasa: Jawa, Sunda, Minangkabau,
Madura, dan Batak Toba.

Tiga temuan dari pengujian itu:

**Menebak bahasa hampir tidak merugikan.** Memberi tahu GADO bahasa kalimatnya
tidak lebih baik daripada membiarkannya menebak sendiri — selisihnya nol. Tahap
pengenalan bahasa sudah cukup akurat untuk tidak menjadi sumber masalah.

**Menerjemahkan dulu memang membantu, tetapi hanya untuk bahasa yang didukung.**
Untuk bahasa Sunda, jalur terjemahan menaikkan hasil 4 poin dibanding menilai
teks aslinya langsung. Jawa dan Minangkabau juga naik. Madura dan Batak Toba
tidak berubah sama sekali, karena keduanya belum punya mesin penerjemah dan
tetap dinilai langsung.

**Terjemahan adalah titik lemahnya.** Dari batas atas 0,90 — hasil bila
terjemahannya dikerjakan manusia — sistem turun ke 0,86. Hampir seluruh
selisih itu berasal dari kesalahan terjemahan, bukan dari kesalahan menebak
bahasa. Di situlah perbaikan berikutnya paling berdampak.

## Batasan yang perlu diketahui

- Dilatih dan diuji pada teks pendek satu kalimat. Paragraf panjang belum diuji.
- Model pengenal bahasa akurat pada jenis teks yang serupa dengan data
  latihnya. Diuji pada sumber teks yang berbeda, akurasinya turun cukup jauh.
- Skor keyakinan sentimen sudah dikalibrasi untuk model dua pilihan, jadi
  angkanya mendekati peluang benar yang sesungguhnya. Model tiga pilihan yang
  dipakai demo masih memakai skor aslinya, karena data penyetelannya terlalu
  sedikit untuk dikalibrasi dengan aman; untuk model itu angkanya menunjukkan
  urutan keyakinan, bukan peluang sebenarnya.
- Hanya tiga bahasa yang bisa diterjemahkan, dan hanya enam bahasa yang bisa
  dinilai nadanya. Enam bahasa sisanya dikenali tetapi tidak dinilai.
- Bukan alat siap pakai untuk keputusan penting. Ini hasil penelitian tugas
  kuliah.

## Data dan rujukan

Dibangun di atas empat himpunan data terbuka:

| Data | Perannya di GADO | Lisensi |
| --- | --- | --- |
| **NusaWrites** (Cahyawijaya dkk., 2023) | data latih utama ketiga tahap | Apache-2.0 |
| **NusaX** (Winata dkk., 2022) | penilaian nada tiga pilihan, pengujian lintas sumber, kamus | CC BY-SA 4.0 |
| **code_mixed_jv_id** | pengujian pada kalimat campuran Jawa-Indonesia | CC BY 3.0 |
| **identifikasi_bahasa** | pengujian pengenalan bahasa di luar domain latih | Apache-2.0 |

Pengenalan bahasa per kata dilatih pada 150 kalimat yang dianotasi sendiri oleh
tim, tersedia di `data/annotation/`.

Penerjemahan memakai IndoBART, penilaian nada kalimat memakai IndoBERT dan
NusaBERT.

## Lisensi

Kode di repositori ini dirilis dengan [Apache License 2.0](LICENSE). Himpunan
data di atas memakai lisensinya masing-masing seperti tertera di tabel — perlu
dicatat NusaX memakai CC BY-SA 4.0 yang mensyaratkan share-alike pada datanya.

## Tentang proyek ini

Tugas besar mata kuliah IF5153 Advanced Natural Language Processing, Institut
Teknologi Bandung — Kelompok 10.

| Bagian | Pengembang |
| --- | --- |
| Pengenalan bahasa | Kefas Kurnia Jonathan (13523113) |
| Penerjemahan | Muhammad Timur Kanigara (13523055) |
| Analisis sentimen dan integrasi | Raka Daffa Iftikhaar (13523018) |
