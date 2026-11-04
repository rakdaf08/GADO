# Project Specification
## Indonesian Local Language & Code-Mixed Text Understanding

**Pipeline:** Language Identification (Text Classification) → Local Language to Indonesian Translation (Seq2Seq / NMT) → Sentiment Analysis

**Mata kuliah:** IF5153 Advanced Natural Language Processing, ITB
**Tim:** 3 orang, 1 task per orang
**Luaran:** demo lewat command prompt + PPT berisi penjelasan algoritma, hasil eksperimen, dan analisis error

> Semua angka dataset di dokumen ini sudah diverifikasi dengan mengunduh file aslinya, bukan dikutip dari abstrak paper. Perintah verifikasinya ada di Lampiran A. Jalankan ulang sebelum mulai supaya kalian yakin sendiri.

---

## 1. Ringkasan dan Pembagian Peran

| Peran | Task NLP (1 per orang) | Jenis | Metrik utama | Komponen bersama yang dimiliki |
|---|---|---|---|---|
| **Orang A** | Language Identification | Klasifikasi teks, 12 kelas + token-level | Accuracy, macro-F1 | Pipeline data (`src/data/`) dan `demo.py` |
| **Orang B** | Machine Translation (daerah → Indonesia) | Seq2Seq | BLEU, chrF++ | Infrastruktur pelatihan dan konvensi pencatatan hasil |
| **Orang C** | Sentiment Analysis | Klasifikasi teks, 2–3 kelas + transfer lintas bahasa | Accuracy, macro-F1 | Evaluasi end-to-end (`src/pipeline/`) dan protokol evaluasi manusia |

Ketiganya digabung jadi satu pipeline. Nilai jual utama presentasi adalah **analisis propagasi error**: mengukur berapa besar akurasi sentimen turun ketika masukannya berupa terjemahan mesin, dibandingkan terjemahan manusia. Eksperimen ini mungkin dilakukan karena datanya paralel dan berlabel sama.

**Tentang keseimbangan beban.** Tiap orang tetap memegang tepat satu task NLP sesuai syarat tugas. Kolom paling kanan bukan task tambahan, melainkan komponen bersama yang dimiliki secara eksplisit, supaya tidak jatuh ke satu orang saja di akhir. Secara alami Task 2 paling berat di sisi komputasi, sedangkan Task 1 paling ringan. Karena itu cakupan Task 1 dan Task 3 sudah diperluas dan komponen bersama dibagi timpang sengaja, supaya total jam kerja manusia setara. Rinciannya beserta perkiraan jam ada di **Bagian 13**. Cek ulang neraca ini di checkpoint minggu 4 dan 6, dan geser pekerjaan kalau ternyata meleset.

### Bahasa yang dicakup

| Cakupan | Bahasa | Alasan |
|---|---|---|
| **Inti (wajib)** | Jawa (jav), Sunda (sun), Minang (min) | Tersedia lengkap di NusaWrites (latih) + NusaX (uji lintas dataset) + didukung NLLB (baseline) |
| **Tambahan (jika sempat)** | Madura (mad), Batak (btk) | Ada di NusaWrites dan NusaX, tapi tidak didukung NLLB |
| **LID saja** | 11 bahasa NusaWrites + Indonesia = 12 kelas | Label tersedia gratis dari korpus paralel |

Task 1 mengenali 12 bahasa, tapi Task 2 hanya menerjemahkan bahasa inti. Ini disengaja dan harus ditangani di kode integrasi (lihat Bagian 7.3).

---

## 2. Data

### 2.1 Sumber dan lisensi

| Dataset | Sumber | Lisensi | Peran |
|---|---|---|---|
| **NusaWrites / NusaTranslation** | `github.com/IndoNLP/nusa-writes`, folder `data/` | Apache-2.0 | **Data latih utama** untuk ketiga task |
| **NusaX** | `github.com/IndoNLP/nusax`, folder `datasets/` | CC BY-SA 4.0 | Uji lintas dataset, sentimen 3 kelas, kamus |
| **code_mixed_jv_id** | Google Sheets via loader SEACrowd | Apache-2.0 (per SEACrowd) | Test set code-mixed dunia nyata |
| **identifikasi_bahasa** | `github.com/joanitolopo/identifikasi-bahasa` | Apache-2.0 | Test set LID out-of-domain |

Cantumkan sitasi Winata et al. 2022 (NusaX) dan Cahyawijaya et al. 2023 (NusaWrites) di slide.

### 2.2 Angka terverifikasi

**NusaWrites `nusa_kalimat-mt`** — total **72.444** pasangan paralel, 11 bahasa. Sesuai klaim README repo.

| Kelompok | Bahasa | train | valid | test |
|---|---|---|---|---|
| Besar | bew, btk, jav, mad, mak, min, sun | 6.600 | 849 | 2.000 |
| Kecil | abs, bhp, mui, rej | 1.000 | 174 | 400 |

Kolom: `id`, `ind_text`, `tgt_text`.

**NusaWrites `nusa_kalimat-senti`** — total 38.713 baris. Per bahasa besar: 5.048 baris (train 3.400 / valid 448 / test 1.200). **Hanya 2 label**: negative 3.562, positive 1.486. Tidak ada netral. Kolom: `id`, `text`, `label`.

**NusaX-senti** — per bahasa: train 500 / valid 100 / test 400. Distribusi train: negatif 192, netral 119, positif 189. 12 bahasa. **3 label.**

**NusaX-MT** — 1.000 kalimat (500/100/400), satu kolom per bahasa, 12 bahasa.

**code_mixed_jv_id** — 977 baris. Kolom: teks Jawa campuran, label (-1/0/1), terjemahan Indonesia. Distribusi: netral 696, positif 146, negatif 135. Sangat timpang.

**identifikasi_bahasa** — 56.445 baris, 3 kelas: Jawa 44.109, Indo 10.044, Ambon 2.292.

### 2.3 Cara unduh (jangan pakai `load_dataset`)

Loader HuggingFace `indonlp/*` dan `SEACrowd/*` masih memakai skrip yang butuh `trust_remote_code`, dan pustaka `datasets` versi 3.x sudah menghapus dukungan itu. Ambil CSV langsung:

```bash
# NusaWrites (data latih utama)
BASE=https://raw.githubusercontent.com/IndoNLP/nusa-writes/main/data
for L in jav sun min mad btk; do
  for T in mt senti emot; do
    for S in train valid test; do
      curl -sS -o "data/raw/nusa_kalimat-$T-$L-$S.csv" "$BASE/nusa_kalimat-$T-$L-$S.csv"
    done
  done
done

# NusaX (uji lintas dataset)
BASE2=https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets
for S in train valid test; do curl -sS -o "data/raw/nusax-mt-$S.csv" "$BASE2/mt/$S.csv"; done
for L in indonesian javanese sundanese minangkabau madurese; do
  for S in train valid test; do
    curl -sS -o "data/raw/nusax-senti-$L-$S.csv" "$BASE2/sentiment/$L/$S.csv"
  done
done

# Test set code-mixed
curl -sSL -o "data/raw/codemix_jv_id.csv" \
  "https://docs.google.com/spreadsheets/d/1mq2VyPEDfXl7K6p5TbRPsaefYwkuy7RQ/export?format=csv&gid=356398080"

# Test set LID out-of-domain
curl -sSL -o "data/raw/identifikasi_bahasa.xlsx" \
  "https://github.com/joanitolopo/identifikasi-bahasa/raw/main/DataKlasifikasi.xlsx"
```

Total unduhan di bawah 10 MB.

---

## 3. Aturan Split dan Pencegahan Kebocoran Data

**Baca bagian ini sebelum menulis kode apa pun. Ini masalah nyata yang sudah ditemukan di datanya, bukan kehati-hatian teoretis.**

Di NusaWrites, seluruh 5.048 kalimat bersentimen juga muncul di korpus MT, **tetapi pembagian split-nya tidak sama**. Hasil pengecekan untuk jav, sun, min, mad (angkanya identik untuk keempatnya):

| Split di senti | Split di MT | Jumlah |
|---|---|---|
| train | train | 2.404 |
| train | test | 702 |
| train | valid | 294 |
| **test** | **train** | **829** |
| test | valid | 99 |
| test | test | 272 |
| valid | train | 319 |
| valid | test | 92 |
| valid | valid | 37 |

Artinya: kalau model MT dilatih apa adanya dengan `mt-train`, lalu pipeline diuji dengan `senti-test`, maka **829 kalimat uji sudah pernah dilihat model MT saat latihan**. Hasil end-to-end kalian akan terlihat bagus secara palsu, dan ini jenis kesalahan yang mudah ditanyakan saat presentasi.

**Aturan wajib:**

1. Bangun `data/processed/holdout_ids.txt` berisi semua `id` dari `nusa_kalimat-senti-{lang}-valid.csv` dan `-test.csv`.
2. **Orang B wajib membuang id tersebut dari data latih MT.** Hasilnya: 6.600 → **5.452** baris latih per bahasa (1.148 dibuang). Angka ini sudah diverifikasi untuk jav.
3. Evaluasi end-to-end hanya boleh memakai `senti-test` (1.200 kalimat per bahasa).
4. NusaX aman dipakai apa adanya. Split sentimen dan MT-nya persis sama (irisan dengan split lain = 0), dan label sentimennya identik di 12 bahasa (0 ketidakcocokan). Jadikan NusaX sebagai uji lintas dataset yang bersih.

Skrip pembangun split ini dikerjakan bersama di awal, ditaruh di `src/data/build_splits.py`, dan hasilnya dipakai ketiga orang. **Jangan ada yang bikin split sendiri-sendiri.**

### Pembersihan data bersama

- Buang atau tandai 2 sel berisi teks literal `#ERROR!` di NusaX-MT (satu di kolom sundanese, satu di buginese).
- Normalkan mojibake pada data code-mixed (`Â²`, `ï¿½`), entitas HTML (`&gt`), dan URL.
- Placeholder `[USERNAME]` di NusaWrites dibiarkan apa adanya, jangan dihapus, karena konsisten antara sisi Indonesia dan sisi daerah.
- Laporkan jumlah baris yang dibuang di setiap tahap. Ini masuk slide.

---

## 4. Orang A — Task 1: Language Identification

Cakupan Orang A terdiri atas tiga bagian: (a) LID tingkat kalimat, (b) **LID tingkat token untuk teks campuran**, dan (c) kepemilikan pipeline data bersama serta `demo.py`. Bagian (b) dan (c) ditambahkan supaya beban setara dengan Orang B dan C, karena model LID tingkat kalimat saja hanya butuh waktu latih beberapa menit.

### 4.1 Tujuan

1. **Tingkat kalimat.** Menentukan bahasa dari sebuah kalimat pendek, di antara 12 kelas: `abs, bew, bhp, btk, jav, mad, mak, min, mui, rej, sun, ind`.
2. **Tingkat token.** Untuk kalimat campuran, memberi label bahasa pada setiap kata: `jav`, `ind`, atau `other` (nama diri, angka, URL, emotikon). Bagian inilah yang membuat kata "Code-Mixed" di judul proyek benar-benar ada isinya.

### 4.2 Kontrak input/output

```
Input : string (satu kalimat mentah)
Output: {
  "lang": "jav",
  "confidence": 0.87,
  "top3": [["jav",0.87],["mad",0.06],["ind",0.03]],
  "is_mixed": true,
  "token_langs": [["tapi","ind"],["ujunge","jav"],["ngilang","jav"],["yo","jav"],["podo","jav"],["wae","jav"],["min","other"]],
  "mix_ratio": {"jav": 0.71, "ind": 0.14, "other": 0.14}
}
```

Modul: `src/task1_lid/predict.py`, fungsi `predict(text: str) -> dict`.

Field `is_mixed` bernilai benar jika tidak ada satu bahasa pun yang menguasai lebih dari ambang tertentu (misalnya 80% token). Ambang ini ditentukan secara empiris, bukan ditebak, dan caranya dijelaskan di eksperimen A8.

### 4.3 Data

Label diambil gratis dari korpus paralel. Untuk setiap baris `nusa_kalimat-mt-{lang}-{split}.csv`:
- kolom `tgt_text` → label = `{lang}`
- kolom `ind_text` → label = `ind`

Karena `ind_text` berulang di semua bahasa, ambil sisi Indonesia hanya sekali (deduplikasi berdasarkan `id`), supaya kelas `ind` tidak membengkak.

Perkiraan ukuran kalau memakai 11 bahasa: puluhan ribu kalimat. Laporkan angka pastinya setelah deduplikasi.

**Catatan penting:** kelasnya akan timpang karena 7 bahasa punya 6.600 baris latih dan 4 bahasa hanya 1.000. Tangani dengan salah satu cara berikut, lalu laporkan perbandingannya: (a) biarkan apa adanya, (b) subsampling ke ukuran terkecil, (c) class weight. Perbandingan ketiganya sudah cukup jadi satu eksperimen sendiri.

### 4.3b Data untuk LID tingkat token

Tidak ada dataset siap pakai, jadi bagian ini butuh anotasi kecil. Ini satu-satunya anotasi manual di seluruh proyek, dan sengaja dijaga tetap kecil.

- Ambil **150 kalimat acak** dari `code_mixed_jv_id.csv` (seed 42, catat id-nya).
- Beri label bahasa per kata: `jav`, `ind`, `other`.
- **100 kalimat** dianotasi Orang A sendiri sebagai data latih dan validasi.
- **50 kalimat** dianotasi oleh ketiga anggota secara terpisah sebagai test set, lalu hitung **kesepakatan antar-anotator (Cohen's kappa atau Fleiss' kappa)**. Angka kappa ini wajib masuk slide. Kalau kappa-nya rendah, itu justru temuan: menandakan batas antar bahasa memang kabur pada teks campuran.
- Perbedaan anotasi diselesaikan lewat diskusi, dan aturan yang disepakati ditulis di `docs/annotation_guideline.md` (maksimal 1 halaman).

Sesi anotasi bersama untuk 50 kalimat itu diperkirakan memakan 1 jam, dan dihitung sebagai beban bersama di Bagian 13.

Untuk data latih tambahan tanpa anotasi, bangun **data campuran sintetis**: ambil pasangan paralel dari NusaWrites, lalu sambung potongan kalimat Indonesia dengan potongan kalimat bahasa daerah dari baris yang sama. Label token didapat gratis karena kalian tahu potongan mana berasal dari sisi mana. Bandingkan hasil model yang dilatih data sintetis ini dengan model yang dilatih 100 kalimat asli (eksperimen A7).

### 4.4 Model yang dibandingkan (minimal 3)

| # | Model | Konfigurasi awal |
|---|---|---|
| 1 | **TF-IDF karakter + Linear SVM** | `char_wb` n-gram 2–5, `min_df=2`, `LinearSVC(C=1.0)` |
| 2 | **fastText supervised** | `dim=100, epoch=25, wordNgrams=2, minn=2, maxn=5, lr=0.5` |
| 3 | **Fine-tune NusaBERT-base** | `LazarusNLP/NusaBERT-base`, lr 2e-5, batch 32, 4 epoch, max_len 128 |
| 4 (opsional) | Naive Bayes n-gram karakter | pembanding klasik yang sangat cepat |

Baseline wajib: **majority class**. Cantumkan di tabel supaya terlihat seberapa besar peningkatannya.

Untuk **LID tingkat token**, bandingkan minimal 3 pendekatan:

| # | Model | Konfigurasi awal |
|---|---|---|
| 1 | **Pencarian kamus** | Pakai lexicon NusaX (`datasets/lexicon/javanese.csv`) plus daftar kata Indonesia. Kata yang ada di dua-duanya diberi label ambigu |
| 2 | **CRF atau Logistic Regression per token** | Fitur: n-gram karakter kata, awalan dan akhiran, huruf kapital, kata tetangga kiri dan kanan |
| 3 | **Token classification NusaBERT** | `AutoModelForTokenClassification`, lr 3e-5, batch 16, 10 epoch |

Metrik tingkat token: accuracy per token, macro-F1 tiga kelas, dan **F1 khusus titik peralihan bahasa** (token yang bahasanya berbeda dari token sebelumnya). Metrik terakhir ini yang paling jujur, karena accuracy per token akan tinggi hanya dengan menebak kelas mayoritas.

### 4.5 Eksperimen yang harus dijalankan

| Kode | Eksperimen | Yang diukur |
|---|---|---|
| A1 | Perbandingan 4 model di test set NusaWrites | Accuracy, macro-F1 |
| A2 | Pengaruh rentang n-gram karakter (2-3, 2-5, 3-6) | Sensitivitas fitur |
| A3 | Pengaruh panjang kalimat: bagi test set jadi <5 kata, 5-15, >15 | Titik jatuh model |
| A4 | Penanganan ketimpangan kelas (3 strategi di 4.3) | macro-F1 per kelas |
| A5 | **Uji out-of-domain** ke `identifikasi_bahasa` (kelas Jawa dan Indo saja) | Seberapa jatuh akurasi di data medsos asli |
| A6 | **Uji code-mixed** ke `code_mixed_jv_id` | Distribusi prediksi pada kalimat campuran |
| A7 | **LID tingkat token**: 3 model, dilatih dari data asli vs data sintetis vs gabungan | Accuracy token, macro-F1, F1 titik peralihan |
| A8 | **Kalibrasi dan ambang penolakan.** Plot reliability diagram, hitung ECE, lalu tentukan ambang `is_mixed` dan ambang confidence yang dipakai pipeline di Bagian 7.3 | Ambang yang berdasar data, bukan tebakan |
| A9 | **Dampak praproses** terhadap akurasi: mentah, setelah normalisasi mojibake, setelah pembuangan URL dan emoji | Nilai tambah pembersihan data |

A3, A5, A6, A7, dan A8 adalah bagian yang membuat task ini menarik. A1 saja akan menghasilkan akurasi tinggi dan membosankan.

A8 punya konsekuensi nyata: ambang yang kalian hasilkan dipakai langsung oleh kode integrasi. Jadi hasil Orang A bukan cuma angka di slide, tapi keputusan desain yang dipakai tim.

### 4.6 Analisis error yang harus disiapkan

1. **Confusion matrix 12×12.** Prediksi kemungkinan besar tertukar antar bahasa yang serumpun. Tunjukkan pasangan mana yang paling sering tertukar dan berikan 3 contoh kalimat verbatim untuk pasangan terburuk.
2. **Kalimat pendek.** Ambil semua kalimat uji di bawah 5 kata yang salah. Berapa persen dari total error? Tunjukkan contoh seperti `weh ono tenan toh` yang memang ambigu.
3. **Batas konsep pada data campuran.** Di data code-mixed, tunjukkan contoh berlabel Jawa yang isinya murni Indonesia, misalnya `Takut yang di bawah juga ada 4`. Argumenkan bahwa "satu label per kalimat" memang tidak memadai untuk teks campuran. Ini poin diskusi yang kuat, bukan kegagalan.
4. **Kalimat ambigu lintas bahasa.** Di NusaX hanya ditemukan 2 kalimat dari 11.000 yang identik di lebih dari satu bahasa. Lakukan pengecekan yang sama di NusaWrites dan laporkan angkanya.
5. **Error tingkat token.** Kata mana yang paling sering salah dilabeli? Dugaan awal: kata yang memang milik kedua bahasa (`tapi`, `aku`, `iki`), nama diri, dan slang. Tunjukkan 10 kata paling bermasalah beserta frekuensinya.
6. **Bandingkan dengan kappa antar-anotator.** Kalau error model pada suatu kata ternyata terjadi tepat di kata yang membuat ketiga anotator manusia berbeda pendapat, itu tanda model sudah menyentuh batas ketidakpastian data, bukan sekadar kurang pintar. Ini argumen kuat untuk slide.

### 4.7 Komponen bersama yang dimiliki Orang A

Selain Task 1, Orang A memegang dan bertanggung jawab atas:

1. **`src/data/`** — `download.py`, `build_splits.py` (termasuk `holdout_ids.txt` di Bagian 3), dan `clean.py`. Ini dikerjakan di minggu 1–2, sebelum orang lain bisa mulai modeling, jadi Orang A memulai lebih awal dan beban awalnya lebih berat.
2. **`demo.py`** — ketiga mode di Bagian 8, penanganan bahasa tak didukung di Bagian 7.3, plus penyiapan 8–10 kalimat contoh dan pengukuran waktu proses.
3. **`docs/annotation_guideline.md`** — panduan anotasi token, maksimal 1 halaman.

Konsekuensinya: kalau `build_splits.py` telat, seluruh tim telat. Ini tanggung jawab paling kritis di jadwal, dan sepadan dengan beban komputasi Orang B.

### 4.8 Deliverable Orang A

- `src/data/` lengkap dan terdokumentasi
- `src/task1_lid/` berisi `build_dataset.py`, `build_token_dataset.py`, `train.py`, `train_token.py`, `evaluate.py`, `predict.py`
- `demo.py` berfungsi di tiga mode
- `data/processed/codemix_token_annotated.csv` berisi 150 kalimat beranotasi
- `results/task1_results.csv` berisi semua angka eksperimen A1–A9
- `results/task1_confusion_matrix.png`, `results/task1_calibration.png`
- `models/task1/` berisi model kalimat dan model token
- 6 slide

**Definition of done:** `predict.py` bisa dipanggil sebagai modul oleh `demo.py`, `demo.py` berjalan mulus di laptop mana pun milik anggota tim, dan semua angka di slide bisa direproduksi dengan satu perintah.

---

## 5. Orang B — Task 2: Machine Translation

Task ini paling berat di **jam komputasi**, tapi sebagian besar waktunya berjalan tanpa ditunggui. Karena itu cakupannya tidak ditambah, dan dua pekerjaan justru dipindahkan keluar: koordinasi evaluasi manusia dipegang Orang C, dan fine-tune NLLB bersifat benar-benar opsional. Sebagai gantinya Orang B memegang infrastruktur pelatihan yang dipakai bersama. Lihat Bagian 13 untuk perbandingan jamnya.

### 5.1 Tujuan

Menerjemahkan kalimat bahasa daerah ke bahasa Indonesia, untuk jav, sun, min (wajib) dan mad (opsional).

### 5.2 Kontrak input/output

```
Input : {"text": "...", "src_lang": "jav"}
Output: {"translation": "...", "model": "indobart-v2-jav"}
```

Modul: `src/task2_mt/predict.py`, fungsi `translate(text: str, src_lang: str) -> dict`.

### 5.3 Data

`nusa_kalimat-mt-{lang}-{split}.csv`, kolom `tgt_text` (sumber) → `ind_text` (target).

**Data latih wajib memakai `holdout_ids.txt` dari Bagian 3.** Per bahasa: 5.452 latih, 849 valid, 2.000 test.

Keputusan desain yang harus diambil dan dilaporkan: satu model per bahasa, atau satu model multilingual dengan token bahasa di awal masukan. Model multilingual lebih menarik untuk dibahas dan lebih hemat waktu latih. Kalau sempat, bandingkan keduanya.

### 5.4 Model yang dibandingkan (minimal 3)

| # | Model | Konfigurasi awal | Catatan |
|---|---|---|---|
| 1 | **Baseline kamus** | Terjemah kata per kata pakai lexicon NusaX (`datasets/lexicon/*.csv`) | Hanya tersedia untuk bahasa yang ada di NusaX. Akan jelek, dan memang itu gunanya |
| 2 | **NLLB-200-distilled-600M zero-shot** | `facebook/nllb-200-distilled-600M`, src `jav_Latn`/`sun_Latn`/`min_Latn`, tgt `ind_Latn`, beam 5 | Tanpa latih sama sekali. Kode bahasa sudah diverifikasi ada di model card |
| 3 | **Fine-tune IndoBART-v2** | `indobenchmark/indobart-v2`, lr 5e-5, batch 16, grad accum 2, 10 epoch, max_len 128, beam 5, early stopping di chrF++ valid | Model utama |
| 4 (opsional) | **Fine-tune NLLB-600M** | lr 1e-4, 3 epoch | Kalau GPU memadai. Biasanya menang |

Baseline paling bawah yang wajib dicantumkan: **copy input** (keluarkan kalimat sumber apa adanya). Karena bahasa daerah dan Indonesia serumpun, skor BLEU-nya tidak akan nol, dan ini justru membuat pembaca sadar bahwa BLEU tinggi saja belum berarti model bekerja.

### 5.5 Metrik

- **BLEU** dan **chrF++** memakai `sacrebleu` (wajib laporkan versi dan signature-nya, karena BLEU beda tokenizer beda angka)
- Laporkan per bahasa, jangan hanya rata-rata
- **Evaluasi manusia** pada 50 kalimat acak per bahasa: skor adekuasi dan kefasihan skala 1–5. **Protokol, lembar penilaian, dan penghitungan kesepakatannya disiapkan Orang C**, dan penilaiannya dikerjakan bertiga dalam satu sesi. Orang B cukup menyediakan keluaran terjemahannya. Kalau tidak ada yang bisa berbahasa daerah, nilai saja kewajaran sisi Indonesia-nya dan bandingkan dengan terjemahan acuan yang sudah tersedia

### 5.6 Eksperimen yang harus dijalankan

| Kode | Eksperimen | Yang diukur |
|---|---|---|
| B1 | Perbandingan 4 model, per bahasa | BLEU, chrF++ |
| B2 | Pengaruh ukuran data latih (25%, 50%, 100%) | Kurva belajar, penting untuk argumen low-resource |
| B3 | Satu model per bahasa vs satu model multilingual | BLEU, dan efisiensi |
| B4 | Pengaruh beam size (1, 4, 5, 8) | Trade-off kualitas dan kecepatan |
| B5 | **Tanpa vs dengan pembersihan kebocoran data** (6.600 vs 5.452 baris latih) | Selisih BLEU. Ini bukti konkret bahwa Bagian 3 penting |
| B6 | Uji lintas dataset: model dilatih NusaWrites, diuji NusaX-MT | Seberapa umum modelnya |

B5 hampir pasti akan jadi salah satu slide terbaik kalian, karena sedikit kelompok yang menemukan masalah semacam itu di datanya sendiri.

### 5.7 Analisis error yang harus disiapkan

1. **Kategorikan 50 terjemahan terburuk** (chrF++ terendah) ke dalam kelas: kata tidak diterjemahkan (tetap bahasa daerah), halusinasi, kalimat terpotong, pengulangan, salah makna, dan sebenarnya benar tapi beda kata dari acuan. Kategori terakhir itu penting karena menunjukkan keterbatasan BLEU.
2. **Kata yang tidak tertangani.** Hitung berapa persen token keluaran yang tidak ada di kosakata bahasa Indonesia. Tunjukkan contoh.
3. **Panjang kalimat vs kualitas.** Plot chrF++ terhadap panjang kalimat sumber.
4. **Perbandingan zero-shot vs fine-tune.** Cari contoh di mana NLLB zero-shot justru lebih baik daripada IndoBART hasil fine-tune, lalu jelaskan kenapa.
5. **Kalimat yang sudah mirip Indonesia.** Bandingkan skor baseline copy-input dengan model. Di kalimat mana model justru merusak yang sudah benar?

### 5.8 Komponen bersama yang dimiliki Orang B

1. **Infrastruktur pelatihan** — skrip latih yang bisa dipakai ulang Orang A dan C (loop training, early stopping, penyimpanan checkpoint ke Drive, seed, logging).
2. **Skema pencatatan hasil** — bentuk `results/*.csv` di Bagian 9 dan skrip kecil yang merangkumnya jadi tabel siap tempel ke slide.
3. **Panduan lingkungan** — `requirements.txt` yang sudah teruji, dan catatan singkat cara menyiapkan Colab dengan GPU.

### 5.9 Deliverable Orang B

- `src/task2_mt/` berisi `prepare_data.py`, `train.py`, `evaluate.py`, `predict.py`, `baseline_dict.py`
- Utilitas pelatihan bersama dan skrip perangkum hasil
- `results/task2_results.csv`, `results/task2_learning_curve.png`
- `results/task2_error_taxonomy.csv` berisi 50 kalimat terklasifikasi manual
- `models/task2/`
- 6 slide

**Definition of done:** `translate()` bisa dipanggil `demo.py` dan menghasilkan keluaran dalam waktu wajar di CPU, atau ada catatan jelas bahwa demo butuh GPU.

---

## 6. Orang C — Task 3: Sentiment Analysis

Cakupan Orang C terdiri atas: (a) analisis sentimen dalam tiga varian data, (b) **eksperimen transfer lintas bahasa**, dan (c) kepemilikan seluruh evaluasi end-to-end di Bagian 7 beserta protokol evaluasi manusia. Bagian (b) dan (c) ditambahkan supaya beban setara, karena melatih pengklasifikasi sentimen jauh lebih cepat daripada melatih model terjemahan.

### 6.1 Tujuan

Menentukan sentimen sebuah kalimat. Dua konfigurasi dilaporkan:
- **2 kelas** (negative, positive) memakai NusaWrites, data banyak
- **3 kelas** (negative, neutral, positive) memakai NusaX, data sedikit tapi ada kelas netral

Jangan campur keduanya.

### 6.2 Kontrak input/output

```
Input : {"text": "...", "lang": "ind"}
Output: {"label": "negative", "confidence": 0.91, "probs": {"negative":0.91,"positive":0.09}}
```

Modul: `src/task3_sentiment/predict.py`, fungsi `classify(text: str, lang: str = "ind") -> dict`.

### 6.3 Data

Task ini punya keuntungan yang tidak dimiliki kelompok lain: karena `id` di file senti dan file MT bisa di-join, kalian punya **triplet lengkap** untuk setiap kalimat: teks bahasa daerah, terjemahan manusia ke bahasa Indonesia, dan label sentimen. Sudah diverifikasi, irisannya 5.048 dari 5.048 (100%).

Ini memungkinkan tiga varian pelatihan:

| Varian | Data latih | Dipakai untuk |
|---|---|---|
| **C-ind** | `ind_text` + label | Model utama pipeline. Klasifikasi pada keluaran terjemahan |
| **C-local** | `tgt_text` + label | Pembanding: langsung klasifikasi bahasa daerah, tanpa terjemahan |
| **C-mix** | gabungan keduanya | Apakah menggabungkan membantu |

Ukuran: 3.400 latih / 448 valid / 1.200 uji per bahasa. Label: negative 3.562, positive 1.486 dari total 5.048, jadi **timpang sekitar 70:30**. Gunakan macro-F1, jangan accuracy saja.

### 6.4 Model yang dibandingkan (minimal 3)

| # | Model | Konfigurasi awal |
|---|---|---|
| 1 | **TF-IDF kata + Logistic Regression** | unigram+bigram, `min_df=2`, `class_weight='balanced'` |
| 2 | **Fine-tune IndoBERT** | `indobenchmark/indobert-base-p1`, lr 2e-5, batch 32, 5 epoch, max_len 128 |
| 3 | **Fine-tune NusaBERT-base** | `LazarusNLP/NusaBERT-base`, konfigurasi sama. Lebih cocok untuk varian C-local |
| 4 (opsional) | mBERT atau XLM-R base | pembanding multilingual umum |

Baseline wajib: majority class (akan sekitar 70% accuracy di data 2 kelas, dan itu justru pesan pentingnya).

### 6.5 Eksperimen yang harus dijalankan

| Kode | Eksperimen | Yang diukur |
|---|---|---|
| C1 | 4 model × konfigurasi 2 kelas | Accuracy, macro-F1 |
| C2 | 4 model × konfigurasi 3 kelas (NusaX) | Seberapa sulit kelas netral |
| C3 | **C-ind vs C-local vs C-mix** | Apakah menerjemahkan dulu itu membantu |
| C4 | Penanganan ketimpangan: apa adanya, class weight, oversampling | macro-F1 |
| C5 | Uji lintas dataset: latih NusaWrites, uji NusaX | Generalisasi |
| C6 | **Uji code-mixed** ke `code_mixed_jv_id` | Perhatian: 696 dari 977 berlabel netral, jadi model 2 kelas tidak bisa dipakai langsung. Laporkan masalah ini, jangan disembunyikan |
| C7 | **Transfer lintas bahasa zero-shot**: latih hanya di jav, uji di sun dan min. Ulangi dengan bahasa sumber yang berbeda | Apakah model sentimen satu bahasa daerah bisa dipakai di bahasa lain |
| C8 | **Latih multilingual** (gabungan jav+sun+min) vs per bahasa | Apakah berbagi data membantu bahasa yang datanya sedikit |
| C9 | **Few-shot**: tambahkan 50, 100, 250, 500 contoh bahasa target ke model zero-shot C7 | Kurva: berapa sedikit data yang cukup untuk bahasa baru |

C7 sampai C9 adalah inti argumen low-resource proyek ini. Kalau ternyata 250 contoh sudah cukup mendekati model penuh, itu temuan yang berguna dan enak dipresentasikan.

### 6.6 Analisis error yang harus disiapkan

1. **Kelas netral.** Di konfigurasi 3 kelas, tunjukkan bahwa sebagian besar error melibatkan netral. Berikan 5 contoh verbatim yang manusia pun bisa berbeda pendapat.
2. **Negasi dan sarkasme.** Cari contoh salah yang mengandung negasi. Ini pola klasik dan mudah ditunjukkan di slide.
3. **Selisih C-ind vs C-local.** Kalau klasifikasi langsung bahasa daerah ternyata lebih baik daripada lewat terjemahan, itu temuan menarik yang menantang premis pipeline. Katakan apa adanya.
4. **Kata penentu.** Untuk model TF-IDF, tampilkan 15 fitur berbobot tertinggi per kelas. Mudah dibuat dan enak dilihat di slide.
5. **Kegagalan lintas dataset.** Bandingkan error di NusaWrites vs NusaX. Domainnya berbeda (ulasan vs media sosial), jadi selisihnya akan terlihat.
6. **Bahasa mana yang paling sulit ditransfer.** Dari C7, urutkan pasangan bahasa sumber dan target berdasarkan penurunan macro-F1, lalu kaitkan dengan kemiripan leksikal antar bahasa (misalnya proporsi kosakata yang beririsan). Ini menghubungkan hasil kalian dengan sifat bahasanya, bukan sekadar melaporkan angka.

### 6.7 Komponen bersama yang dimiliki Orang C

1. **`src/pipeline/`** — `run_pipeline.py` dan `evaluate_e2e.py`, termasuk seluruh eksperimen E1–E4 di Bagian 7 dan analisis gabungan di Bagian 7.2. Ini pekerjaan minggu 7 yang tadinya tidak bertuan.
2. **Protokol evaluasi manusia** — lembar penilaian untuk 50 kalimat terjemahan per bahasa, aturan penilaian adekuasi dan kefasihan, penjadwalan sesi bertiga, dan penghitungan kesepakatan antar-penilai.
3. **Tabel hasil gabungan untuk slide akhir** — menyatukan angka ketiga task menjadi satu narasi pipeline.

### 6.8 Deliverable Orang C

- `src/task3_sentiment/` berisi `prepare_data.py`, `train.py`, `evaluate.py`, `predict.py`
- `src/pipeline/` lengkap dengan hasil E1–E4
- `results/task3_results.csv`, `results/task3_confusion_matrix.png`, `results/task3_top_features.csv`
- `results/task3_transfer_matrix.png` (matriks bahasa sumber × bahasa target dari C7)
- `results/e2e_results.csv` dan `results/e2e_error_cases.csv` berisi minimal 20 kasus terpilih
- `results/human_eval.csv`
- `models/task3/`
- 6 slide

**Definition of done:** `classify()` bisa dipanggil `demo.py`, tersedia dua model terlatih (2 kelas dan 3 kelas), dan `evaluate_e2e.py` bisa menghasilkan tabel E1–E4 dengan satu perintah.

---

## 7. Integrasi dan Eksperimen End-to-End

**Penanggung jawab: Orang C.** Orang A dan B wajib menyediakan modul yang berfungsi sebelum checkpoint minggu 6 dan membantu menafsirkan error di bidangnya masing-masing, tapi kode dan angkanya milik Orang C. **Alokasikan waktu khusus, jangan diasumsikan akan beres sendiri di hari terakhir.**

### 7.1 Eksperimen utama: propagasi error

Jalankan di test set yang sama (senti-test, 1.200 kalimat per bahasa), dengan empat konfigurasi:

| Konfigurasi | Masukan ke pengklasifikasi sentimen | Yang dijawab |
|---|---|---|
| **E1 Oracle** | Terjemahan manusia (`ind_text` asli) | Batas atas pipeline |
| **E2 Pipeline penuh** | Keluaran MT dari Task 2 | Kinerja sebenarnya |
| **E3 Langsung** | Teks bahasa daerah mentah, model C-local | Apakah pipeline sepadan |
| **E4 Pipeline + LID prediksi** | Sama seperti E2, tapi bahasa ditentukan Task 1, bukan diberi tahu | Dampak error LID |

Selisih **E1 − E2** adalah biaya error terjemahan. Selisih **E2 − E4** adalah biaya error identifikasi bahasa. Dua angka ini adalah inti presentasi kalian.

### 7.2 Analisis gabungan

- Ambil kalimat yang benar di E1 tapi salah di E2. Baca terjemahannya. Kesalahan terjemahan jenis apa yang membalik prediksi sentimen? Kategorikan dan berikan minimal 5 contoh verbatim di slide.
- Plot chrF++ terjemahan terhadap probabilitas sentimen yang benar. Apakah ada korelasi?
- Hitung berapa error E4 yang disebabkan LID salah tebak.

### 7.3 Penanganan bahasa yang tidak didukung

Task 1 mengenali 12 bahasa, Task 2 hanya menerjemahkan 3–4. Tentukan perilaku eksplisit dan tulis di laporan:

```
jika lang == "ind"                      -> lewati terjemahan, langsung klasifikasi
jika lang ada di model MT               -> terjemahkan, lalu klasifikasi
jika lang tidak ada di model MT         -> coba NLLB kalau didukung, kalau tidak beri peringatan
                                           dan klasifikasi langsung dengan model C-local
jika confidence LID < ambang (mis. 0.5) -> tampilkan top-3 dan pakai yang teratas, beri tanda
```

---

## 8. Spesifikasi Demo

**Penanggung jawab: Orang A.** Slide menuntut demo lewat command prompt. Buat `demo.py` di akar repo.

### Mode 1: kalimat tunggal

```bash
$ python demo.py --text "tapi ujunge ngilang yo podo wae min"

[1] Language Identification
    Detected : Javanese (jav)   confidence 0.84
    Top-3    : jav 0.84 | mad 0.07 | ind 0.04

[2] Machine Translation (jav -> ind)
    Model    : indobart-v2-finetuned
    Output   : tapi ujungnya menghilang ya sama saja min

[3] Sentiment Analysis
    Label    : negative   confidence 0.72
    Probs    : negative 0.72 | positive 0.28

Total waktu: 0.9 detik
```

### Mode 2: berkas batch

```bash
$ python demo.py --file contoh.txt --out hasil.csv
```

### Mode 3: perbandingan, untuk demo analisis error

```bash
$ python demo.py --text "..." --compare
# menampilkan berdampingan: hasil via terjemahan vs klasifikasi langsung
```

### Siapkan 8–10 kalimat contoh

Pilih supaya demo bercerita, bukan sekadar berhasil:

1. Dua kalimat Jawa bersih yang berhasil sempurna
2. Satu kalimat Sunda dan satu Minang
3. Satu kalimat Indonesia murni (menguji apakah LID tidak salah tebak)
4. **Satu kalimat campuran** yang membuat LID ragu, tunjukkan confidence-nya rendah
5. **Satu kalimat yang terjemahannya salah dan membalik sentimen**, lalu jelaskan
6. Satu kalimat sangat pendek yang gagal

Nomor 4, 5, dan 6 justru yang membuat demo kalian terlihat jujur dan matang. Jangan hanya memamerkan yang berhasil.

---

## 9. Struktur Repo dan Lingkungan

Setiap folder punya satu pemilik yang jelas. Kalau butuh mengubah folder milik orang lain, bicarakan dulu.

```
tubes/
├── README.md                     # pemilik: Orang A
├── requirements.txt              # pemilik: Orang B
├── demo.py                       # pemilik: Orang A
├── docs/
│   └── annotation_guideline.md   # pemilik: Orang A
├── data/
│   ├── raw/                      # hasil unduhan, jangan diedit
│   └── processed/
│       ├── holdout_ids.txt       # WAJIB, lihat Bagian 3
│       ├── codemix_token_annotated.csv
│       ├── lid/
│       ├── mt/
│       └── sentiment/
├── src/
│   ├── data/                     # pemilik: Orang A
│   │   ├── download.py
│   │   ├── build_splits.py
│   │   └── clean.py
│   ├── common/                   # pemilik: Orang B (utilitas latih, logging, seed)
│   ├── task1_lid/                # pemilik: Orang A
│   ├── task2_mt/                 # pemilik: Orang B
│   ├── task3_sentiment/          # pemilik: Orang C
│   └── pipeline/                 # pemilik: Orang C
│       ├── run_pipeline.py
│       └── evaluate_e2e.py
├── models/
├── results/
├── notebooks/
└── slides/
```

**requirements.txt:**

```
torch>=2.0
transformers>=4.40
sentencepiece
scikit-learn>=1.3
sacrebleu>=2.4
pandas
numpy
matplotlib
seaborn
openpyxl
fasttext-wheel
tqdm
```

Catatan: **jangan** masukkan `datasets` sebagai jalur utama pemuatan data. Baca CSV dengan pandas.

**Konvensi bersama:**

- Semua eksperimen menulis satu baris ke `results/{task}_results.csv` dengan kolom: `exp_id, model, lang, config, metric_name, value, timestamp, seed`
- Seed tetap `42` di semua tempat, dan dicatat
- Setiap skrip latih menyimpan `config.json` di samping model

---

## 10. Jadwal

Delapan minggu sebelum presentasi di minggu 14–15. Sesuaikan ke kalender akademik kalian.

| Minggu | Orang A | Orang B | Orang C |
|---|---|---|---|
| **1** | **`download.py`, verifikasi semua angka dataset** | Siapkan `requirements.txt`, uji lingkungan Colab, jalankan NLLB zero-shot (tanpa latih) | Siapkan `src/common/` bersama B, pelajari struktur join id senti–mt |
| **2** | **`build_splits.py` dan `clean.py`. Seluruh tim menunggu ini** | Baseline kamus dan baseline copy-input, siapkan skrip latih bersama | Siapkan tiga varian data (C-ind, C-local, C-mix), baseline TF-IDF |
| **3** | Bangun dataset LID, jalankan A1 dan A2 | **Mulai fine-tune IndoBART (paling lama, mulai paling awal)** | Fine-tune IndoBERT, eksperimen C1 |
| **4** | Fine-tune NusaBERT, A3 dan A4 | Lanjut latih, B1 dan B2 | C2 dan C4, siapkan protokol evaluasi manusia |
| | *Checkpoint 1: setiap orang punya minimal satu angka baseline yang tercatat di `results/`* | | |
| **5** | **Anotasi 100 kalimat token, mulai A7** | B5 (uji kebocoran data) dan B3 | **C7 dan C8 (transfer lintas bahasa)** |
| **6** | Selesaikan A7, A8, A9, analisis error | B4, B6, taksonomi error 50 kalimat | C3, C5, C6, C9, analisis error |
| | *Checkpoint 2: semua modul punya `predict.py` yang berfungsi. Tidak bisa ditawar* | | |
| **7** | **Bangun `demo.py`**, siapkan 8–10 kalimat contoh | Bantu tafsirkan error terjemahan, siapkan tabel hasil MT untuk slide | **Integrasi pipeline, eksperimen E1–E4, analisis gabungan** |
| | *Sesi bersama minggu 7: anotasi 50 kalimat token (1 jam) + evaluasi manusia 150 terjemahan (1,5 jam)* | | |
| **8** | Rapikan repo dan README, slide 2–4 dan 6–11 | Slide 5 dan 12–16 | Slide 17–22 |
| | *Latihan presentasi bersama minimal 2 kali* | | |

Perhatikan bahwa beban Orang A menumpuk di minggu 1–2 dan 7, Orang B di minggu 3–6, dan Orang C menyebar merata dengan puncak di minggu 7. Ini disengaja supaya tidak ada minggu di mana ketiganya sama-sama kepepet.

Risiko jadwal terbesar tetap di minggu 7. Kalau satu orang terlambat, integrasi mundur dan tidak ada waktu tersisa. Karena itu checkpoint minggu 6 tidak bisa ditawar.

---

## 11. Pembagian Slide Presentasi

Perkiraan 20 menit, sekitar 20 slide.

| Slide | Isi | Pembicara |
|---|---|---|
| 1 | Judul dan anggota | — |
| 2–3 | Latar belakang: bahasa daerah dan code-mixing, kenapa NLP kesulitan | Orang A |
| 4 | Arsitektur pipeline | Orang A |
| 5 | Dataset dan angkanya, termasuk temuan kebocoran split | Orang B |
| 6–8 | Task 1a: LID tingkat kalimat, algoritma, hasil, confusion matrix | Orang A |
| 9–10 | Task 1b: LID tingkat token, kappa antar-anotator, analisis error | Orang A |
| 11 | Kalibrasi dan ambang yang dipakai pipeline | Orang A |
| 12–16 | Task 2: algoritma, hasil, kurva belajar, dampak kebocoran data, taksonomi error | Orang B |
| 17–19 | Task 3: algoritma, hasil, C-ind vs C-local, analisis error | Orang C |
| 20 | Transfer lintas bahasa dan kurva few-shot | Orang C |
| 21–22 | **Eksperimen end-to-end E1–E4 dan propagasi error** | Orang C |
| 23 | Kesimpulan, keterbatasan, dan arah lanjutan | dibagi tiga, satu poin per orang |
| — | Demo langsung | Orang A mengoperasikan (pemilik `demo.py`), semua menjawab |

Porsi bicara: Orang A slide 2–11 (10), Orang B slide 5 dan 12–16 (6), Orang C slide 17–22 (6). Slide Orang B lebih sedikit tapi paling padat isinya, dan ia juga yang paling banyak menjawab pertanyaan teknis soal model. Kalau saat latihan ternyata durasinya timpang, geser slide 5 ke Orang C atau slide 11 ke Orang B.

Bagian yang akan paling diingat penguji: temuan kebocoran split di slide 5, kappa antar-anotator di slide 9–10, dan angka propagasi error di slide 21–22.

---

## 12. Risiko dan Mitigasi

| Risiko | Dampak | Mitigasi |
|---|---|---|
| Fine-tune MT terlalu lama atau kehabisan GPU | Jadwal mundur | Mulai minggu 4. Siapkan NLLB zero-shot sebagai hasil cadangan yang tetap bisa dilaporkan |
| Tidak ada anggota yang berbahasa Jawa/Sunda/Minang | Analisis error terjemahan dangkal | Datanya paralel, jadi terjemahan acuan manusia selalu tersedia sebagai pembanding. Cukup |
| Kelas netral di data code-mixed tidak cocok dengan model 2 kelas | Eksperimen C6 macet | Laporkan ketidakcocokan label sebagai temuan, atau gunakan model 3 kelas dari NusaX |
| Modul antar orang tidak kompatibel saat integrasi | Panik di minggu 7 | Kontrak input/output sudah ditetapkan di Bagian 4.2, 5.2, 6.2. Buat file stub sejak minggu 2 yang mengembalikan nilai palsu, supaya `demo.py` bisa diuji lebih awal |
| Colab terputus saat latih | Kehilangan pekerjaan | Simpan checkpoint tiap epoch ke Google Drive |
| Hasil end-to-end ternyata jelek | Terasa seperti gagal | Ini bukan kegagalan. Pipeline low-resource memang rapuh, dan mengukur kerapuhannya secara kuantitatif justru isi laporannya |
| Beban ternyata tetap timpang di tengah jalan | Satu orang kelelahan, satu lagi menganggur | Bagian 13.4 sudah menyiapkan daftar pekerjaan yang boleh dipindah. Periksa di checkpoint minggu 4 dan 6, jangan menunggu sampai ada yang mengeluh |
| Anotasi token memakan waktu lebih lama dari perkiraan | Eksperimen A7 mundur | Turunkan jadi 100 kalimat total (70 latih, 30 uji). Kesepakatan antar-anotator tetap bisa dihitung, hanya selang kepercayaannya melebar. Laporkan apa adanya |

---

## 13. Neraca Beban

Rancangan awal proyek ini timpang: Task 1 bisa selesai dalam beberapa jam, sedangkan Task 2 makan berminggu-minggu. Bagian ini mencatat bagaimana beban disetarakan, supaya bisa diperiksa dan dikoreksi, bukan sekadar diklaim adil.

### 13.1 Prinsip

Bedakan dua hal yang sering tertukar:

- **Jam kerja manusia** — waktu yang benar-benar dihabiskan mengetik, membaca hasil, dan menganalisis. Inilah yang harus setara.
- **Jam komputasi** — waktu model berlatih. Ini berjalan sendiri sambil ditinggal tidur, jadi tidak dihitung sebagai beban yang setara.

Task 2 punya jam komputasi paling besar, tapi bukan berarti jam kerja manusianya juga paling besar. Karena itu penyetaraan dilakukan dengan menambah cakupan Task 1 dan Task 3, bukan dengan mengurangi Task 2.

### 13.2 Perkiraan jam kerja manusia

Angka di bawah adalah perkiraan kasar untuk 8 minggu, bukan janji. Gunakan sebagai titik awal, lalu koreksi di checkpoint minggu 4 dan 6.

| Komponen | Orang A | Orang B | Orang C |
|---|---:|---:|---:|
| Persiapan dan praproses data | 8 | 4 | 4 |
| Task inti: bangun model dan latih | 12 | 16 | 14 |
| Eksperimen tambahan | 10 | 12 | 20 |
| Anotasi manual | 5 | — | — |
| Analisis error | 8 | 8 | 8 |
| Komponen bersama yang dimiliki | 14 | 8 | 12 |
| Slide dan latihan presentasi | 7 | 7 | 7 |
| **Total jam manusia** | **≈64** | **≈55** | **≈65** |
| Jam komputasi (tidak ditunggui) | ≈3 | ≈35 | ≈10 |

Rincian komponen bersama:
- **Orang A (14 j):** `src/data/` 8 j, `demo.py` 6 j
- **Orang B (8 j):** utilitas pelatihan bersama 5 j, skema pencatatan hasil dan skrip perangkum 3 j
- **Orang C (12 j):** `src/pipeline/` dan evaluasi E1–E4 9 j, protokol evaluasi manusia 3 j

Selisih antara yang tertinggi dan terendah sekitar 15%. Itu masih dalam batas wajar untuk perkiraan sekasar ini, dan Orang B punya beban tambahan yang tidak terlihat di tabel: dialah yang harus menjaga proses latih tidak mati di tengah jalan, dan memikul risiko paling besar kalau GPU bermasalah.

### 13.3 Beban bersama yang tidak dimiliki siapa pun

Dua kegiatan dikerjakan bertiga dalam sesi terjadwal, masing-masing dihitung penuh untuk setiap orang:

| Kegiatan | Durasi | Minggu | Koordinator |
|---|---|---|---|
| Anotasi 50 kalimat tingkat token untuk uji kesepakatan | 1 jam | 7 | Orang A |
| Evaluasi manusia 150 terjemahan (50 per bahasa) | 1,5 jam | 7 | Orang C |
| Latihan presentasi | 2 × 1,5 jam | 8 | bergilir |

### 13.4 Kalau ternyata tetap timpang

Periksa neraca di checkpoint minggu 4 dan 6 dengan satu pertanyaan sederhana: berapa jam yang benar-benar terpakai minggu lalu? Kalau selisihnya lebih dari 25%, geser pekerjaan berikut, yang memang dirancang mudah dipindah:

| Pekerjaan | Dari | Ke | Catatan |
|---|---|---|---|
| Taksonomi error 50 terjemahan (5.7 poin 1) | Orang B | siapa pun | Tidak butuh pemahaman kode model |
| Eksperimen A9 (dampak praproses) | Orang A | Orang C | Datanya sudah ada di `clean.py` |
| Eksperimen C9 (kurva few-shot) | Orang C | Orang A | Pola kodenya sama dengan C7 |
| Slide 5 (dataset dan kebocoran data) | Orang B | Orang A | Orang A yang menulis `build_splits.py` |
| Penyiapan 8–10 kalimat contoh demo | Orang A | Orang C | Butuh pemahaman hasil, bukan kode |
| Fine-tune NLLB (B4 opsional) | — | Orang C | **Hanya kalau Orang C kekurangan beban dan GPU tersedia** |

Aturan praktisnya: kalau satu orang selesai lebih dulu, ia mengambil pekerjaan dari daftar ini, bukan memoles bagiannya sendiri sampai berlebihan.

---

## Lampiran A: Perintah Verifikasi Data

Jalankan sendiri. Jangan percaya angka di dokumen ini begitu saja.

```python
import csv, collections

# 1. Jumlah baris dan distribusi label NusaWrites senti
for lang in ["jav", "sun", "min", "mad"]:
    c = collections.Counter(); n = 0
    for s in ["train", "valid", "test"]:
        for x in csv.DictReader(open(f"data/raw/nusa_kalimat-senti-{lang}-{s}.csv", encoding="utf-8")):
            c[x["label"]] += 1; n += 1
    print(lang, n, dict(c))
# Harapan: 5048 {'negative': 3562, 'positive': 1486}

# 2. Buktikan kebocoran split (Bagian 3)
lang = "jav"
mt = {}; se = {}
for s in ["train", "valid", "test"]:
    for x in csv.DictReader(open(f"data/raw/nusa_kalimat-mt-{lang}-{s}.csv", encoding="utf-8")):
        mt[x["id"]] = s
    for x in csv.DictReader(open(f"data/raw/nusa_kalimat-senti-{lang}-{s}.csv", encoding="utf-8")):
        se[x["id"]] = s
xtab = collections.Counter((se[i], mt[i]) for i in set(mt) & set(se))
print(xtab)
# Harapan: ('test','train') muncul 829 kali -> inilah kebocorannya

# 3. Buktikan data latih MT bersih berjumlah 5452
holdout = {i for i, s in se.items() if s in ("valid", "test")}
tr = list(csv.DictReader(open(f"data/raw/nusa_kalimat-mt-{lang}-train.csv", encoding="utf-8")))
print(len(tr), "->", len([x for x in tr if x["id"] not in holdout]))
# Harapan: 6600 -> 5452

# 4. NusaX aman: buktikan split senti dan MT sejajar, dan label identik lintas bahasa
# 5. Cari 2 sel '#ERROR!' di NusaX-MT (kolom sundanese dan buginese)
```

---

## Lampiran B: Referensi Model

| Kegunaan | Model | Ukuran |
|---|---|---|
| Encoder bahasa daerah | `LazarusNLP/NusaBERT-base` | ~110M |
| Encoder bahasa Indonesia | `indobenchmark/indobert-base-p1` | ~125M |
| Seq2Seq Indonesia | `indobenchmark/indobart-v2` | ~130M |
| MT multilingual | `facebook/nllb-200-distilled-600M` | ~600M |

Kode bahasa NLLB yang relevan dan sudah diverifikasi ada di model card: `ind_Latn`, `jav_Latn`, `sun_Latn`, `min_Latn`, `ace_Latn`, `ace_Arab`, `ban_Latn`, `bjn_Latn`, `bjn_Arab`, `bug_Latn`.

Perhatikan: NLLB tidak mendukung Madura, Betawi, Makassar, Musi, Rejang, Ambon, dan Bima. Jadi untuk bahasa-bahasa itu, baseline zero-shot tidak tersedia dan hal ini perlu disebutkan di laporan.
