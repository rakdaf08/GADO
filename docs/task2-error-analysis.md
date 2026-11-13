# Analisis error MT dan bahan evaluasi manusia

Analisis offline atas **6.000 terjemahan B1 IndoBART multilingual**, 2.000 per
bahasa Jawa, Sunda, Minang, menggunakan NusaWrites test. Tidak ada training
baru atau perubahan skor B1/B4/B6. Semua keluaran dapat dibuat ulang dengan:

```powershell
python -m src.task2_mt.analyze_errors
python -m src.task2_mt.verify_error_analysis
```

Tabel rincian `task2_sentence_analysis.csv`, `task2_reference_vocabulary.csv`,
`task2_oov_tokens.csv`, dan `task2_worst_lowercase.csv` tidak disimpan di Git.
Sesudah clone, siapkan data sesuai panduan training, lalu jalankan generator
di atas sebelum audit. Ringkasan, grafik, prediksi, dan lembar review tetap
disimpan. Generator mempertahankan penilaian/review yang telah diisi.

Generator memakai CPU dan prediksi tersimpan. Manifest menyimpan versi
SacreBLEU 2.6.0, definisi populasi, seed, kosakata, dan hash input. Audit
memeriksa 6.000 identitas/prediksi, 108 penghitungan ulang skor per kalimat,
cakupan kelompok panjang, rasio OOV, pemilihan 50 kasus, dan seluruh sampel
penilaian. `verified` berarti artefak konsisten, bukan label manusia selesai.
Hash log hasil dibatasi pada baris B1 bahasa inti yang menjadi acuan analisis;
penambahan eksperimen B2/B3/B5 tidak membatalkan analisis B1 yang tidak berubah.

## 1. Lima puluh kasus terburuk: draf siap diperiksa

`results/task2_error_taxonomy.csv` berisi **50 terjemahan dengan chrF++ per
kalimat paling rendah secara global**, bukan 50 per bahasa: Jawa 19, Sunda 16,
Minang 15. Kelima puluh baris mewakili 21 ID konten, karena konten paralel
yang sama bisa bermasalah di beberapa bahasa. Pemecah skor seri: bahasa, ID.

Kolom sumber, referensi, keluaran model, keluaran NLLB/copy, skor, dan skor
sensitivitas tersedia. `suggested_category` dan `suggested_note` adalah **draf
AI dari pembacaan 50 pasangan**, bukan anotasi manusia. `manual_category`,
`manual_note`, dan `reviewer` masih kosong; `review_status` masih `pending`.
Penutur atau anggota tim harus meninjau sebelum draf dipakai sebagai hasil
taksonomi manual pada laporan. Beberapa kasus bisa memiliki lebih dari satu
masalah; pilih satu kategori dominan dan jelaskan masalah tambahan di catatan.

Kategori dari spek:

| Nilai pada CSV | Arti |
| --- | --- |
| `untranslated` | Kata sumber tetap muncul atau tidak memperoleh padanan jelas |
| `hallucination` | Keluaran menambahkan isi yang tidak didukung sumber |
| `truncation` | Isi akhir hilang/terpotong; cek pula apakah sumber memang terpotong |
| `repetition` | Pengulangan token, karakter, atau placeholder menggeser isi |
| `wrong_meaning` | Makna, rujukan, negasi, atau tindakan berubah |
| `acceptable_reference_difference` | Makna cukup sesuai; skor rendah karena variasi acuan |

Contoh yang terlihat pada prediksi:

- Jawa `emot-test-191`: `sayangku` diulang sampai sebagian besar isi hilang.
- Jawa/Sunda `emot-validation-255`: keluaran didominasi `[username]` berulang.
- Minang `emot-train-3074`: *paling tulus* berubah menjadi *paling benci*.
- Jawa/Minang `indolem-train-1967`: acuan `WC Bau`, keluaran `wc bau`;
  ini perbedaan kapitalisasi, bukan bukti salah makna.

Kasus terburuk dipilih berdasarkan metrik, sehingga tidak mewakili frekuensi
error pada seluruh test. Jangan mengekstrapolasi distribusi kategori dari 50
baris ini menjadi persentase kegagalan model secara keseluruhan.

## 2. Sensitivitas kapitalisasi

Metrik resmi tetap `CHRF(word_order=2)` yang case-sensitive. Sebagai diagnosis,
ditambahkan `CHRF(word_order=2, lowercase=True)` tanpa mengubah log eksperimen.

| Bahasa | Rerata chrF++ per kalimat resmi | Rerata per kalimat, lowercase |
| --- | ---: | ---: |
| Jawa | 53,66 | 64,76 |
| Sunda | 56,39 | 67,77 |
| Minang | 60,97 | 73,01 |

Angka tabel ini **rerata skor kalimat**, berbeda dari skor corpus chrF++ B1;
jangan menggantikan angka B1 di slide dengan tabel ini. Sebagian referensi
uppercase sedangkan keluaran IndoBART cenderung lowercase. Misalnya Sunda
`indolem-train-1100`, `AIR PANAS BULLSHITTTTT` versus `air panas omong kosonggggg`,
mendapat skor resmi nol walaupun padanan *omong kosong* masuk akal.
`results/task2_worst_lowercase.csv` menyediakan 50 kasus terendah pada metrik
sensitivitas agar inspeksi tidak hanya didominasi kapitalisasi. Ini daftar
tambahan, tidak menggantikan pemilihan taksonomi resmi.

## 3. Token di luar kosakata acuan

Kosakata acuan berisi **17.972 tipe token**, dibangun dari referensi Indonesia
MT train bersih tiga bahasa dan kolom Indonesia lexicon NusaX tiga bahasa.
Valid/test tidak dipakai untuk membangun kosakata. Tokenisasi: huruf Unicode,
casefold, mempertahankan tanda hubung/apostrof di dalam kata; URL, placeholder,
mention, hashtag, dan angka dikeluarkan. Denominator adalah token leksikal
keluaran, dengan pengulangan ikut dihitung, bukan jumlah tipe unik.

| Bahasa | Token keluaran | Token di luar acuan | Persentase |
| --- | ---: | ---: | ---: |
| Jawa | 42.355 | 2.470 | 5,83% |
| Sunda | 42.470 | 2.339 | 5,51% |
| Minang | 42.715 | 2.547 | 5,96% |

Ini **proxy cakupan kosakata korpus**, bukan pemeriksaan terhadap kamus lengkap
bahasa Indonesia dan bukan persentase kata salah. Nama, kata Inggris, slang,
variasi ejaan, dan imbuhan yang benar dapat terhitung OOV. Untuk klaim literal
“bukan kosakata Indonesia”, masih diperlukan sumber kamus yang disepakati dan
review. Daftar lengkap tipe/frekuensi: `results/task2_oov_tokens.csv`;
contoh OOV per kalimat: `results/task2_sentence_analysis.csv`.
Contoh nyata dalam daftar: `meteng`, `deui`, dan `rakyaik` perlu diperiksa
sebagai kemungkinan sisa bahasa sumber, tetapi `fisika`, `balap`, dan `jatah`
juga terhitung OOV meskipun dikenal dalam bahasa Indonesia. Ini menunjukkan
mengapa rasio tersebut tidak boleh langsung disebut tingkat kesalahan kata.

## 4. Panjang kalimat dan kualitas

Grafik siap dipakai pada slide:
[task2_length_quality.png](../results/task2_length_quality.png), dengan versi
vektor `.svg` dan data kelompok pada `results/task2_length_quality.csv`.
Panjang dihitung dari pemisahan whitespace, bukan token subword model.
Setiap titik adalah satu kalimat; garis adalah rerata pada interval tetap
1–10, 11–20, 21–30, 31–50, 51–80, 81+ token. Grafik memakai skor case-sensitive.

Pada Jawa, rerata turun dari 58,26 (1–10 token, n=308) menjadi 51,23 (21–30,
n=530). Sunda dan Minang juga memiliki rerata 21–30 lebih rendah daripada
1–10. Polanya tidak terus menurun pada semua kelompok; kelompok 81+ hanya
berisi 1–2 kalimat per bahasa. Karena itu belum layak menyimpulkan hubungan
monoton atau sebab-akibat antara panjang dan kualitas. Kapitalisasi, topik,
dan jenis teks dapat ikut memengaruhi.

## 5. NLLB versus IndoBART dan copy-input

Jumlah kalimat dengan skor pembanding lebih tinggi (selisih positif, bukan uji
signifikansi):

| Bahasa | NLLB > IndoBART, resmi | NLLB > IndoBART, lowercase | Copy > IndoBART, resmi | Copy > IndoBART, lowercase |
| --- | ---: | ---: | ---: | ---: |
| Jawa | 701 | 257 | 453 | 47 |
| Sunda | 618 | 207 | 451 | 45 |
| Minang | 770 | 267 | 507 | 63 |

Penurunan jumlah kemenangan saat mengabaikan kapitalisasi menunjukkan bahwa
peringkat kalimat sensitif pada bentuk huruf. Kemenangan metrik tidak selalu
berarti penilaian semantik lebih baik. Contoh dari
`results/task2_comparison_examples.csv`:

- Jawa `indolem-train-1842`: NLLB memakai *pemanas air kurang baik*, sementara
  IndoBART memakai *water heaternya kurang bagus*. NLLB lebih dekat acuan;
  sebagian selisih adalah variasi leksikal, bukan kegagalan makna yang pasti.
- Sunda `indolem-train-2101`: NLLB *Wifi tidak tertangkap* tepat sama dengan
  acuan; IndoBART *wifi tidak berfungsi* lebih umum dan mengubah keadaan yang
  dinyatakan.
- Minang `indolem-train-3071`: NLLB *Air hangat kadang mati* cocok dengan
  acuan; IndoBART memakai *air panas*. Perbedaan tingkat suhu menurunkan skor.

Ini penjelasan berdasarkan keluaran yang terlihat, bukan bukti penyebab
internal model atau bukti NLLB lebih baik secara keseluruhan. Prediksi NLLB
lama tersimpan sebagai teks tanpa ID: panjang file dan skor corpus diperiksa
terhadap B1, dan skrip aslinya mengembalikan keluaran ke urutan test. Batas
provenance ini dicatat pada manifest.

Sesudah normalisasi casefold/whitespace, copy sama persis dengan referensi
pada 13 kalimat Jawa, 10 Sunda, dan 13 Minang. Model mengubah hasil itu pada
1, 3, dan 3 kalimat. **Tujuh perubahan ini tidak otomatis tujuh kesalahan**:
contoh Minang `mantap` menjadi `bagus` masih padanan wajar. Ada perubahan
bermasalah, seperti Minang `indolem-train-1665`, *jadi ganyaman* menjadi
*jadi nyaman* (negasi hilang), dan Sunda `emot-test-353`, *selalu kunanti*
menjadi *selalu terjaga*. Beberapa URL juga berubah. Kandidat copy yang dekat
acuan (chrF++ lowercase >=80) tetapi mendapat skor lebih tinggi daripada model
tersimpan pada `results/task2_copy_damage_candidates.csv`, untuk review.

## 6. Paket evaluasi manusia dan yang masih perlu dikerjakan tim

`results/task2_human_eval/samples.csv` memuat 150 terjemahan: 50 ID konten acak
yang sama untuk ketiga bahasa, tanpa pengembalian, NumPy default_rng seed 42.
Tiga lembar `ratings_A/B/C.csv` masing-masing memuat 150 baris dengan skor
kosong, tanpa skor otomatis agar tidak mengarahkan penilai. Panduan paket:
[task2_human_eval/README.md](../results/task2_human_eval/README.md).

Yang sudah selesai: perhitungan otomatis, grafik, daftar contoh, draf saran
50 kategori beserta alasan, dan penyediaan keluaran evaluasi manusia.
Yang masih perlu manusia: validasi kategori (terutama bahasa daerah), skor
adekuasi/kefasihan, protokol final dan kesepakatan antar-penilai oleh anggota C.
Belum ada skor, kesepakatan, atau taksonomi yang diklaim sebagai hasil manusia.

Pengulangan generator mempertahankan kolom review dan penilaian. Jika identitas
populasi berubah, generator berhenti agar anotasi tidak terhapus. B2/B3/B5 dan
kurva ukuran data kini selesai; lihat [hasil ablation](task2-ablations.md).
Slide final dan pekerjaan manusia di atas belum dinyatakan selesai.
