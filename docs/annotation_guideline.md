# Panduan Anotasi LID Tingkat Token

Dipakai untuk 150 kalimat `code_mixed_jv_id` (spec Bagian 4.3b). Satu baris = satu token, label salah satu dari `jav`, `ind`, `other`.

## Berkas

| Berkas | Isi | Siapa |
|---|---|---|
| `data/annotation/prelabel.csv` | label awal otomatis untuk 150 kalimat | jangan diedit |
| `data/annotation/review_{kefas,timur,raka}.csv` | 50 kalimat per orang (campuran latih, validasi, uji), label awal sudah terisi | masing-masing mengoreksi |

Teks lengkap ada di kolom `sentence` pada token pertama tiap kalimat. Token `other` dari aturan otomatis (angka, URL, mention, hashtag, emotikon, tawa) juga boleh diganti kalau keliru, misalnya `kw` (*kowe*) = `jav`.

## Cara mengoreksi (`review_*.csv`)

1. Buka di Excel atau Google Sheets. Baca kalimat di kolom `sentence`, lalu periksa label tiap tokennya dengan aturan di bawah.
2. Kalau label salah, ganti isi kolom `label`. Kolom `cek` berisi `?` untuk token yang paling sering keliru (kata milik dua bahasa, nama, kata yang diragukan model), jadi perhatikan baris itu. Token tanpa `?` tetap harus dilihat sekilas.
3. Setelah satu kalimat selesai diperiksa, tulis `1` di kolom `dicek` pada baris pertama kalimat itu. Kalimat tanpa `1` dianggap belum diperiksa.
4. Jangan menambah, menghapus, atau mengurutkan ulang baris. Simpan tetap sebagai CSV UTF-8.

## Aturan

1. **`jav`**: kata Jawa, ngoko maupun krama, termasuk ejaan tidak baku (`raiso`, `ra`, `seng`, `nko`). Kata Indonesia yang mendapat imbuhan Jawa juga `jav` (`bayangke`, `disia-siake`, `layar e`).
2. **`ind`**: kata Indonesia baku maupun gaul (`udah`, `gak`, `kayak`, `bgt`), serapan yang sudah lazim dalam bahasa Indonesia (`insyaallah`, `komitmen`), dan kata Indonesia dengan imbuhan Indonesia (`disia-siain`).
3. **`other`**: nama diri (orang, tempat, merek, judul lagu: `Aftershine`, `Solo`, `Malang`), akronim (`KUA`, `SMA`, `SD`, `TL`), `Allah` dan gabungannya (`Yallah`), angka, URL, mention, hashtag, emoji, emotikon, tawa (`wkwk`, `haha`), interjeksi tanpa bahasa (`Eh`, `Eee`, `Johhh`), dan kata asing yang belum diserap (`on the way`, `move on`, `aware`, `top`).
4. **Kata milik dua bahasa** (`aku`, `apa`, `ada`, `iya`/`ya`, `sama`, `tapi`, `mas`, `kok`, `lho`, `sih`): ikuti bahasa klausa tempat kata itu berada. Contoh: *aku ga gelem* → `aku` = `jav`; *aku sayang kamu* → `aku` = `ind`. Kalau klausanya sendiri campuran, pilih bahasa mayoritas dalam klausa itu.
5. **Ejaan menentukan kalau maknanya sama**: `opo` = `jav`, `apa` di klausa Jawa = `jav`; `ora`/`ra` = `jav`. `ga`/`gak`/`G` di klausa Jawa = `jav` (Jawa Timuran, *ga gelem*), di klausa Indonesia = `ind` (*gak ada*).
6. **Sapaan**: `mas`, `mbak`, `dek`, `cak`, `lur` mengikuti aturan 4; `min` (admin) = `other` seperti contoh di spec; `bro` = `other`.
7. **Ungkapan Arab yang lazim** (`insyaallah`, `bismillah`, `astaghfirullah`) = `ind`. Kata Indonesia tanpa imbuhan Jawa yang jarang dipakai dalam bahasa Jawa (`terlalu`, `kenapa`, `ternyata`, `kisah`, `pelaku`) tetap `ind` walaupun berada di klausa Jawa; kata yang sudah lazim di kedua bahasa (`masalah`, `sabar`, `pengalaman`, `pasangan`) ikut klausanya.
8. **Salah ketik** diberi label bahasa yang dimaksud penulis (`koww` = `jav`, `sbagaimna` = `ind`).
9. **Ragu?** Pilih label terbaik menurut kamu dan lanjut.

## Setelah selesai

```bash
python -m src.task1_lid.build_token_dataset compile
```

Perintah ini membangun `data/processed/codemix_token_annotated.csv` dari label hasil koreksi (kolom `source` berisi nama pengoreksi, atau `prelabel` untuk kalimat yang belum diperiksa) dan mencatat persentase label yang diubah per orang ke `results/task1_results.csv`.
