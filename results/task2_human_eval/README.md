# Paket keluaran MT untuk evaluasi manusia

Status: **siap dinilai; belum ada skor manusia**. Ini kontribusi Timur untuk
evaluasi Task 2 sesuai `docs/project-spec.md` bagian 5.5. Anggota C tetap
memegang protokol final, koordinasi sesi, serta penghitungan kesepakatan.
Template ini dapat disesuaikan C sebelum penilaian.

- `samples.csv`: 150 terjemahan IndoBART B1, 50 per bahasa Jawa/Sunda/Minang.
- `ratings_A.csv`, `ratings_B.csv`, `ratings_C.csv`: masing-masing 150 baris,
  untuk diisi terpisah oleh tiga penilai. Tidak berisi skor otomatis.
- Seed 42, sampling acak tanpa pengembalian dari 2.000 ID test. Lima puluh
  ID konten yang sama dipakai untuk ketiga bahasa agar perbandingan berpasangan.
  Sampel ini berbeda tujuan dari 50 kasus terburuk pada taksonomi error.
- `tgt_text`: sumber bahasa daerah; `ind_text`: referensi Indonesia;
  `prediction`: terjemahan model. Skor otomatis tidak ditampilkan di lembar ini.

Kolom rancangan: `adequacy_1_5` untuk keterjagaan makna, `fluency_1_5` untuk
kewajaran bahasa Indonesia, `cannot_assess_adequacy` jika penilai tidak mampu
menilai makna dari bahasa sumber, dan `notes` untuk alasan. Skala 1 berarti
sangat buruk dan 5 sangat baik; anggota C perlu menyepakati batas tiap tingkat
dan aturan penilaian dari sumber versus pembandingan dengan referensi sebelum
sesi. Nilai yang tidak bisa dinilai dibiarkan kosong, bukan diberi nol.

Penilai mengisi secara independen sebelum mendiskusikan perbedaan. Jangan
menyamakan skor chrF++ dengan skor manusia atau mengisi nilai memakai model AI.
Angka rata-rata dan kesepakatan belum boleh dilaporkan sebelum penilaian nyata.

Generator: `python -m src.task2_mt.analyze_errors`. Pengulangan mempertahankan
kolom penilaian berdasarkan `sample_id` dan `rater`; jika populasi berubah,
generator berhenti supaya pekerjaan penilai tidak terhapus. Jangan mengubah
kolom identitas. Simpan salinan jika protokol C menambah/mengubah struktur.
