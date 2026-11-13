# B2, B3, B5: training dan pengumpulan hasil

**Selesai:** B2, B3, dan B5 versi 2 berstatus COMPLETE di Kaggle, seluruh bobot
dan hasil sudah diunduh, dan enam model baru lolos audit lokal (24.000
prediksi test baru). `results/task2_results.csv` kini berisi 86 baris; hasil
B1/B4/B6 sebelumnya dipertahankan. Status antrean pada
`kaggle/ablation_queue/output/v2/queue-status.json` menyatakan
`all_verified: true`. Ini tidak mencakup anotasi atau skor manusia.

Pemantau B3 sempat berhenti setelah delapan pengecekan API ditolak, sementara
training Kaggle tetap selesai. Pengunduhan dan audit B3 dipulihkan lewat CLI
tanpa training ulang; riwayat kegagalan tetap tersimpan pada output antrean.

## Hasil B2: ukuran data

BLEU/chrF++ corpus pada test NusaWrites, ditampilkan per bahasa:

| Train | Jawa BLEU / chrF++ | Sunda BLEU / chrF++ | Minang BLEU / chrF++ |
| --- | ---: | ---: | ---: |
| 25% | 27,35 / 49,07 | 29,80 / 51,69 | 33,56 / 55,22 |
| 50% | 29,19 / 51,21 | 31,65 / 54,01 | 36,59 / 58,47 |
| 100% (B1) | 30,56 / 53,00 | 33,34 / 55,88 | 38,88 / 60,97 |

Rerata BLEU tiga bahasa meningkat **30,24 → 32,48 → 34,26**. Grafik
[task2_learning_curve.png](../results/task2_learning_curve.png) sudah dibuat
dan diperiksa visual; versi SVG juga tersedia. Ini satu seed, tanpa interval
ketidakpastian, sehingga tidak merupakan uji signifikansi atau jaminan pola
yang sama pada semua pengulangan. Jumlah epoch maksimum sama, bukan jumlah
optimizer steps yang sama.

Model 25% selesai 10 epoch dengan checkpoint terpilih epoch 10; model 50%
selesai 10 epoch dengan checkpoint terpilih epoch 8. B1 berhenti di epoch 6
dan memilih epoch 3. Total training yang tercatat, termasuk evaluasi validasi,
sekitar 83,02 / 96,20 / 81,59 menit. Data lebih sedikit tidak otomatis lebih
cepat pada prosedur ini: jumlah evaluasi validasi dan early stopping berbeda.

## Hasil B3: monolingual versus multilingual

| Bahasa | Multilingual BLEU / chrF++ | Monolingual BLEU / chrF++ | Selisih BLEU mono − multi |
| --- | ---: | ---: | ---: |
| Jawa | 30,56 / 53,00 | 31,38 / 54,29 | +0,82 |
| Sunda | 33,34 / 55,88 | 34,45 / 57,28 | +1,11 |
| Minang | 38,88 / 60,97 | 41,36 / 63,64 | +2,48 |

Ketiga model monolingual lebih tinggi pada run ini, dengan biaya menyimpan
tiga bobot sekitar **1,58 GB**, dibanding satu bobot multilingual sekitar
**526 MB** (safetensors, belum termasuk tokenizer). Jumlah waktu training
ketiga model sekitar **127,76 menit**, dibanding **81,59 menit** untuk B1.
Ini jumlah durasi run yang tercatat, bukan pengukuran FLOPS atau biaya billing.
Semua model mono selesai 10 epoch, memilih epoch 7/10/10 untuk jav/sun/min;
perbedaan checkpoint dan penghentian ini membatasi generalisasi hasil.

Model demo default tetap B1 bersih. Hasil perbandingan pada test tidak dipakai
untuk memilih ulang checkpoint atau mengubah model produksi secara otomatis.

## Hasil B5: raw train versus train bersih

| Bahasa | BLEU bersih | BLEU raw/leaky | Selisih | chrF++ raw/leaky |
| --- | ---: | ---: | ---: | ---: |
| Jawa | 30,56 | 31,08 | +0,52 | 53,49 |
| Sunda | 33,34 | 33,81 | +0,47 | 56,17 |
| Minang | 38,88 | 39,70 | +0,82 | 61,57 |

Model raw/leaky selesai 8 epoch, memilih checkpoint epoch 5, dan memerlukan
sekitar 115,50 menit training. Skornya lebih tinggi pada test MT ini, tetapi
**hasil tersebut tidak membuktikan bahwa kebocoran aman atau bahwa kenaikan
seluruhnya disebabkan kebocoran**. Data latih bertambah dan test MT tidak
terkontaminasi langsung; holdout yang terpapar adalah holdout sentimen.
Evaluasi dampak end-to-end memerlukan pipeline anggota C. Model B5 tetap
khusus eksperimen dan ditolak oleh demo.

## Rencana eksperimen

| Eksperimen | Run baru | Data train per bahasa | Bahasa model |
| --- | --- | ---: | --- |
| B2 | `b2-p25` | 1.363 | jav, sun, min |
| B2 | `b2-p50` | 2.726 | jav, sun, min |
| B3 | `b3-jav` | 5.452 | jav |
| B3 | `b3-sun` | 5.452 | sun |
| B3 | `b3-min` | 5.452 | min |
| B5 | `b5-leaky-multi` | 6.600 | jav, sun, min |

B1 sudah menyediakan pembanding data 100%, multilingual, bersih (5.452 per
bahasa), sehingga tidak dilatih ulang. Tabel akhir menyatakan `reused_B1`.
B2 memakai subset bertingkat: 25% adalah subset 50%, keduanya subset train
bersih penuh. Valid/test tetap 849/2.000 per bahasa. B3 memilih checkpoint
menurut validasi bahasanya sendiri; model multilingual memakai rerata tiga
bahasa sesuai prosedur B1. Ini batas perbedaan model-selection yang dilaporkan.

Semua run baru dimulai dari pretrained `indobenchmark/indobart-v2`, revision
`7192ee75ba70ca247c7abfb8e7268588145c0bde`, **bukan** dari bobot hasil fine-tune
B1. Seed 42, lr 5e-5, batch 4 x accumulation 8, max length 128, beam 5,
maksimal 10 epoch, early stopping patience 3 pada macro chrF++ validasi.
Konfigurasi ini mengikuti B1. Hasil test tidak dipakai untuk memilih checkpoint.
Jumlah epoch/checkpoint terpilih dicatat per run; jangan menyatakan semua
run selesai 10 epoch jika early stopping bekerja.

## Arti dan batasan B5

Regime `b5-leaky` hanya tersedia lewat flag eksplisit. Nama direktori output
wajib dimulai `b5-leaky`, dan model tidak boleh dipakai `translate()`/demo/E2E.
Evaluasi wajib memakai `exp-id B5`. Guard clean pada `prepare_data.load_splits`
tetap menolak holdout; tidak ada bypass pada jalur normal.

Train raw berisi 1.148 ID holdout sentimen per bahasa. Loader membuktikan
bahwa raw minus holdout identik dengan train bersih dan tetap melarang overlap
MT valid/test. Daftar exposed IDs dan hash raw disimpan dalam konfigurasi.

Kebocoran ini menyangkut evaluasi sentimen/end-to-end: **test MT NusaWrites
tidak menjadi data train**. Perbedaan BLEU pada test MT tidak sendirian
mengukur optimisme skor sentimen akibat kebocoran. Ukuran train juga berubah,
sehingga perubahan skor tidak boleh seluruhnya diatribusikan pada kebocoran.
Pengukuran dampak end-to-end tetap perlu pipeline/hasil anggota C.

## Eksekusi dan antrean tanpa AI untuk polling

Pemantau dan antrean yang disebut di bagian ini adalah otomasi lokal saat
eksperimen, tidak disertakan dalam repo bersama. Reproduksi tidak memerlukan
otomasi tersebut: notebook training dan collector/auditor tetap disertakan.
Sesudah generator dijalankan, kirim tiap grup melalui CLI, misalnya:

```powershell
kaggle kernels push -p kaggle/mt_b2 --accelerator NvidiaTeslaT4
kaggle kernels status tkanigara/gado-mt-b2
kaggle kernels output tkanigara/gado-mt-b2/2 -p kaggle/mt_b2/output --file-pattern '^gado-b2-.*\.zip$'
python -m src.task2_mt.collect_ablations --group b2 --artifacts kaggle/mt_b2/output
```

Ganti akun/slug/versi dengan run milik tim yang sesuai. Perintah `push` memulai
training baru; untuk mengambil hasil yang sudah ada, gunakan `output` saja.
Jalankan generator sebelum `push` bila kode berubah. File `*-status.json`
adalah keluaran lokal/arsip run dan tidak disimpan terpisah di Git; bukti audit
per model `*-verification.json` tetap disertakan.

Notebook dibuat dengan:

```powershell
python -m src.task2_mt.make_ablation_notebooks
```

Notebook private: `tkanigara/gado-mt-b2`, `tkanigara/gado-mt-b3`, dan
`tkanigara/gado-mt-b5`. Masing-masing melampirkan output B1 sebagai snapshot
data; bobot B1 diperiksa hash untuk mengidentifikasi versi input, bukan untuk
inisialisasi pelatihan baru. Pemeriksaan teks menormalkan CRLF/LF agar cocok
antara Windows/Linux. Hash byte asli juga tetap direkam.

Versi 1 ketiga notebook berhenti saat setup karena beda akhir baris holdout;
isinya terbukti sama. Versi 2 ketiganya sudah memakai perbaikan tersebut.
Kegagalan awal ini bukan
hasil training dan tidak masuk tabel skor.

Kaggle membatasi dua sesi batch GPU pada akun ini. Antrean
`src.common.kaggle_ablation_queue` memantau B2/B5 tiap 180 detik. Saat salah
satu berakhir, antrean mengirim B3. Hanya penolakan submit akibat slot penuh
yang dicoba lagi secara terbatas; training yang berhasil dimulai tidak diulang
otomatis. CLI bisa mengembalikan exit code 0 meskipun submit ditolak, sehingga
skrip juga memeriksa pesan versi yang berhasil dibuat.

Proses background lokal membutuhkan komputer menyala dan jaringan tersedia.
Tidak ada panggilan AI/API OpenAI, pergantian model, atau kontrol device.
Jika program/koneksi berulang kali gagal, error disimpan untuk diagnosis dengan
model coding pilihan pengguna. Sesi percakapan yang ditutup tidak dibangunkan.

Jangan memulai antrean kedua untuk run yang sama. Untuk memulihkan pemantauan
setelah proses berhenti, periksa status tiap kernel dahulu; jangan langsung
push ulang notebook karena akan memulai training baru. Gunakan monitor biasa
untuk run yang sudah dikirim, dan kumpulkan hasil dengan perintah berikut.

## Unduhan, audit, dan tabel otomatis

Notebook menyimpan ZIP kecil `gado-b2/b3/b5-results.zip` berisi prediksi, skor,
log, konfigurasi dan training history; setiap model terbaik memiliki ZIP
tersendiri. Checkpoint optimizer tidak diduplikasi ke ZIP model. Antrean
mengunduh seluruh ZIP yang sesuai untuk grup, kemudian menjalankan collector:

```powershell
python -m src.task2_mt.collect_ablations --group b2 --artifacts kaggle/ablation_queue/output/v2/b2/artifacts
```

Ganti `b2` dengan grup lain bila perlu. Collector menolak menimpa file berbeda
atau skor lama yang konflik; model disimpan di `models/task2/<run>/best`,
terpisah dari model demo B1. Pemeriksaan lokal memuat ulang populasi data,
memeriksa konfigurasi, checkpoint maksimum validasi, hash model terhadap audit
remote, seluruh ID/sumber/referensi/prediksi, dan penghitungan ulang skor test.

Jika audit lulus, artefak berikut tersedia:

- `results/task2_results.csv`: skor lama dipertahankan, skor baru digabungkan.
- `results/ablations/*-verification.json`: audit setiap run.
- `results/ablations/*-local-status.json`: grup sudah diaudit lokal.
- `results/task2_ablation_reference.json`: asal pembanding B1.
- `results/task2_ablation_summary.csv`: perbandingan per bahasa, termasuk
  pembanding B1 yang dinyatakan sebagai hasil pakai ulang.
- `results/task2_ablation_efficiency.csv`: satu baris per model/varian dalam
  tiap eksperimen, dengan waktu training, epoch selesai, ukuran bobot, dan
  throughput test. Tiga baris model monolingual B3 boleh dijumlahkan untuk
  biaya tiga model; jangan menjumlahkan ulang pembanding B1 antar-eksperimen.
  Waktu test B1 berasal dari run lama tanpa warmup yang sama dengan run baru,
  sehingga throughput B1 bukan perbandingan kecepatan terkontrol dengan run baru.
- `results/task2_learning_curve.png` dan `.svg`: kurva B2, dibuat setelah
  tiga ukuran data lengkap. Grafik perlu diperiksa visual sebelum slide final.

`all_verified: true` pada queue berarti semua tiga grup lolos koleksi/audit
lokal. Bukan berarti kategori manual, evaluasi manusia, dampak E2E, atau slide
final sudah selesai. Notebook berisi sel komputasi yang telah divalidasi schema
dan sintaksnya; bukti keberhasilan eksekusi penuh tetap berasal dari output
run Kaggle dan audit, bukan dari pemeriksaan sintaks.
