# Task 2 (Timur): persiapan dan training IndoBART

Panduan kode, training, dan evaluasi model utama B1. Semua perintah dijalankan
dari akar `GADO/`.

Update hasil: training Kaggle versi 2 sudah selesai. Model terbaik sudah
tersedia lokal di `models/task2/indobart-multi/best/`. Lihat
`kaggle/indobart_finetune/README.md` untuk hasil dan verifikasi run tersebut.

## Lingkungan

Kode mendukung Python 3.11 lokal dan Python 3.13 pada image Kaggle saat ini. Gunakan virtual environment untuk menghindari
perubahan paket milik proyek lain. Pada komputer ini `.venv/` sudah disiapkan
dengan akses ke PyTorch CPU yang terpasang; di Kaggle nanti gunakan PyTorch CUDA
bawaan platform.

```powershell
python -m venv --system-site-packages .venv
.venv/Scripts/python.exe -m pip install -r requirements-mt.txt
. ./.venv/Scripts/Activate.ps1
$env:HF_HOME = "$PWD/.venv/hf-cache"
```

`requirements-mt.txt` memasang Transformers 4.57.6, tokenizers 0.22.2,
Accelerate, SentencePiece, dan SacreBLEU. Versi lama Transformers 4.44.2
memerlukan tokenizers 0.19 yang tidak menyediakan wheel Python 3.13, sehingga
instalasi pada Kaggle gagal. Pemuatan data tetap memakai **pandas**, bukan
`datasets.load_dataset`.

Perintah `python` berikut mengasumsikan environment sudah aktif. Jika PowerShell
menolak aktivasi, panggil `.venv/Scripts/python.exe` sebagai pengganti `python`;
tidak perlu mengubah execution policy.

## Data

Jika data sudah diunduh dan `build_splits` sudah dijalankan, cukup audit:

```powershell
python -m src.task2_mt.prepare_data --check-only
python -m src.task2_mt.train --dry-run
```

Kedua perintah ini hanya membutuhkan dependensi data (pandas/numpy), tidak
mengunduh model dan tidak memulai training. Hilangkan `--check-only` untuk
menyimpan laporan audit dan SHA-256 di
`data/processed/mt/task2_data_report.json`.

| Bahasa | Train | Valid | Test |
|---|---:|---:|---:|
| jav | 5.452 | 849 | 2.000 |
| sun | 5.452 | 849 | 2.000 |
| min | 5.452 | 849 | 2.000 |
| Total | 16.356 | 2.547 | 6.000 |

Sumber: `data/processed/mt/{lang}-{split}.csv`. Input = `tgt_text`,
target = `ind_text`, identitas = `id`. Skrip menolak kolom hilang, nilai kosong,
ID duplikat dalam file, ID train yang ada di `holdout_ids.txt`, dan ID yang
tumpang tindih antar-split termasuk lintas bahasa. Audit seluruh data dilakukan
sebelum mengambil sebagian train. File asli tidak diubah.

## Tokenizer dan format model

Model menggunakan `indobenchmark/indobart-v2` dengan adapter **MTTokenizer**
yang mempertahankan pemetaan ID dan lowercase milik IndoNLGTokenizer resmi.
Adapter memakai API publik Transformers modern; toolkit lama bergantung pada
API privat yang sudah dihapus. Fixture regresi tokenisasi diambil dari tokenizer
resmi sebelum migrasi. Jangan menggantinya dengan MBartTokenizer karena ID-nya berbeda.

Implementasi `src/task2_mt/indobart.py` menambahkan tag Minang `[minangkabau]`
pada ID 40004, setelah kosakata asli (40004 token). Embedding model diperbesar
menjadi 40005 token. Embedding tag baru dilatih pada fine-tuning, sedangkan tag
Jawa/Sunda/Indonesia memakai ID asli. Tag tersebut direkonstruksi saat memuat
checkpoint lokal sehingga pemetaan train dan inference sama.

- Encoder: `<s> teks sumber </s> [tag bahasa sumber]`.
- Decoder input: `[indonesian] <s> teks target`.
- Labels: `<s> teks target </s>`; padding labels = `-100`.
- Panjang maksimal dihitung termasuk special tokens; suffix bahasa tetap
  dipertahankan saat truncation.
- Tokenizer resmi melakukan lowercase. Referensi metrik tetap teks asli,
  tanpa mengubah pengaturan case SacreBLEU baseline.
- Batas pengulangan bawaan model untuk summarization dinonaktifkan agar
  pengulangan dalam MT bisa dievaluasi secara jujur.

Referensi implementasi:
[toolkit resmi](https://github.com/indobenchmark/indobenchmark-toolkit),
[konfigurasi model](https://huggingface.co/indobenchmark/indobart-v2/blob/main/config.json),
[Seq2SeqTrainer versi yang dipakai](https://huggingface.co/docs/transformers/v4.57.3/en/main_classes/trainer).

## Menjalankan lewat Kaggle CLI (tanpa kontrol browser)

CLI menggunakan login Kaggle tersendiri. Untuk login pertama, jalankan sendiri
`kaggle auth login`; token tidak perlu ditempelkan ke chat. Notebook akun ini
adalah `tkanigara/gado-indobart-timur`, tetap private.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python -m src.task2_mt.make_training_notebook --kernel tkanigara/gado-indobart-timur
kaggle kernels push -p kaggle/indobart_finetune --accelerator NvidiaTeslaT4
kaggle kernels status tkanigara/gado-indobart-timur
kaggle kernels logs tkanigara/gado-indobart-timur --follow
```

Default push di atas hanya smoke test. Setelah lolos, generate notebook dengan
`--full-training --kernel tkanigara/gado-indobart-timur` lalu push lagi. Versi
baru menjalankan smoke dan training penuh secara berurutan di server Kaggle.
Unduh hasil selesai dengan `kaggle kernels output tkanigara/gado-indobart-timur -p kaggle/indobart_finetune/output`.

## Pemeriksaan singkat sebelum training penuh

Setelah tersedia GPU, jalankan dua optimizer steps terlebih dahulu:

```powershell
python -m src.task2_mt.train --smoke-test --batch-size 2 --eval-batch-size 2 --grad-accum 1
```

Ini memakai model pretrained asli, 16 train dan 4 valid per bahasa. Hasilnya
masuk subfolder `smoke/`, terpisah dari model riset, dan tidak masuk
`results/task2_results.csv`. Untuk pengujian CPU tanpa mengunduh bobot 526 MB:

```powershell
python -m src.task2_mt.train --smoke-test --tiny-model --batch-size 2 --eval-batch-size 2 --grad-accum 1 --max-length 16 --beam 1
```

Mode tiny hanya memakai arsitektur mBART kecil dengan bobot **acak** dan
tokenizer asli. Skor dan terjemahannya tidak bermakna. Unduhan tokenizer pertama
tetap perlu internet. Untuk memakainya sepenuhnya offline, arahkan `--model`
ke folder tokenizer yang sudah disimpan lokal.

## Training penuh B1 (dijalankan nanti dengan GPU)

```powershell
python -m src.task2_mt.train --output-dir models/task2/indobart-multi
```

Default: jav/sun/min, lr `5e-5`, batch per device `16`, gradient accumulation
`2`, maksimal `10` epoch, panjang `128`, beam `5`, seed `42`, patience `3`.
Pada satu GPU effective batch = 32; konfigurasi multi-GPU mengikuti jumlah
device yang dipakai Trainer. Precision otomatis fp16 pada CUDA dan fp32 pada CPU.
Untuk GPU dengan memori terbatas, gunakan `--batch-size 4 --grad-accum 8`,
dan bila perlu `--gradient-checkpointing`. Catat perubahan batch di laporan.

Checkpoint dipilih berdasarkan **rata-rata chrF++ per bahasa pada validasi**.
BLEU dan chrF++ validasi per bahasa juga disimpan. Test set tidak digunakan
untuk early stopping atau pemilihan checkpoint. Run tidak menulis skor riset
hingga perintah evaluasi dijalankan terpisah.

Keluaran:

```text
models/task2/indobart-multi/
  run_config.json         # parameter, versi paket, jumlah data, SHA-256, revision
  checkpoint-*/           # model, tokenizer, optimizer, scheduler, RNG, trainer state
  training_history.json   # loss dan metrik validasi untuk grafik sesudah training
  selection.json          # checkpoint terpilih dan skor validasinya
  trainer_state.json
  best/                   # model/tokenizer terpilih untuk evaluasi dan demo
    config.json           # konfigurasi arsitektur Hugging Face
    run_config.json       # konfigurasi eksperimen GADO
    model.safetensors
    generation_config.json
    sentencepiece.bpe.model
    ...
```

Direktori output yang sudah berisi file ditolak agar model lama tidak tertimpa.
Resume menggunakan direktori asli dan argumen training asli:

```powershell
python -m src.task2_mt.train --output-dir models/task2/indobart-multi --resume-from-checkpoint models/task2/indobart-multi/checkpoint-N
```

Ganti `N` dengan checkpoint yang benar-benar ada. Simpan seluruh direktori run,
bukan hanya `best/`, bila ingin melanjutkan training. Resume memeriksa konfigurasi
dan hash data. Checkpoint tetap berada di filesystem tempat training dijalankan;
kode ini tidak mengunggah atau menyinkronkan ke Drive/Kaggle secara otomatis.

## Evaluasi setelah training

Untuk mengaudit hasil yang sudah diunduh tanpa inference ulang 6.000 kalimat:

```powershell
python -m src.task2_mt.verify_run
```

Perintah memeriksa pemilihan checkpoint, holdout, urutan ID/sumber/referensi,
file prediksi teks, signature metrik, dan skor yang dihitung ulang.

Notebook lokal siap diimpor tersedia di
`kaggle/indobart_finetune/gado-indobart-finetune.ipynb`. Notebook menyertakan
modul proyek agar tidak perlu clone repo private. Workflow sudah dijalankan
pada Kaggle versi 2; revisi lokal sesudahnya menambahkan audit hasil dan log
yang langsung di-flush. Perubahan tersebut tidak memerlukan training ulang
model versi 2. Setelah mengubah kode, buat ulang dengan:

```powershell
python -m src.task2_mt.make_training_notebook
```

Saat nanti diimpor, aktifkan GPU dan Internet. Default hanya menjalankan smoke
test. Untuk training penuh, ubah `RUN_FULL_TRAINING = True` pada sel parameter.
Notebook memakai batch 4 dan accumulation 8 (effective batch tetap 32 pada satu
GPU), serta gradient checkpointing. Sesudah training dan evaluasi, arsip hasil
disiapkan di `/kaggle/working/gado-indobart-results.zip`. Arsip ini berisi model
`best/`, bukan checkpoint optimizer; simpan seluruh direktori run dari Output
Kaggle bila perlu resume. Pemeriksaan GPU dan eksekusi penuh notebook tetap
perlu dilakukan pada sesi Kaggle nanti.

```powershell
python -m src.task2_mt.evaluate --model-dir models/task2/indobart-multi/best
python -m src.common.results task2 --exp B1
```

Skor BLEU/chrF++ per bahasa masuk `results/task2_results.csv`. Prediksi, ID,
sumber, referensi, signature, waktu, dan konfigurasi masuk subfolder khusus di
`results/task2_preds/`. Nama folder mencakup eksperimen, run, dataset, split,
dan beam sehingga evaluasi berikutnya tidak menimpa prediksi baseline.

Untuk mencoba inference beberapa kalimat tanpa mencatat skor riset:

```powershell
python -m src.task2_mt.evaluate --model-dir models/task2/indobart-multi/best --limit 4 --langs jav
```

## Memakai model pada demo

Letakkan folder `best/` hasil training pada lokasi default di atas, atau:

```powershell
$env:GADO_MT_MODEL_DIR = "C:/path/ke/best"
$env:GADO_MT_DEVICE = "cpu"
python -m src.task2_mt.predict --lang jav --text "aku ora seneng"
python demo.py --text "aku ora seneng"
```

Kontrak `translate(text, src_lang)` tetap menghasilkan `translation` dan
`model`. Model dimuat sekali dan di-cache. Tanpa bobot, fungsi memberikan pesan
bahwa model belum tersedia, **bukan** hasil terjemahan palsu. Demo penuh masih
bergantung pada implementasi LID/sentimen anggota lain. Bobot smoke ditolak oleh
inference demo dan evaluasi riset.

## Dukungan eksperimen selanjutnya

B2/B3/B5 versi 2 **sudah selesai dan lolos audit lokal**. Enam model baru,
24.000 prediksi test, tabel perbandingan, tabel efisiensi, dan kurva B2 tersedia;
lihat [hasil dan prosedur ablation](task2-ablations.md). Penilaian manusia dan
slide final masih terpisah.

- **B2:** `--train-fraction 0.25`, `0.5`, `1.0`, masing-masing output-dir berbeda.
  Sampling deterministik per bahasa; subset 25% masuk ke subset 50%; valid/test
  tetap. Gunakan `--exp-id B2` saat evaluasi hasilnya.
- **B3:** `--langs jav` (atau sun/min) untuk model per bahasa; bandingkan dengan
  multilingual. Gunakan output-dir berbeda dan `--exp-id B3` pada evaluasi.
- **B4 selesai:** checkpoint yang sama sudah dievaluasi dengan beam `1`, `4`,
  `5`, `8`, masing-masing 6.000 prediksi NusaWrites test. Skor dan waktu
  inference tersedia pada `results/task2_b4_b6_summary.csv`.
- **B6 selesai:** checkpoint yang sama sudah dievaluasi pada NusaX test,
  beam `5`, 400 kalimat per bahasa (1.200 total), tanpa adaptasi NusaX.
  Rincian kedua eksperimen dan keterbatasan timing tersedia di
  [catatan run B4/B6](../kaggle/mt_b4_b6/README.md).
- **B5:** memakai loader eksperimen terpisah, flag `--data-regime b5-leaky`,
  dan output bernama `b5-leaky...`. Guard clean tetap aktif; model B5 ditolak
  oleh demo dan wajib dievaluasi dengan `exp-id B5`. Split/model bersih normal
  tidak diganti. Perhatikan batas interpretasi MT versus kebocoran sentimen
  pada catatan ablation.

Analisis otomatis dan paket evaluasi manusia sudah disiapkan dari prediksi B1:
lihat [analisis error](task2-error-analysis.md). Ada 50 kasus terburuk dengan
saran kategori AI yang menunggu review manusia, grafik panjang/kualitas,
diagnosis kapitalisasi, proxy OOV, perbandingan NLLB/copy, dan 150 sampel untuk
tiga penilai. Skor manusia dan kategori manual belum diisi. Buat ulang dengan
`python -m src.task2_mt.analyze_errors`, lalu audit memakai
`python -m src.task2_mt.verify_error_analysis`.
