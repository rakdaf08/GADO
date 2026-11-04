# Panduan BEAM Fase 3 — Sentiment Analysis

File diagram: `beam_fase3_sentiment.boxology` (buka di https://t4b.komunitech.id → **Open**)

> Catatan kebijakan AI kelas: file diagram di folder ini adalah **draf kerangka**, bukan jawaban final. Isi tiap kartu risiko sengaja saya turunkan dari angka yang sudah ada di `project-spec.md` supaya kamu bisa mengeceknya sendiri, lalu menulis ulang kalimatnya dengan gaya kamu. Bagian §5 di bawah berisi daftar hal yang sebaiknya kamu putuskan sendiri.

---

## 1. Dari mana skema filenya

`.boxology` itu JSON model GoJS (`GraphLinksModel`), bukan XML. Struktur minimalnya:

```json
{ "class": "GraphLinksModel",
  "modelData": {"boxologyId": "<uuid>", "boxologyLabel": "<judul>"},
  "nodeDataArray": [ ... ],
  "linkDataArray": [ {"from": "<key>", "to": "<key>"} ] }
```

Warna dan `type` untuk kartu risk perspective saya ambil langsung dari bundle JavaScript T4B (`/assets/index-*.js`), bukan dikira-kira dari screenshot. Verifikasi sendiri kalau mau:

```bash
curl -s https://t4b.komunitech.id/ | grep -o 'assets/index-[^"]*\.js'
curl -s https://t4b.komunitech.id/assets/<nama>.js | grep -o 'group:"BEAM Risk"' -B0
```

Tabel hasilnya:

| Elemen BEAM | `name` & `type` | `color` | `stroke` | `shape` |
|---|---|---|---|---|
| System | `System` | `#e8f5e9` | `#388e3c` | Rectangle |
| Context | `Context` | `#f5f5f5` | `#757575` | Rectangle |
| Note | `Note` | `#fffde7` | `#9e9e9e` | Note |
| Risk Source | `RiskSource` | `#fffde7` | `#f9a825` | Rectangle |
| Risk Control | `RiskControl` | `#e8f5e9` | `#388e3c` | Rectangle |
| Risk | `Risk` | `#fff3e0` | `#fb8c00` | Rectangle |
| Consequence | `Consequence` | `#fce4ec` | `#e91e63` | Rectangle |
| Impact | `Impact` | `#ef9a9a` | `#c62828` | Rectangle |

Semua kartu BEAM memakai `"category":"beamCard"` dan punya dua field teks: `label` (judul tebal) dan `subtext` (isi). Field `"size":"260 NaN"` artinya lebar dikunci 260 px, tinggi menyesuaikan teks — jadi subtext panjang tidak terpotong.

Node workflow biasa (warisan boxology lama) yang saya pakai:

| Elemen | `name` / `type` | `color` / `stroke` | `shape` |
|---|---|---|---|
| Data | `Data` | `#c4e8ffff` / `#1E5F8B` | Rectangle |
| Symbol | `Symbol` | `#d1f0c9ff` / `#218721ff` | Rectangle |
| Statistical Model | `Model` / `StatisticalModel` | `#edd3f3ff` / `#8B4F8B` | Hexagon (`parameter1: 1`) |
| Transform | `Transform` | `#fbf1b0ff` / `#B8A600` | RoundedRectangle (`parameter1: 15`) |
| Train | `Train` | `#ffc2a0` / `#c05f30` | RoundedRectangle |
| Deduce (Inference) | `Deduce` | `#ffcdcd` / `#4c003bff` | RoundedRectangle |

Container = node dengan `{"isGroup": true, "category": "ClusterGroup", "label": "..."}`. Node masuk container lewat field `"group": "<key container>"`.

Panah risiko dibuat putus-putus dengan `"dash": true`; T4B sendiri otomatis memberi `"category":"annotation"` pada tiap link yang salah satu ujungnya kartu BEAM. Di file ini saya tulis keduanya eksplisit.

---

## 2. Isi diagram: sisi sistem

Empat container, mengikuti Bagian 6 dan 7 spec.

**Dataset Preparation** — `NusaWrites Senti (id, text, label)`, `NusaWrites MT (id, ind_text, tgt_text)`, `holdout_ids.txt` (Symbol), dan `NusaX-senti (3 classes)` masuk ke `Join by id + Build 3 Variants` (Transform), keluar tiga dataset: `C-ind`, `C-local`, `C-mix`.

Alasan `holdout_ids.txt` dimodelkan sebagai **Symbol**, bukan Data: isinya daftar id dengan makna terstruktur yang dipakai sebagai aturan penyaringan, bukan teks mentah. Kalau kamu ragu, heuristik pembicara di kuliah BEAM adalah "kalau ragu, pakai Data" — dan kalau kamu pilih Data, siapkan alasannya.

**Sentiment Training** — tiga jalur latih yang menghasilkan tiga model (laporan §3.3), karena spec melarang mencampur konfigurasi 2 kelas dan 3 kelas: `C-ind` + `C-mix` → `Fine-tune C-ind / C-mix` → `Sentiment Model (C-ind, 2-class)`; `C-local` → `Fine-tune C-local (NusaBERT)` → `Sentiment Model (C-local, 2-class)`; dan `NusaX-senti` → `Fine-tune 3-class (NusaX)` → `Sentiment Model (3-class)`. Seperti di Gambar 3 laporan, jalur C-local digambar di bawah container `Sentiment Training`, bukan di dalamnya.

**Sentiment Inference** — `Text to Classify (ind_text, MT output, or raw local)` + `Language Label (from LID)` masuk ke `Sentiment Classification` (Deduce), yang memakai salah satu dari ketiga model, menghasilkan `Sentiment Output (label, confidence, probs)`. Ini persis kontrak I/O di spec §6.2.

**End-to-End Evaluation (E1-E4)** — empat node Data sebagai empat konfigurasi masukan, masuk ke `Error Propagation Analysis` (Deduce), keluar `e2e_results.csv`. Yang tersambung ke sini adalah model C-ind (untuk E1, E2, E4) dan model C-local (untuk E3), bukan model 3 kelas, karena E1-E4 dijalankan di senti-test NusaWrites yang memang 2 kelas (spec §7.1).

**Cross-lingual Transfer (C7-C9)** — `Target-Language Test Set (sun, min)` dan `Few-shot Target Samples (50-500)` masuk ke `Cross-lingual Transfer Eval (C7-C9)` (Deduce) yang memakai `Sentiment Model (C-ind, 2-class)`, keluar `task3_transfer_matrix.csv`.

Container ini ditambahkan karena §2.3 laporan kelompok mendefinisikan Task 3 sebagai dua hal: klasifikasi sentimen dua konfigurasi **dan** uji transfer lintas bahasa ("melatih model pada satu bahasa daerah lalu mengujinya pada bahasa lain"). Tanpa container ini, separuh definisi Task 3 versi laporan sendiri tidak terwakili di Gambar 3, padahal Gambar 1 dan Gambar 2 konsisten menggambarkan semua yang disebut di §2.1 dan §2.2.

Satu kelonggaran pemodelan yang perlu kamu sadari: `Few-shot Target Samples` sebenarnya data **latih** untuk C9, bukan masukan inference, jadi menyambungkannya ke node Deduce itu tidak sepenuhnya tepat. Saya pilih ini supaya container tetap ringkas. Kalau kamu mau ketat, pecah jadi dua: node Train `Few-shot Adaptation (C9)` yang menerima `Few-shot Target Samples` plus `Sentiment Model (C-ind, 2-class)` dan menghasilkan model teradaptasi, lalu node Deduce `Zero-shot Transfer Eval (C7-C8)` untuk sisanya. Siapkan jawabannya kalau ditanya.

### Tata letak

Koordinat `loc` di file mengikuti Gambar 3 laporan (`beam_fase3_sentiment.png`). `Cross-lingual Transfer` ada di kiri atas, `Dataset Preparation` dan `Sentiment Training` di tengah, `End-to-End Evaluation` di kanan atas, dan `Sentiment Inference` di kanan bawah. Tiap rantai risiko disusun berbentuk salib di dekat elemen yang dianotasi: Risk Control di kiri Risk, Consequence di kanan, lalu Risk Source dan Impact di atas atau di bawahnya.

| Rantai | Posisi | Anchor |
|---|---|---|
| 1 (ketimpangan label) | atas tengah | `Fine-tune C-ind / C-mix` |
| 2 (label netral) | bawah tengah | `Sentiment Model (C-ind, 2-class)` |
| 3 (kebocoran split) | kanan atas | `E2: MT Output` |
| 4 (jadwal integrasi) | kanan, di bawah container E1-E4 | `Error Propagation Analysis` |

Kanvasnya lebar, sekitar 3160 x 1420 unit. Untuk slide, potong per wilayah (misalnya satu slide untuk sisi sistem, satu untuk sisi risiko) daripada mengecilkan seluruh diagram sampai teksnya tidak terbaca.

Container keempat ini yang membedakan diagram kamu dari diagram teman: Orang C memang pemilik `src/pipeline/` (spec §6.7), jadi wajar kalau modul sentimen kamu yang menampung E1-E4. Kalau tim mau ketiga diagram simetris, container ini gampang dihapus — pilih container-nya di T4B lalu Delete, node di dalamnya ikut terhapus.

---

## 3. Isi diagram: sisi risiko

Empat rantai, masing-masing `Risk Source → Risk ← Risk Control`, lalu `Risk → Consequence → Impact`, dan `Risk` menempel ke satu elemen sistem.

| # | Risk Source | Risk | Risk Control | Menempel ke |
|---|---|---|---|---|
| 1 | Label timpang 70:30, tanpa netral | Model condong ke mayoritas | Class weight / oversampling (C4) + macro-F1 | `Fine-tune C-ind / C-mix` |
| 2 | code_mixed_jv_id 696/977 netral | C6 tak bisa jalan dengan model 2 kelas | Pakai model 3 kelas NusaX, laporkan ketidakcocokan | `Sentiment Model (C-ind, 2-class)` |
| 3 | 829 kalimat senti-test bocor ke mt-train | Kualitas E2 terlihat lebih tinggi | Model MT wajib pakai holdout_ids.txt | `E2: MT Output` |
| 4 | E1-E4 bergantung modul LID & MT | Integrasi minggu 7 tidak cukup waktu | Stub predict() sejak minggu 2; E1 & E3 duluan | `Error Propagation Analysis` |

Semua angka di atas ada di `project-spec.md` (§2.2, §3, §6.3, §6.5, §10). Jalankan dulu Lampiran A spec-nya supaya kamu bisa menyebut angka itu di presentasi tanpa ragu.

Risiko 3 memang berasal dari data milik Orang B, tapi tetap pantas ada di diagram kamu: yang terdampak adalah angka E1 − E2 milik kamu. Justru di situ nilai BEAM — risiko ditempelkan ke elemen, bukan ke sistem secara keseluruhan.

---

## 4. Satu perbedaan sengaja dari diagram teman

Di dua diagram fase 1 dan fase 2, panah putus-putus berjalan dari kartu `Risk Source` dan `Risk Control` **langsung ke node workflow**, dan tidak ada panah dari `Risk Control` ke `Risk`.

Di file ini saya buat `Risk Control → Risk` dan `Risk Source → Risk`, lalu `Risk → node workflow`. Alasannya bukan estetika: relasi BEAM untuk risk control adalah `beamr:modifiesRiskConcept ?risk`. Query contoh di slide 40 kuliah BEAM mencari elemen yang punya risiko **tanpa** risk control terkait:

```sparql
?element beamr:hasRisk ?risk .
FILTER NOT EXISTS { ?mitigation beamr:modifiesRiskConcept ?risk }
```

Kalau `Risk Control` hanya tersambung ke node workflow dan tidak ke `Risk`-nya, hasil ekspor `.ttl` akan menampilkan keempat risiko sebagai belum termitigasi, padahal di diagram kontrolnya jelas ada. Ini perlu kamu sepakati dengan tim sebelum ketiga diagram digabung — entah semua ikut pola ini, atau semua ikut pola teman. Yang penting seragam. Cara mengeceknya: ekspor `.ttl` dari T4B, lalu baca apakah `modifiesRiskConcept` muncul.

---

## 5. Yang sebaiknya kamu putuskan sendiri sebelum dikumpulkan

1. **Verifikasi angka.** Jalankan Lampiran A `project-spec.md`. Kalau ada angka yang meleset, perbaiki di subtext kartu, jangan biarkan.
2. **Tulis ulang subtext dengan kalimatmu.** Isi sekarang ringkas dan agak kaku; kamu yang akan mempresentasikannya.
3. **Risiko kelima?** Container `Cross-lingual Transfer` sekarang belum punya anotasi risiko sama sekali. Kandidat yang paling kuat: transfer gagal pada bahasa dengan kemiripan leksikal rendah, atau pergeseran domain NusaWrites (ulasan) vs NusaX (media sosial) untuk C5. Kalau ditambah, letakkan di band atas dengan koridor di sekitar x 570, yang masih kosong. Jangan tambah semuanya — diagramnya jadi penuh.
4. **Container E1-E4 dipertahankan atau tidak.** Lihat §2.
5. **Judul diagram.** Sekarang `Fase 3 - Sentiment Analysis` di `modelData.boxologyLabel`. Samakan gaya dengan punya teman.
6. **Tata letak.** Koordinat `loc` saya susun manual dengan asumsi lebar teks yang dikalibrasi dari ekspor PNG kamu. Kalau kamu mengubah `label` atau `subtext` jadi jauh lebih panjang, kotaknya melebar dan bisa bertabrakan — cek lagi dengan skrip di §6. Jangan pakai **Auto-arrange** T4B: fiturnya memakai layout graf berlapis dan akan memperlakukan panah risiko sebagai sisi alur biasa, sehingga penempatan per koridor di atas jadi hilang.

---

## 6. Cara mengecek file tanpa membuka browser

```bash
python -c "import json,io; d=json.load(io.open('beam_fase3_sentiment.boxology',encoding='utf-8')); \
ks={n['key'] for n in d['nodeDataArray']}; \
print('dangling:', [(l['from'],l['to']) for l in d['linkDataArray'] if l['from'] not in ks or l['to'] not in ks])"
```

Sudah saya jalankan: 55 node, 50 link, tidak ada key ganda, tidak ada link menggantung, tidak ada node yang menunjuk container yang tidak ada, tidak ada kotak yang bertumpuk, keempat koridor panah risiko bersih, dan seluruh isi file ASCII (aman dari masalah encoding).

Deliverable akhir untuk pengumpulan biasanya `.boxology` + ekspor PNG/JPG + `.ttl` — ketiganya ada di menu Export T4B.
