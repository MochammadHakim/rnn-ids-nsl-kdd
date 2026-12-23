# Deteksi Intrusi Jaringan dengan RNN pada NSL-KDD

Tugas Besar mata kuliah Pembelajaran Mendalam untuk Teknik Elektro.
Replikasi C. Yin, Y. Zhu, J. Fei, X. He, "A Deep Learning Approach for Intrusion Detection Using Recurrent Neural
Networks," *IEEE Access*, 2017 (DOI [10.1109/ACCESS.2017.2762418](https://doi.org/10.1109/ACCESS.2017.2762418)),
dilanjutkan optimasi dan satu metode pembanding.

## Daftar isi

- [Gambaran proyek](#gambaran-proyek)
- [Isi repository](#isi-repository)
- [1. Instalasi](#1-instalasi)
- [2. Smoke test](#2-smoke-test)
- [3. Replikasi eksperimen penuh](#3-replikasi-eksperimen-penuh)
- [Kode seleksi parameter usulan](#kode-seleksi-parameter-usulan)
- [Parameter](#parameter)
- [Hasil utama](#hasil-utama)
- [Kesimpulan](#kesimpulan)
- [Dataset](#dataset)
- [Atribusi](#atribusi)
- [Anggota dan kontribusi](#anggota-dan-kontribusi)

## Gambaran proyek

Proyek ini mengembangkan sistem deteksi intrusi jaringan berbasis pembelajaran mendalam menggunakan dataset NSL-KDD. Model menerima fitur dari record koneksi jaringan dan memprediksi apakah koneksi normal atau merupakan serangan (klasifikasi biner), serta membedakan lima kelas: Normal, DoS, Probe, R2L, dan U2R.

Eksperimen mencakup empat tahap.

1. **Replikasi paper (01).** Melatih RNN dengan konfigurasi acuan Yin et al. (2017) dan membandingkan hasilnya dengan paper.
2. **Perubahan parameter (02).** Menguji pengaruh learning rate, ukuran hidden layer, dan konfigurasi training terhadap performa.
3. **Method A — RNN teroptimasi (03).** Menguji regularisasi, pembobotan kelas, ensemble, dan threshold keputusan untuk meningkatkan deteksi serangan.
4. **Method B — Transformer + Autoencoder (04).** Mengevaluasi arsitektur pembanding untuk melihat performa klasifikasi biner dan lima kelas.

Setiap tahap mencakup preprocessing, pelatihan, evaluasi pada data uji, dan analisis hasil. Data latih menggunakan KDDTrain+, sedangkan KDDTest+ dan KDDTest-21 digunakan untuk evaluasi. Hasil akhir tersedia dalam [laporan PDF](docs/laporan.pdf), [laporan Word](docs/laporan.docx), dan [slide presentasi](docs/presentasi.pptx).

## Isi repository
| Path | Isi |
|---|---|
| `data/` | `KDDTrain+.txt`, `KDDTest+.txt`, `KDDTest-21.txt` |
| `notebooks/01_replication_paper.ipynb` | Replikasi dengan parameter paper |
| `notebooks/02_parameter_tuning.ipynb` | Perubahan parameter training dan pencarian berbatas waktu |
| `notebooks/03_proposed_optimization.ipynb` | Metode usulan: RNN teroptimasi, ablasi, analisis FPR |
| `notebooks/04_comparison_transformer_ae.ipynb` | Pembanding: Transformer + Autoencoder |
| `scripts/original_selection/` | Kode seleksi parameter metode usulan (validasi subtype-held-out) |
| `results/` | Tabel (CSV/JSON) dan gambar yang dihasilkan notebook |
| `docs/laporan.pdf`, `docs/laporan.docx` | Laporan eksperimen |
| `docs/presentasi.pptx` | Slide presentasi |

Setiap notebook berdiri sendiri: import, load data, EDA, preprocessing, metrik, model, training, evaluasi, analisis.

## 1. Instalasi

Lingkungan eksperimen menggunakan Windows 11, Python 3.13.1, dan NVIDIA RTX 4060 Laptop. GPU NVIDIA mempercepat training. Notebook juga memilih CPU secara otomatis jika CUDA tidak tersedia, dengan waktu eksekusi lebih lama.

### Langkah 1 — Siapkan perangkat lunak

- Instal [Python](https://www.python.org/downloads/) dan [Git](https://git-scm.com/downloads).
- Buka PowerShell (Windows) atau Terminal (Linux/macOS).
- Periksa instalasi dengan perintah berikut.

```bash
python --version
git --version
```

Pada Linux/macOS, gunakan `python3` jika perintah `python` belum tersedia sebelum aktivasi virtual environment.

### Langkah 2 — Unduh repository

Jalankan perintah berikut untuk membuat salinan kerja khusus pengujian.

```bash
git clone -b rnn-ids-patch https://github.com/MochammadHakim/rnn-ids-nsl-kdd.git rnn-ids-nsl-kdd-uji
cd rnn-ids-nsl-kdd-uji
```

Jika menggunakan ZIP dari GitHub, ekstrak ZIP dan buka terminal di folder yang berisi `run_all.py`, `requirements.txt`, dan `data/`. Dataset telah disertakan.

### Langkah 3 — Buat dan aktifkan virtual environment

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS (Bash)**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Aktivasi berhasil jika muncul `(.venv)` pada awal prompt terminal.

### Langkah 4 — Instal dependensi

Jika menggunakan GPU NVIDIA dengan CUDA 12.6, instal PyTorch sesuai lingkungan eksperimen.

```bash
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

Kemudian instal dependensi proyek. Pengguna CPU dapat langsung menjalankan perintah berikut.

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name python3 --display-name "Python 3 (RNN IDS)"
```

Periksa apakah PyTorch dapat diimpor dan GPU terdeteksi.

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

`CUDA: True` menunjukkan GPU tersedia. `CUDA: False` berarti notebook akan menggunakan CPU.

## 2. Smoke test

Smoke test adalah pengujian awal untuk memastikan alur program dapat berjalan dari membaca dataset, preprocessing, training singkat, evaluasi, hingga menyimpan hasil. Durasi training dipersingkat sehingga penguji dapat memeriksa fungsi notebook sebelum menjalankan eksperimen penuh.

| Aspek | Smoke test | Eksperimen penuh |
|---|---|---|
| Epoch RNN (01–03) | 2 per konfigurasi | Sesuai konfigurasi notebook |
| Seed per ensemble | 2 | 5 |
| Pencarian parameter (02) | 3 perubahan pertama | Seluruh ruang pencarian |
| Transformer dan AE (04) | Maks. 2 epoch masing-masing | Maks. 80 dan 60 epoch dengan early stopping |
| Output | `results_smoke/` | `results/` |

### Langkah 1 — Pastikan instalasi selesai

Ikuti [langkah instalasi](#1-instalasi). Terminal harus berada di root repository dan virtual environment harus aktif. Gunakan salinan kerja pengujian karena `run_all.py` menyimpan output sel ke file notebook.

### Langkah 2 — Jalankan satu notebook

Mulai dengan notebook 01 untuk menguji alur replikasi paper.

**Windows (PowerShell)**

```powershell
$env:RNNIDS_SMOKE = "1"
python run_all.py 01
```

**Linux/macOS (Bash)**

```bash
RNNIDS_SMOKE=1 python run_all.py 01
```

Tunggu hingga terminal menampilkan pesan `selesai 01_replication_paper.ipynb (... menit)`. Waktu eksekusi bergantung pada perangkat dan jumlah konfigurasi yang diuji.

### Langkah 3 — Periksa hasil

- Pastikan tidak ada exception atau traceback di terminal.
- Buka notebook 01 dan periksa output awal yang memuat informasi perangkat dan `smoke: True`.
- Buka folder `results_smoke/` dan periksa keberadaan `01_replication_test.csv`, `01_confusion_2class.png`, serta `01_confusion_5class.png`.
- Buka CSV untuk melihat metrik dan gambar untuk melihat confusion matrix.

Jika seluruh langkah selesai, alur eksekusi notebook 01 berhasil diuji. Metrik dari smoke test hanya digunakan untuk memeriksa fungsi program.

### Langkah 4 — Uji seluruh notebook

Setelah notebook 01 berhasil, jalankan semua notebook melalui perintah berikut.

**Windows (PowerShell)**

```powershell
$env:RNNIDS_SMOKE = "1"
python run_all.py
Remove-Item Env:RNNIDS_SMOKE
```

**Linux/macOS (Bash)**

```bash
RNNIDS_SMOKE=1 python run_all.py
```

Urutan eksekusi otomatis adalah 01, 03, 04, kemudian 02. Pastikan pesan `selesai` muncul untuk setiap notebook dan hasil uji tersedia di `results_smoke/`.

### Langkah 5 — Mengulang atau beralih ke eksperimen penuh

Jika ingin mengulang smoke test dari awal, hapus cache di `results_smoke/cache/` melalui pengelola file. Pada PowerShell, nonaktifkan mode smoke dengan `Remove-Item Env:RNNIDS_SMOKE -ErrorAction SilentlyContinue`. Pada Bash, gunakan `unset RNNIDS_SMOKE`.

Hasil smoke test menggunakan training singkat dan tidak dapat digunakan untuk menilai akurasi final atau membandingkan performa dengan paper. Skrip seleksi parameter di `scripts/original_selection/` dijalankan secara terpisah.

## 3. Replikasi eksperimen penuh

### Langkah 1 — Siapkan mode penuh

Selesaikan instalasi dan pastikan variabel lingkungan smoke test sudah dinonaktifkan. Untuk melatih ulang dari awal, hapus folder `results/cache/` jika tersedia. Cache menyimpan probabilitas prediksi dan metadata training.

### Langkah 2 — Jalankan eksperimen

Untuk mengikuti tahapan penelitian satu per satu, jalankan perintah berikut secara berurutan dan tunggu setiap perintah selesai.

```bash
python run_all.py 01
python run_all.py 02
python run_all.py 03
python run_all.py 04
```

Alternatif untuk menjalankan semuanya secara otomatis adalah `python run_all.py` (urutan 01, 03, 04, 02).

Jika ingin mengikuti proses secara interaktif, jalankan `jupyter lab`, buka folder `notebooks/`, pilih kernel Python dari virtual environment, lalu gunakan **Run All Cells** untuk setiap notebook.

Training penuh memerlukan beberapa jam pada RTX 4060 dan dapat berlangsung jauh lebih lama pada CPU.

### Langkah 3 — Periksa dan bandingkan hasil

| Notebook | File hasil utama di `results/` |
|---|---|
| 01 — Replikasi | `01_replication_test.csv` |
| 02 — Perubahan parameter | `02_lr_test.csv`, `02_search_round2.csv` |
| 03 — Method A | `03_proposed_test.csv`, `03_ablation_binary.csv`, `03_ablation_five.csv` |
| 04 — Method B | `04_transformer_results.csv` |

Bandingkan nilai accuracy, detection rate (DR), dan false positive rate (FPR) dengan tabel [hasil utama](#hasil-utama). Periksa juga confusion matrix dan recall per kelas untuk mengetahui jenis serangan yang sulit dideteksi. Perbedaan kecil antarperangkat dapat terjadi karena komputasi GPU tidak selalu deterministik.

## Kode seleksi parameter usulan
Kode di `scripts/original_selection/` adalah kode yang menghasilkan `results/selection_record/`:
`rnn_ids_round3.py` (dua kelas), `rnn_ids_holdout.py` (lima kelas dan pembagian fold), dan `rnn_ids_final.py` (model,
training, grid threshold).

- Hanya `KDDTrain+` yang dipakai untuk memilih. Empat fold, masing-masing menahan satu kelompok subtipe serangan dari
  data latih (`neptune` selalu ada di data latih). Data validasi adalah satu blok 25% berurutan ditambah semua record
  subtipe yang ditahan; prediksi keempat fold digabung.
- Kriteria: DR-FPR (dua kelas) dan macro-F1 (lima kelas). Grid threshold 0.05-0.95 dengan langkah 0.01.
- Desain ini dipilih setelah terlihat selisih antara validasi blok biasa dan `KDDTest+`, dan lr 0.5 ditemukan dengan
  melihat `KDDTest+`. Karena itu hasilnya *test-informed*.

`rnn_ids_holdout.py select` juga memilih kandidat dua kelas dari putaran sebelumnya; untuk dua kelas, yang dipakai
adalah hasil `rnn_ids_round3.py`.

Hasil ditulis ke `scripts/original_selection/results_final/`; `rnn_ids_round3.py` juga melatih 5 seed konfigurasi
terpilih dan mengevaluasinya pada data uji.

Menjalankan ulang (training penuh dengan GPU; file prediksi per fold tidak disertakan), dari root repository:
```bash
# Windows:  set NSLKDD_DATA=data        Linux/macOS:  export NSLKDD_DATA=data
python scripts/original_selection/rnn_ids_holdout.py cv
python scripts/original_selection/rnn_ids_holdout.py select
python scripts/original_selection/rnn_ids_round3.py
```

## Parameter
| | Replikasi (01) | Ubah parameter (02) | Usulan (03) |
|---|---|---|---|
| Hidden node | 80 | dicari (20-240) | biner 80, lima kelas 20 |
| Optimizer | SGD | SGD (+momentum) | biner SGD, lima kelas Adam + cosine |
| Learning rate | 0.1 / 0.5 | 0.5 dan variasi | 0.5 / 0.003 |
| Epoch | 100 / 80 | 50-300 | 100 / 40 |
| Lain | - | BPTT, jumlah stream | weight decay, bobot kelas, ensemble 5 seed, threshold 0.05 |

Sama di semuanya: 122 fitur, 16 stream dan BPTT 8 (kecuali yang diubah di 02), seed 0-4.

Catatan penting: GPU tidak dijamin deterministik, jadi angka bisa berbeda tipis antar mesin. Konfigurasi di 02 dan
learning rate 0.5 di 03 dipilih dengan melihat data uji (*test-informed*).

## Hasil utama

Evaluasi pada `KDDTest+` menggunakan accuracy (persentase prediksi benar), DR (persentase serangan yang terdeteksi), dan FPR (persentase koneksi normal yang keliru dianggap serangan). Seluruh angka dalam tabel dinyatakan dalam persen dengan urutan accuracy / DR / FPR.
| Model | Biner | Lima kelas |
|---|---|---|
| Paper | 83.28 / 72.95 / 3.07 | 81.29 / 73.12 / 3.44 |
| Replikasi (5 seed) | 79.00 / 68.67 / 7.35 | 76.22 / 65.13 / 4.72 |
| Usulan RNN | 84.38 / 79.04 / 8.56 | 76.69 / 67.48 / 6.42 |
| Transformer + AE | 81.13 / 72.63 / 7.64 | 82.58 / 76.92 / 4.38 |

FPR makin rendah makin baik. Usulan biner bergantung pada urutan record (57.46 / 85.10 / 79.08 bila state di-reset).

## Kesimpulan

Replikasi RNN menghasilkan akurasi 79,00% pada klasifikasi biner dan 76,22% pada klasifikasi lima kelas. Method A meningkatkan akurasi biner menjadi 84,38% dan detection rate menjadi 79,04%, dengan FPR sebesar 8,56%. Peningkatan kemampuan deteksi ini disertai lebih banyak alarm palsu dibandingkan paper acuan yang memiliki FPR 3,07%.

Method B menghasilkan akurasi lima kelas tertinggi di antara model yang diuji, yaitu 82,58%, dengan DR 76,92% dan FPR 4,38%. Pada klasifikasi biner, Method A memberikan akurasi dan DR lebih tinggi daripada Method B. Pemilihan model bergantung pada kebutuhan sistem deteksi dan toleransi terhadap alarm palsu.

Evaluasi masih terbatas pada NSL-KDD. Sebagian eksplorasi parameter dilakukan dengan informasi hasil data uji, dan performa RNN biner sensitif terhadap urutan record. Karena itu, hasil optimasi memerlukan validasi independen sebelum digunakan untuk menilai generalisasi pada jaringan nyata.

## Dataset
NSL-KDD, Canadian Institute for Cybersecurity, University of New Brunswick:
<https://www.unb.ca/cic/datasets/nsl.html>. M. Tavallaee, E. Bagheri, W. Lu, A. A. Ghorbani, "A detailed analysis of
the KDD CUP 99 data set," IEEE CISDA, 2009.

## Atribusi
- Metode dasar: Yin et al. (2017).
- Arsitektur Transformer pembanding dirujuk ke Aggul (2026), *Frontiers in Big Data*, DOI 10.3389/fdata.2026.1934235.
- **Penggunaan AI generatif:** Anggota tim menentukan alur preprocessing dan memilih Method A (optimasi RNN) serta Method B (Transformer + Autoencoder) melalui penelaahan paper secara manual. Anthropic Claude (Claude Code) dan OpenAI Codex membantu menghasilkan kode sesuai rancangan tim, menjalankan eksperimen, memeriksa dan menganalisis hasil, serta menyusun draf laporan, README, dan slide. Anggota melakukan cross-check kode, konfigurasi dan hasil; keputusan metodologis, interpretasi akhir, serta tanggung jawab atas isi akhir tetap berada pada tim.

## Anggota dan kontribusi
| Nama | Bagian |
|---|---|
| Mochammad Hakim Al Irsyad | Replikasi dan perubahan parameter |
| Siti Nurhayati Syafaningrum | Optimasi metode usulan |
| Putri Aqilah Mumtaz | Metode pembanding |
