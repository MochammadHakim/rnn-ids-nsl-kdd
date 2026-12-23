# Deteksi Intrusi Jaringan dengan RNN pada NSL-KDD

Tugas Besar mata kuliah Pembelajaran Mendalam untuk Teknik Elektro. Kami mereplikasi paper C. Yin, Y. Zhu, J. Fei,
X. He, "A Deep Learning Approach for Intrusion Detection Using Recurrent Neural Networks," *IEEE Access*, 2017
(DOI [10.1109/ACCESS.2017.2762418](https://doi.org/10.1109/ACCESS.2017.2762418)), lalu mencoba mengoptimasinya dan
membandingkannya dengan satu metode lain.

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

Proyek ini mendeteksi serangan pada jaringan memakai deep learning dan dataset NSL-KDD. Model membaca fitur dari satu record koneksi, lalu menjawab salah satu dari dua pertanyaan:

- Apakah koneksi ini normal atau serangan? (klasifikasi biner)
- Termasuk kelas apa: Normal, DoS, Probe, R2L, atau U2R? (klasifikasi lima kelas)

Eksperimennya ada empat tahap, masing-masing satu notebook.

1. **Replikasi paper (01).** RNN dilatih dengan konfigurasi Yin et al. (2017), lalu hasilnya dibandingkan dengan paper.
2. **Perubahan parameter (02).** Kami mengubah learning rate, ukuran hidden layer, dan konfigurasi training untuk melihat pengaruhnya.
3. **Method A, RNN teroptimasi (03).** Kami mencoba regularisasi, pembobotan kelas, ensemble, dan threshold keputusan supaya lebih banyak serangan terdeteksi.
4. **Method B, Transformer + Autoencoder (04).** Arsitektur pembanding untuk klasifikasi biner dan lima kelas.

Model dilatih dengan KDDTrain+ dan diuji dengan KDDTest+ serta KDDTest-21. Hasil lengkapnya ada di [laporan PDF](docs/Laporan_RNN-IDS_NSL-KDD.pdf) dan [slide presentasi](docs/Presentasi_RNN-IDS_NSL-KDD.pptx).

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
| `docs/Laporan_RNN-IDS_NSL-KDD.pdf` | Laporan eksperimen |
| `docs/Presentasi_RNN-IDS_NSL-KDD.pptx` | Slide presentasi |

Setiap notebook bisa dibaca dan dijalankan sendiri. Urutan isinya: import, load data, EDA, preprocessing, metrik, model, training, evaluasi, dan analisis.

## 1. Instalasi

Kami menjalankan eksperimen di Windows 11 dengan Python 3.13.1 dan NVIDIA RTX 4060 Laptop. Anda tidak wajib punya GPU. Kalau CUDA tidak tersedia, notebook otomatis memakai CPU, hanya saja prosesnya lebih lama.

### Langkah 1: Siapkan perangkat lunak

- Instal [Python](https://www.python.org/downloads/) dan [Git](https://git-scm.com/downloads).
- Buka PowerShell (Windows) atau Terminal (Linux/macOS).
- Periksa instalasi dengan perintah berikut.

```bash
python --version
git --version
```

Di Linux/macOS, kalau perintah `python` tidak dikenali, pakai `python3`. Setelah virtual environment aktif, `python` sudah bisa dipakai.

### Langkah 2: Unduh repository

Perintah berikut membuat salinan repository khusus untuk pengujian.

```bash
git clone https://github.com/MochammadHakim/rnn-ids-nsl-kdd.git rnn-ids-nsl-kdd-uji
cd rnn-ids-nsl-kdd-uji
```

Kalau Anda mengunduh ZIP dari GitHub, ekstrak dulu, lalu buka terminal di folder yang berisi `run_all.py`, `requirements.txt`, dan `data/`. Dataset sudah ikut di dalamnya.

### Langkah 3: Buat dan aktifkan virtual environment

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Kalau PowerShell menolak menjalankan script tersebut, jalankan perintah berikut, lalu ulangi aktivasi. Pengaturan ini hanya berlaku di jendela terminal yang sedang dibuka.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

**Linux/macOS (Bash)**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Kalau berhasil, tulisan `(.venv)` muncul di awal baris terminal.

### Langkah 4: Instal dependensi

Kalau Anda punya GPU NVIDIA (CUDA 12.6), instal dulu PyTorch versi GPU.

```bash
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

Lalu instal dependensi proyek. Kalau tidak punya GPU, lewati perintah di atas dan langsung jalankan yang ini.

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name python3 --display-name "Python 3 (RNN IDS)"
```

Terakhir, cek bahwa PyTorch bisa dipakai dan GPU terbaca.

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

`CUDA: True` berarti GPU terbaca. `CUDA: False` berarti notebook akan memakai CPU.

## 2. Smoke test

Smoke test adalah uji cepat untuk memastikan program jalan dari awal sampai akhir: membaca dataset, preprocessing, training, evaluasi, dan menyimpan hasil. Training-nya dibuat sangat singkat, jadi Anda bisa tahu ada yang rusak atau tidak sebelum menjalankan eksperimen penuh.

| Aspek | Smoke test | Eksperimen penuh |
|---|---|---|
| Epoch RNN (01–03) | 2 per konfigurasi | Sesuai konfigurasi notebook |
| Seed per ensemble | 2 | 5 |
| Pencarian parameter (02) | 3 perubahan pertama | Seluruh ruang pencarian |
| Transformer dan AE (04) | Maks. 2 epoch masing-masing | Maks. 80 dan 60 epoch dengan early stopping |
| Output | `results_smoke/` | `results/` |

### Langkah 1: Pastikan instalasi selesai

Ikuti dulu [langkah instalasi](#1-instalasi). Terminal harus berada di folder utama repository dan virtual environment harus aktif.

Pakai salinan khusus pengujian, karena `run_all.py` menimpa output di file notebook.

### Langkah 2: Jalankan satu notebook

Mulai dari notebook 01 (replikasi paper).

**Windows (PowerShell)**

```powershell
$env:RNNIDS_SMOKE = "1"
python run_all.py 01
```

**Linux/macOS (Bash)**

```bash
RNNIDS_SMOKE=1 python run_all.py 01
```

Tunggu sampai muncul pesan `selesai 01_replication_paper.ipynb (... menit)`. Lamanya tergantung perangkat.

### Langkah 3: Periksa hasil

- Pastikan tidak ada exception atau traceback di terminal.
- Buka `notebooks/01_replication_paper.ipynb` (misalnya lewat `jupyter lab`). Output awalnya memuat informasi perangkat dan `smoke: True`.
- Buka folder `results_smoke/` dan pastikan ada `01_replication_test.csv`, `01_confusion_2class.png`, dan `01_confusion_5class.png`.
- Buka file CSV untuk melihat metrik, dan file PNG untuk melihat confusion matrix.

Kalau semuanya cocok, notebook 01 berjalan dengan baik.

### Langkah 4: Uji seluruh notebook

Kalau notebook 01 sudah berhasil, jalankan semuanya.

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

Urutan jalannya 01, 03, 04, lalu 02. Pastikan pesan `selesai` muncul di terminal untuk setiap notebook dan hasilnya ada di `results_smoke/`.

### Langkah 5: Mengulang atau beralih ke eksperimen penuh

Untuk mengulang smoke test dari nol, hapus folder `results_smoke/cache/` lewat File Explorer atau file manager.

Sebelum pindah ke eksperimen penuh, matikan mode smoke. Di PowerShell: `Remove-Item Env:RNNIDS_SMOKE -ErrorAction SilentlyContinue`. Di Bash: `unset RNNIDS_SMOKE`.

Angka dari smoke test jangan dipakai untuk menilai akurasi atau dibandingkan dengan paper, karena training-nya terlalu singkat. Skrip seleksi parameter di `scripts/original_selection/` dijalankan terpisah.

## 3. Replikasi eksperimen penuh

### Langkah 1: Siapkan mode penuh

Pastikan instalasi selesai dan mode smoke sudah mati. Kalau ingin training ulang dari nol, hapus folder `results/cache/` (kalau ada). Folder ini menyimpan probabilitas prediksi dan metadata training.

### Langkah 2: Jalankan eksperimen

Jalankan satu per satu sesuai urutan penelitian. Tunggu tiap perintah selesai sebelum lanjut.

```bash
python run_all.py 01
python run_all.py 02
python run_all.py 03
python run_all.py 04
```

Atau jalankan semuanya sekaligus dengan `python run_all.py` (urutan 01, 03, 04, 02).

Kalau ingin melihat prosesnya langsung, jalankan `jupyter lab`, buka folder `notebooks/`, pilih kernel Python dari virtual environment, lalu klik **Run All Cells** di tiap notebook.

Training penuh butuh beberapa jam di RTX 4060, dan jauh lebih lama di CPU.

### Langkah 3: Periksa dan bandingkan hasil

| Notebook | File hasil utama di `results/` |
|---|---|
| 01 — Replikasi | `01_replication_test.csv` |
| 02 — Perubahan parameter | `02_lr_test.csv`, `02_search_round2.csv` |
| 03 — Method A | `03_proposed_test.csv`, `03_ablation_binary.csv`, `03_ablation_five.csv` |
| 04 — Method B | `04_transformer_results.csv` |

Bandingkan accuracy, detection rate (DR), dan false positive rate (FPR) dengan tabel [hasil utama](#hasil-utama). Confusion matrix dan recall per kelas menunjukkan serangan mana yang sulit dideteksi. Angka Anda bisa sedikit berbeda, karena komputasi GPU tidak selalu deterministik.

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

Untuk menjalankan ulang, gunakan perintah berikut dari folder utama repository. Prosesnya training penuh dengan GPU, dan file prediksi per fold tidak disertakan.
```bash
# Windows (PowerShell):  $env:NSLKDD_DATA = "data"        Linux/macOS:  export NSLKDD_DATA=data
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

Semua angka diukur pada `KDDTest+`, dalam persen, dengan urutan accuracy / DR / FPR:

- **Accuracy:** persentase prediksi yang benar.
- **DR:** persentase serangan yang terdeteksi. Makin tinggi makin baik.
- **FPR:** persentase koneksi normal yang salah dianggap serangan. Makin rendah makin baik.

| Model | Biner | Lima kelas |
|---|---|---|
| Paper | 83.28 / 72.95 / 3.07 | 81.29 / 73.12 / 3.44 |
| Replikasi (5 seed) | 79.00 / 68.67 / 7.35 | 76.22 / 65.13 / 4.72 |
| Usulan RNN | 84.38 / 79.04 / 8.56 | 76.69 / 67.48 / 6.42 |
| Transformer + AE | 81.13 / 72.63 / 7.64 | 82.58 / 76.92 / 4.38 |

Perlu diperhatikan: hasil usulan biner bergantung pada urutan record. Kalau state di-reset, hasilnya menjadi 57.46 / 85.10 / 79.08.

## Kesimpulan

Replikasi RNN mencapai akurasi 79,00% (biner) dan 76,22% (lima kelas), masih di bawah paper.

Method A menaikkan akurasi biner menjadi 84,38% dan detection rate menjadi 79,04%. Konsekuensinya, alarm palsu lebih banyak: FPR 8,56%, sedangkan paper 3,07%.

Method B punya akurasi lima kelas tertinggi di antara model yang kami uji, yaitu 82,58%, dengan DR 76,92% dan FPR 4,38%. Untuk klasifikasi biner, akurasi dan DR Method A lebih tinggi daripada Method B. Model mana yang dipilih tergantung kebutuhan sistem deteksinya dan seberapa banyak alarm palsu yang bisa diterima.

Batasannya: kami hanya menguji pada NSL-KDD, sebagian parameter dipilih setelah melihat hasil data uji, dan RNN biner sensitif terhadap urutan record. Hasil optimasi ini masih perlu validasi independen sebelum bisa dianggap berlaku di jaringan nyata.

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
