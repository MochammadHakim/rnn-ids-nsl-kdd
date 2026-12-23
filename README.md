# Deteksi Intrusi Jaringan dengan RNN pada NSL-KDD

Tugas Besar mata kuliah Pembelajaran Mendalam untuk Teknik Elektro.
Replikasi C. Yin, Y. Zhu, J. Fei, X. He, "A Deep Learning Approach for Intrusion Detection Using Recurrent Neural
Networks," *IEEE Access*, 2017 (DOI [10.1109/ACCESS.2017.2762418](https://doi.org/10.1109/ACCESS.2017.2762418)),
dilanjutkan optimasi dan satu metode pembanding.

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
| `laporan.pdf` | Laporan eksperimen versi terbaru |
| `presentasi.pptx` | Slide presentasi versi terbaru |

Setiap notebook berdiri sendiri: import, load data, EDA, preprocessing, metrik, model, training, evaluasi, analisis.

## Instalasi
Diuji dengan Windows 11, Python 3.13.1, NVIDIA RTX 4060 Laptop.

```bash
git clone <url-repository>
cd <nama-folder>
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/macOS:  source .venv/bin/activate

# GPU NVIDIA (CUDA 12.6):
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
# Tanpa GPU:  pip install torch==2.14.1

pip install -r requirements.txt
```

## Menjalankan
Interaktif:
```bash
jupyter lab            # buka folder notebooks/, lalu Run All satu per satu
```
Atau semuanya berurutan tanpa membuka Jupyter:
```bash
python run_all.py              # 01, 03, 04, 02
python run_all.py 01           # satu notebook saja
```
Beberapa jam pada RTX 4060; di CPU jauh lebih lama. Probabilitas prediksi dan metadata training disimpan di `results/cache/`; bukan bobot model.
Hapus folder tersebut untuk menjalankan training dari nol.

### Smoke test (uji cepat alur eksekusi)

Smoke test memeriksa apakah notebook dapat memuat data, melakukan preprocessing, menjalankan training, evaluasi,
dan menyimpan output tanpa error. Ini **bukan eksperimen penuh, validasi performa, atau pengujian akurasi model**.

| Aspek | Mode smoke | Mode penuh |
|---|---|---|
| Epoch RNN (01–03) | 2 per konfigurasi | Sesuai konfigurasi notebook |
| Seed per ensemble | 2 | 5 |
| Pencarian parameter (02) | 3 perubahan pertama | Seluruh ruang pencarian yang ditentukan |
| Transformer dan AE (04) | Maks. 2 epoch masing-masing | Maks. 80 dan 60 epoch dengan early stopping |
| Direktori output dan cache | `results_smoke/`, `results_smoke/cache/` | `results/`, `results/cache/` |

Jalankan dari root repository, setelah instalasi dependensi dan aktivasi virtual environment. Dianjurkan menggunakan
salinan kerja terpisah karena `run_all.py` menyimpan output sel langsung ke file notebook, termasuk saat smoke test.

**Linux/macOS (Bash):**
```bash
RNNIDS_SMOKE=1 python run_all.py 01   # satu notebook
RNNIDS_SMOKE=1 python run_all.py      # semua notebook: 01, 03, 04, 02
```

**Windows (PowerShell):**
```powershell
$env:RNNIDS_SMOKE = "1"
python run_all.py 01
python run_all.py
Remove-Item Env:RNNIDS_SMOKE
```

Indikasi berhasil: setiap notebook yang dipilih selesai tanpa exception dan menghasilkan output di
`results_smoke/`. Angka smoke test **tidak boleh** digunakan untuk laporan atau dibandingkan dengan paper.
Untuk mengulang smoke test tanpa cache, hapus `results_smoke/cache/`. Untuk kembali ke mode penuh,
pastikan variabel lingkungan `RNNIDS_SMOKE` tidak aktif dan jalankan notebook biasa.
Jangan commit output notebook smoke test sebagai hasil eksperimen utama. Smoke test ini tidak menjalankan
skrip seleksi parameter di `scripts/original_selection/`.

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

## Hasil utama (`KDDTest+`, acc / DR / FPR dalam %)
| Model | Biner | Lima kelas |
|---|---|---|
| Paper | 83.28 / 72.95 / 3.07 | 81.29 / 73.12 / 3.44 |
| Replikasi (5 seed) | 79.00 / 68.67 / 7.35 | 76.22 / 65.13 / 4.72 |
| Usulan RNN | 84.38 / 79.04 / 8.56 | 76.69 / 67.48 / 6.42 |
| Transformer + AE | 81.13 / 72.63 / 7.64 | 82.58 / 76.92 / 4.38 |

FPR makin rendah makin baik. Usulan biner bergantung pada urutan record (57.46 / 85.10 / 79.08 bila state di-reset).
