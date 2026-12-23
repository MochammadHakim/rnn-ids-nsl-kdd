# Revisi audit NSL-KDD

Basis: ZIP repository dan dokumen terakhir yang diberikan (snapshot lokal, bukan HEAD GitHub yang terverifikasi). Branch target yang disarankan: `revision/validation-literature`. Main tidak disentuh. 
   
## 1. Reproducibility seleksi metode usulan
- Ditambahkan `scripts/validate_proposed.py`: empat fold berdasarkan subtipe serangan KDDTrain+, seed pembentukan fold 41, pembagian Normal deterministik; preprocessing hanya pada fit tiap fold; seleksi DR-FPR (biner) dan macro-F1 (5 kelas).
- Nama kandidat mengikuti JSON lama; parameter yang belum tercatat, pembagian fold dan threshold grid adalah asumsi baru. Kandidat dan grid tercantum eksplisit dalam protocol.json.
- Plan-only dijalankan: semua 125,973 record mendapat satu fold, setiap subtype serangan hanya muncul pada satu fold validasi dan tidak ada overlap subtype fit/validasi; lima keluarga ada di setiap fold. Ukuran feature fold adalah 117/122/121/122. Tidak ada file uji yang digunakan pada proses ini.
- **Training belum dijalankan** (PyTorch tidak tersedia pada lingkungan revisi). Belum ada kandidat atau skor seleksi baru. Angka lama tidak diubah; `results/selection_record/` tidak disentuh. Jalankan perintah di README menggunakan GPU, lalu perbarui konfigurasi dan evaluasi apabila dipilih untuk mengganti hasil lama.
- Notebook 03 mengungkapkan keterbatasan catatan historis; output eksperimen asli tetap sama.

## 2. Koreksi Abdelnaby (Symmetry 18, 1438, 2026)
- Section 3.9 membedakan five-fold cross-validation untuk model machine learning/gradient boosting dari lima independent runs dengan seed berbeda pada split resmi KDDTrain+/KDDTest+ untuk deep models.
- Table 2 menggunakan 67 U2R pada data uji, berbeda dari 200 pada pemetaan tugas ini. Nilai perbandingan paper dipertahankan sebagai konteks, bukan perbandingan terkontrol. 
- Laporan: terkait work, pemilihan parameter, pembahasan ablasi, Table XV dan catatan tabel, limitations.
- Slide ID dan EN: slide 8, 10 dan 12 direvisi; slide lainnya dipertahankan.
- Koreksi README: cache menyimpan probabilitas dan metadata, bukan bobot model.

## Push
Akses GitHub untuk repository private tersebut belum tersedia bagi connector. Terapkan file-file patch ini ke checkout repo terbaru setelah memeriksa perbedaan, buat branch baru dari HEAD main, kemudian commit dan push branch baru. Jangan overwrite main. Berkas `docs/` ditambahkan dengan nama terpisah.
