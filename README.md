# FP RSNA Kelompok 2

Proyek Komputasi Biomedik untuk estimasi usia tulang dari radiograf tangan dan jenis kelamin. Prediksi dilaporkan dalam bulan.

[Panduan lengkap run dan training](docs/Panduan_Run_Training.md) · [Buka notebook di Colab](https://colab.research.google.com/github/jejow/fp-rsna-kelompok-2/blob/v0.1.1/notebooks/Lanjutkan_Bram_Colab.ipynb) · [Unduh model dan checkpoint](https://github.com/jejow/fp-rsna-kelompok-2/releases/tag/v0.1.0) · [Alur kerja tim](docs/Training_Tim.md)

## Jalankan training

Buka notebook, pilih runtime GPU, isi `RUN_ID`, lalu jalankan semua sel. Notebook memasang dependensi, mengambil checkpoint, menyiapkan RSNA versi 2, dan menyimpan log serta checkpoint di Drive. Untuk mulai dari bobot ImageNet, pilih ID baru dan aktifkan `DARI_AWAL`.

Anggota tim juga bisa menjalankan notebook dari terminal laptop dengan Colab CLI. Gunakan WSL saat memakai Windows. Untuk latihan tanpa Colab, jalankan trainer pada GPU NVIDIA dengan CUDA. [Panduan terminal Colab](docs/Panduan_Run_Training.md#training-colab-dari-terminal-pc-anggota) · [Training lokal](docs/Panduan_Run_Training.md#training-di-pc-dengan-gpu-nvidia)

ZIP dataset RSNA v2 sekitar 10 GB dan dibutuhkan saat penyiapan. Kalau pengunduhan otomatis gagal, unduh ZIP versi 2 dari Kaggle, lalu letakkan `rsna-v2.zip` di folder `MyDrive/FP_RSNA_Bram`. [RSNA Bone Age v2 di Kaggle](https://www.kaggle.com/datasets/kmader/rsna-bone-age/versions/2)

## Hasil internal

FP memakai split terkunci dengan 10.088 citra latih dan 2.523 citra validasi. Target MAE adalah di bawah 4 bulan.

[Contoh paper Word](docs/Paper_Kelompok_2_RSNA.docx) · [Panduan pengisian, materi PPT, dan referensi](docs/Panduan_Paper_RSNA.md)

| Model atau varian | MAE dalam bulan | Evaluasi |
| --- | ---: | --- |
| Ensemble ResNet50 dan ConvNeXt + atlas | 5,9457 | Validasi internal FP, 2.523 citra |
| Pembanding T02 + atlas | 6,0947 | Validasi internal FP, 2.523 citra |
| Bram preprocessing + augmentasi | 6,5261 | Pengembangan fold pertama, 2.018 citra |
| Bram kontrol | 7,1738 | Pengembangan fold pertama, 2.018 citra |

MAE ensemble bersifat eksploratif karena validasi internal juga dipakai untuk pemilihan model. Evaluasi akhir Bram menunggu ensemble lima fold. [Catatan eksperimen](docs/Eksperimen.md)

## Demo lokal

Pasang Python 3.11 atau lebih baru dengan Tkinter dan gunakan `requirements-bram.txt`. Unduh `kandidat.zip` dari rilis. [Instalasi PyTorch](https://pytorch.org/get-started/locally/) · [Rilis model](https://github.com/jejow/fp-rsna-kelompok-2/releases/tag/v0.1.0)

```text
python -m pip install -r requirements-bram.txt Pillow
python fp_rsna/demo.py --model ensemble --checkpoint kandidat.zip
```

Pilih citra rontgen tangan dan jenis kelamin pada anotasi. Demo menampilkan prediksi dalam bulan. Jalankan `python fp_rsna/demo.py --model baseline` untuk demo CNN awal.

`notebooks/` juga memuat notebook baseline dan notebook Kaggle yang digunakan dalam FP. Kode, split, dan pembanding berada di `fp_rsna/`. Bobot Bram, kandidat ensemble, dan model T02 tersedia pada halaman rilis.

## Atribusi dataset

Data dan anotasi berasal dari RSNA Pediatric Bone Age Challenge untuk pendidikan, penelitian, dan penggunaan nonkomersial sesuai ketentuan RSNA. Dataset radiograf diunduh langsung saat diperlukan. [Dataset dan ketentuan RSNA](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pediatric-bone-age-challenge-2017) · [Halabi dkk., The RSNA Pediatric Bone Age Machine Learning Challenge](https://doi.org/10.1148/radiol.2018180736)
