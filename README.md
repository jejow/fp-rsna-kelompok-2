# FP RSNA Kelompok 2

Proyek Komputasi Biomedik untuk estimasi usia tulang dari radiograf tangan dan jenis kelamin. Prediksi dilaporkan dalam bulan.

[Coba demo prediksi di browser](https://jejow.github.io/fp-rsna-kelompok-2/) · [Kode demo web](site/)

[Unduh model utama FP](https://github.com/jejow/fp-rsna-kelompok-2/releases/tag/v0.1.2-preview.1) · [Panduan run dan training](docs/Panduan_Run_Training.md) · [Buka notebook di Colab](https://colab.research.google.com/github/jejow/fp-rsna-kelompok-2/blob/v0.1.1/notebooks/Lanjutkan_Bram_Colab.ipynb) · [Checkpoint training](https://github.com/jejow/fp-rsna-kelompok-2/releases/tag/v0.1.0) · [Alur kerja tim](docs/Training_Tim.md)

## Jalankan training

Buka notebook, pilih runtime GPU, isi `RUN_ID`, lalu jalankan semua sel. Notebook memasang dependensi, mengambil checkpoint, menyiapkan RSNA versi 2, dan menyimpan log serta checkpoint di Drive. Untuk mulai dari bobot ImageNet, pilih ID baru dan aktifkan `DARI_AWAL`.

Anggota tim juga bisa menjalankan notebook dari terminal laptop dengan Colab CLI. Gunakan WSL saat memakai Windows. Untuk latihan tanpa Colab, jalankan trainer pada GPU NVIDIA dengan CUDA. [Panduan terminal Colab](docs/Panduan_Run_Training.md#training-colab-dari-terminal-pc-anggota) · [Training lokal](docs/Panduan_Run_Training.md#training-di-pc-dengan-gpu-nvidia)

ZIP dataset RSNA v2 sekitar 10 GB dan dibutuhkan saat penyiapan. Kalau pengunduhan otomatis gagal, unduh ZIP versi 2 dari Kaggle, lalu letakkan `rsna-v2.zip` di folder `MyDrive/FP_RSNA_Bram`. [RSNA Bone Age v2 di Kaggle](https://www.kaggle.com/datasets/kmader/rsna-bone-age/versions/2)

## Hasil Final FP

**Ensemble Bram tiga model** menjadi model utama. Keluaran kontinu mendapat **MAE 4,2496 bulan** pada 200 radiograf tes konsensus RSNA. Analisis galat per usia tulang dan jenis kelamin memakai 2.523 prediksi kontinu pada validasi internal FP. [Laporan Hasil Final FP](docs/Hasil_Final_FP.md) · [Presentasi PDF](docs/presentasi/Komputasi_Biomedik_Kelompok_2_Final.pdf) · [PPTX](docs/presentasi/Komputasi_Biomedik_Kelompok_2_Final.pptx)

Kurva training, distribusi galat, dan perbandingan model tersedia juga sebagai grafik di laporan. [Visualisasi lengkap](docs/Hasil_Final_FP.md#visualisasi-lengkap)

FP memakai split terkunci dengan 10.088 citra latih dan 2.523 citra validasi. Target MAE adalah maksimal 4 bulan.

[Contoh paper Word](docs/Paper_Kelompok_2_RSNA.docx) · [Panduan pengisian, materi PPT, dan referensi](docs/Panduan_Paper_RSNA.md)

| Model atau varian | MAE dalam bulan | Evaluasi |
| --- | ---: | --- |
| **Ensemble tiga model Bram + atlas σ = 4** | **5,7947** | Validasi internal FP, 2.523 citra |
| Ensemble tiga model Bram, keluaran kontinu | 4,2496 | Tes konsensus RSNA, 200 citra |
| Ensemble ResNet50 dan ConvNeXt + atlas | 5,9457 | Validasi internal FP, 2.523 citra |
| Pembanding T02 + atlas | 6,0947 | Validasi internal FP, 2.523 citra |
| Bram preprocessing + augmentasi | 6,5261 | Pengembangan fold pertama, 2.018 citra |
| Bram kontrol | 7,1738 | Pengembangan fold pertama, 2.018 citra |

Rilis memadukan ResNet50, ConvNeXt-Tiny kampanye, dan ConvNeXt-Tiny dengan preprocessing serta augmentasi Bram. Setiap komponen berbobot sepertiga. MAE FP bersifat eksploratif karena validasi internal juga dipakai untuk pemilihan model. Varian lima fold memperoleh 5,7642 bulan dengan atlas pada validasi internal FP. [Catatan eksperimen](docs/Eksperimen.md) · [Hasil dan batas interpretasi](docs/Hasil_Final_FP.md)

## Demo lokal

Pasang Python 3.11 atau lebih baru dengan Tkinter. Simpan `model-terbaik-rsna.zip` di direktori utama repo dan jalankan perintah berikut. ZIP berisi ketiga aset bobot yang dibutuhkan preset `bram-ensemble`. [Unduh ZIP model](https://github.com/jejow/fp-rsna-kelompok-2/releases/download/v0.1.2-preview.1/model-terbaik-rsna.zip) · [Checksum SHA-256](docs/Release_Model_Terbaik.json)

```text
python -m pip install -r requirements-bram.txt Pillow
python -m zipfile -e model-terbaik-rsna.zip .
python fp_rsna/demo.py --model bram-ensemble --continuous
```

Pilih citra rontgen tangan dan jenis kelamin pada anotasi. Perintah di atas memakai keluaran kontinu seperti evaluasi RSNA200. Untuk keluaran atlas, jalankan `python fp_rsna/demo.py --model bram-ensemble`. Preset `baseline` menjalankan MobileNetV3-Small.

`notebooks/` juga memuat notebook baseline dan notebook Kaggle yang digunakan dalam FP. Kode, split, dan pembanding berada di `fp_rsna/`. Bobot Bram, kandidat ensemble, dan model T02 tersedia pada halaman rilis.

## Atribusi dataset

Data dan anotasi berasal dari RSNA Pediatric Bone Age Challenge untuk pendidikan, penelitian, dan penggunaan nonkomersial sesuai ketentuan RSNA. Dataset radiograf diunduh langsung saat diperlukan. [Dataset dan ketentuan RSNA](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pediatric-bone-age-challenge-2017) · [Halabi dkk., The RSNA Pediatric Bone Age Machine Learning Challenge](https://doi.org/10.1148/radiol.2018180736)
