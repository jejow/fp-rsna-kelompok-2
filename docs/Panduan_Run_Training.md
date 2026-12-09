# Panduan run dan training FP RSNA

| Tujuan | Jalur | Perangkat |
| --- | --- | --- |
| Estimasi usia dari satu citra | [Demo lokal](#jalankan-demo-di-pc) | CPU bisa dipakai |
| Lanjutkan checkpoint Bram | [Notebook Colab](#training-di-colab-lewat-browser) atau [Colab dari terminal](#training-colab-dari-terminal-pc-anggota) | GPU Colab |
| Latih Bram di komputer sendiri | [Training lokal](#training-di-pc-dengan-gpu-nvidia) | GPU NVIDIA dengan CUDA |
| Coba CNN satu epoch | [Baseline Kaggle](#baseline-cnn-di-kaggle) | GPU Kaggle |

## Jalankan demo di PC

Pasang Git dan Python 3.11 atau lebih baru dengan Tkinter. Contoh perintah berikut untuk PowerShell. Pada Linux atau macOS, aktifkan virtual environment dengan `source .venv/bin/activate` dan gunakan `python` pada perintah yang memakai `$python`. [Instalasi PyTorch](https://pytorch.org/get-started/locally/)

```powershell
git clone https://github.com/jejow/fp-rsna-kelompok-2.git
cd fp-rsna-kelompok-2
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-bram.txt Pillow
& $python fp_rsna/demo.py --model baseline
```

Di jendela demo, pilih citra PNG, JPEG, atau TIFF. Isi jenis kelamin jika diminta. Estimasi tampil dalam bulan. Bobot baseline sudah tersedia di `fp_rsna/hasil/model_final.pt`.

Untuk memakai model utama FP, unduh paket rilis dan ekstrak dari direktori utama repo. Perintah ini memakai prediksi kontinu seperti pada tes 200 radiograf konsensus RSNA. Pilihan atlas σ = 4 tersedia melalui `--model bram-ensemble`. [Rilis model utama](https://github.com/jejow/fp-rsna-kelompok-2/releases/tag/v0.1.2-preview.1) · [Checksum SHA-256](Release_Model_Terbaik.json) · [Hasil Final FP](Hasil_Final_FP.md)

```powershell
curl.exe --fail --location --output model-terbaik-rsna.zip https://github.com/jejow/fp-rsna-kelompok-2/releases/download/v0.1.2-preview.1/model-terbaik-rsna.zip
& $python -m zipfile -e model-terbaik-rsna.zip .
& $python fp_rsna/demo.py --model bram-ensemble --continuous
```

Untuk memakai ensemble ResNet50 dan ConvNeXt dengan atlas, unduh `kandidat.zip` dari rilis. Berikan ZIP langsung ke demo. [Rilis model v0.1.0](https://github.com/jejow/fp-rsna-kelompok-2/releases/tag/v0.1.0)

```powershell
curl.exe --fail --location --output kandidat.zip https://github.com/jejow/fp-rsna-kelompok-2/releases/download/v0.1.0/kandidat.zip
& $python fp_rsna/demo.py --model ensemble --checkpoint kandidat.zip
```

## Training di Colab lewat browser

1. Buka notebook dengan akun Google yang akan memakai kuota GPU. Pilih **Runtime → Change runtime type → GPU**. T4 bisa dipakai jika tersedia. [Buka notebook Bram](https://colab.research.google.com/github/jejow/fp-rsna-kelompok-2/blob/v0.1.1/notebooks/Lanjutkan_Bram_Colab.ipynb)
2. Di sel penyiapan, isi `RUN_ID` seperti `bram-andi-01`. Gunakan karakter huruf kecil, angka, dan tanda hubung. Untuk melanjutkan run yang sama, pakai akun Drive dan `RUN_ID` yang sama.
3. Biarkan `DARI_AWAL=False` untuk memakai dua checkpoint fold pertama dari rilis. Untuk memulai ablasi dari bobot ImageNet, pakai ID baru dan pilih `DARI_AWAL=True`. Biarkan mode itu saat melanjutkan run tersebut.
4. Jalankan sel berurutan atau gunakan **Runtime → Run all**. Setujui akses Drive dengan akun yang akan menyimpan hasil. Notebook menginstal dependensi dan menyiapkan data secara otomatis.
5. Cek MAE pengembangan di output sel training atau di `MyDrive/FP_RSNA_Bram/hasil/<RUN_ID>/training.log`. Setelah evaluasi selesai, jalankan sel **Baca MAE validasi**.

Dataset mentah RSNA v2 berukuran sekitar 10 GB. Siapkan sekitar 20 GB ruang kosong di runtime untuk arsip dan array preprocessing. Jika unduhan otomatis gagal, unduh ZIP **versi 2** dari Kaggle dan taruh sebagai `MyDrive/FP_RSNA_Bram/rsna-v2.zip`. Jalankan kembali sel training. [Unduh RSNA Bone Age versi 2](https://www.kaggle.com/datasets/kmader/rsna-bone-age/versions/2)

## Training Colab dari terminal PC anggota

Laptop anggota menjalankan Colab CLI. GPU dan kuota berasal dari akun Google yang dipakai untuk membuat sesi. Gunakan terminal Linux atau macOS. Pada Windows yang belum memakai WSL, jalankan `wsl --install -d Ubuntu` dari PowerShell administrator, restart jika diminta, lalu buka terminal Ubuntu. [Instalasi WSL](https://learn.microsoft.com/windows/wsl/install) · [Colab CLI resmi](https://github.com/googlecolab/google-colab-cli)

Pasang Git dan `uv` pada terminal anggota. Untuk Ubuntu baru, `sudo apt update` lalu `sudo apt install -y git curl` menyiapkan Git dan curl. Jika `uv` baru dipasang, buka ulang terminal agar dikenali. Pada `colab sessions` pertama, buka tautan login yang ditampilkan CLI dan selesaikan otorisasi di terminal milik sendiri. [Instalasi uv](https://docs.astral.sh/uv/getting-started/installation/) · [Dokumentasi Colab CLI](https://github.com/googlecolab/google-colab-cli)

```bash
uv tool install "google-colab-cli==0.8.0"
colab version
colab sessions
git clone https://github.com/jejow/fp-rsna-kelompok-2.git
cd fp-rsna-kelompok-2
```

Bila repo sudah pernah dikloning, buka direktorinya dan jalankan `git pull --ff-only` untuk mendapatkan notebook dan petunjuk terbaru.

Buat runtime, mount Drive, lalu jalankan notebook yang sama melalui CLI. Ubah nilai `RUN_ID` agar hasil setiap anggota mudah ditemukan. Gunakan `AWAL=0` untuk checkpoint rilis atau `AWAL=1` untuk ablasi baru. `--timeout 0` menghilangkan batas tunggu keluaran di sisi CLI. Masa hidup dan batas kuota runtime tetap mengikuti Colab. [Perintah sesi dan eksekusi](https://github.com/googlecolab/google-colab-cli#command-index) · [Batas runtime Colab](https://research.google.com/colaboratory/faq.html)

```bash
RUN_ID=bram-andi-01
AWAL=0
colab new -s "$RUN_ID" --gpu T4
colab drivemount -s "$RUN_ID" /content/drive
colab exec -s "$RUN_ID" --timeout 0 \
  --env "FP_RSNA_RUN_ID=$RUN_ID" \
  --env "FP_RSNA_DARI_AWAL=$AWAL" \
  -f notebooks/Lanjutkan_Bram_Colab.ipynb
```

Gunakan terminal kedua untuk mengecek status runtime. Hasil ada di Drive akun yang di-mount. Setelah training selesai dan file hasil sudah terlihat di Drive, hentikan sesi dengan nama run yang sesuai.

```bash
RUN_ID=bram-andi-01
colab sessions
colab status -s "$RUN_ID"
colab stop -s "$RUN_ID"
```

Saat tersambung kembali, cek dulu daftar sesi. Jika sesi asli masih aktif, pantau log di Drive. Jika sesi sudah berakhir, buat sesi baru, mount Drive yang sama, lalu ulangi `colab exec` dengan ID dan mode yang sama. Jalankan satu proses training untuk setiap `RUN_ID`. [Pembagian akun dan tanggung jawab tim](Training_Tim.md)

## Training di PC dengan GPU NVIDIA

Clone repo dan siapkan virtual environment seperti pada langkah demo. Untuk training, pasang pasangan PyTorch dan Torchvision dengan dukungan CUDA sesuai driver dan platformmu, lalu pasang dependensi proyek. Verifikasi bahwa CUDA terbaca sebelum mengunduh dataset. [Instalasi PyTorch dengan CUDA](https://pytorch.org/get-started/locally/)

```powershell
& $python -m pip install -r requirements-bram.txt
& $python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA belum tersedia')"
```

Unduh dan ekstrak checkpoint rilis pada direktori utama repo. Periksa SHA-256 dengan nilai `bram-checkpoints.zip` pada manifest rilis. [Checksum aset](Release_Checksums.json)

```powershell
curl.exe --fail --location --output bram-checkpoints.zip https://github.com/jejow/fp-rsna-kelompok-2/releases/download/v0.1.0/bram-checkpoints.zip
Get-FileHash .\bram-checkpoints.zip -Algorithm SHA256
& $python -m zipfile -e bram-checkpoints.zip .
& $python lanjutkan_bram.py --hasil hasil_lanjutan/bram-01 --kerja cache_bram
```

Tambahkan `--data` jika ZIP sudah diunduh. Sertakan lagi saat melanjutkan. `--kerja` menyimpan arsip serta array preprocessing, sedangkan `--hasil` menyimpan log, checkpoint, dan evaluasi run.

```powershell
& $python lanjutkan_bram.py --hasil hasil_lanjutan/bram-01 --kerja cache_bram --data "D:\dataset\rsna-v2.zip"
```

Untuk ablasi baru dari bobot ImageNet, pakai folder hasil baru dan `--dari-awal`. Folder cache bisa dipakai kembali setelah persiapan data sebelumnya selesai.

```powershell
& $python lanjutkan_bram.py --dari-awal --hasil hasil_lanjutan/bram-baru-01 --kerja cache_bram
```

Pada Linux atau macOS dengan CUDA yang didukung, panggil interpreter dari virtual environment dan ganti lokasi ZIP sesuai sistem. Training memakai GPU CUDA. Untuk perangkat dengan CPU saja, jalankan demo atau gunakan GPU Colab.

## Baseline CNN di Kaggle

1. Unggah [Baseline_CNN_RSNA.ipynb](../notebooks/Baseline_CNN_RSNA.ipynb) ke Kaggle dan pasang kedua input `kmader/rsna-bone-age` dan `wootthikraisoising/boneage-224`. [Label RSNA](https://www.kaggle.com/datasets/kmader/rsna-bone-age) · [Citra BoneAge 224](https://www.kaggle.com/datasets/wootthikraisoising/boneage-224)
2. Pilih GPU di pengaturan notebook. Biarkan `EPOCHS=1` untuk smoke test, lalu jalankan semua sel.
3. Cek `metrics.json` dan `validation_predictions.csv` di `/kaggle/working/rsna_baseline/`. MAE satu epoch terlihat di output. Bobot dari notebook ini tersimpan sebagai `baseline_cnn.pt`.
4. Untuk eksperimen FP historis dengan dua varian metadata dan evaluasi pada salinan validasi resmi RSNA, gunakan [FP_RSNA_Kaggle.ipynb](../notebooks/FP_RSNA_Kaggle.ipynb). Tambahkan input `arafat7r5/rsna-bone-age-dataset-02` di samping dua input sebelumnya. Aktifkan Internet jika notebook perlu mengambil bobot ImageNet. Hasil tersimpan di `/kaggle/working/rsna_final/`. [Kohort validasi resmi di Kaggle](https://www.kaggle.com/datasets/arafat7r5/rsna-bone-age-dataset-02)

Catat split dan jumlah citra saat melaporkan skor. Gunakan split terkunci Bram untuk membandingkan kandidat pada 2.523 kasus FP. [Protokol eksperimen](Eksperimen.md)

## Hasil yang perlu disimpan

| File | Kapan muncul | Isi |
| --- | --- | --- |
| `training.log` | Selama training | Tahap dataset, MAE pengembangan tiap epoch, dan ringkasan akhir |
| `progress.json` | Selama training | Tahap aktif, epoch, dan progres batch |
| `checkpoint/snapshot.json` | Setelah penyiapan dan setelah fold selesai | Daftar fold yang selesai, metadata, dan checksum |
| `checkpoint/in_progress.json` beserta bobot state | Setiap lima epoch selama fold aktif | Epoch yang bisa dilanjutkan beserta optimizer, scheduler, scaler, dan state acak |
| `metrik.json` | Setelah evaluasi akhir | MAE tiap varian, MAE ensemble, dan jumlah citra validasi |
| `prediksi.csv.gz` | Setelah evaluasi akhir | Prediksi dan nilai referensi per citra FP |
| `model_ensemble.pt` | Setelah evaluasi akhir | Bobot ensemble Bram dan konfigurasi preprocessing |

Untuk laporan FP, ambil `metrics.ensemble.mae` di `metrik.json` dan verifikasi `locked_validation_n` bernilai 2.523. Skor `development MAE` di log dipakai untuk pemilihan resep pada fold pengembangan. Simpan satu folder hasil per run agar bobot, konfigurasi, dan prediksi bisa ditelusuri.

## Jika run terhenti

| Gejala | Langkah |
| --- | --- |
| CUDA belum tersedia | Pilih runtime GPU di Colab atau periksa pasangan PyTorch dan Torchvision pada PC lokal |
| Dataset gagal diunduh | Pakai ZIP v2 dari Kaggle. Taruh pada folder Drive yang ditentukan atau gunakan `--data` di terminal lokal |
| MAE belum terlihat | Lihat tahap terakhir di `training.log`. MAE pengembangan muncul setelah validasi epoch pertama |
| Runtime berakhir | Sambungkan runtime baru dan jalankan dengan akun Drive, `RUN_ID`, serta mode yang sama. Run memakai checkpoint terakhir yang tersedia |
| Checksum checkpoint berbeda | Ambil kembali checkpoint yang sesuai dengan rilis atau salin satu folder `checkpoint` utuh dari run yang sama |

[Training ulang ensemble fine-tuning](Eksperimen.md#training-ulang-ensemble-fine-tuning) · [Alur kerja tim](Training_Tim.md)
