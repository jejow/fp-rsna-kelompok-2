# Eksperimen RSNA

Pembagian FP memakai 10.088 citra latih dan 2.523 citra validasi internal yang dikunci dengan checksum. MAE dihitung dalam bulan. Bobot terbaik yang sudah dievaluasi adalah rata-rata `warm-guard` ResNet50 dan `convnext-512`, disusul penyesuaian atlas berbasis label partisi latih. MAE internal adalah 5,9457 bulan.

Bram menguji kontrol, preprocessing foreground, dan preprocessing plus augmentasi. Ketiga varian memakai ConvNeXt-Tiny ImageNet, input 448 px, metadata jenis kelamin, batch 16, loss L1, AdamW dengan LR 0,0001 dan weight decay 0,001, serta seed 42. Early stopping memakai enam validasi tanpa kemajuan kumulatif 0,02 bulan. Resep dipilih pada fold pengembangan, lalu dijalankan pada empat fold lain untuk ensemble lima model. Checkpoint epoch ditulis setiap lima epoch pada fold aktif. [Bram dkk.](https://doi.org/10.1177/03635465251359618) · [Deeplasia](https://pmc.ncbi.nlm.nih.gov/articles/PMC10776485/)

Notebook Colab memulai dari checkpoint lengkap yang tersedia di rilis, lalu menyimpan checkpoint berikutnya ke Drive. File `metrik.json` dan `prediksi.csv.gz` muncul saat evaluasi akhir selesai. Ringkas setiap percobaan dengan metode, preprocessing, setelan, GPU, split, dan MAE. [Referensi metode](../fp_rsna/eksperimen_model/Referensi_Metode.bib)

## Training ulang ensemble fine-tuning

Gunakan runtime GPU baru di Colab. Jalankan sel **Siapkan kode dan Google Drive** dari notebook Bram, lalu buat sel baru untuk perintah berikut. Model T02 dipakai sebagai bobot awal pada varian `warm-guard` dan `warm-old`. [Notebook penyiapan](https://colab.research.google.com/github/jejow/fp-rsna-kelompok-2/blob/v0.1.1/notebooks/Lanjutkan_Bram_Colab.ipynb) · [Aset model T02](https://github.com/jejow/fp-rsna-kelompok-2/releases/tag/v0.1.0)

```bash
%%bash
set -e
cd /content/fp-rsna-kelompok-2-v0.1.1
curl --fail --location --output /content/model-t02.zip https://github.com/jejow/fp-rsna-kelompok-2/releases/download/v0.1.0/model-t02.zip
sha256sum /content/model-t02.zip
python -m zipfile -e /content/model-t02.zip fp_rsna/eksperimen_model/05_training_tim/hasil
python -u fp_rsna/eksperimen_model/06_upgrade/train_campaign.py
```

Checksum acuan tersedia di manifest. Jika unduhan dataset otomatis gagal dan ZIP v2 sudah ada di Drive, tambahkan `export FP4_ARCHIVE_FILE=/content/drive/MyDrive/FP_RSNA_Bram/rsna-v2.zip` sebelum perintah training. [Checksum aset rilis](Release_Checksums.json)

Kampanye menjalankan screening kandidat dan early stopping. Hasil tersimpan di `fp_rsna/eksperimen_model/06_upgrade/hasil_training/`. Baca `kampanye.json` untuk konfigurasi dan MAE. `prediksi.csv.gz` menyimpan prediksi per kasus. Unduh atau salin folder hasil ke Drive setelah selesai. `kandidat.zip` dari hasil run bisa dipakai dengan `demo.py --model ensemble --checkpoint kandidat.zip`. [Panduan menjalankan demo](Panduan_Run_Training.md#jalankan-demo-di-pc)

## Eksperimen tambahan

Skrip berikut berada di `fp_rsna/eksperimen_model/06_upgrade/`. Untuk menjalankan salah satunya, gunakan runtime GPU Colab dan pasang `requirements-bram.txt` bersama dependensi pada tabel. Gunakan ZIP model T02 di lokasi yang sama seperti pada kampanye untuk metode yang membutuhkannya.

| Metode | Skrip dan opsi | Dependensi tambahan | Aset |
| --- | --- | --- | --- |
| Perbandingan preprocessing T02 | `benchmark_inputs.py --pilot` untuk uji subset | Paket utama | Model T02 |
| EfficientNet, ViT, dan SKELEX | `train_multimethod.py --suite complementary` | `requirements_multimethod.txt` | Model T02 |
| Kandidat resolusi tinggi | `train_multimethod.py --suite high-resolution` | `requirements_multimethod.txt` | Model T02 dan GPU yang sesuai kebutuhan model |
| ConvNeXt V2 dan Rank-N-Contrast | `train_v2_ranking.py` | `requirements_v2_ranking.txt` | Model T02 untuk metadata dan pembanding |
| Estimasi usia dari analog visual | `train_visual_analogs.py` | `requirements_visual_analogs.txt` | Split dan prediksi pembanding dalam repo |

Contoh menjalankan analog visual dari sel terminal Colab setelah penyiapan.

```bash
%%bash
set -e
cd /content/fp-rsna-kelompok-2-v0.1.1
python -m pip install -r fp_rsna/eksperimen_model/06_upgrade/requirements_visual_analogs.txt
python -u fp_rsna/eksperimen_model/06_upgrade/train_visual_analogs.py
```

Gunakan `--help` pada masing-masing skrip untuk melihat opsi. Folder hasil dibuat di `fp_rsna/eksperimen_model/06_upgrade/hasil*`. Simpan file metrik dan definisi split sebelum membandingkan skor.
