# Eksperimen RSNA

Pembagian FP memakai 10.088 citra latih dan 2.523 citra validasi internal yang dikunci dengan checksum. MAE dihitung dalam bulan. Bobot terbaik yang sudah dievaluasi adalah rata-rata `warm-guard` ResNet50 dan `convnext-512`, disusul penyesuaian atlas berbasis label partisi latih. MAE internal adalah 5,9457 bulan.

Bram menguji kontrol, preprocessing foreground, dan preprocessing plus augmentasi. Ketiga varian memakai ConvNeXt-Tiny ImageNet, input 448 px, metadata jenis kelamin, batch 16, loss L1, AdamW dengan LR 0,0001 dan weight decay 0,001, serta seed 42. Early stopping memakai enam validasi tanpa kemajuan kumulatif 0,02 bulan. Resep dipilih pada fold pengembangan, lalu dijalankan pada empat fold lain untuk ensemble lima model. Checkpoint epoch ditulis setiap lima epoch pada fold aktif. [Bram dkk.](https://doi.org/10.1177/03635465251359618) · [Deeplasia](https://pmc.ncbi.nlm.nih.gov/articles/PMC10776485/)

Notebook Colab memulai dari checkpoint lengkap yang tersedia di rilis, lalu menyimpan checkpoint berikutnya ke Drive. File `metrik.json` dan `prediksi.csv.gz` muncul saat evaluasi akhir selesai. Ringkas setiap percobaan dengan metode, preprocessing, setelan, GPU, split, dan MAE. [Referensi metode](../fp_rsna/eksperimen_model/Referensi_Metode.bib)
