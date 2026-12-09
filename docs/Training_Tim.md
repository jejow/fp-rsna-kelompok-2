# Training tim

## Anggota menjalankan sendiri

1. Buka notebook dari rilis dan login dengan akun Google yang akan menjalankan training.
2. Pilih GPU, isi `RUN_ID`, lalu jalankan sel. Hasil dan checkpoint tersimpan di `MyDrive/FP_RSNA_Bram/hasil/<RUN_ID>`.
3. Lampirkan ringkasan MAE, konfigurasi, dan tautan file hasil pada pull request atau issue percobaan. Beri akses Drive sesuai kebutuhan tim.

[Buka notebook di Colab](https://colab.research.google.com/github/jejow/fp-rsna-kelompok-2/blob/v0.1.0/notebooks/Lanjutkan_Bram_Colab.ipynb) · [Panduan berbagi notebook](https://research.google.com/colaboratory/faq.html)

## Training menggunakan kuota pemilik

Anggota mengisi formulir permintaan training dengan tujuan, konfigurasi, dan hasil yang ingin dibandingkan. Pemilik kuota meninjau usulan, lalu membuka notebook yang sesuai dan menjalankannya dari akunnya. Untuk eksperimen Bram yang tersedia, gunakan notebook rilis di atas dan isi `RUN_ID` dari permintaan. Pemilik dapat membagikan folder hasil dari Drive kepada tim.

[Ajukan training di GitHub Issues](https://github.com/jejow/fp-rsna-kelompok-2/issues/new?template=training.yml)

Google menjalankan runtime Colab personal di akun yang mengeksekusi notebook. Manfaat Colab dari Google AI Ultra tersedia untuk pengelola paket keluarga. [FAQ Colab](https://research.google.com/colaboratory/faq.html) · [Manfaat Colab pada Google AI Ultra](https://support.google.com/googleone/answer/16286513?hl=en)

## Akses langsung dengan tagihan tim

Colab Enterprise mendukung akun anggota terpisah dan akses IAM pada project Google Cloud. Penyiapan membutuhkan project dengan billing aktif, daftar akun atau grup anggota, izin admin, dan anggaran GPU yang disepakati. [IAM Colab Enterprise](https://docs.cloud.google.com/colab/docs/access-control)
