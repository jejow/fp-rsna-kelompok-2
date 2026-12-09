# Training tim

## Anggota menjalankan dari PC sendiri

1. Pilih [notebook lewat browser](Panduan_Run_Training.md#training-di-colab-lewat-browser) atau [Colab CLI dari terminal](Panduan_Run_Training.md#training-colab-dari-terminal-pc-anggota). Pada Windows, gunakan Ubuntu di WSL untuk jalur CLI.
2. Otorisasi akun Google yang akan memakai kuota GPU. CLI menyimpan otorisasi pada PC anggota dan meminta login ulang jika sesi kedaluwarsa.
3. Pilih runtime GPU dan isi `RUN_ID` unik. Buat ID berbeda untuk setiap run yang berjalan bersamaan. Hasil dan checkpoint ada di `MyDrive/FP_RSNA_Bram/hasil/<RUN_ID>`.
4. Setelah evaluasi, bagikan MAE, konfigurasi, split, dan tautan file hasil di issue percobaan atau pull request. Beri akses Drive pada anggota yang perlu melihat file tersebut.

[Buka notebook di Colab](https://colab.research.google.com/github/jejow/fp-rsna-kelompok-2/blob/v0.1.1/notebooks/Lanjutkan_Bram_Colab.ipynb) · [Panduan berbagi notebook](https://research.google.com/colaboratory/faq.html)

## Training menggunakan kuota pemilik

Anggota mengisi formulir permintaan training dengan tujuan, konfigurasi, dan hasil yang ingin dibandingkan. Pemilik kuota meninjau usulan, lalu membuka notebook yang sesuai dan menjalankannya dari akunnya. Untuk eksperimen Bram yang tersedia, gunakan notebook rilis di atas dan isi `RUN_ID` dari permintaan. Pemilik dapat membagikan folder hasil dari Drive kepada tim.

[Ajukan training di GitHub Issues](https://github.com/jejow/fp-rsna-kelompok-2/issues/new?template=training.yml)

Google menjalankan runtime Colab personal di akun yang mengeksekusi notebook. Manfaat Colab dari Google AI Ultra tersedia untuk pengelola paket keluarga. [FAQ Colab](https://research.google.com/colaboratory/faq.html) · [Manfaat Colab pada Google AI Ultra](https://support.google.com/googleone/answer/16286513?hl=en)

## Akses langsung dengan tagihan tim

Colab Enterprise mendukung akun anggota terpisah dan akses IAM pada project Google Cloud. Penyiapan membutuhkan project dengan billing aktif, daftar akun atau grup anggota, izin admin, dan anggaran GPU yang disepakati. [IAM Colab Enterprise](https://docs.cloud.google.com/colab/docs/access-control)
