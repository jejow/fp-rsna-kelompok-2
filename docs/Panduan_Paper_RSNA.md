# Panduan mengisi paper dan PPT RSNA

Mulai dari [contoh paper Word](Paper_Kelompok_2_RSNA.docx). Naskah memakai data dan hasil yang tercatat di repo. Fokusnya estimasi usia tulang dari rontgen tangan anak dan metadata jenis kelamin, dengan galat dilaporkan dalam bulan.

## Dari hasil training ke bagian Word

| Bagian Word | Isi yang ditulis | Bukti |
| --- | --- | --- |
| Judul dan penulis | Tulis estimasi usia tulang, metode utama, serta nama dan NRP empat anggota sesuai urutan yang disepakati. Kolom identitas di contoh bisa diedit. | Daftar anggota kelompok |
| Abstrak | Ringkas tujuan, masukan, dua model yang di-ensemble, split dan hasil utama. Cantumkan MAE **5,95 bulan pada 2.523 citra validasi internal FP** dan sebutkan status target di bawah 4 bulan. | [Ringkasan eksperimen](Eksperimen.md) |
| Pendahuluan dan tinjauan pustaka | Jelaskan alasan mengestimasi kematangan tulang, peran radiograf dan metadata, serta alasan memilih ConvNeXt dan membandingkan prapemrosesan. Pakai Halabi untuk dataset, Bram untuk metode utama, dan Deeplasia untuk augmentasi dan pengujian lintas kohort. | Referensi [1], [3], dan [5] pada tabel di bawah |
| Metodologi | Catat 10.088 citra latih dan 2.523 citra validasi internal untuk ensemble. Jelaskan crop tangan, ukuran masukan, bobot awal, batch, optimizer, learning rate, loss, seed, dan cara memilih checkpoint. Jelaskan juga bahwa prior atlas dihitung dari label latih menurut jenis kelamin. | [Split terkunci](../fp_rsna/eksperimen_model/06_upgrade/splits_rsna.zip), [skrip kampanye](../fp_rsna/eksperimen_model/06_upgrade/train_campaign.py), [trainer](../fp_rsna/eksperimen_model/04_target_mae4/train_native.py) |
| Hasil | Masukkan MAE dengan nama split dan jumlah citra di setiap tabel. Pada split terkunci, T02 dengan atlas mencatat **6,09 bulan** dan ensemble dengan atlas mencatat **5,95 bulan**. Skor fold pengembangan Bram dan evaluasi MobileNet dicantumkan dengan nama kohort masing-masing. | [Prediksi T02](../fp_rsna/eksperimen_model/06_upgrade/hasil/pilot/pembanding_t02.csv.gz), [metrik MobileNet](../fp_rsna/hasil/metrics.json), [ringkasan eksperimen](Eksperimen.md) |
| Pembahasan dan kesimpulan | Tulis bahwa MAE ensemble lebih rendah sekitar **0,15 bulan** dari T02 dengan atlas pada split yang sama. Validasi itu juga dipakai untuk memilih model sehingga skornya bersifat eksploratif. Target proyek di bawah 4 bulan belum tercapai. | [Protokol dan hasil](Eksperimen.md) |

### Cara mengambil angka dan gambar

1. **Untuk tabel dan slide sekarang**, pakai MAE dari tabel hasil Word sesuai kohort. Pada `metrics.json`, angka **17,21 bulan** ada di `rsna_holdout.mae_months`. Itu milik MobileNetV3-Small dengan citra dan jenis kelamin, pada **1.425 citra validasi resmi RSNA**. Uji resmi RSNA yang dipakai Bram di paper memiliki **200 citra**. [Artikel dataset RSNA](https://doi.org/10.1148/radiol.2018180736)
2. **Untuk kurva pelatihan ensemble**, ambil `kampanye.json` dari folder hasil kampanye atau dari `kandidat.zip` bila arsipnya tersedia. Pilih `arms.warm-guard.history` dan `arms.convnext-512.history`. Pakai epoch pada sumbu X dan MAE validasi dalam bulan pada sumbu Y. `best.arms` dan `best.epochs` mencatat checkpoint terpilih. Isi tipe GPU, epoch terpilih, atau durasi hanya jika artefak run memuatnya. [Rilis model](https://github.com/jejow/fp-rsna-kelompok-2/releases/tag/v0.1.0) · [Skrip yang menulis riwayat](../fp_rsna/eksperimen_model/06_upgrade/train_campaign.py)
3. **Untuk eksperimen Bram lima fold**, cek `metrik.json` setelah evaluasi selesai, lalu ambil `metrics.ensemble.mae` dan `locked_validation_n`. `training.log` menyediakan perkembangan selama pelatihan. Angka **6,53** dan **7,17 bulan** yang tercatat sekarang berasal dari **fold pengembangan pertama (2.018 citra)**. [Panduan training](Panduan_Run_Training.md) · [Skrip evaluasi Bram](../fp_rsna/eksperimen_model/06_upgrade/train_bram.py)
4. **Untuk contoh demo**, pilih radiograf RSNA yang penggunaannya sesuai ketentuan dataset. Catat usia tulang referensi dari label, prediksi dari mode ensemble pada demo, lalu hitung galat absolut dalam bulan. Pasangkan screenshot dengan nama model dan sumber kasus. [Panduan demo](Panduan_Run_Training.md#jalankan-demo-di-pc) · [Dataset RSNA](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pediatric-bone-age-challenge-2017)

Sebelum dikumpulkan, isi nama dan NRP di Word, lalu cocokkan judul tabel, satuan, dan ukuran kohort dengan slide. Jika run baru tersedia, catat nama run, checkpoint, split, dan file metrik saat memperbarui naskah.

## Paper utama dan pilihan di database kampus

**Paper utama yang paling dekat dengan repo adalah Bram dkk. (2025).** Mereka menggabungkan fitur radiograf dan jenis kelamin dengan ConvNeXt, menguji prapemrosesan serta augmentasi melalui ablasi, dan merata-ratakan lima model. Model 1 melaporkan **MAE 3,68 bulan** (IK 95% **3,24–4,14**) serta **RMSE 4,92 bulan** pada **uji resmi RSNA, n = 200**. Bagian *Model Development and Training* melaporkan 100 epoch dengan loss MAE dan pencarian learning rate dari 0,00001 hingga 0,0001, weight decay dari 0 hingga 0,1, serta dropout dari 0 hingga 0,2. Tabel 4 melaporkan perubahan MAE dari **4,97** tanpa prapemrosesan, augmentasi, maupun ensemble menjadi **3,74** dengan prapemrosesan dan augmentasi, lalu **3,68 bulan** setelah ensembling. Untuk slide, ambil desain ablasi dan metriknya. Setelan run kelompok diambil dari kode repo. [Bram dkk., teks lengkap di PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC12381387/) · [SAGE, DOI 10.1177/03635465251359618](https://doi.org/10.1177/03635465251359618)

**Jika paper utama wajib tersedia di ScienceDirect**, pilih EMSA-Net oleh D. Wang dkk. (2026). Metodenya CNN multiskala ringan dengan atensi lokal dan global. **MAE 3,80 bulan** dilaporkan pada validasi dalam studi yang memakai RSNA dan RHPE dengan pembagian 70% latih, 20% uji, dan 10% validasi. Untuk slide efisiensi, baca tabel eksperimen tentang jumlah parameter dan FLOPs, lalu catat kondisi pengukurannya. [ScienceDirect, DOI 10.1016/j.bspc.2025.109266](https://www.sciencedirect.com/science/article/pii/S174680942501777X)

**Jika paper utama wajib dari IEEE Xplore**, pilih Ren dkk. sebagai rujukan regresi CNN untuk usia tulang. Gunakan Liu dkk. sebagai sumber arsitektur ConvNeXt. Keduanya termasuk porsi tiga referensi yang lebih lama. [Ren di IEEE Xplore](https://ieeexplore.ieee.org/document/8500181) · [Liu dkk., DOI prosiding IEEE/CVF](https://doi.org/10.1109/CVPR52688.2022.01167)

## Sepuluh referensi untuk paper dan PPT

Kuota dihitung dari tahun edisi publikasi. Tujuh dari sepuluh referensi terbit pada 2023–2026 (70%). Tiga dari sepuluh terbit lebih awal (30%). Nomor mengikuti urutan sitasi di Word.

| No. | Publikasi | Metode atau hasil yang bisa ditulis | Kegunaan untuk slide |
| ---: | --- | --- | --- |
| 1 | Halabi dkk. (2019), *Radiology*. [DOI](https://doi.org/10.1148/radiol.2018180736) | Deskripsi resmi RSNA Pediatric Bone Age Challenge. Pembagian resmi 12.611 latih, 1.425 validasi, 200 uji. | Dataset, anotasi, dan definisi kohort |
| 2 | Ren dkk. (2019), *IEEE Journal of Biomedical and Health Informatics*. [IEEE Xplore](https://ieeexplore.ieee.org/document/8500181) | CNN regresi pada radiograf tangan dengan perhatian pada bagian tulang; DOI 10.1109/JBHI.2018.2876916. | Dasar penggunaan CNN untuk prediksi usia kontinu |
| 3 | Bram dkk. (2025), *The American Journal of Sports Medicine*. [DOI](https://doi.org/10.1177/03635465251359618) | ConvNeXt, metadata jenis kelamin, ablasi, dan ensemble lima fold. MAE **3,68 bulan** pada uji RSNA, n = 200. | **Paper utama** dan desain ablasi |
| 4 | Liu dkk. (2022), *IEEE/CVF CVPR*. [DOI](https://doi.org/10.1109/CVPR52688.2022.01167) | Paper arsitektur ConvNeXt, termasuk varian Tiny. Evaluasi arsitektur memakai tugas visi umum. | Asal backbone |
| 5 | Rassmann dkk. (2024), *Pediatric Radiology*. [DOI](https://doi.org/10.1007/s00247-023-05789-1) | Deeplasia, ensemble berbasis EfficientNet dengan variasi pelatihan. MAD **3,87 bulan** pada uji RSNA (n = 200), **5,81 bulan** pada Digital Hand Atlas (n = 1.383). | Augmentasi dan validasi lintas kohort |
| 6 | Li dkk. (2023), *Frontiers in Artificial Intelligence*. [DOI](https://doi.org/10.3389/frai.2023.1142895) | Ekstraksi otomatis daerah tulang dan regresi dengan metadata jenis kelamin. MAE **5,45 bulan** pada evaluasi RSNA yang dilaporkan. | Alasan memperhatikan area tangan dan metadata |
| 7 | Hu dkk. (2023), *Biomedical Signal Processing and Control*. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1746809423005165) | PSILNet memadukan fitur dari daerah yang saling melengkapi tanpa anotasi lokasi manual. MAE yang dilaporkan **4,09 bulan** pada RSNA. | Pembanding pendekatan atensi; DOI 10.1016/j.bspc.2023.105083 |
| 8 | D. Wang dkk. (2026), *Biomedical Signal Processing and Control*. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S174680942501777X) | EMSA-Net dengan atensi multiskala. MAE validasi **3,80 bulan** pada protokol studi yang memakai RSNA dan RHPE. | **Paper utama bila wajib ScienceDirect** dan contoh pembahasan efisiensi |
| 9 | Santomartino dkk. (2024), *Radiology: Artificial Intelligence*. [DOI](https://doi.org/10.1148/ryai.230240) | Uji ketahanan dengan variasi citra. MAD awal **6,8 bulan** pada validasi RSNA (n = 1.425) dan **6,9 bulan** pada Digital Hand Atlas (n = 1.390). | Dampak kualitas citra dan kebutuhan uji ketahanan |
| 10 | Öztürk dkk. (2025), *Diagnostic and Interventional Radiology*. [DOI](https://doi.org/10.4274/dir.2025.242999) | InceptionV3 dengan data publik dan data rumah sakit Turki. Pada keseluruhan set uji internal studi, MAE **9,2 bulan** untuk model gabungan dan **11,3 bulan** untuk model yang dilatih dengan data publik. | Dampak populasi terhadap interpretasi hasil |

## Susunan slide yang bisa langsung dipakai

| Slide | Isi |
| --- | --- |
| 1. Masalah | Estimasi kematangan tulang dari rontgen tangan. Masukan berupa citra dan metadata jenis kelamin, keluaran berupa usia tulang dalam bulan. |
| 2. Paper utama | Bram dkk. (2025), ConvNeXt dan ensemble lima fold, serta hasil 3,68 bulan pada uji RSNA n = 200. Jika perlu ScienceDirect, pakai D. Wang dkk. dan sebutkan pembagian evaluasinya. |
| 3. Dataset dan metode kelompok | Gambar 1 dari Word. Tulis 10.088 latih, 2.523 validasi internal, lalu paparkan dua backbone dan prior usia tulang berbasis label latih. |
| 4. Hasil kelompok | T02 dengan atlas 6,09 bulan dan ensemble dengan atlas 5,95 bulan pada 2.523 citra yang sama. Tambahkan target proyek dan statusnya. |
| 5. Keterbatasan dan demo | Skor utama berasal dari data yang juga dipakai memilih model. Jika ada, tampilkan satu contoh prediksi dengan nilai referensi dan galat absolutnya. |

Di IEEE Xplore, coba `"bone age assessment" AND "hand radiograph" AND "regression"`. Di ScienceDirect, coba `"bone age assessment" AND RSNA AND ("deep learning" OR ConvNeXt)`, lalu gunakan filter tahun **2023–2026**. Cari judul atau DOI untuk menemukan artikel yang sudah dipilih. Saat membaca metode dan hasil, catat backbone, ukuran masukan, loss, learning rate, ukuran setiap partisi, dan satuan MAE. Bandingkan skor secara langsung hanya jika model dievaluasi pada kohort dan label referensi yang sama.
