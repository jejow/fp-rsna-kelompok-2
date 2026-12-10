# Hasil Final FP Komputasi Biomedik Kelompok 2

Model utama **Ensemble Bram tiga model** dari rilis `v0.1.2-preview.1` memperkirakan usia tulang dari radiograf tangan dan data jenis kelamin. Keluaran kontinu memperoleh **MAE 4,2496 bulan** dengan IK bootstrap 95% **3,80 hingga 4,72 bulan** pada **200 radiograf tes konsensus RSNA**. [Presentasi PDF](presentasi/Komputasi_Biomedik_Kelompok_2_Final.pdf) · [Presentasi PPTX](presentasi/Komputasi_Biomedik_Kelompok_2_Final.pptx) · [Bobot dan checksum model](Release_Model_Terbaik.json)

## Model dan protokol evaluasi

Model menggabungkan prediksi ResNet50 `warm-guard`, ConvNeXt-Tiny `convnext-512`, dan ConvNeXt-Tiny dengan preprocessing serta augmentasi Bram. Anggota ketiga memakai kepala regresi residual global. Setiap anggota berbobot sepertiga. Dua anggota kampanye memakai 10.088 citra latih FP. Cabang Bram memakai 8.070 citra untuk fitting dan 2.018 citra pengembangan pada fold pertama. [Rilis model utama](https://github.com/jejow/fp-rsna-kelompok-2/releases/tag/v0.1.2-preview.1) · [Bram dkk., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12381387/)

| Set | Jumlah citra | Keluaran | MAE (bulan) | RMSE (bulan) |
| --- | ---: | --- | ---: | ---: |
| Tes konsensus RSNA | 200 | Kontinu | **4,2496** | 5,3435 |
| Validasi internal FP | 2.523 | Kontinu | 6,1745 | 8,3219 |
| Validasi internal FP | 2.523 | Atlas σ = 4 bulan | 5,7947 | 8,7054 |

RSNA merilis 12.611 citra latih, 1.425 citra validasi resmi, dan 200 citra tes. Tim membagi 12.611 citra latih menjadi 10.088 pengembangan dan 2.523 validasi internal. Label tes 200 citra berasal dari rata-rata berbobot enam penilaian. Validasi FP pernah dipakai pada iterasi pemilihan model, sehingga skornya bersifat eksploratif. Target awal MAE ≤ 4 bulan pada split FP berjarak 1,79 bulan dari hasil model utama dengan atlas. [Unduh dataset dan anotasi RSNA](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pediatric-bone-age-challenge-2017) · [Halabi dkk., RSNA Pediatric Bone Age Machine Learning Challenge](https://doi.org/10.1148/radiol.2018180736) · [Protokol tes konsensus](https://pmc.ncbi.nlm.nih.gov/articles/PMC6884060/)

## Galat menurut usia tulang dan jenis kelamin

Tabel berikut memakai keluaran kontinu model utama pada 2.523 citra FP. Angka per kelompok bersifat deskriptif.

| Kelompok | n | MAE (bulan) | RMSE (bulan) |
| --- | ---: | ---: | ---: |
| Perempuan | 1.133 | 6,35 | 8,36 |
| Laki-laki | 1.390 | 6,03 | 8,29 |
| Usia tulang <36 bulan | 63 | 5,18 | 6,78 |
| Usia tulang 36–71 bulan | 205 | 5,68 | 7,20 |
| Usia tulang 72–107 bulan | 501 | 7,26 | 9,51 |
| Usia tulang 108–143 bulan | 649 | **7,43** | 9,63 |
| Usia tulang 144–179 bulan | 887 | 4,98 | 6,76 |
| Usia tulang ≥180 bulan | 218 | 5,56 | 8,33 |

MAE tertinggi teramati pada usia tulang 108–143 bulan. Prediksi kontinu berada dalam selisih maksimal 12 bulan pada 2.234 citra FP dan 195 citra tes konsensus. Presentasi menampilkan tiga contoh pada persentil galat ke-10, ke-50, dan ke-95, serta Grad-CAM kualitatif untuk cabang ConvNeXt-Tiny Bram. [Presentasi PDF](presentasi/Komputasi_Biomedik_Kelompok_2_Final.pdf)

## Ablasi dan pemilihan model

| Resep ConvNeXt-Tiny fold 1 | n pengembangan | Epoch terbaik | MAE (bulan) |
| --- | ---: | ---: | ---: |
| Kontrol | 2.018 | 18 | 7,1738 |
| Preprocessing | 2.018 | 20 | 7,1480 |
| Preprocessing + augmentasi | 2.018 | 34 | **6,5261** |

| Varian | MAE FP atlas (bulan) | MAE RSNA200 kontinu (bulan) |
| --- | ---: | ---: |
| Ensemble rilis | 5,7947 | 4,2496 |
| Adaptasi kepala regresi dengan 2.000 citra | 5,8609 | 4,3162 |
| Ensemble dengan Bram lima fold | 5,7642 | Evaluasi belum selesai |

Adaptasi memakai 800 citra pengembangan lain dan berhenti pada epoch 8. Perbandingan berpasangan di RSNA200 memberi ΔMAE +0,0667 bulan dengan IK 95% −0,0447 hingga +0,1802. Varian lima fold memberi ΔMAE FP −0,0305 bulan dengan IK 95% −0,0908 hingga +0,0321. [Catatan eksperimen](Eksperimen.md)

## Visualisasi lengkap

Slide 22–27 memuat komposisi dataset, empat tahap prapemrosesan pada radiograf yang sama, serta kurva pelatihan baseline, ablasi, lima fold, dan adaptasi 2.000 citra. Slide 28–35 memuat analisis keluaran model dan perbandingan kandidat. Ketiga contoh Grad-CAM ada di slide 19. [Presentasi PDF](presentasi/Komputasi_Biomedik_Kelompok_2_Final.pdf) · [PowerPoint](presentasi/Komputasi_Biomedik_Kelompok_2_Final.pptx)

### Proporsi prediksi pada setiap ambang

| Galat absolut | Validasi internal FP | Tes konsensus RSNA |
| --- | ---: | ---: |
| ≤3 bulan | 825 / 2.523 (32,7%) | 92 / 200 (46,0%) |
| ≤6 bulan | 1.495 / 2.523 (59,3%) | 144 / 200 (72,0%) |
| ≤12 bulan | 2.234 / 2.523 (88,5%) | 195 / 200 (97,5%) |
| ≤24 bulan | 2.481 / 2.523 (98,3%) | 200 / 200 (100,0%) |

![Kurva kumulatif galat absolut untuk validasi FP dan tes konsensus RSNA](presentasi/visualisasi/kurva-toleransi.png)

<details>
<summary>Komposisi dataset dan kurva training</summary>

Distribusi dinormalisasi berdasarkan jumlah citra masing-masing partisi. Keempat partisi memiliki ID citra terpisah. [Dataset RSNA](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pediatric-bone-age-challenge-2017)

![Porsi kelompok usia tulang dan jenis kelamin pada empat partisi RSNA](presentasi/visualisasi/komposisi-rsna.png)

![MAE validasi per epoch untuk baseline MobileNet, dengan dan tanpa metadata jenis kelamin](presentasi/visualisasi/training-baseline.png)

![MAE pengembangan per epoch untuk kontrol serta dua resep prapemrosesan Bram](presentasi/visualisasi/training-ablasi.png)

![MAE pengembangan per epoch pada lima fold Bram](presentasi/visualisasi/training-lima-fold.png)

![Riwayat adaptasi 2.000 citra dengan checkpoint yang dipilih pada epoch lima](presentasi/visualisasi/training-2k.png)

Titik pada kurva menandai checkpoint yang dipilih. Adaptasi memilih epoch 5 dengan MAE 4,73 bulan pada 800 citra pengembangan. Lima fold memakai set pengembangan berbeda pada tiap fold. [Catatan eksperimen](Eksperimen.md)

</details>

<details>
<summary>Prediksi, distribusi galat, dan analisis subkelompok</summary>

![Prediksi kontinu terhadap label usia tulang untuk setiap radiograf](presentasi/visualisasi/prediksi-dan-label.png)

![Histogram prediksi dikurangi label, dalam bulan](presentasi/visualisasi/histogram-galat.png)

![Plot Bland–Altman dengan rerata galat dan batas kesepakatan deskriptif](presentasi/visualisasi/kesepakatan-prediksi.png)

![Peta MAE, galat bertanda, dan jumlah citra menurut usia tulang dan jenis kelamin](presentasi/visualisasi/galat-usia-dan-kelamin.png)

Rata-rata galat kontinu adalah −0,32 bulan pada validasi FP dan +0,51 bulan pada tes RSNA. Pada tabel silang usia dan jenis kelamin dalam validasi FP, MAE tertinggi tercatat pada laki-laki usia tulang 72–107 bulan sebesar 8,06 bulan dari 184 citra. Ukuran sel terkecil adalah 31 citra. Hasil kelompok bersifat deskriptif.

</details>

<details>
<summary>Kontribusi ensemble, atlas, dan pilihan model</summary>

![MAE kontinu cabang Bram, rata-rata dua model kampanye, dan ensemble rilis](presentasi/visualisasi/komponen-ensemble.png)

![Perubahan MAE dan RMSE dari keluaran kontinu ke keluaran atlas dengan interval bootstrap](presentasi/visualisasi/efek-atlas.png)

![Perubahan MAE adaptasi 2.000 citra dan lima fold terhadap model pembanding pada set yang sama](presentasi/visualisasi/selisih-kandidat.png)

Pada validasi internal FP, atlas mengubah MAE sebesar −0,380 bulan dan RMSE sebesar +0,383 bulan. Pada tes konsensus RSNA, perubahannya +0,717 bulan untuk MAE dan +0,923 bulan untuk RMSE. Interval pada grafik atlas memakai 5.000 pengambilan ulang berpasangan tingkat radiograf. Grafik kandidat memakai interval berpasangan yang tersimpan dalam log masing-masing percobaan. [Model utama dan checksum](Release_Model_Terbaik.json)

</details>

## Jalankan model utama

Ekstrak `model-terbaik-rsna.zip` di direktori utama repo. Setelah memasang dependensi, jalankan keluaran kontinu seperti pada tes RSNA200. [Unduh model](https://github.com/jejow/fp-rsna-kelompok-2/releases/download/v0.1.2-preview.1/model-terbaik-rsna.zip) · [Panduan instalasi](Panduan_Run_Training.md#jalankan-demo-di-pc)

```powershell
python fp_rsna/demo.py --model bram-ensemble --continuous
```
