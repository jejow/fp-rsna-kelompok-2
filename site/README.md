# Demo estimasi usia tulang

Situs menggunakan tiga anggota ensemble rilis `v0.1.2-preview.1`. Pyodide menjalankan prapemrosesan OpenCV dan Pillow. ONNX Runtime Web menjalankan model di browser. Citra yang dipilih pengguna tetap di perangkat.

`export.py` memuat checkpoint dan memeriksa SHA-256 lewat pemuat rilis. Ekspor mempertahankan prapemrosesan, prediksi horizontal flip pada dua model kampanye, dan kepala residual global Bram. Verifikasi ekspor menghitung prediksi ONNX terhadap keluaran asli pada radiograf contoh.

Untuk membangun aset situs, ekstrak paket model di akar repo dan pasang `requirements-bram.txt` serta `onnx` dan `onnxruntime`. Jalankan perintah berikut dengan citra contoh RSNA, ditemani `examples.json` yang memuat `file`, `male`, dan `reference_months`.

```powershell
python site/export.py dist-rsna --sample path/contoh_2.png
python -m http.server 8080 --directory dist-rsna
```

Direktori hasil ekspor siap dilayani dari root branch `gh-pages`. Aset model float32 dibagi menjadi beberapa file dengan checksum agar tiap file muat dalam batas GitHub.
