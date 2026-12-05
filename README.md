# Streamlit - Prediksi Minat Pembelian Warung Dirga 22

## Menjalankan aplikasi
1. Pastikan Python sudah terpasang.
2. Buka terminal pada folder aplikasi.
3. Install dependensi:
   `pip install -r requirements.txt`
4. Jalankan:
   `streamlit run app.py`

Aplikasi akan membaca `data_penjualan_warung_dirga22.csv` yang berada satu folder dengan `app.py`.
Jika file tidak tersedia, unggah CSV melalui sidebar.

## Catatan metodologi
- Kelas minat dibentuk dari median kolom BANYAK per transaksi.
- Fitur model: NAMA_BARANG dan HARGA.
- Target: KELAS_MINAT.
- Model: Gaussian Naive Bayes.
- Pembagian data: 80:20, random_state=42, stratify=y.
- Metrik dihitung ulang saat aplikasi berjalan; hasil dapat berbeda dari PDF apabila file sumber/hasil pembersihan berbeda.
