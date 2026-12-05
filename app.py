import re
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score
)

st.set_page_config(page_title="Prediksi Minat Pembelian | Warung Dirga 22",
                   page_icon="📊", layout="wide")

st.title("📊 Prediksi Minat Pembelian Produk")
st.caption("Warung Dirga 22 · Algoritma Gaussian Naive Bayes")

def to_number(value):
    if pd.isna(value):
        return np.nan
    digits = re.sub(r"[^0-9]", "", str(value))
    return float(digits) if digits else np.nan

def parse_date(value):
    if pd.isna(value) or not str(value).strip():
        return pd.NaT
    s = str(value).strip().replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", "", s)
    for fmt in ("%d-%m-%Y", "%m-%d-%Y", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            return pd.to_datetime(s, format=fmt)
        except (ValueError, TypeError):
            pass
    return pd.to_datetime(s, errors="coerce", dayfirst=True)

def clean_dataset(file):
    # File CSV asli memiliki judul pada baris pertama, header pada baris kedua,
    # serta baris subtotal "Jumlah" yang bukan transaksi.
    raw = pd.read_csv(file, header=None, dtype=str)
    header_idx = None
    for i in range(min(8, len(raw))):
        vals = raw.iloc[i].fillna("").astype(str).str.upper().tolist()
        if "TANGGAL" in vals and "BANYAK" in vals:
            header_idx = i
            break
    if header_idx is None:
        # Dukungan untuk CSV yang sudah memiliki header standar.
        file.seek(0)
        data = pd.read_csv(file)
        data.columns = [str(c).strip().upper().replace(" ", "_") for c in data.columns]
        aliases = {"NAMA_BARANG": ["NAMA_BARANG", "NAMA"], "BANYAK": ["BANYAK"],
                   "HARGA": ["HARGA"], "JUMLAH": ["JUMLAH"], "TANGGAL": ["TANGGAL"]}
        def find_col(key):
            return next((c for c in aliases[key] if c in data.columns), None)
        required = {k: find_col(k) for k in aliases}
        if any(required[k] is None for k in ["BANYAK", "NAMA_BARANG", "HARGA"]):
            raise ValueError("Kolom wajib: BANYAK, NAMA_BARANG/NAMA, dan HARGA.")
        out = pd.DataFrame({
            "TANGGAL": data[required["TANGGAL"]] if required["TANGGAL"] else pd.NaT,
            "BANYAK": data[required["BANYAK"]].map(to_number),
            "NAMA_BARANG": data[required["NAMA_BARANG"]].astype(str).str.strip(),
            "HARGA": data[required["HARGA"]].map(to_number),
            "JUMLAH": data[required["JUMLAH"]].map(to_number) if required["JUMLAH"] else np.nan
        })
    else:
        data = raw.iloc[header_idx + 1:, :5].copy()
        data.columns = ["TANGGAL", "BANYAK", "NAMA_BARANG", "HARGA", "JUMLAH"]
        # Baris transaksi memiliki kuantitas dan nama produk; baris subtotal dikeluarkan.
        data["BANYAK"] = data["BANYAK"].map(to_number)
        data["HARGA"] = data["HARGA"].map(to_number)
        data["JUMLAH"] = data["JUMLAH"].map(to_number)
        data["NAMA_BARANG"] = data["NAMA_BARANG"].astype(str).str.strip()
        data = data[data["BANYAK"].notna() & data["NAMA_BARANG"].ne("")].copy()
        data["TANGGAL"] = data["TANGGAL"].replace("", np.nan).ffill().map(parse_date)
        out = data
    out["NAMA_BARANG"] = out["NAMA_BARANG"].astype(str).str.strip()
    out = out[out["NAMA_BARANG"].ne("") & out["NAMA_BARANG"].ne("nan")]
    out["BANYAK"] = pd.to_numeric(out["BANYAK"], errors="coerce")
    out["HARGA"] = pd.to_numeric(out["HARGA"], errors="coerce")
    out["JUMLAH"] = pd.to_numeric(out["JUMLAH"], errors="coerce")
    out = out.dropna(subset=["BANYAK", "HARGA", "NAMA_BARANG"]).copy()
    out["JUMLAH"] = out["JUMLAH"].fillna(out["BANYAK"] * out["HARGA"])
    out["TANGGAL"] = pd.to_datetime(out["TANGGAL"], errors="coerce")
    out["NAMA_BARANG"] = out["NAMA_BARANG"].str.replace(r"\s+", " ", regex=True).str.title()
    # Sesuai Bab 4: kelas dibentuk dari median kolom BANYAK per transaksi.
    median_qty = out["BANYAK"].median()
    out["KELAS_MINAT"] = np.where(out["BANYAK"] >= median_qty,
                                  "Minat Tinggi", "Minat Rendah")
    return out.reset_index(drop=True), median_qty

def rupiah(x):
    return "Rp " + f"{x:,.0f}".replace(",", ".")

default_path = Path(__file__).with_name("data_penjualan_warung_dirga22.csv")
uploaded = st.sidebar.file_uploader("Unggah data CSV", type=["csv"])
try:
    if uploaded is not None:
        df, median_qty = clean_dataset(uploaded)
        source_name = uploaded.name
    elif default_path.exists():
        with open(default_path, "rb") as f:
            df, median_qty = clean_dataset(f)
        source_name = default_path.name
    else:
        st.info("Unggah file CSV penjualan melalui panel sebelah kiri untuk memulai.")
        st.stop()
except Exception as exc:
    st.error(f"Data tidak dapat dibaca: {exc}")
    st.stop()

if len(df) < 5 or df["KELAS_MINAT"].nunique() < 2:
    st.error("Data belum cukup untuk melatih model. Pastikan terdapat minimal dua kelas minat.")
    st.stop()

# Model mengikuti pendekatan Bab 4: fitur nama produk dan harga, target kelas minat.
X = df[["NAMA_BARANG", "HARGA"]]
y = df["KELAS_MINAT"]
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
except ValueError as exc:
    st.error(f"Pembagian data tidak dapat dilakukan: {exc}")
    st.stop()

preprocessor = ColumnTransformer(
    transformers=[
        ("kategori", OneHotEncoder(handle_unknown="ignore"), ["NAMA_BARANG"]),
        ("numerik", "passthrough", ["HARGA"])
    ],
    sparse_threshold=0
)
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", GaussianNB())
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
labels = ["Minat Tinggi", "Minat Rendah"]
cm = confusion_matrix(y_test, y_pred, labels=labels)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, pos_label="Minat Tinggi", zero_division=0)
rec = recall_score(y_test, y_pred, pos_label="Minat Tinggi", zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label="Minat Tinggi", zero_division=0)

st.sidebar.success(f"Data aktif: {source_name}")
st.sidebar.caption(f"{len(df)} transaksi · Median kuantitas: {median_qty:g} unit")
menu = st.sidebar.radio("Navigasi", [
    "Dashboard", "Data Penjualan", "Preprocessing & Klasifikasi",
    "Prediksi Produk", "Evaluasi Model"
])

if menu == "Dashboard":
    st.subheader("Ringkasan Penjualan")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total transaksi", f"{len(df)}")
    c2.metric("Total unit terjual", f"{df['BANYAK'].sum():,.0f}".replace(",", "."))
    c3.metric("Total pendapatan", rupiah(df["JUMLAH"].sum()))
    c4.metric("Jenis produk", f"{df['NAMA_BARANG'].nunique()}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Pendapatan per produk**")
        prod = df.groupby("NAMA_BARANG", as_index=False)["JUMLAH"].sum().sort_values("JUMLAH", ascending=True)
        fig = px.bar(prod, x="JUMLAH", y="NAMA_BARANG", orientation="h",
                     labels={"JUMLAH": "Pendapatan (Rp)", "NAMA_BARANG": "Produk"})
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("**Distribusi kelas minat**")
        dist = df["KELAS_MINAT"].value_counts().rename_axis("Kelas").reset_index(name="Jumlah")
        fig = px.pie(dist, names="Kelas", values="Jumlah", hole=0.48)
        st.plotly_chart(fig, use_container_width=True)
    if df["TANGGAL"].notna().any():
        monthly = df.dropna(subset=["TANGGAL"]).assign(BULAN=lambda d: d["TANGGAL"].dt.to_period("M").astype(str))
        monthly = monthly.groupby("BULAN", as_index=False)["JUMLAH"].sum()
        st.markdown("**Pendapatan per bulan**")
        st.plotly_chart(px.bar(monthly, x="BULAN", y="JUMLAH",
                               labels={"BULAN": "Periode", "JUMLAH": "Pendapatan (Rp)"}),
                        use_container_width=True)

elif menu == "Data Penjualan":
    st.subheader("Data Transaksi")
    st.caption("Baris subtotal pada CSV sumber dikeluarkan saat proses pembacaan.")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Unduh data yang sudah dibersihkan",
                       df.to_csv(index=False).encode("utf-8-sig"),
                       "data_penjualan_bersih.csv", "text/csv")

elif menu == "Preprocessing & Klasifikasi":
    st.subheader("Preprocessing dan Penentuan Kelas")
    a, b, c = st.columns(3)
    a.metric("Data setelah dibersihkan", len(df))
    b.metric("Median BANYAK", f"{median_qty:g} unit")
    c.metric("Jumlah produk", df["NAMA_BARANG"].nunique())
    st.write("Label kelas dibentuk sesuai pendekatan Bab 4: transaksi dengan BANYAK ≥ median diberi label **Minat Tinggi**, sedangkan transaksi di bawah median diberi label **Minat Rendah**.")
    st.dataframe(df[["TANGGAL", "NAMA_BARANG", "BANYAK", "HARGA", "JUMLAH", "KELAS_MINAT"]],
                 use_container_width=True, hide_index=True)
    st.markdown("**Distribusi kelas**")
    st.dataframe(df["KELAS_MINAT"].value_counts().rename_axis("Kelas").reset_index(name="Jumlah"),
                 use_container_width=True, hide_index=True)
    st.markdown("**Pembagian data 80:20**")
    st.write(f"Data training: **{len(X_train)}** transaksi · Data testing: **{len(X_test)}** transaksi.")
    st.caption("random_state=42 dan stratify=y digunakan agar pembagian dapat direproduksi dan proporsi kelas dipertahankan.")

elif menu == "Prediksi Produk":
    st.subheader("Prediksi Minat Pembelian")
    st.write("Masukkan produk dan harga untuk memperoleh prediksi kelas dari model yang telah dilatih.")
    products = sorted(df["NAMA_BARANG"].unique().tolist())
    selected = st.selectbox("Nama produk", products)
    price_default = int(df.loc[df["NAMA_BARANG"] == selected, "HARGA"].median())
    price = st.number_input("Harga produk (Rp)", min_value=0, value=price_default, step=1000)
    if st.button("Prediksi Minat Pembelian", type="primary"):
        sample = pd.DataFrame([{"NAMA_BARANG": selected, "HARGA": price}])
        prediction = model.predict(sample)[0]
        probabilities = model.predict_proba(sample)[0]
        st.success(f"Hasil prediksi: **{prediction}**")
        prob_df = pd.DataFrame({"Kelas": model.classes_, "Probabilitas": probabilities})
        prob_df["Persentase"] = (prob_df["Probabilitas"] * 100).round(2)
        st.dataframe(prob_df[["Kelas", "Persentase"]], hide_index=True, use_container_width=True)
        st.caption("Prediksi menggunakan model Gaussian Naive Bayes yang dilatih dari data training pada dataset aktif.")

elif menu == "Evaluasi Model":
    st.subheader("Evaluasi Model Gaussian Naive Bayes")
    st.caption("Metrik dihitung ulang dari data testing pada dataset yang sedang dimuat.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{acc*100:.2f}%")
    c2.metric("Precision", f"{prec*100:.2f}%")
    c3.metric("Recall", f"{rec*100:.2f}%")
    c4.metric("F1-Score", f"{f1*100:.2f}%")
    st.markdown("**Confusion Matrix**")
    cm_df = pd.DataFrame(cm, index=["Aktual Minat Tinggi", "Aktual Minat Rendah"],
                         columns=["Prediksi Minat Tinggi", "Prediksi Minat Rendah"])
    st.dataframe(cm_df, use_container_width=True)
    fig = px.imshow(cm, text_auto=True, x=labels, y=labels, color_continuous_scale="Blues",
                    labels=dict(x="Kelas Prediksi", y="Kelas Aktual", color="Jumlah"))
    st.plotly_chart(fig, use_container_width=True)
    result = X_test.reset_index(drop=True).copy()
    result["KELAS_AKTUAL"] = y_test.reset_index(drop=True)
    result["KELAS_PREDIKSI"] = y_pred
    st.markdown("**Perbandingan kelas aktual dan prediksi**")
    st.dataframe(result, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Unduh hasil prediksi data testing",
                       result.to_csv(index=False).encode("utf-8-sig"),
                       "hasil_prediksi_testing.csv", "text/csv")

st.divider()
st.caption("Aplikasi pendukung penelitian skripsi · Warung Dirga 22")
