import streamlit as st
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# =========================
# KONFIGURASI HALAMAN
# =========================
st.set_page_config(
    page_title="Segmentasi Anak Putus Sekolah",
    layout="wide"
)

st.title("📊 Segmentasi Anak Putus Sekolah (Hasil Final Iterasi)")

# =========================
# LOAD DATA (FINAL)
# =========================
@st.cache_data
def load_data():
    return pd.read_csv("dataset_final_cluster.csv")

df = load_data()

fitur = ["V1", "V2", "V3", "V4", "V5"]

# =========================
# RINGKASAN DATA
# =========================
st.subheader("📌 Ringkasan Data")
st.write(f"Jumlah Data: **{len(df)}**")
st.write("Distribusi Cluster:")
st.dataframe(df["Cluster"].value_counts().sort_index())

# =========================
# PILIH CLUSTER
# =========================
st.subheader("🎯 Pilih Cluster")
cluster_pilih = st.selectbox(
    "Pilih Cluster untuk ditampilkan:",
    sorted(df["Cluster"].unique())
)

df_cluster = df[df["Cluster"] == cluster_pilih]

# =========================
# RINGKASAN CLUSTER
# =========================
st.subheader(f"📌 Ringkasan Cluster {cluster_pilih}")

jumlah_data = len(df_cluster)
rata_rata = df_cluster[fitur].mean().mean()

if rata_rata < 0.35:
    tingkat = "Rendah (Sedikit Lebih Baik)"
elif rata_rata < 0.6:
    tingkat = "Sedang"
else:
    tingkat = "Tinggi (Paling Rentan)"

st.markdown(f"""
- **Jumlah Data** : {jumlah_data}  
- **Skor Rata-rata** : {rata_rata:.2f}  
- **Tingkat Kerentanan** : **{tingkat}**
""")

# =========================
# PCA VISUALISASI
# =========================
st.subheader("📈 Visualisasi PCA")

pca = PCA(n_components=2)
X_pca = pca.fit_transform(df[fitur])

df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
df_pca["Cluster"] = df["Cluster"]

fig, ax = plt.subplots(figsize=(8, 5))

for c in sorted(df_pca["Cluster"].unique()):
    subset = df_pca[df_pca["Cluster"] == c]
    ax.scatter(
        subset["PC1"],
        subset["PC2"],
        label=f"Cluster {c}",
        alpha=0.7
    )

ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")
ax.legend()
ax.grid(True)

st.pyplot(fig)

# =========================
# TABEL ANGGOTA CLUSTER
# =========================
st.subheader(f"📋 Anggota Cluster {cluster_pilih}")

st.dataframe(
    df_cluster[fitur].reset_index(drop=True),
    use_container_width=True,
    height=400
)

# =========================
# CATATAN METODOLOGI
# =========================
st.info(
    "Cluster pada aplikasi ini menggunakan hasil iterasi terakhir algoritma K-Means "
    "sebagai klaster final. Prototipe berfungsi sebagai media visualisasi dan analisis, "
    "tanpa melakukan proses pengelompokan ulang."
)
