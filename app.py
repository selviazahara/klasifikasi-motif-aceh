from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

st.set_page_config(page_title="Klasifikasi Motif Aceh", page_icon="🧵", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1100px; padding-top: 2.5rem;}
.hero {background: linear-gradient(120deg, #5b0f1f, #9b1c31 60%, #b7791f);
       padding: 2rem; border-radius: 18px; text-align: center; margin-bottom: 1.5rem;}
.hero h1 {color: #fff; font-size: 2.1rem; margin: 0;}
.hero p {color: #fde8c8; margin: .5rem 0 0;}
.hasil {background: #fff8ec; border-left: 8px solid #b7791f; border-radius: 12px;
        padding: 1.2rem 1.5rem; margin-bottom: 1rem;}
.hasil small {color: #7a5a2f;}
.hasil h2 {color: #7b1425; margin: 0; padding: .2rem 0;}
.footer {text-align: center; opacity: .6; font-size: .85rem; margin-top: 2.5rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>Klasifikasi Motif Batik Aceh</h1>
  <p>Kenali motif warisan budaya Aceh dari foto</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def muat_model():
    return YOLO(str(Path(__file__).parent / "best.pt"))


with st.sidebar:
    st.header("Tentang Aplikasi")
    daftar = ", ".join(f"**{n.replace('_', ' ')}**" for n in muat_model().names.values())
    st.write(f"Model YOLOv8n-cls untuk mengenali motif: {daftar}.")
    st.subheader("Tips Foto")
    st.markdown("- Pencahayaan cukup\n- Motif terlihat jelas\n- Tidak buram")
    st.caption("Model selalu memilih salah satu motif di atas, termasuk untuk foto yang bukan motif.")
    st.divider()
    st.info("Proyek Akhir\n\nTeknik Informatika - Universitas Jabal Ghafur")

st.subheader("📤 Masukkan Foto")
files = st.file_uploader(
    "Unggah foto motif (bisa lebih dari satu)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

st.subheader("🔍 Hasil Klasifikasi")
if not files:
    st.info("Unggah satu atau beberapa foto untuk melihat hasilnya.")
else:
    hasil = []
    with st.spinner(f"Menganalisis {len(files)} foto..."):
        model = muat_model()
        for file in files:
            try:
                img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
            except OSError:
                st.error(f"{file.name} tidak bisa dibaca sebagai gambar.")
                continue
            r = model(img, verbose=False)[0]
            img.thumbnail((500, 500))
            hasil.append((file.name, img, r))

    if hasil:
        # Ringkasan jumlah foto per kelas
        semua_kelas = hasil[0][2].names
        kolom = st.columns(len(semua_kelas) + 1)
        kolom[0].metric("Total foto", len(hasil))
        for k, (i, label) in zip(kolom[1:], semua_kelas.items()):
            k.metric(label.replace("_", " "), sum(r.probs.top1 == i for _, _, r in hasil))

    for nomor, (nama_file, pratinjau, r) in enumerate(hasil, start=1):
        with st.container(border=True):
            kiri, kanan = st.columns(2, gap="large")
            with kiri:
                st.image(pratinjau, caption=f"Foto {nomor}: {nama_file}")
            with kanan:
                nama = r.names[r.probs.top1].replace("_", " ")
                yakin = float(r.probs.top1conf)
                st.markdown(
                    f'<div class="hasil"><small>Motif terdeteksi sebagai</small>'
                    f'<h2>{nama}</h2><small>Keyakinan model: {yakin:.2%}</small></div>',
                    unsafe_allow_html=True,
                )
                st.write("**Perbandingan skor tiap kelas**")
                for i, skor in enumerate(r.probs.data.tolist()):
                    st.progress(min(max(skor, 0.0), 1.0),
                                text=f"{r.names[i].replace('_', ' ')}: {skor:.2%}")

    if hasil:
        st.caption("Skor tinggi tidak menjamin tebakan benar.")

st.markdown('<div class="footer">Tugas Besar Pengolahan Citra · Kelompok 1 · Universitas Jabal Ghafur</div>',
            unsafe_allow_html=True)