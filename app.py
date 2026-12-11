
import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Mengatur judul halaman aplikasi
st.set_page_config(
    page_title="FilterLab",
    page_icon="🖼️",
    layout="wide"
)

# Menampilkan judul aplikasi
st.title("🖼️ FilterLab")
st.subheader("Aplikasi Perbandingan Filter Citra")
st.write("Aplikasi untuk mengolah dan membandingkan hasil filter pada citra digital.")

# Fungsi untuk mengubah gambar menjadi grayscale
def proses_grayscale(gambar):
    return cv2.cvtColor(gambar, cv2.COLOR_RGB2GRAY)

# Fungsi untuk melakukan thresholding Otsu
def proses_otsu(gambar):
    abu = proses_grayscale(gambar)
    _, hasil = cv2.threshold(
        abu, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return hasil

# Fungsi untuk menerapkan filter blur
def proses_blur(gambar):
    return cv2.GaussianBlur(gambar, (15, 15), 0)

# Fungsi untuk menerapkan filter sharpen
def proses_sharpen(gambar):
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])
    return cv2.filter2D(gambar, -1, kernel)

# Fungsi untuk mendeteksi tepi gambar
def proses_edge(gambar):
    abu = proses_grayscale(gambar)
    return cv2.Canny(abu, 100, 200)

# Mengunggah gambar dari komputer
file_gambar = st.file_uploader(
    "Pilih gambar",
    type=["jpg", "jpeg", "png"]
)

if file_gambar is not None:

    # Membaca gambar yang diunggah
    data = np.frombuffer(file_gambar.getvalue(), np.uint8)
    gambar = cv2.imdecode(data, cv2.IMREAD_COLOR)
    gambar = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)

    st.divider()
    st.subheader("Gambar Asli")
    st.image(gambar, caption="Citra Original", use_container_width=True)

    # Memilih jenis pengolahan citra
    pilihan = st.selectbox(
        "Pilih teknik pengolahan:",
        [
            "Grayscale",
            "Thresholding Otsu",
            "Blur",
            "Sharpen",
            "Edge Detection"
        ]
    )

    # Memproses gambar sesuai pilihan
    if pilihan == "Grayscale":
        hasil = proses_grayscale(gambar)
    elif pilihan == "Thresholding Otsu":
        hasil = proses_otsu(gambar)
    elif pilihan == "Blur":
        hasil = proses_blur(gambar)
    elif pilihan == "Sharpen":
        hasil = proses_sharpen(gambar)
    else:
        hasil = proses_edge(gambar)

    # Menampilkan perbandingan gambar
    st.divider()
    st.subheader("Perbandingan Hasil")

    kolom1, kolom2 = st.columns(2)

    with kolom1:
        st.image(gambar, caption="Gambar Asli", use_container_width=True)

    with kolom2:
        st.image(hasil, caption=pilihan, use_container_width=True)

    # Menampilkan histogram gambar
    st.divider()
    st.subheader("Histogram Citra")

    if len(hasil.shape) == 2:
        fig, ax = plt.subplots()
        ax.hist(hasil.ravel(), bins=256, range=(0, 256))
        ax.set_xlabel("Intensitas Piksel")
        ax.set_ylabel("Jumlah Piksel")
        ax.set_title("Histogram Citra")
        st.pyplot(fig)
        plt.close(fig)

    else:
        fig, ax = plt.subplots()
        warna = ["Red", "Green", "Blue"]

        for i, nama in enumerate(warna):
            ax.hist(
                hasil[:, :, i].ravel(),
                bins=256,
                range=(0, 256),
                alpha=0.4,
                label=nama
            )

        ax.set_xlabel("Intensitas Piksel")
        ax.set_ylabel("Jumlah Piksel")
        ax.set_title("Histogram Citra")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    # Menyediakan tombol untuk mengunduh hasil
    st.download_button(
        label="Download Hasil Gambar",
        data=cv2.imencode(
            ".png",
        hasil if len(hasil.shape) == 2 else cv2.cvtColor(hasil, cv2.COLOR_RGB2BGR)    
        )[1].tobytes(),
        file_name="hasil_filterlab.png",
        mime="image/png"
    )

else:
    st.info("Silakan unggah gambar terlebih dahulu untuk memulai pengolahan.")
