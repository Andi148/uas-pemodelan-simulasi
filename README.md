# Simulator Sistem Cerdas Terintegrasi

Repositori ini berisi proyek akhir untuk demonstrasi integrasi sistem simulasi. Aplikasi ini merupakan sebuah sintesis akhir yang menggabungkan pengolahan data, mesin prediksi (Machine Learning), penjelasan logika (XAI), dan Sistem Pendukung Keputusan (SPK)[cite: 1]. 

## Fitur Utama
* **Fungsionalitas Prediktif:** Menggunakan model Machine Learning yang telah divalidasi untuk memberikan prediksi (misal: risiko kegagalan) berdasarkan input pengguna[cite: 1].
* **Interaktivitas (What-If Analysis):** Dilengkapi dengan antarmuka Streamlit yang intuitif, memungkinkan intervensi variabel secara langsung melalui *slider* untuk melihat sensitivitas model dan perubahan skenario secara *real-time*[cite: 1].
* **Transparansi (Explainable AI):** Mengintegrasikan grafik SHAP untuk memberikan bukti kontribusi fitur, sehingga setiap hasil simulasi dapat dijelaskan logikanya[cite: 1].
* **Kapasitas Preskriptif:** Simulator memberikan saran tindakan konkret atau prioritas menggunakan metode MCDM yang terintegrasi dengan matriks keputusan[cite: 1].

## Struktur Repositori
* `app.py`: File utama antarmuka Streamlit[cite: 1].
* `models/`: Folder berisi file `.joblib` untuk model Machine Learning dan Scaler[cite: 1].
* `requirements.txt`: Daftar library Python beserta versinya untuk memastikan konsistensi *environment* dan *replayability*[cite: 1].
* `README.md`: Panduan dokumentasi proyek[cite: 1].

## Cara Menjalankan Secara Lokal
1. Pastikan Python sudah terinstal di komputer.
2. *Clone* atau unduh repositori ini ke komputer lokal.
3. Buka terminal/command prompt dan arahkan ke dalam folder proyek.
4. Instal semua dependensi dengan perintah:
   ```bash
   pip install -r requirements.txt
