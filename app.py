import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# --- 1. MEMUAT MODEL (Serialization) ---
model_ml = joblib.load('models/model_prediksi.joblib')
scaler = joblib.load('models/scaler.joblib')

st.title("Simulator Sistem Cerdas Terintegrasi")
st.write("Simulasi intervensi What-If untuk pengambilan keputusan.")

# --- 2. INTERVENSI LIVE (Slider Input) ---
st.sidebar.header("Input Parameter Skenario")
input_1 = st.sidebar.slider("Suhu Mesin", min_value=0, max_value=200, value=75)
input_2 = st.sidebar.slider("Anggaran Pemeliharaan", min_value=0, max_value=1000, value=500)

input_data = pd.DataFrame({'Suhu': [input_1], 'Anggaran': [input_2]})
input_scaled = scaler.transform(input_data)

# --- 3. INFERENCE (Prediksi ML) ---
prediksi_risiko = model_ml.predict(input_scaled)[0]
st.subheader("Hasil Prediksi")
st.write(f"Prediksi Risiko Kegagalan: **{prediksi_risiko:.2f}**")

# --- 4. EXPLAINABILITY (XAI dengan SHAP) ---
st.subheader("Mengapa Hasilnya Demikian?")
explainer = shap.Explainer(model_ml)
shap_values = explainer(input_scaled)

fig, ax = plt.subplots()
shap.plots.waterfall(shap_values[0], show=False)
st.pyplot(fig)

# --- 5. ACTIONABLE RECOMMENDATION (MCDM / SPK) ---
st.subheader("Rekomendasi Tindakan (MCDM)")
# Asumsi Matriks X: Kriteria [Risiko (ML), Biaya (Statis), Efisiensi (Statis)]
matriks_x = [
    [prediksi_risiko, 100, 80],  # Alternatif A
    [prediksi_risiko * 0.8, 150, 90] # Alternatif B
]
bobot_ahp = [0.5, 0.3, 0.2]

# Fungsi dummy perhitungan SAW
def jalankan_saw(matriks, bobot):
    # Implementasi normalisasi dan perkalian bobot di sini
    return [0.75, 0.82] 

skor_akhir = jalankan_saw(matriks_x, bobot_ahp)
st.write(f"Skor Alternatif A: {skor_akhir[0]}")
st.write(f"Skor Alternatif B: {skor_akhir[1]}")