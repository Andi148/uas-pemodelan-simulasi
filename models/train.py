import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor

# 1. Menyiapkan Dataset Dummy 
data = {
    'Suhu': [60, 75, 80, 95, 120, 150, 180, 200],
    'Anggaran': [800, 750, 600, 500, 400, 300, 200, 100],
    'Risiko_Kegagalan': [0.1, 0.2, 0.3, 0.5, 0.6, 0.8, 0.9, 0.95]
}
df = pd.DataFrame(data)

# Memisahkan Fitur (X) dan Target (y)
X = df[['Suhu', 'Anggaran']]
y = df['Risiko_Kegagalan']

# 2. Preprocessing (Scaler)
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# 3. Melatih Model ML
model_ml = RandomForestRegressor(n_estimators=100, random_state=42)
model_ml.fit(X_scaled, y)

# 4. Menyimpan (Serialization) Model dan Scaler ke file .joblib
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(model_ml, 'models/model_prediksi.joblib')
joblib.dump(scaler, 'models/scaler.joblib')

print("Proses selesai! File model_prediksi.joblib dan scaler.joblib berhasil disimpan di folder 'models/'.")