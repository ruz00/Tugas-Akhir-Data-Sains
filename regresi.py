import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# =========================
# 1. LOAD DATASET
# =========================
df = pd.read_csv('spotify_analysis_dataset.csv')

# =========================
# MEMBERSIHKAN DATA (AGAR TIDAK ADA NaN)
# =========================
df = df.dropna(subset=['tempo', 'popularity'])

# =========================
# 2. VISUALISASI DATA PERTAMA
# (Hubungan Variabel Asli)
# =========================
plt.figure(figsize=(10, 6))
plt.scatter(df['tempo'], df['popularity'])
plt.xlabel('Tempo')
plt.ylabel('Popularity')
plt.title('Hubungan antara Tempo dan Popularitas Lagu')
plt.grid(True)
plt.show()

# =========================
# 3. BAGI DATA LATIH & UJI
# =========================
X = df[['tempo']]
y = df['popularity']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 4. BANGUN MODEL REGRESI
# =========================
model = LinearRegression()
model.fit(X_train, y_train)

# =========================
# 5. PREDIKSI DATA UJI
# =========================
y_pred = model.predict(X_test)

# =========================
# 6. EVALUASI MODEL
# =========================
r_squared = model.score(X_test, y_test)
print("R-squared:", r_squared)

# =========================
# 7. VISUALISASI HASIL PREDIKSI
# =========================
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, label='Data Uji (Asli)')
plt.plot(X_test, y_pred, color='red', label='Garis Prediksi')
plt.xlabel('Tempo')
plt.ylabel('Popularity')
plt.title('Prediksi Popularitas Lagu berdasarkan Tempo')
plt.legend()
plt.grid(True)
plt.show()

# =========================
# 8. PREDIKSI DATA BARU
# =========================
new_data = [[120]]  # contoh tempo lagu
predicted_val = model.predict(new_data)

print("--- Hasil Prediksi Data Baru ---")
print("Tempo lagu yang dimasukkan:", 120)
print("Prediksi Popularitas Lagu:", predicted_val[0])