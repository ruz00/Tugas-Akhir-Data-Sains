import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv('spotify_analysis_dataset.csv')

# =========================
# MEMBUAT TARGET KLASIFIKASI
# Popularity >= 60 = 1 (Populer)
# Popularity < 60  = 0 (Tidak Populer)
# =========================
df['popular_class'] = np.where(df['popularity'] >= 60, 1, 0)

# =========================
# FITUR (X) DAN TARGET (y)
# =========================
X = df[['danceability', 'energy', 'loudness', 'tempo']]
y = df['popular_class']

# =========================
# SPLIT DATA LATIH & UJI
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# SCALING DATA
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# MODEL KNN
# =========================
k = 5
model = KNeighborsClassifier(n_neighbors=k)
model.fit(X_train_scaled, y_train)

# =========================
# PREDIKSI DATA UJI
# =========================
y_pred = model.predict(X_test_scaled)

# =========================
# EVALUASI MODEL
# =========================
accuracy = accuracy_score(y_test, y_pred)
print("Akurasi:", accuracy)
print("\nLaporan Klasifikasi:")
print(classification_report(y_test, y_pred))
print("\nMatriks Konfusi:")
print(confusion_matrix(y_test, y_pred))

# =========================
# CONTOH INPUT DATA BARU
# =========================
new_song = pd.DataFrame({
    'danceability': [0.65],
    'energy': [0.80],
    'loudness': [-5],
    'tempo': [120]
})

# Pastikan urutan kolom sama
new_song = new_song[X.columns]

# Scaling data baru
new_song_scaled = scaler.transform(new_song)

# Prediksi
prediction = model.predict(new_song_scaled)

if prediction[0] == 1:
    print("\nLagu baru diprediksi POPULER")
else:
    print("\nLagu baru diprediksi TIDAK POPULER")