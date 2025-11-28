# ------------------------------
# ravdess_cnn_training.py
# ------------------------------

import glob
import librosa
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical

import tensorflow as tf
import os

# ------------------------------
# 1️⃣ Duygu kodları
# ------------------------------
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# ------------------------------
# 2️⃣ MFCC çıkarma fonksiyonu
# ------------------------------
def extract_features(file_path, max_len=200):
    audio, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    
    # Sabit uzunluğa pad veya crop
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0,0),(0,pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_len]
        
    return mfcc

# ------------------------------
# 3️⃣ Veriyi yükle
# ------------------------------
X = []
y = []

files = glob.glob("data/*/*.wav")  # tüm Actor klasörlerini tarar

for f in files:
    code = f.split("-")[2]  # 3. sayı = duygu kodu
    emotion = emotion_map[code]
    feature = extract_features(f)
    X.append(feature)
    y.append(emotion)

X = np.array(X)
y = np.array(y)

print("✅ Özellikler çıkarıldı. Shape:", X.shape)
print("✅ Etiketler hazır. Örnek:", y[:5])

# ------------------------------app
# 4️⃣ Etiketleri encode et
# ------------------------------
le = LabelEncoder()
y_enc = to_categorical(le.fit_transform(y))

# CNN için reshape
X = X.reshape(X.shape[0], 40, 200, 1)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42)

# ------------------------------
# 5️⃣ Basit CNN modeli
# ------------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(40,200,1)),
    tf.keras.layers.MaxPool2D((2,2)),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPool2D((2,2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(8, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ------------------------------
# 6️⃣ Modeli eğitme
# ------------------------------
model.fit(X_train, y_train, epochs=30, batch_size=32, validation_data=(X_test, y_test))

# ------------------------------
# 7️⃣ Modeli kaydetme
# ------------------------------
os.makedirs("models", exist_ok=True)
model.save("models/ravdess_cnn_model.h5")
print("✅ Model kaydedildi: models/ravdess_cnn_model.h5")
