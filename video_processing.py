import cv2
import os
from fer import FER
import numpy as np
import pyodbc
from datetime import datetime

# --- SQL bağlantı fonksiyonu ---
def get_db_connection():
    conn = pyodbc.connect(
        "Driver={ODBC Driver 17 for SQL Server};"
        "Server=ARD-31636\\SQLEXPRESS;"
        "Database=DuyguAnaliziDB;"
        "Trusted_Connection=yes;"
    )
    return conn

detector = FER(mtcnn=False)
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

def analyze_video(user, video_path):

    results = []
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return ["Video açılamadı!"], None

    # Kullanıcıyı veritabanına ekle
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        "IF NOT EXISTS (SELECT 1 FROM Kisiler WHERE kisi_ismi = ?) "
        "INSERT INTO Kisiler (kisi_ismi) VALUES (?)",
        (user, user)
    )
    conn.commit()

    cursor.execute("SELECT kisi_id FROM Kisiler WHERE kisi_ismi = ?", (user,))
    kisi_id = cursor.fetchone()[0]

    # İşlenmiş videoyu kaydetmek için
    output_video_path = "static/uploads/result_" + os.path.basename(video_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(3))
    height = int(cap.get(4))

    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    prev_gray = None
    movement_detected = False

    frame_index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_index += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Hareket Algılama
        if prev_gray is not None:
            diff = cv2.absdiff(prev_gray, gray)
            _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            if np.sum(thresh) > 40000:
                movement_detected = True

        prev_gray = gray

        # Yüz tespit
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi = frame[y:y+h, x:x+w]

            emotion, score = detector.top_emotion(roi)

            if emotion is not None:
                results.append(f"Frame {frame_index}: {emotion} ({score:.2f})")

                # Veritabanına kaydet
                cursor.execute(
                    "INSERT INTO DuyguAnalizi (kisi_id, kisi_resim, kisi_duygu, guven_skoru, analiz_tarihi) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (kisi_id, os.path.basename(video_path), emotion, score, datetime.now())
                )
                conn.commit()

                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame, f"{emotion} ({score:.2f})",
                            (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)

        out.write(frame)

    cap.release()
    out.release()
    conn.close()

    if movement_detected:
        results.append("Hareket Algılandı")
    else:
        results.append("Hareket Algılanmadı")

    return results, os.path.basename(output_video_path)
