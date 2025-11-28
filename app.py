from flask import Flask, render_template, request
import os
import cv2
from fer import FER
import pyodbc
from datetime import datetime

# --- Video analiz fonksiyonunu import et ---
from video_processing import analyze_video

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# --- SQL SERVER BAĞLANTISI ---
def get_db_connection():
    conn = pyodbc.connect(
        "Driver={ODBC Driver 17 for SQL Server};"
        "Server=ARD-31636\\SQLEXPRESS;"
        "Database=DuyguAnaliziDB;"
        "Trusted_Connection=yes;"
    )
    return conn

# Model ve yüz / göz tanıma
detector = FER(mtcnn=False)
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier("haarcascade_eye.xml")


# ---------------------------------------------------------
# 📌 ANA SAYFA (RESİM ANALİZİ)
# ---------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    uploaded_image = None
    result_text = []

    if request.method == "POST":
        file = request.files.get("photo")
        kisi_ismi = request.form.get("kisi_ismi")

        if not kisi_ismi:
            result_text = ["Lütfen kullanıcı ismi girin!"]
            return render_template("index.html", uploaded_image=uploaded_image, result_text=result_text)

        if file and file.filename != "":
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(file_path)
            uploaded_image = file.filename

            img = cv2.imread(file_path)
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(img_gray, 1.3, 5)

            conn = get_db_connection()
            cursor = conn.cursor()

            # Kullanıcı ekle
            cursor.execute(
                "IF NOT EXISTS (SELECT 1 FROM Kisiler WHERE kisi_ismi = ?) "
                "INSERT INTO Kisiler (kisi_ismi) VALUES (?)",
                (kisi_ismi, kisi_ismi)
            )
            conn.commit()

            cursor.execute("SELECT kisi_id FROM Kisiler WHERE kisi_ismi = ?", (kisi_ismi,))
            kisi_id = cursor.fetchone()[0]

            for i, (x, y, w, h) in enumerate(faces):
                roi_color = img[y:y+h, x:x+w]

                # FER tahmini
                emotion, score = detector.top_emotion(roi_color)
                result_text.append(f"Yüz {i+1}: {emotion} ({score:.2f})")

                # DuyguAnalizi tablosuna kaydet
                cursor.execute(
                    "INSERT INTO DuyguAnalizi (kisi_id, kisi_resim, kisi_duygu, guven_skoru, analiz_tarihi) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (kisi_id, file.filename, emotion, score, datetime.now())
                )
                conn.commit()

                # Görsel işleme
                cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(img, f"{emotion} ({score:.2f})", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                # Göz tespiti
                roi_gray = img_gray[y:y+h, x:x+w]
                eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 20)
                for ex, ey, ew, eh in eyes:
                    cv2.rectangle(img, (ex+x, ey+y), (ex+ew+x, ey+eh+y), (0, 255, 0), 1)

            conn.close()

            output_path = os.path.join(app.config["UPLOAD_FOLDER"], "result_" + uploaded_image)
            cv2.imwrite(output_path, img)
            uploaded_image = "result_" + uploaded_image

        else:
            result_text = ["Dosya seçilmedi!"]

    return render_template("index.html", uploaded_image=uploaded_image, result_text=result_text)



# ---------------------------------------------------------
# 📌 VİDEO ANALİZİ ROUTE (Yeni eklenen bölüm)
# ---------------------------------------------------------
@app.route("/video", methods=["POST"])
def video_route():
    video_user = request.form.get("video_user")
    video_file = request.files.get("video_file")

    if not video_user:
        return render_template("index.html", result_text=["Kullanıcı adı gerekli!"])

    if video_file and video_file.filename != "":
        video_path = os.path.join(app.config["UPLOAD_FOLDER"], video_file.filename)
        video_file.save(video_path)

        # Video analizini video_processing.py'den al
        result_text, output_video = analyze_video(video_user, video_path)

        return render_template(
            "index.html",
            result_video=output_video,
            result_text=result_text
        )

    return render_template("index.html", result_text=["Video seçilmedi!"])



# ---------------------------------------------------------
# 📌 UYGULAMAYI BAŞLAT
# ---------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)





