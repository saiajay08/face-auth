from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import pickle

app = Flask(__name__)

# load existing embeddings or create new one
try:
    with open("user_embeddings.pkl", "rb") as f:
        saved_embeddings = pickle.load(f)
except:
    saved_embeddings = []

# load haarcascade directly from OpenCV
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def get_embedding(face):
    # simple feature (NOT facenet) — enough to run project
    face = cv2.resize(face, (100, 100))
    face = face.astype("float32") / 255.0
    return face.flatten()


def match_face(embedding):
    for emb in saved_embeddings:
        distance = np.linalg.norm(emb - embedding)

        # lower distance means more similar
        if distance < 25:     
            return True
    return False


@app.route("/")
def index():
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")

    file = request.files["image"]
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = img[y:y+h, x:x+w]
        emb = get_embedding(face)

        saved_embeddings.append(emb)

        with open("user_embeddings.pkl", "wb") as f:
            pickle.dump(saved_embeddings, f)

        return jsonify({"message": "Face registered successfully"})

    return jsonify({"message": "No face detected"})



@app.route("/authenticate", methods=["POST"])
def authenticate():
    file = request.files["image"]
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = img[y:y+h, x:x+w]
        emb = get_embedding(face)

        if match_face(emb):
            return jsonify({"status": "success", "message": "User Verified"})

    return jsonify({"status": "fail", "message": "Authentication Failed"})


if __name__ == "__main__":
    app.run(debug=True)
