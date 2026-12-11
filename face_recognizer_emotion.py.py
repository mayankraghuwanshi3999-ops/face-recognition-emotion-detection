import os
import sys
import json
import time

# Quiet TensorFlow messages and make tf-keras work with DeepFace
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import cv2
import numpy as np
from deepface import DeepFace

# ---------------- SETTINGS ----------------
PEOPLE = ["Mayank"]          # used when you run:  add   (with no name)
SAMPLES_PER_PERSON = 5       # how many photos to save per person
MODEL = "Facenet"
MATCH_THRESHOLD = 0.40       # lower = stricter matching
DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faces_db.json")
# ------------------------------------------

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def load_db():
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "r") as f:
            return json.load(f)
    return {}


def save_db(db):
    with open(DB_FILE, "w") as f:
        json.dump(db, f)


def find_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # helps in dim rooms
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
    )
    return list(faces)


def crop_face(frame, box):
    x, y, w, h = box
    pad = int(0.15 * w)
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(frame.shape[1], x + w + pad)
    y2 = min(frame.shape[0], y + h + pad)
    return frame[y1:y2, x1:x2]


def get_embedding(face_img):
    result = DeepFace.represent(
        img_path=face_img,
        model_name=MODEL,
        detector_backend="skip",
        enforce_detection=False,
    )
    return result[0]["embedding"]


def get_emotion(face_img):
    result = DeepFace.analyze(
        img_path=face_img,
        actions=["emotion"],
        detector_backend="skip",
        enforce_detection=False,
        silent=True,
    )
    if isinstance(result, list):
        result = result[0]
    return result["dominant_emotion"]


def cosine_distance(a, b):
    a = np.array(a)
    b = np.array(b)
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def add_person(name):
    print(f"Adding {name}. Look at the camera. Press q to cancel.")
    cam = cv2.VideoCapture(0)
    embeddings = []
    last_time = 0
    status = ""

    while len(embeddings) < SAMPLES_PER_PERSON:
        ok, frame = cam.read()
        if not ok:
            print("Could not read from the camera.")
            break

        faces = find_faces(frame)

        if len(faces) == 0:
            status = "No face found - sit in the middle, add light"
        else:
            # use the biggest face
            box = max(faces, key=lambda b: b[2] * b[3])
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            status = "Face found - hold still"

            now = time.time()
            if now - last_time > 1.0:
                try:
                    emb = get_embedding(crop_face(frame, box))
                    embeddings.append(emb)
                    last_time = now
                    print(f"Saved sample {len(embeddings)}/{SAMPLES_PER_PERSON}")
                except Exception as e:
                    print(f"Error occurred: {e}")
                    last_time = now

        cv2.putText(frame, f"{name}: {len(embeddings)}/{SAMPLES_PER_PERSON}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, status, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        cv2.imshow("Add person", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()

    if embeddings:
        db = load_db()
        db[name] = embeddings
        save_db(db)
        print(f"{name} saved successfully.")
    else:
        print("No face was saved.")


def run():
    db = load_db()
    if not db:
        print("No saved faces yet. Run:  python face_recognizer_emotion.py add Mayank")
        return

    print("Recognizing faces. Press q to quit.")
    cam = cv2.VideoCapture(0)
    results = []      # list of (box, label)
    last_time = 0

    while True:
        ok, frame = cam.read()
        if not ok:
            print("Could not read from the camera.")
            break

        now = time.time()
        if now - last_time > 0.7:
            last_time = now
            results = []
            for box in find_faces(frame)[:3]:
                try:
                    face = crop_face(frame, box)
                    emb = get_embedding(face)
                    emotion = get_emotion(face)

                    best_name, best_dist = "Unknown", 999
                    for person, samples in db.items():
                        for s in samples:
                            d = cosine_distance(emb, s)
                            if d < best_dist:
                                best_dist = d
                                best_name = person
                    if best_dist > MATCH_THRESHOLD:
                        best_name = "Unknown"

                    results.append((box, f"{best_name} - {emotion}"))
                except Exception as e:
                    print(f"Error occurred: {e}")

        for (x, y, w, h), label in results:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Face Recognizer + Emotion", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


def show_usage():
    print("""
Face Recognizer + Emotion Detector

Usage:
    python face_recognizer_emotion.py add Mayank   -> save a person's face
    python face_recognizer_emotion.py add          -> save everyone in PEOPLE list
    python face_recognizer_emotion.py run          -> recognize faces + show mood
""")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        show_usage()
    elif sys.argv[1] == "add":
        if len(sys.argv) >= 3:
            add_person(sys.argv[2])
        else:
            for person in PEOPLE:
                add_person(person)
    elif sys.argv[1] == "run":
        run()
    else:
        show_usage()