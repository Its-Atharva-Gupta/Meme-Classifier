import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH  = "../model.keras"
GIFS_FOLDER = "../gifs"
IMAGE_SIZE  = (224, 224)
DISPLAY_H   = 480
CONFIDENCE  = 0.6

CLASS_NAMES = [
    "67",
    "agree",
    "disagree",
    "shocked",
    "surprised_pikachu",
    "tough_baby",
]

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded!")

# ── Load media (gif or image) into a list of frames ──────────────────────────
def load_media(path, height):
    ext = os.path.splitext(path)[1].lower()
    
    if ext == ".gif":
        gif    = Image.open(path)
        frames = []
        try:
            while True:
                frame = gif.copy().convert("RGB")
                frame = np.array(frame)
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                h, w  = frame.shape[:2]
                frame = cv2.resize(frame, (int(w * height / h), height))
                frames.append(frame)
                gif.seek(gif.tell() + 1)
        except EOFError:
            pass
        return frames
    else:
        # Static image — load once, return as single-frame list
        frame = cv2.imread(path)
        h, w  = frame.shape[:2]
        frame = cv2.resize(frame, (int(w * height / h), height))
        return [frame]  # wrap in list so the rest of the code works the same

print("Loading media...")
media = {}
EXTENSIONS = [".gif", ".png", ".jpg", ".jpeg", ".webp"]
for name in CLASS_NAMES:
    for ext in EXTENSIONS:
        path = os.path.join(GIFS_FOLDER, f"{name}{ext}")
        if os.path.exists(path):
            media[name] = load_media(path, DISPLAY_H)
            kind = "gif" if ext == ".gif" else "image"
            print(f"  Loaded {name}{ext} as {kind} — {len(media[name])} frame(s)")
            break
    else:
        print(f"  WARNING: no media found for {name}")

# ── Fallback question mark panel ─────────────────────────────────────────────
def make_question_panel(width=300):
    panel = np.zeros((DISPLAY_H, width, 3), dtype=np.uint8)
    cv2.putText(panel, "?", (width // 2 - 40, DISPLAY_H // 2 + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 5, (255, 255, 255), 8)
    return panel

question_panel = make_question_panel()

# ── Webcam ────────────────────────────────────────────────────────────────────
cam = cv2.VideoCapture(0)
cv2.namedWindow("Meme Classifier", cv2.WINDOW_NORMAL)

frame_idx = 0

while True:
    ret, frame = cam.read()
    if not ret:
        break

    # ── Predict ──────────────────────────────────────────────────────────────
    img           = cv2.resize(frame, IMAGE_SIZE)
    img           = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img           = np.expand_dims(img, axis=0).astype("float32")
    predictions   = model.predict(img, verbose=0)
    probabilities = tf.nn.softmax(predictions[0]).numpy()
    top_index     = np.argmax(probabilities)
    top_conf      = probabilities[top_index]
    top_class     = CLASS_NAMES[top_index]

    # ── Resize webcam frame ───────────────────────────────────────────────────
    h, w      = frame.shape[:2]
    cam_frame = cv2.resize(frame, (int(w * DISPLAY_H / h), DISPLAY_H))

    # ── Label ─────────────────────────────────────────────────────────────────
    if top_conf >= CONFIDENCE:
        label, color = f"{top_class}  {top_conf * 100:.1f}%", (0, 255, 0)
    else:
        label, color = f"? ({top_class} {top_conf * 100:.1f}%)", (0, 165, 255)

    cv2.putText(cam_frame, label, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    # ── Right panel ───────────────────────────────────────────────────────────
    if top_conf >= CONFIDENCE and top_class in media:
        frames      = media[top_class]
        right_panel = frames[frame_idx % len(frames)]
        frame_idx  += 1
    else:
        right_panel = question_panel
        frame_idx   = 0

    combined = np.hstack((cam_frame, right_panel))
    cv2.imshow("Meme Classifier", combined)

    if cv2.waitKey(30) % 256 == 27:
        break

cam.release()
cv2.destroyAllWindows()