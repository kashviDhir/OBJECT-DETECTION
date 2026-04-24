# ============================================================
# Real-Time Dangerous Object Detection using YOLOv8 + Webcam
# ♿ Voice Alerts Added for Physically Challenged / Visually Impaired Users
# ============================================================

import cv2
from ultralytics import YOLO
import pyttsx3          # Offline Text-to-Speech (no internet needed)
import threading        # Run voice in background so video doesn't freeze
import time

# ── 1. Load Model ──────────────────────────────────────────
model = YOLO("yolov8n.pt")

# ── 2. Define Dangerous vs Safe Objects ────────────────────
DANGEROUS_OBJECTS = {
    "knife", "scissors", "gun", "pistol", "rifle",
    "fire", "sword", "axe", "weapon", "bomb",
    "baseball bat"
}

SAFE_OBJECTS = {
    "person", "bottle", "chair", "laptop", "book",
    "cell phone", "cup", "backpack", "umbrella",
    "keyboard", "mouse", "remote", "tv", "clock"
}

# Colors: BGR format for OpenCV
RED   = (0, 0, 255)
GREEN = (0, 255, 0)
WHITE = (255, 255, 255)

# ── 3. Voice Engine Setup ──────────────────────────────────
engine = pyttsx3.init()

# ♿ Accessibility settings:
engine.setProperty('rate', 150)      # Speed: 150 words/min (clear & not too fast)
engine.setProperty('volume', 1.0)    # Max volume

# Try to use a female voice (easier to hear in noisy environments)
voices = engine.getProperty('voices')
for voice in voices:
    if "female" in voice.name.lower() or "zira" in voice.name.lower():
        engine.setProperty('voice', voice.id)
        break

# ── 4. Voice Alert Logic (runs in a background thread) ────
# We track recently spoken alerts to avoid repeating every frame
last_spoken = {}          # { label: timestamp }
SPEAK_COOLDOWN = 4        # seconds between repeating same alert
is_speaking    = False    # prevent overlapping speech

def speak(text):
    """Speak text in a background thread so video stream stays smooth."""
    global is_speaking
    if is_speaking:
        return  # Don't interrupt ongoing speech
    def _speak():
        global is_speaking
        is_speaking = True
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception:
            pass
        is_speaking = False
    threading.Thread(target=_speak, daemon=True).start()

def maybe_speak(label, status):
    """Only speak if cooldown has passed for this label."""
    now = time.time()
    last_time = last_spoken.get(label, 0)
    if now - last_time >= SPEAK_COOLDOWN:
        last_spoken[label] = now
        if status == "DANGEROUS":
            speak(f"Warning! Dangerous object detected. {label}.")
        elif status == "SAFE":
            speak(f"Safe object detected. {label}.")
        else:
            speak(f"Unknown object detected. {label}. Please be cautious.")

# ── 5. Open Webcam ─────────────────────────────────────────
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: Cannot open webcam. Check permissions!")
    speak("Error. Cannot open webcam. Please check permissions.")
    exit()

speak("System ready. Real time object detection started. I will alert you when objects are detected.")
print("✅ Webcam opened. Press Q to quit.")
print("🔊 Voice alerts are ACTIVE for accessibility.")
print("🔍 Detection started...\n")

# ── 6. Main Detection Loop ─────────────────────────────────
while True:
    ret, frame = cap.read()

    if not ret:
        print("❌ Failed to grab frame. Exiting...")
        speak("Camera feed lost. Exiting.")
        break

    results = model(frame, conf=0.4, verbose=False)

    detected_this_frame = []   # collect labels for summary voice alert

    for result in results:
        for box in result.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            class_id = int(box.cls[0])
            label    = model.names[class_id].lower()
            conf     = float(box.conf[0])
            conf_pct = f"{conf * 100:.1f}%"

            # ── Decide Color & Status ───────────────────────
            if label in DANGEROUS_OBJECTS:
                color     = RED
                status    = "DANGEROUS"
                thickness = 3
            elif label in SAFE_OBJECTS:
                color     = GREEN
                status    = "SAFE"
                thickness = 2
            else:
                color     = RED
                status    = "UNKNOWN"
                thickness = 2

            # ── Draw Bounding Box ──────────────────────────
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # ── Draw Label Background ──────────────────────
            display_text = f"{label} {conf_pct}"
            (text_w, text_h), _ = cv2.getTextSize(
                display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                frame,
                (x1, y1 - text_h - 10),
                (x1 + text_w + 6, y1),
                color, -1
            )

            # ── Draw Label Text ────────────────────────────
            cv2.putText(
                frame, display_text,
                (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                WHITE, 2
            )

            # ── ♿ Trigger Voice Alert ──────────────────────
            maybe_speak(label, status)

            detected_this_frame.append(f"[{status}] {label} ({conf_pct})")

    # ── Print Console Summary ──────────────────────────────
    if detected_this_frame:
        for d in detected_this_frame:
            print(d)

    # ── Show Status Text on Frame ──────────────────────────
    cv2.putText(frame, "YOLOv8 | Voice Alerts ON | Press Q to quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2)

    # ── Accessibility Indicator ────────────────────────────
    cv2.putText(frame, "♿ Voice Mode Active",
                (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

    cv2.imshow("Real-Time Dangerous Object Detection [Voice Enabled]", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        speak("Shutting down. Goodbye.")
        print("\n👋 Exiting... Goodbye!")
        break

# ── Release Resources ──────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
