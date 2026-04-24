import cv2
from ultralytics import YOLO
import threading
import time
import queue
import subprocess
import numpy as np
import torch

print("⏳ Model load ho raha hai...")
model = YOLO("yolov8s.pt")

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🖥️  Device: {DEVICE.upper()}")

DANGEROUS_OBJECTS = {
    "knife", "scissors", "gun", "pistol", "rifle",
    "fire", "sword", "axe", "weapon", "bomb", "baseball bat"
}

SAFE_OBJECTS = {
    "person", "bottle", "chair", "laptop", "book",
    "cell phone", "cup", "backpack", "umbrella",
    "keyboard", "mouse", "remote", "tv", "clock", "handbag", "tie"
}

RED    = (0, 0, 255)
GREEN  = (0, 200, 0)
ORANGE = (0, 165, 255)
WHITE  = (255, 255, 255)
BLACK  = (0, 0, 0)

voice_queue = queue.Queue(maxsize=3)

def _voice_worker():
    while True:
        text = voice_queue.get()
        if text is None:
            break
        try:
            subprocess.run(["say", "-r", "200", text], timeout=4)
        except Exception as e:
            print(f"🔇 Voice error: {e}")
        voice_queue.task_done()

voice_thread = threading.Thread(target=_voice_worker, daemon=True)
voice_thread.start()

def speak(text):
    try:
        voice_queue.put_nowait(text)
    except queue.Full:
        pass

last_spoken = {}
COOLDOWN_DANGEROUS = 4
COOLDOWN_SAFE      = 8

def alert(label, status):
    now = time.time()
    cooldown = COOLDOWN_DANGEROUS if status == "DANGEROUS" else COOLDOWN_SAFE
    if now - last_spoken.get(label, 0) >= cooldown:
        last_spoken[label] = now
        if status == "DANGEROUS":
            speak(f"Warning! {label} detected!")
        elif status == "SAFE":
            speak(f"{label} detected")
        else:
            speak(f"Unknown object. {label}. Be cautious.")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Webcam nahi khul raha!")
    exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

time.sleep(1)
speak("Detection system ready.")
print("✅ System Ready | Press Q to quit\n")

latest_results = []
results_lock   = threading.Lock()
latest_frame_for_inference = None
frame_lock     = threading.Lock()

def inference_worker():
    global latest_results
    while True:
        with frame_lock:
            frame = latest_frame_for_inference
        if frame is None:
            time.sleep(0.005)
            continue
        results = model(frame, conf=0.35, iou=0.45, device=DEVICE, verbose=False, imgsz=480)
        with results_lock:
            latest_results = results

inf_thread = threading.Thread(target=inference_worker, daemon=True)
inf_thread.start()

fps_counter = 0
fps_display = 0
fps_timer   = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    with frame_lock:
        latest_frame_for_inference = frame.copy()

    with results_lock:
        current_results = list(latest_results)

    detected_dangerous = False

    for result in current_results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_id = int(box.cls[0])
            label    = model.names[class_id].lower()
            conf     = float(box.conf[0])
            conf_pct = f"{conf*100:.0f}%"

            if label in DANGEROUS_OBJECTS:
                color, status, thickness = RED, "DANGEROUS", 3
                detected_dangerous = True
            elif label in SAFE_OBJECTS:
                color, status, thickness = GREEN, "SAFE", 2
            else:
                color, status, thickness = ORANGE, "UNKNOWN", 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            disp = f"{label}  {status}  {conf_pct}"
            (tw, th), _ = cv2.getTextSize(disp, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (x1, y1 - th - 12), (x1 + tw + 8, y1), color, -1)
            cv2.putText(frame, disp, (x1 + 4, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 2)
            alert(label, status)

    if detected_dangerous:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), RED, -1)
        cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)
        cv2.rectangle(frame, (2, 2), (frame.shape[1]-2, frame.shape[0]-2), RED, 3)

    fps_counter += 1
    if time.time() - fps_timer >= 1.0:
        fps_display = fps_counter
        fps_counter = 0
        fps_timer   = time.time()

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), BLACK, -1)
    cv2.putText(frame, f"FPS: {fps_display}  |  Device: {DEVICE.upper()}  |  Q = Quit",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)

    cv2.imshow("Dangerous Object Detector", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        speak("Shutting down. Goodbye.")
        break

cap.release()
cv2.destroyAllWindows()
voice_queue.put(None)
print("👋 Band ho gaya.")
