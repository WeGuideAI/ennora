import faiss
import numpy as np
import serial
import time
import json
import queue
import shutil
import subprocess
import threading
import sounddevice as sd
from vosk import Model, KaldiRecognizer
from sentence_transformers import SentenceTransformer

# ---------------- CONFIG ----------------
QA_FILE = "ennora1_qa.txt"
ESP_PORT = "COM7"
ESP_BAUD = 115200
VOSK_MODEL_PATH = "model/vosk-model-small-en-us-0.15"
SAMPLE_RATE = 16000
SIM_THRESHOLD = 0.45
TTS_SPEED = "165"
# ---------------------------------------

# ---------- ESP32 ----------
esp = serial.Serial(ESP_PORT, ESP_BAUD, timeout=1)
time.sleep(2)
print("[OK] ESP32 Connected")

# ---------- VOSK STT ----------
vosk_model = Model(VOSK_MODEL_PATH)

# ---------- SENTENCE MODEL ----------
model = SentenceTransformer("./models/minilm")

# ---------- LOAD QA ----------
questions, answers = [], []

with open(QA_FILE, "r", encoding="utf-8") as f:
    lines = [l.strip() for l in f if l.strip()]

i = 0
while i < len(lines):
    if lines[i].startswith("Q:") and i + 1 < len(lines) and lines[i+1].startswith("A:"):
        qs = lines[i][2:].lower().split("|")
        ans = lines[i+1][2:].split("|")[0].strip()
        for q in qs:
            questions.append(q.strip())
            answers.append(ans)
        i += 2
    else:
        i += 1

print(f"[OK] Loaded {len(questions)} questions")

# ---------- FAISS ----------
emb = model.encode(questions, normalize_embeddings=True).astype("float32")
index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb)

# ---------- ESP CONTROL ----------
def start_talk():
    esp.write(b"START_TALK\n")
    esp.flush()

def stop_talk():
    esp.write(b"STOP_TALK\n")
    esp.flush()

# ---------- TTS (cross-platform, subprocess espeak-ng) ----------
def speak(text):
    print("[SPEAKING]:", text)
    start_talk()
    try:
        piper = subprocess.Popen(
            [
                "piper",
                "--model", "model/en_US-lessac-medium.onnx",
                "--output-raw"
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE  # capture errors
        )
        raw_audio, err = piper.communicate(input=text.encode())
        
        if err:
            print("[PIPER STDERR]:", err.decode())
        
        print(f"[DEBUG] Audio bytes received: {len(raw_audio)}")
        
        if len(raw_audio) == 0:
            print("[ERROR] No audio generated!")
            return

        audio_np = np.frombuffer(raw_audio, dtype=np.int16)
        print(f"[DEBUG] Samples: {len(audio_np)}")
        
        sd.play(audio_np, samplerate=22050)
        sd.wait()

    except FileNotFoundError:
        print("[ERROR] piper not found in PATH")
    except Exception as e:
        print("[TTS ERROR]:", e)
    stop_talk()
    time.sleep(0.2)

# ---------- OFFLINE STT ----------
def listen():
    q = queue.Queue()
    recognizer = KaldiRecognizer(vosk_model, SAMPLE_RATE)

    def callback(indata, frames, time_info, status):
        if status:
            print("[MIC STATUS]:", status)
        q.put(bytes(indata))

    print("🎤 Listening...")
    try:
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=4000,
            dtype="int16",
            channels=1,
            callback=callback
        ):
            while True:
                try:
                    data = q.get(timeout=15)
                except queue.Empty:
                    print("[WARN] Listen timeout, retrying...")
                    return None

                if recognizer.AcceptWaveform(data):
                    result = json.loads(recognizer.Result())
                    text = result.get("text", "").strip()
                    if text:
                        print("You said:", text)
                        return text
    except Exception as e:
        print("[MIC ERROR]:", e)
        return None

# ---------- QA ----------
def get_answer(q_text):
    q_emb = model.encode([q_text.lower()], normalize_embeddings=True).astype("float32")
    scores, idx = index.search(q_emb, 1)
    sim = scores[0][0]
    print(f"[DEBUG] Similarity: {sim:.3f}")
    if sim < SIM_THRESHOLD:
        return "I'm not sure about that. Could you rephrase?"
    return answers[idx[0][0]]

# ---------- MAIN ----------
print("[OK] Ennora Offline Ready")
speak("Hello. I am Ennora Omega, listening.")

while True:
    user_text = listen()

    if not user_text:
        speak("Please say that again.")
        continue

    if any(w in user_text.lower() for w in ("exit", "stop", "goodbye")):
        speak("Goodbye.")
        break

    answer = get_answer(user_text)
    speak(answer)

esp.close()