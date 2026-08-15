import os
import re
import csv
import secrets
import struct
import queue
import threading
import time
from datetime import datetime
from collections import deque

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, redirect, render_template, flash, Response, jsonify
from werkzeug.utils import secure_filename

# -----------------------------------------------------------------------
# BEEP SOUND SYSTEM  (Windows built-in — no extra install needed)
# -----------------------------------------------------------------------
try:
    import winsound
    BEEP_AVAILABLE = True
    print("[INFO] winsound loaded — beep alerts ENABLED.")
except ImportError:
    BEEP_AVAILABLE = False
    print("[WARNING] winsound not available — beep alerts disabled.")

# Cooldowns — prevent constant beeping on every frame
_last_violence_beep = 0.0
_last_audio_beep    = 0.0
_beep_lock          = threading.Lock()
VIOLENCE_BEEP_COOLDOWN = 4.0   # seconds between violence beeps
AUDIO_BEEP_COOLDOWN    = 3.0   # seconds between audio beeps

# Beep profiles (frequency_hz, duration_ms)
#   Violence  → HIGH pitch 1200 Hz, 400 ms  — sharp urgent beep
#   Audio     → MED pitch   800 Hz, 300 ms  — softer warning
#   Combined  → URGENT     1500 Hz, 600 ms  — both triggered together
BEEP_VIOLENCE = (1200, 400)
BEEP_AUDIO    = (800,  300)
BEEP_COMBINED = (1500, 600)


def _play_beep(freq, duration):
    """Play beep in a background thread so it never blocks the video stream."""
    if not BEEP_AVAILABLE:
        return
    def _b():
        try:
            winsound.Beep(freq, duration)
        except Exception:
            pass
    threading.Thread(target=_b, daemon=True).start()


def beep_violence(also_audio=False):
    """Trigger violence beep with cooldown. also_audio=True plays combined tone."""
    global _last_violence_beep
    now = time.time()
    with _beep_lock:
        if now - _last_violence_beep < VIOLENCE_BEEP_COOLDOWN:
            return
        _last_violence_beep = now
    _play_beep(*(BEEP_COMBINED if also_audio else BEEP_VIOLENCE))
    print(f"[BEEP] Violence beep fired ({'combined' if also_audio else 'video only'})")


def beep_audio():
    """Trigger audio-alert beep with cooldown."""
    global _last_audio_beep
    now = time.time()
    with _beep_lock:
        if now - _last_audio_beep < AUDIO_BEEP_COOLDOWN:
            return
        _last_audio_beep = now
    _play_beep(*BEEP_AUDIO)
    print("[BEEP] Audio beep fired")


# -----------------------------------------------------------------------
# FIX: Patch DepthwiseConv2D for older models on TF 2.12+
# -----------------------------------------------------------------------
try:
    _orig_from_cfg = tf.keras.layers.DepthwiseConv2D.from_config

    @classmethod
    def _patched_from_cfg(cls, config):
        config.pop('groups', None)
        return _orig_from_cfg.__func__(cls, config)

    tf.keras.layers.DepthwiseConv2D.from_config = _patched_from_cfg
    print("[INFO] DepthwiseConv2D patch applied.")
except Exception as e:
    print(f"[WARNING] Patch failed: {e}")


# -----------------------------------------------------------------------
# AUDIO DETECTION
# -----------------------------------------------------------------------
FOUL_WORDS = frozenset({
    "fuck", "fucker", "fucking", "shit", "bitch", "asshole", "bastard",
    "damn", "crap", "piss", "dick", "cock", "cunt",
    "motherfucker", "bullshit", "idiot", "moron",
    "kill", "murder", "stab", "shoot", "gun", "knife",
    "beat", "hit", "punch", "fight", "attack", "hurt", "die",
    "madarchod", "bhenchod", "chutiya", "gaandu", "saala",
    "haramzada", "harami", "kamina",
})

DISTRESS_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"\bhelp\b", r"\bsomebody help\b", r"\bstop\b.*\bplease\b",
        r"\blet me go\b", r"\bdon.t hit\b", r"\bdon.t touch\b",
        r"\bi.m scared\b", r"\bcall.*police\b", r"\bsave me\b",
        r"\bget off\b", r"\bback off\b",
    ]
]

AUDIO_CONFIG = {
    "rate": 16000, "chunk": 1024, "channels": 1,
    "shout_amplitude_threshold": 4000,
    "shout_duration_frames": 8,
    "stt_chunk_seconds": 3,
}

AUDIO_AVAILABLE = False
try:
    import pyaudio
    import speech_recognition as sr
    AUDIO_AVAILABLE = True
    print("[INFO] Audio modules loaded (pyaudio + SpeechRecognition).")
except ImportError as e:
    print(f"[WARNING] Audio disabled: {e}")
    print("[WARNING] Run: pip install pyaudio SpeechRecognition")


class AudioDetector:
    """Background mic thread — pushes events to result_queue and fires beeps."""

    def __init__(self):
        self.result_queue = queue.Queue()
        self._running     = False
        self._audio_buf   = queue.Queue()
        self._pa          = pyaudio.PyAudio()
        self._rec         = sr.Recognizer()
        self._rec.energy_threshold        = 300
        self._rec.dynamic_energy_threshold = True

    def start(self):
        self._running = True
        threading.Thread(target=self._capture_loop, daemon=True).start()
        threading.Thread(target=self._stt_loop,     daemon=True).start()
        print("[AudioDetector] Microphone active.")

    def stop(self):
        self._running = False
        self._pa.terminate()

    def _capture_loop(self):
        cfg = AUDIO_CONFIG
        try:
            stream = self._pa.open(
                rate=cfg["rate"], channels=cfg["channels"],
                format=pyaudio.paInt16, input=True,
                frames_per_buffer=cfg["chunk"],
            )
        except Exception as e:
            print(f"[AudioDetector] Cannot open mic: {e}")
            return

        shout_ctr  = 0
        stt_frames = []
        fpt        = int(cfg["rate"] / cfg["chunk"] * cfg["stt_chunk_seconds"])

        while self._running:
            try:
                data = stream.read(cfg["chunk"], exception_on_overflow=False)
            except OSError:
                continue

            samples   = struct.unpack(f"{cfg['chunk']}h", data)
            amplitude = max(abs(s) for s in samples)

            if amplitude > cfg["shout_amplitude_threshold"]:
                shout_ctr += 1
                if shout_ctr == cfg["shout_duration_frames"]:
                    # 🔔 BEEP for shouting
                    beep_audio()
                    self._emit("shouting", f"Amplitude {amplitude}", "")
            else:
                shout_ctr = max(0, shout_ctr - 1)

            stt_frames.append(data)
            if len(stt_frames) >= fpt:
                self._audio_buf.put(b"".join(stt_frames))
                stt_frames = []

        stream.stop_stream()
        stream.close()

    def _stt_loop(self):
        cfg = AUDIO_CONFIG
        while self._running:
            try:
                raw = self._audio_buf.get(timeout=1)
            except queue.Empty:
                continue

            audio_data = sr.AudioData(raw, cfg["rate"], 2)
            try:
                transcript = self._rec.recognize_google(audio_data)
            except sr.UnknownValueError:
                continue
            except Exception as e:
                print(f"[STT] Error: {e}")
                continue

            print(f"[STT] Heard: {transcript}")
            t_lower = transcript.lower()
            words   = re.findall(r"\b\w+\b", t_lower)
            foul    = [w for w in words if w in FOUL_WORDS]
            if foul:
                # 🔔 BEEP for foul word
                beep_audio()
                self._emit("foul_word", f"Words: {', '.join(foul)}", transcript)
            for pat in DISTRESS_PATTERNS:
                if pat.search(t_lower):
                    # 🔔 BEEP for distress phrase
                    beep_audio()
                    self._emit("distress", pat.pattern, transcript)
                    break

    def _emit(self, etype, detail, transcript):
        ev = {"type": etype, "detail": detail,
              "transcript": transcript, "timestamp": datetime.now()}
        self.result_queue.put(ev)
        print(f"[AUDIO ALERT] {etype.upper()} | {detail} | '{transcript}'")


# -----------------------------------------------------------------------
# ALERT LOGGER (CSV)
# -----------------------------------------------------------------------
class AlertLogger:
    def __init__(self, log_dir="logs"):
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filepath = os.path.join(log_dir, f"alerts_{ts}.csv")
        with open(self.filepath, "w", newline="") as f:
            csv.writer(f).writerow(
                ["timestamp", "source", "type", "detail", "transcript"])
        print(f"[Logger] Saving to {self.filepath}")

    def log(self, source, etype, detail, transcript=""):
        with open(self.filepath, "a", newline="") as f:
            csv.writer(f).writerow(
                [datetime.now().isoformat(), source, etype, detail, transcript])


# -----------------------------------------------------------------------
# FLASK APP SETUP
# -----------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = secrets.token_hex(32)

UPLOAD_FOLDER = "uploads"
ALLOWED_EXT   = {"mp4", "avi", "mov", "mkv", "wmv", "flv"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"]      = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024


def allowed_file(name):
    return "." in name and name.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# -----------------------------------------------------------------------
# LOAD MODEL
# -----------------------------------------------------------------------
model = None
try:
    if os.path.exists("newmodel.h5"):
        model = tf.keras.models.load_model("newmodel.h5")
        print("[INFO] Model loaded successfully.")
    else:
        print("[WARNING] newmodel.h5 not found — place it next to main.py")
except Exception as e:
    print(f"[ERROR] Could not load model: {e}")


# -----------------------------------------------------------------------
# GLOBAL SHARED STATE
# -----------------------------------------------------------------------
logger       = AlertLogger()
audio_det    = None
audio_events = []
audio_lock   = threading.Lock()


def _start_audio():
    global audio_det
    if AUDIO_AVAILABLE and audio_det is None:
        audio_det = AudioDetector()
        audio_det.start()


def _poll_audio():
    global audio_events
    if audio_det is None:
        return
    while not audio_det.result_queue.empty():
        ev = audio_det.result_queue.get_nowait()
        logger.log("audio", ev["type"], ev["detail"], ev.get("transcript", ""))
        with audio_lock:
            audio_events.append(ev)
            if len(audio_events) > 20:
                audio_events.pop(0)


# -----------------------------------------------------------------------
# VIDEO FILE DETECTION  (with beep on result)
# -----------------------------------------------------------------------
def detect_violence_in_file(filename):
    if model is None:
        return 0

    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if not os.path.exists(path):
        return 0

    vs = cv2.VideoCapture(path)
    if not vs.isOpened():
        return 0

    fps    = vs.get(cv2.CAP_PROP_FPS) or 30
    Q      = deque(maxlen=int(3 * fps))
    writer = None
    W = H  = None
    count  = 0

    while True:
        ok, frame = vs.read()
        if not ok:
            break
        if W is None:
            H, W = frame.shape[:2]

        output = frame.copy()
        img    = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (128, 128)
        ).astype("float32") / 255.0

        preds   = model.predict(np.expand_dims(img, 0), verbose=0)[0]
        Q.append(preds)
        results = np.array(Q).mean(axis=0)
        label   = bool((preds > 0.50)[0])

        color = (0, 0, 255) if label else (0, 255, 0)
        cv2.putText(output, f"Violence: {label}", (35, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        if writer is None:
            writer = cv2.VideoWriter(
                os.path.join(app.config["UPLOAD_FOLDER"], "output.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H), True)
        writer.write(output)

        if results[0] > 0.50:
            count += 1
            logger.log("video", "violence_frame", f"frame={count}")

    if writer:
        writer.release()
    vs.release()

    # 🔔 BEEP once after full video scan if violence was found
    if count >= 2:
        beep_violence()

    return count


# -----------------------------------------------------------------------
# LIVE STREAM (MJPEG) — beeps on every new detection
# -----------------------------------------------------------------------
def generate_frames():
    if model is None:
        return

    _start_audio()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    Q           = deque(maxlen=3)
    frame_count = 0

    while True:
        frame_count += 1
        ok, frame = cap.read()
        if not ok:
            break

        if frame_count % 2 != 0:   # skip odd frames for speed
            continue

        _poll_audio()

        output  = frame.copy()
        img     = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (128, 128)
        ).astype("float32") / 255.0

        preds   = model.predict(np.expand_dims(img, 0), verbose=0)[0]
        Q.append(preds)
        results = np.array(Q).mean(axis=0)
        label   = bool((results > 0.5)[0])

        # recent audio events in last 10 s
        with audio_lock:
            recent = [e for e in audio_events
                      if (datetime.now() - e["timestamp"]).seconds < 10]

        # ── 🔔 BEEP TRIGGERS ────────────────────────────────────────
        if label and recent:
            beep_violence(also_audio=True)   # combined urgent beep
        elif label:
            beep_violence(also_audio=False)  # violence-only beep
        elif recent:
            beep_audio()                     # audio-only beep

        # ── Video label ──────────────────────────────────────────────
        v_color = (0, 0, 255) if label else (0, 255, 0)
        cv2.putText(output, f"Violence: {label}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, v_color, 2)

        if label:
            logger.log("live", "violence_frame", "live_stream")

        # ── Audio label on frame ─────────────────────────────────────
        if recent:
            last_ev = recent[-1]
            cv2.rectangle(output, (0, 60), (440, 94), (30, 30, 180), -1)
            cv2.putText(
                output,
                f"AUDIO: {last_ev['type'].upper()} — {last_ev.get('transcript','')[:30]}",
                (8, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # ── Top alert banner ─────────────────────────────────────────
        if label and recent:
            cv2.rectangle(output, (0, 0), (output.shape[1], 44), (0, 0, 210), -1)
            cv2.putText(output, "!! VIOLENCE + AUDIO ALERT !!",
                        (10, 32), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2)
        elif label:
            cv2.rectangle(output, (0, 0), (output.shape[1], 44), (0, 0, 160), -1)
            cv2.putText(output, "MOTION VIOLENCE DETECTED",
                        (10, 32), cv2.FONT_HERSHEY_DUPLEX, 0.85, (255, 255, 255), 2)
        elif recent:
            cv2.rectangle(output, (0, 0), (output.shape[1], 44), (0, 100, 200), -1)
            cv2.putText(output, f"AUDIO ALERT: {recent[-1]['type'].upper()}",
                        (10, 32), cv2.FONT_HERSHEY_DUPLEX, 0.85, (255, 255, 255), 2)

        # timestamp
        cv2.putText(output, datetime.now().strftime("%H:%M:%S"),
                    (output.shape[1] - 92, output.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        ret, buf = cv2.imencode(".jpg", output)
        if not ret:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + buf.tobytes() + b"\r\n")

    cap.release()


# -----------------------------------------------------------------------
# ROUTES
# -----------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("upload.html",
                           model_status="loaded" if model else "missing",
                           audio_status="available" if AUDIO_AVAILABLE else "unavailable",
                           beep_status="enabled" if BEEP_AVAILABLE else "disabled")


@app.route("/upload", methods=["POST"])
def upload_video():
    ms  = "loaded"    if model          else "missing"
    aus = "available" if AUDIO_AVAILABLE else "unavailable"
    bs  = "enabled"   if BEEP_AVAILABLE  else "disabled"

    if model is None:
        flash("ERROR: newmodel.h5 missing.")
        return render_template("upload.html",
                               model_status=ms, audio_status=aus, beep_status=bs)

    if "file" not in request.files or request.files["file"].filename == "":
        flash("No file selected.")
        return redirect(request.url)

    file = request.files["file"]
    if not allowed_file(file.filename):
        flash("Invalid file type. Please upload mp4, avi, mov, or mkv.")
        return render_template("upload.html",
                               model_status=ms, audio_status=aus, beep_status=bs)

    filename = secure_filename(file.filename)
    file.save(os.path.join(app.config["UPLOAD_FOLDER"], filename))

    count = detect_violence_in_file(filename)
    if count < 2:
        flash("✅ No violence detected in the video.")
    else:
        flash(f"⚠️ Violence detected! ({count} violent frames found)")

    return render_template("upload.html",
                           model_status=ms, audio_status=aus, beep_status=bs)


@app.route("/video_feed_live")
def video_feed_live():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/audio_events")
def audio_events_api():
    with audio_lock:
        data = [
            {"type":       e["type"],
             "detail":     e["detail"],
             "transcript": e.get("transcript", ""),
             "time":       e["timestamp"].strftime("%H:%M:%S")}
            for e in audio_events[-5:]
        ]
    return jsonify(data)


@app.route("/logs")
def view_logs():
    try:
        with open(logger.filepath) as f:
            content = f.read()
        return (f"<pre style='background:#111;color:#0f0;"
                f"padding:20px;font-size:13px'>{content}</pre>")
    except Exception:
        return "No logs yet.", 200


# -----------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)