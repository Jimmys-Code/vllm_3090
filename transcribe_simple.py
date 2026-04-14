import requests
import os
import time
import dotenv

dotenv.load_dotenv(override=True)

url = os.getenv("CANARY_URL", "http://localhost:8008/transcribe")

files = [
    "asr_recordings/6.wav",
    "asr_recordings/slowest.wav",
]

for path in files:
    start = time.time()
    with open(path, "rb") as f:
        response = requests.post(url, files={"file": (os.path.basename(path), f, "audio/wav")})
    latency = (time.time() - start) * 1000
    transcript = response.json()["transcription"]
    print(f"[{latency:.0f}ms] {path}: {transcript}")
