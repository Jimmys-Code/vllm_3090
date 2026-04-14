import requests
import os
import time
import dotenv

dotenv.load_dotenv(override=True)

url = os.getenv("ZIPVOICE_URL", "http://127.0.0.1:8007")

texts = [
    "Hello, how are you doing today?",
    "The quick brown fox jumps over the lazy dog.",
    "I'd be happy to help you with that request.",
]

for text in texts:
    start = time.time()
    response = requests.post(f"{url}/synthesize", json={"text": text}, timeout=30)
    response.raise_for_status()
    latency = (time.time() - start) * 1000
    print(f"[{latency:.0f}ms] ({len(response.content)} bytes) {text}")

# Save last one
with open("output.wav", "wb") as f:
    f.write(response.content)
print("Last saved to output.wav")
