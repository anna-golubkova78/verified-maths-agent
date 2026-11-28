"""Quick API check: tries one tiny call on each text 'flash' model and shows which ones work right now."""
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                      http_options=types.HttpOptions(timeout=30_000, retry_options=types.HttpRetryOptions(attempts=1)))

names = [m.name.replace("models/", "") for m in client.models.list()]
candidates = [n for n in names if "flash" in n and "image" not in n and "omni" not in n]
print("Testing", len(candidates), "models...\n")
working = []
for name in candidates:
    start = time.time()
    try:
        r = client.models.generate_content(model=name, contents="Reply with the word OK.")
        print(f"  WORKS   {name:24} ({time.time() - start:.1f}s)")
        working.append(name)
    except Exception as exc:
        print(f"  failed  {name:24} {str(exc)[:70]}")
if working:
    print(f"\nPut this in .env:  GEMINI_MODEL={working[-1]}")
    print(f"and this line too: GEMINI_FALLBACKS={','.join(reversed(working[:-1]))}")
else:
    print("\nNo model works right now - Google is overloaded. Try again in 15-30 minutes.")
