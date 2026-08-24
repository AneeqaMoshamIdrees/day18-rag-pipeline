"""
================================================================================
 DAY 18 - PART 3: LLM CLIENT (Gemini)
================================================================================
WHAT THIS FILE DOES:
  A small wrapper around Google's Gemini API. Takes the finished prompt
  (question + injected context) and sends it to the model, returning the
  generated answer text.

SETUP NEEDED:
  1. pip install google-genai python-dotenv --break-system-packages
  2. Add this line to your .env file in the project root:
       GEMINI_API_KEY=your_actual_key_here
  The SDK automatically reads GEMINI_API_KEY from your environment - we
  just need python-dotenv to load your .env file into the environment
  first, since it's not a real OS environment variable otherwise.
================================================================================
"""

import os
import time
from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "gemini-3.6-flash"   # fast + inexpensive, good default for RAG
MAX_RETRIES = 5
INITIAL_RETRY_DELAY_SECONDS = 5   # doubles each retry: 5s, 10s, 20s, 40s, 80s


def call_llm(prompt: str, model: str = DEFAULT_MODEL) -> str:
    """
    Sends the prompt to Gemini and returns the generated answer text.

    Automatically retries on a transient server error (503 "high demand"),
    with EXPONENTIAL BACKOFF - each retry waits twice as long as the last
    (5s, 10s, 20s, 40s, 80s). This gives busy servers more time to free up
    on later attempts, instead of hammering them at a fixed short interval.
    Does NOT retry on errors like a bad model name or missing API key,
    since those would fail identically every time.
    """
    from google import genai
    from google.genai import errors

    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY not found. Add it to your .env file in the project root."
        )

    client = genai.Client()
    delay = INITIAL_RETRY_DELAY_SECONDS

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            return response.text
        except errors.ServerError as e:
            if attempt == MAX_RETRIES:
                raise
            print(f"[llm_client] Gemini server busy (attempt {attempt}/{MAX_RETRIES}). "
                  f"Retrying in {delay}s...")
            time.sleep(delay)
            delay *= 2


if __name__ == "__main__":
    # Quick manual test
    answer = call_llm("Say hello in exactly 5 words.")
    print(answer)