import os
import requests
from openai import OpenAI

API_BASE_URL = "https://aanshjain-email-triage-env-demo.hf.space"


def safe_json(response):
    try:
        return response.json()
    except Exception:
        return {}


def call_llm():
    client = OpenAI(
        base_url=os.environ["API_BASE_URL"],
        api_key=os.environ["API_KEY"],
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": "Classify this email as urgent, normal, or spam: meeting tomorrow"}
        ],
    )

    return response.choices[0].message.content


def reset():
    try:
        requests.post(f"{API_BASE_URL}/reset")
    except Exception:
        pass


def step():
    try:
        requests.post(
            f"{API_BASE_URL}/step",
            json={"label": "urgent"}
        )
    except Exception:
        pass


if __name__ == "__main__":
    print("[START]")

    reset()
    step()

    result = call_llm()
    print("[LLM OUTPUT]", result)

    print("[END]")
