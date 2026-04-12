import requests

API_BASE_URL = "https://aanshjain-email-triage-env-demo.hf.space"

print("[START]")

reset_response = requests.post(
    f"{API_BASE_URL}/reset"
)

obs = reset_response.json()

print("[STEP]", obs)

step_response = requests.post(
    f"{API_BASE_URL}/step",
    json={"label": "urgent"}
)

result = step_response.json()

print("[STEP]", result)

print("[END]")
