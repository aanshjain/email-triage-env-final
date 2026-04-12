import requests

API_BASE_URL = "https://aanshjain-email-triage-env-demo.hf.space"


def safe_json(response):
    try:
        return response.json()
    except Exception:
        return {}


def reset():
    try:
        response = requests.post(f"{API_BASE_URL}/reset")
        return safe_json(response)
    except Exception:
        return {"status": "reset_failed"}


def step(action):
    try:
        response = requests.post(
            f"{API_BASE_URL}/step",
            json={"label": action}
        )
        return safe_json(response)
    except Exception:
        return {"status": "step_failed"}


if __name__ == "__main__":
    print("[START]")

    obs = reset()
    print("[RESET]", obs)

    result = step("urgent")
    print("[STEP]", result)

    print("[END]")
