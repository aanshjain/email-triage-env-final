from fastapi import FastAPI
from app.environment import EmailTriageEnv

app = FastAPI()

env = EmailTriageEnv()


@app.post("/reset")
def reset():

    obs = env.reset()

    return {
        "email_subject": obs.email_subject,
        "sender": obs.sender,
        "contains_keyword_urgent": obs.contains_keyword_urgent,
        "contains_attachment": obs.contains_attachment,
    }


@app.post("/step")
def step(action: dict):

    obs, reward, done, info = env.step(action)

    return {
        "observation": {
            "email_subject": obs.email_subject,
            "sender": obs.sender,
            "contains_keyword_urgent": obs.contains_keyword_urgent,
            "contains_attachment": obs.contains_attachment,
        },
        "reward": reward.score,
        "done": done,
        "info": info,
    }
