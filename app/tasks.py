from app.environment import EmailTriageEnv
from app.models import Action


def easy_task():
    env = EmailTriageEnv()
    obs = env.reset()

    action = Action(label="urgent")

    _, reward, _, _ = env.step(action)

    return max(0.0, min(1.0, reward.score))


def medium_task():
    env = EmailTriageEnv()
    obs = env.reset()

    action = Action(label="normal")

    _, reward, _, _ = env.step(action)

    return max(0.0, min(1.0, reward.score))


def hard_task():
    env = EmailTriageEnv()
    obs = env.reset()

    action = Action(label="spam")

    _, reward, _, _ = env.step(action)

    return max(0.0, min(1.0, reward.score))
