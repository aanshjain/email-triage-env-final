def easy_task(env, action=None, info=None):
    obs = env.last_observation

    if obs and obs.get("contains_keyword_urgent"):
        return 0.6

    return 0.4


def medium_task(env, action=None, info=None):
    obs = env.last_observation

    if obs and obs.get("sender") == "boss":
        return 0.7

    return 0.5


def hard_task(env, action=None, info=None):
    obs = env.last_observation

    if obs and obs.get("contains_attachment"):
        return 0.8

    return 0.3
