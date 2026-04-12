def easy_task(env, action=None, info=None):
    obs = env.reset()

    if obs.get("contains_keyword_urgent"):
        return 0.6

    return 0.4


def medium_task(env, action=None, info=None):
    obs = env.reset()

    if obs.get("sender") == "boss":
        return 0.7

    return 0.5


def hard_task(env, action=None, info=None):
    obs = env.reset()

    if obs.get("contains_attachment"):
        return 0.8

    return 0.3
