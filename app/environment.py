from __future__ import annotations

from copy import deepcopy
from typing import Any

from app.models import Action, Observation, Reward
from app.tasks import get_task_definition


class EmailTriageEnv:
    def __init__(self):
        self.current_task = "easy"
        self.current_email = None
        self.last_observation = None
        self.last_action = None
        self.expected_label = None
        self.done = False
        self.total_reward = 0.0

    def reset(self, task_id: str | None = None):
        task = get_task_definition(task_id or self.current_task)
        sample = deepcopy(task["sample_observation"])

        self.current_task = task["id"]
        self.current_email = {
            "subject": sample["email_subject"],
            "sender": sample["sender"],
            "urgent": sample["contains_keyword_urgent"],
            "attachment": sample["contains_attachment"],
            "label": task["expected_label"],
        }
        self.last_action = None
        self.expected_label = task["expected_label"]
        self.done = False
        self.total_reward = 0.0

        self.last_observation = {
            "email_subject": sample["email_subject"],
            "sender": sample["sender"],
            "contains_keyword_urgent": sample["contains_keyword_urgent"],
            "contains_attachment": sample["contains_attachment"],
        }
        return Observation(**self.last_observation)

    def step(self, action: Action | dict[str, Any]):
        if isinstance(action, dict):
            action = Action(**action)

        if self.last_observation is None:
            self.reset(self.current_task)

        chosen_label = action.label
        self.last_action = {"label": chosen_label}

        if chosen_label == self.expected_label:
            reward_value = 0.9
        elif chosen_label == "normal":
            reward_value = 0.4
        else:
            reward_value = 0.1

        self.total_reward += reward_value
        self.done = True

        return (
            Observation(**self.last_observation),
            Reward(score=reward_value),
            self.done,
            {
                "task_id": self.current_task,
                "expected_label": self.expected_label,
                "last_action": deepcopy(self.last_action),
            },
        )

    def state(self):
        return {
            "current_task": self.current_task,
            "current_email": deepcopy(self.current_email),
            "last_observation": deepcopy(self.last_observation),
            "last_action": deepcopy(self.last_action),
            "expected_label": self.expected_label,
            "total_reward": self.total_reward,
            "done": self.done,
        }
