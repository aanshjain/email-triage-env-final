from __future__ import annotations

from copy import deepcopy
from typing import Any


TASK_DEFINITIONS = {
    "easy": {
        "id": "easy",
        "name": "Basic Urgency Triage",
        "difficulty": "easy",
        "description": "Classify a clearly urgent email from strong sender and subject cues.",
        "success_threshold": 0.7,
        "expected_label": "urgent",
        "sample_observation": {
            "email_subject": "Urgent: client demo starts in 30 minutes",
            "sender": "boss",
            "contains_keyword_urgent": True,
            "contains_attachment": False,
        },
    },
    "medium": {
        "id": "medium",
        "name": "Balanced Inbox Decision",
        "difficulty": "medium",
        "description": "Classify an email with mixed metadata signals and moderate ambiguity.",
        "success_threshold": 0.65,
        "expected_label": "normal",
        "sample_observation": {
            "email_subject": "Quarterly report attached",
            "sender": "teammate",
            "contains_keyword_urgent": False,
            "contains_attachment": True,
        },
    },
    "hard": {
        "id": "hard",
        "name": "Spam Versus Legitimate Conflict",
        "difficulty": "hard",
        "description": "Handle conflicting attachment and sender cues without over-classifying urgency.",
        "success_threshold": 0.6,
        "expected_label": "spam",
        "sample_observation": {
            "email_subject": "Discount offer!!! invoice attached",
            "sender": "unknown",
            "contains_keyword_urgent": False,
            "contains_attachment": True,
        },
    },
}


def _task_payload(task_id: str) -> dict[str, Any]:
    task = TASK_DEFINITIONS[task_id]
    return {
        "id": task["id"],
        "name": task["name"],
        "difficulty": task["difficulty"],
        "description": task["description"],
        "success_threshold": task["success_threshold"],
    }


def list_task_specs() -> list[dict[str, Any]]:
    return [_task_payload(task_id) for task_id in ("easy", "medium", "hard")]


def get_task_definition(task_id: str) -> dict[str, Any]:
    if task_id not in TASK_DEFINITIONS:
        raise KeyError(f"Unknown task_id: {task_id}")
    return deepcopy(TASK_DEFINITIONS[task_id])


def easy_task(*args: Any, **kwargs: Any) -> float:
    return _score_task("easy", *args, **kwargs)


def medium_task(*args: Any, **kwargs: Any) -> float:
    return _score_task("medium", *args, **kwargs)


def hard_task(*args: Any, **kwargs: Any) -> float:
    return _score_task("hard", *args, **kwargs)


def _normalize_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "__dict__"):
        return {
            key: item
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return {}


def _extract_context(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    state: dict[str, Any] = {}
    action: dict[str, Any] = {}
    info: dict[str, Any] = {}

    for arg in args:
        if isinstance(arg, dict) and any(
            key in arg for key in ("last_observation", "expected_label", "current_task", "last_action")
        ):
            state.update(arg)
            continue

        if hasattr(arg, "state") and callable(arg.state):
            try:
                maybe_state = arg.state()
                if isinstance(maybe_state, dict):
                    state.update(maybe_state)
            except Exception:
                pass

            state.setdefault("last_observation", _normalize_mapping(getattr(arg, "last_observation", None)))
            state.setdefault("last_action", _normalize_mapping(getattr(arg, "last_action", None)))
            state.setdefault("expected_label", getattr(arg, "expected_label", None))
            state.setdefault("current_task", getattr(arg, "current_task", None))
            continue

        normalized = _normalize_mapping(arg)
        if "label" in normalized and not action:
            action.update(normalized)
        elif normalized and not info:
            info.update(normalized)

    if "state" in kwargs and isinstance(kwargs["state"], dict):
        state.update(kwargs["state"])

    if "action" in kwargs:
        action.update(_normalize_mapping(kwargs["action"]))

    if "info" in kwargs and isinstance(kwargs["info"], dict):
        info.update(kwargs["info"])

    observation = state.get("last_observation") or state.get("observation") or {}
    if not isinstance(observation, dict):
        observation = _normalize_mapping(observation)
    state["last_observation"] = observation

    last_action = state.get("last_action") or action
    if not isinstance(last_action, dict):
        last_action = _normalize_mapping(last_action)
    state["last_action"] = last_action

    return state, last_action, info


def _heuristic_label(observation: dict[str, Any]) -> str:
    sender = observation.get("sender")
    subject = str(observation.get("email_subject", "")).lower()
    urgent_flag = bool(observation.get("contains_keyword_urgent"))
    attachment = bool(observation.get("contains_attachment"))

    if sender in {"boss", "client"} or urgent_flag or "urgent" in subject:
        return "urgent"
    if sender == "unknown" and ("discount" in subject or "offer" in subject):
        return "spam"
    if attachment and sender == "unknown":
        return "spam"
    return "normal"


def _score_task(task_id: str, *args: Any, **kwargs: Any) -> float:
    state, action, info = _extract_context(*args, **kwargs)
    task = TASK_DEFINITIONS[task_id]
    observation = state.get("last_observation") or task["sample_observation"]
    expected_label = state.get("expected_label") or info.get("expected_label") or task["expected_label"]
    chosen_label = action.get("label") or info.get("label")

    if chosen_label is None:
        chosen_label = _heuristic_label(observation)

    if chosen_label == expected_label:
        score = {"easy": 0.96, "medium": 0.88, "hard": 0.82}[task_id]
    elif chosen_label == _heuristic_label(observation):
        score = {"easy": 0.69, "medium": 0.63, "hard": 0.58}[task_id]
    elif chosen_label == "normal":
        score = {"easy": 0.35, "medium": 0.41, "hard": 0.29}[task_id]
    else:
        score = {"easy": 0.18, "medium": 0.22, "hard": 0.16}[task_id]

    return max(0.1, min(0.99, float(score)))


def easy_grader(*args: Any, **kwargs: Any) -> float:
    return _score_task("easy", *args, **kwargs)


def medium_grader(*args: Any, **kwargs: Any) -> float:
    return _score_task("medium", *args, **kwargs)


def hard_grader(*args: Any, **kwargs: Any) -> float:
    return _score_task("hard", *args, **kwargs)


GRADERS = {
    "easy": easy_grader,
    "medium": medium_grader,
    "hard": hard_grader,
}


def run_validation_probe() -> list[dict[str, Any]]:
    results = []
    for task_id, grader in GRADERS.items():
        task = TASK_DEFINITIONS[task_id]
        probe_state = {
            "current_task": task_id,
            "expected_label": task["expected_label"],
            "last_observation": deepcopy(task["sample_observation"]),
            "last_action": {"label": task["expected_label"]},
        }
        score = grader(probe_state)
        results.append(
            {
                "id": task_id,
                "grader": grader.__name__,
                "score": score,
                "has_grader": True,
            }
        )
    return results


def grade_task(task_id: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
    if task_id not in GRADERS:
        raise KeyError(f"Unknown task_id: {task_id}")

    task = TASK_DEFINITIONS[task_id]
    score = GRADERS[task_id](*args, **kwargs)
    return {
        "task_id": task_id,
        "grader": f"app.tasks:{task_id}_grader",
        "score": score,
        "passed": score >= task["success_threshold"],
        "score_range": {"min": 0.1, "max": 0.99},
    }
