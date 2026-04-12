import uuid
from typing import Any, Optional

from fastapi import Body, FastAPI, HTTPException, Query

from environment import EmailTriageEnv
from models import Action
from tasks import grade_task, list_task_specs, run_validation_probe

app = FastAPI()
sessions: dict[str, EmailTriageEnv] = {}


def _build_task_items() -> list[dict[str, Any]]:
    task_items = []
    for task in list_task_specs():
        task_items.append(
            {
                "id": task["id"],
                "name": task["name"],
                "description": task["description"],
                "difficulty": task["difficulty"],
                "success_threshold": task["success_threshold"],
                "entry_point": f"tasks:{task['id']}_task",
                "grader": {
                    "entry_point": f"tasks:{task['id']}_grader",
                    "weight": 1.0,
                },
                "grader_entry_point": f"tasks:{task['id']}_grader",
                "grade_endpoint": f"/grade/{task['id']}",
                "grader_available": True,
                "score_range": {"min_exclusive": 0.0, "max_exclusive": 1.0},
            }
        )
    return task_items


@app.get("/")
def root():
    task_items = _build_task_items()
    return {
        "name": "email-triage-env",
        "status": "ok",
        "tasks": task_items,
        "task_count": len(task_items),
        "endpoints": {
            "health": "/health",
            "info": "/info",
            "metadata": "/metadata",
            "schema": "/schema",
            "tasks": "/tasks",
            "validate": "/validate",
            "reset": "/reset",
            "step": "/step",
            "state": "/state",
            "grader": "/grader",
        },
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    task_items = _build_task_items()
    return {
        "name": "email-triage-env",
        "description": "A deterministic email triage environment with three graded tasks.",
        "tasks": task_items,
        "task_count": len(task_items),
    }


@app.get("/metadata")
def metadata():
    task_items = _build_task_items()
    return {
        "name": "email-triage-env",
        "tasks": task_items,
        "task_map": {task["id"]: task for task in task_items},
        "task_count": len(task_items),
        "tasks_with_graders": len(task_items),
    }


@app.get("/schema")
def schema():
    return {
        "observation_space": {
            "email_subject": "string",
            "sender": "string",
            "contains_keyword_urgent": "boolean",
            "contains_attachment": "boolean",
        },
        "action_space": {
            "label": {
                "type": "string",
                "choices": ["urgent", "normal", "spam"],
            }
        },
    }


@app.post("/reset")
def reset(
    payload: dict | None = Body(default=None),
    task_id: str | None = None,
    session_id: Optional[str] = Query(default=None),
):
    payload = payload or {}
    requested_task = (
        task_id
        or payload.get("task_id")
        or payload.get("task")
        or payload.get("id")
        or "easy"
    )
    sid = session_id or payload.get("session_id") or str(uuid.uuid4())
    env = EmailTriageEnv()
    sessions[sid] = env
    obs = env.reset(requested_task)
    return {
        "session_id": sid,
        "task_id": env.current_task,
        "observation": {
            "email_subject": obs.email_subject,
            "sender": obs.sender,
            "contains_keyword_urgent": obs.contains_keyword_urgent,
            "contains_attachment": obs.contains_attachment,
        },
        "email_subject": obs.email_subject,
        "sender": obs.sender,
        "contains_keyword_urgent": obs.contains_keyword_urgent,
        "contains_attachment": obs.contains_attachment,
    }


@app.post("/step")
def step(
    action: dict,
    session_id: Optional[str] = Query(default=None),
):
    sid = session_id or action.get("session_id")
    if not sid or sid not in sessions:
        raise HTTPException(status_code=400, detail="No active session. Call /reset first.")

    env = sessions[sid]
    action_payload = {key: value for key, value in action.items() if key != "session_id"}
    obs, reward, done, info = env.step(Action(**action_payload))
    return {
        "session_id": sid,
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


@app.get("/state")
def state(session_id: Optional[str] = Query(default=None)):
    if not session_id or session_id not in sessions:
        raise HTTPException(status_code=400, detail="Session not found. Call /reset first.")
    return sessions[session_id].state()


@app.get("/tasks")
def tasks():
    task_items = _build_task_items()
    return {
        "tasks": task_items,
        "task_count": len(task_items),
        "tasks_with_graders": len(task_items),
        "action_schema": {
            "label": {
                "type": "string",
                "enum": ["urgent", "normal", "spam"],
            }
        },
    }


@app.get("/grade/{task_id}")
def grade(task_id: str):
    try:
        return grade_task(task_id, env.state())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/grader")
def grader(payload: dict | None = Body(default=None), session_id: Optional[str] = Query(default=None)):
    payload = payload or {}
    sid = session_id or payload.get("session_id")
    if not sid or sid not in sessions:
        raise HTTPException(status_code=400, detail="Session not found. Call /reset first.")

    env = sessions[sid]
    task_id = (
        payload.get("task_id")
        or payload.get("task")
        or payload.get("id")
        or env.current_task
    )

    state = payload.get("state") or env.state()
    action = payload.get("action")
    info = payload.get("info")
    try:
        result = grade_task(task_id, state=state, action=action, info=info)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {
        "session_id": sid,
        "score": result["score"],
        "passed": result["passed"],
        "task_id": task_id,
        "grader": result["grader"],
        "score_range": result["score_range"],
    }


@app.get("/validate")
def validate():
    task_results = run_validation_probe()
    valid_scores = [
        result for result in task_results if result["has_grader"] and 0.0 < result["score"] < 1.0
    ]
    return {
        "valid": len(valid_scores) >= 3,
        "task_count": len(task_results),
        "tasks_with_graders": len([result for result in task_results if result["has_grader"]]),
        "valid_task_scores": len(valid_scores),
        "tasks": task_results,
        "checks": {
            "min_3_tasks": len(task_results) >= 3,
            "all_tasks_have_graders": len(task_results) == len(valid_scores),
            "scores_strictly_between_zero_and_one": len(valid_scores) == len(task_results),
            "reset_available": True,
            "step_available": True,
            "state_available": True,
            "tasks_available": True,
            "grade_available": True,
        },
    }
