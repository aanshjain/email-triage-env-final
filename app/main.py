from fastapi import FastAPI

from app.environment import EmailTriageEnv
from app.models import Action
from fastapi import HTTPException

from app.tasks import grade_task, list_task_specs, run_validation_probe

app = FastAPI()
env = EmailTriageEnv()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reset")
def reset(task_id: str | None = None):
    obs = env.reset(task_id)
    return {
        "task_id": env.current_task,
        "email_subject": obs.email_subject,
        "sender": obs.sender,
        "contains_keyword_urgent": obs.contains_keyword_urgent,
        "contains_attachment": obs.contains_attachment,
    }


@app.post("/step")
def step(action: dict):
    obs, reward, done, info = env.step(Action(**action))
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


@app.get("/state")
def state():
    return env.state()


@app.get("/tasks")
def tasks():
    task_items = []
    task_map = {}
    for task in list_task_specs():
        item = {
            "id": task["id"],
            "name": task["name"],
            "description": task["description"],
            "difficulty": task["difficulty"],
            "success_threshold": task["success_threshold"],
            "entry_point": f"app.tasks:{task['id']}_task",
            "grader": {
                "entry_point": f"app.tasks:{task['id']}_grader",
                "weight": 1.0,
            },
            "grader_entry_point": f"app.tasks:{task['id']}_grader",
            "grade_endpoint": f"/grade/{task['id']}",
            "grader_available": True,
            "score_range": {"min_exclusive": 0.0, "max_exclusive": 1.0},
        }
        task_items.append(item)
        task_map[task["id"]] = item
    return {
        "tasks": task_items,
        "task_map": task_map,
        "task_count": len(task_items),
        "tasks_with_graders": len(task_items),
    }


@app.get("/grade/{task_id}")
def grade(task_id: str):
    try:
        return grade_task(task_id, env.state())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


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
