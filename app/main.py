from fastapi import FastAPI

from app.environment import EmailTriageEnv
from app.models import Action
from app.tasks import list_task_specs, run_validation_probe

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
    for task in list_task_specs():
        task_items.append(
            {
                **task,
                "grader": f"app.tasks:{task['id']}_grader",
            }
        )
    return {"tasks": task_items}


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
        },
    }
