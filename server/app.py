from fastapi import FastAPI
from inference import reset, step


def main():
    app = FastAPI()

    @app.post("/reset")
    def reset_env():
        return reset()

    @app.post("/step")
    def step_env(action: dict):
        return step(action)

    return app


if __name__ == "__main__":
    main()
