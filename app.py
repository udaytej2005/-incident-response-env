"""
app.py — FastAPI server exposing the Incident Response OpenEnv via HTTP.
Deployed as a Hugging Face Space tagged with 'openenv'.
"""
import os
import uuid
import time
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from env.environment import IncidentResponseEnv, TASK_CONFIG
from env.models import Action, ActionType
from graders import grade

app = FastAPI(
    title="Incident Response OpenEnv",
    description="OpenEnv-compliant SRE incident response training environment",
    version="1.0.0",
)

# In-memory session store
sessions: dict = {}
SESSION_TTL = 3600  # 1 hour


# ─── Request/Response schemas ─────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id: int = 1
    seed: int = 42


class StepRequest(BaseModel):
    session_id: str
    action_type: str
    target: str
    params: Optional[dict] = {}


class GradeRequest(BaseModel):
    session_id: str


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _get_session(session_id: str) -> IncidentResponseEnv:
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found. Call /reset first.")
    sessions[session_id]["last_access"] = time.time()
    return sessions[session_id]["env"]


def _cleanup_sessions():
    now = time.time()
    expired = [sid for sid, s in sessions.items() if now - s["last_access"] > SESSION_TTL]
    for sid in expired:
        del sessions[sid]


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "name": "Incident Response OpenEnv",
        "version": "1.0.0",
        "description": "AI agent training environment for SRE incident response",
        "tasks": {
            str(tid): cfg["name"] for tid, cfg in TASK_CONFIG.items()
        },
        "endpoints": ["/reset", "/step", "/state", "/grade", "/health", "/openenv.yaml"],
    }


@app.get("/health")
def health():
    return {"status": "ok", "sessions_active": len(sessions)}


@app.post("/reset")
def reset(req: ResetRequest):
    """Start a new episode. Returns session_id and initial observation."""
    _cleanup_sessions()

    if req.task_id not in TASK_CONFIG:
        raise HTTPException(status_code=400, detail=f"task_id must be 1, 2, or 3")

    session_id = str(uuid.uuid4())
    env = IncidentResponseEnv(task_id=req.task_id, seed=req.seed)
    obs = env.reset()

    sessions[session_id] = {
        "env": env,
        "last_access": time.time(),
        "created_at": time.time(),
    }

    return {
        "session_id": session_id,
        "task_id": req.task_id,
        "task_name": TASK_CONFIG[req.task_id]["name"],
        "observation": obs.model_dump(),
    }


@app.post("/step")
def step(req: StepRequest):
    """Execute one action step. Returns observation, reward, done, info."""
    env = _get_session(req.session_id)

    try:
        action = Action(
            action_type=ActionType(req.action_type),
            target=req.target,
            params=req.params or {},
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid action: {e}")

    try:
        obs, reward, done, info = env.step(action)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "observation": obs.model_dump(),
        "reward": reward.model_dump(),
        "done": done,
        "info": info,
    }


@app.get("/state/{session_id}")
def state(session_id: str):
    """Return full internal environment state."""
    env = _get_session(session_id)
    return env.state().model_dump()


@app.post("/grade")
def grade_episode(req: GradeRequest):
    """Return final score for a completed episode."""
    env = _get_session(req.session_id)
    score = grade(env)
    state = env.state()
    return {
        "session_id": req.session_id,
        "task_id": env.task_id,
        "score": score,
        "steps_taken": state.step,
        "services_restored": state.services_restored,
        "root_causes_identified": state.root_causes_identified,
        "wrong_restarts": state.wrong_restarts,
        "destructive_actions": state.destructive_actions,
        "sla_breached": state.sla_breached,
        "system_crashed": state.system_crashed,
        "cumulative_reward": state.cumulative_reward,
    }


@app.get("/openenv.yaml")
def openenv_yaml():
    """Return the openenv.yaml spec as JSON."""
    import yaml
    try:
        with open("openenv.yaml") as f:
            data = yaml.safe_load(f)
        return data
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="openenv.yaml not found")


@app.get("/tasks")
def list_tasks():
    """List all available tasks."""
    return {
        "tasks": [
            {
                "task_id": tid,
                "name": cfg["name"],
                "description": cfg["description"],
                "difficulty": ["easy", "medium", "hard"][tid - 1],
                "max_steps": cfg["max_steps"],
                "sla_seconds": cfg["sla_seconds"],
            }
            for tid, cfg in TASK_CONFIG.items()
        ]
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
