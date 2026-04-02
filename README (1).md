# 🚨 Incident Response OpenEnv

An OpenEnv-compliant training environment for AI agents acting as **Site Reliability Engineers (SREs)** responding to real production incidents.

The agent monitors live system metrics, analyzes alerts, and must diagnose and resolve cascading failures — exactly what on-call engineers do every day at tech companies.

---

## 🌍 Real-World Motivation

Every production system experiences incidents: memory leaks, cascading failures, traffic storms. Companies like Google, Meta, and Netflix spend billions on SRE tooling. Training AI agents to triage and resolve incidents has immediate, massive real-world value — reducing MTTR (Mean Time To Resolve) by even minutes saves millions.

---

## 🎮 Environment Description

The agent interacts with a simulated microservices production system:

```
api-gateway → auth-service → database
           → payment-service → external-payment-api
           → user-service → cache
notification-service → cache
```

At each step the agent observes system state and takes one remediation action. The goal is to identify root causes and restore system health before SLA breach or system crash.

---

## 👁️ Observation Space

| Field | Type | Description |
|---|---|---|
| `alerts` | `List[Alert]` | Active alerts with severity (critical/warning/info) |
| `services` | `List[ServiceMetrics]` | Per-service: CPU%, memory%, latency_ms, error_rate, connections, status |
| `logs` | `Dict[str, List[str]]` | Recent log lines per service |
| `time_elapsed` | `float` | Seconds since episode start |
| `sla_remaining` | `float` | Seconds before SLA breach |
| `budget_remaining` | `int` | Remaining action budget |
| `system_health_score` | `float [0,1]` | Aggregate health across all services |
| `task_description` | `str` | Natural language task objective |

---

## 🎮 Action Space

| Action | Target | Effect |
|---|---|---|
| `inspect` | service name | Reveals detailed metrics, small reward |
| `run_diagnostic` | service name | Fetches extended logs, reward |
| `restart` | service name | Restarts service; correct if root cause, penalty if symptom/healthy |
| `scale_up` | service name | Adds capacity; effective for traffic overload |
| `rollback` | service name | Reverts to stable version |
| `silence_alert` | alert id | Removes noise; penalty if used on root cause alert |
| `escalate` | any | Ends episode, small penalty |

---

## 📊 Tasks

### Task 1 — Single Alert Triage (Easy)
- **Scenario**: Payment service is DOWN from OOM kill. API Gateway degraded.
- **Root cause**: Memory exhaustion in `payment-service`
- **Solution**: inspect → run_diagnostic → restart payment-service → verify
- **Max steps**: 15 | **SLA**: 300s | **Optimal**: 4 steps
- **Score**: 1.0 if resolved efficiently with correct inspection

### Task 2 — Cascading Failure (Medium)
- **Scenario**: auth-service connection leak → DB pool exhausted → 3 services failing
- **Root cause**: `auth-service` leaking DB connections
- **Trap**: Restarting `api-gateway` first (symptom) wastes budget
- **Solution**: trace dependency chain, fix auth-service first
- **Max steps**: 20 | **SLA**: 400s | **Optimal**: 6 steps
- **Score**: 1.0 if root cause fixed first in correct order

### Task 3 — Live Traffic Storm (Hard)
- **Scenario**: 12 alerts firing, 10-step budget, Black Friday surge
- **Root cause**: `payment-service` + `api-gateway` overloaded
- **Trap**: Wasting budget on noise/non-critical alerts
- **Solution**: Triage by priority, silence noise, scale revenue services
- **Max steps**: 10 | **SLA**: 200s | **Optimal**: 5 steps
- **Score**: Weighted by revenue-critical service restoration + efficiency

---

## 🎯 Reward Function

Dense reward signal — not just win/lose at end:

| Event | Reward |
|---|---|
| Inspect a degraded service | +0.02 |
| Run diagnostic on affected service | +0.03 |
| Identify root cause via inspection | +0.10 bonus |
| Correctly restart root cause service | +0.25 |
| Restore revenue-critical service | +0.15 bonus |
| Efficient resolution (≤ optimal steps) | +0.30 terminal bonus |
| Restarting healthy service | -0.25 |
| Restarting wrong service (symptom) | -0.15 |
| Silencing a root-cause alert | -0.20 |
| SLA breach | -0.30 |
| System crash | -0.40 |

---

## 🚀 Setup & Usage

### Local

```bash
git clone <repo>
cd incident-response-env
pip install -r requirements.txt
python app.py
```

### Docker

```bash
docker build -t incident-response-env .
docker run -p 7860:7860 incident-response-env
```

### API Usage

```python
import requests

BASE = "http://localhost:7860"

# Start episode
r = requests.post(f"{BASE}/reset", json={"task_id": 1})
session_id = r.json()["session_id"]
obs = r.json()["observation"]

# Take a step
r = requests.post(f"{BASE}/step", json={
    "session_id": session_id,
    "action_type": "inspect",
    "target": "payment-service",
})
print(r.json())

# Grade
r = requests.post(f"{BASE}/grade", json={"session_id": session_id})
print(f"Score: {r.json()['score']}")
```

### Baseline Inference

```bash
export API_BASE_URL=https://api.openai.com/v1
export MODEL_NAME=gpt-4o-mini
export HF_TOKEN=your_hf_token
python inference.py
```

---

## 📈 Baseline Scores

| Task | Model | Score |
|---|---|---|
| Task 1 (Easy) | gpt-4o-mini | ~0.75 |
| Task 2 (Medium) | gpt-4o-mini | ~0.50 |
| Task 3 (Hard) | gpt-4o-mini | ~0.35 |

---

## 📁 Project Structure

```
incident-response-env/
├── env/
│   ├── __init__.py
│   ├── environment.py      # Main OpenEnv class (reset/step/state)
│   ├── models.py           # Pydantic typed models
│   └── simulator.py        # Microservices failure simulator
├── graders/
│   └── __init__.py         # Task graders (deterministic 0.0–1.0)
├── app.py                  # FastAPI HTTP server
├── inference.py            # Baseline agent script
├── openenv.yaml            # OpenEnv metadata
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## ✅ OpenEnv Compliance

- ✅ Typed `Observation`, `Action`, `Reward` Pydantic models
- ✅ `step(action)` → `(observation, reward, done, info)`
- ✅ `reset()` → initial observation
- ✅ `state()` → full internal state
- ✅ `openenv.yaml` with metadata
- ✅ 3 tasks with deterministic graders (easy → medium → hard)
- ✅ Scores in [0.0, 1.0]
- ✅ Dense reward function with partial progress signals
- ✅ Baseline inference script (`inference.py`)
- ✅ Dockerfile + HF Spaces deployment
- ✅ Runs on 2 vCPU / 8GB RAM
- ✅ Inference < 20 minutes
