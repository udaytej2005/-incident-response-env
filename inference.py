"""
inference.py — Baseline inference script for Incident Response OpenEnv.

Uses the OpenAI client with API_BASE_URL and MODEL_NAME environment variables.
Runs the agent against all 3 tasks and reports scores.

Usage:
    export API_BASE_URL=https://api.openai.com/v1
    export MODEL_NAME=gpt-4o-mini
    export HF_TOKEN=your_token   # if needed
    python inference.py
"""

import os
import json
import sys
import time
from openai import OpenAI
from env.environment import IncidentResponseEnv, TASK_CONFIG
from env.models import Action, ActionType
from graders import grade

# ─── Config ──────────────────────────────────────────────────────────────────

API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN or "placeholder")

SYSTEM_PROMPT = """You are an expert Site Reliability Engineer (SRE) acting as an on-call incident responder.
You have access to a production system's monitoring data and must diagnose and resolve incidents.

At each step you receive:
- Active alerts with severity (critical/warning/info)
- Service metrics (CPU, memory, latency, error rate, connections, status)
- Service logs
- Time elapsed, SLA remaining, and action budget remaining

You must respond with a single JSON action in this exact format:
{
  "action_type": "<one of: inspect, restart, scale_up, rollback, silence_alert, run_diagnostic, escalate>",
  "target": "<service name or alert id>",
  "params": {}
}

Available services: api-gateway, auth-service, payment-service, user-service, database, cache, external-payment-api, notification-service

Strategy tips:
- ALWAYS inspect/run_diagnostic before restarting (to confirm root cause)
- Fix ROOT CAUSES, not symptoms
- Restarting a healthy service causes disruption (penalty)
- Silence INFO-level noise alerts to focus attention
- Do NOT escalate unless truly stuck
- Prioritize revenue-critical services under budget pressure

Respond ONLY with the JSON action object. No explanation."""


def obs_to_prompt(obs_dict: dict, step: int) -> str:
    """Convert observation to a human-readable prompt for the LLM."""
    alerts = obs_dict.get("alerts", [])
    services = obs_dict.get("services", [])
    logs = obs_dict.get("logs", {})

    alert_str = "\n".join(
        f"  [{a['severity'].upper()}] {a['id']} | {a['service']}: {a['message']}"
        for a in alerts
    ) or "  (none)"

    svc_str = "\n".join(
        f"  {s['name']}: status={s['status']}, cpu={s['cpu_percent']:.1f}%, "
        f"mem={s['memory_percent']:.1f}%, latency={s['latency_ms']:.0f}ms, "
        f"errors={s['error_rate']:.2%}, conn={s['connections']}"
        for s in services
    )

    # Show last 3 log lines for degraded/down services only
    log_str = ""
    for svc_name, entries in logs.items():
        svc_status = next((s["status"] for s in services if s["name"] == svc_name), "healthy")
        if svc_status != "healthy" and entries:
            recent = entries[-3:]
            log_str += f"\n  [{svc_name}]\n" + "\n".join(f"    {l}" for l in recent)

    return f"""=== STEP {step} ===
Task: {obs_dict.get('task_description', '')}

ACTIVE ALERTS:
{alert_str}

SERVICE METRICS:
{svc_str}

RELEVANT LOGS:{log_str if log_str else ' (no anomalies)'}

System Health: {obs_dict.get('system_health_score', 0):.1%}
SLA Remaining: {obs_dict.get('sla_remaining', 0):.0f}s
Budget Remaining: {obs_dict.get('budget_remaining', 0)} actions
"""


def parse_action(response_text: str) -> Action:
    """Parse LLM response into an Action object."""
    text = response_text.strip()
    # Strip markdown code blocks if present
    if "```" in text:
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    text = text.strip()

    data = json.loads(text)
    return Action(
        action_type=ActionType(data["action_type"]),
        target=data.get("target", ""),
        params=data.get("params", {}),
    )


def run_task(task_id: int, max_steps: int = None, verbose: bool = True) -> dict:
    """Run a single task episode and return results."""
    env = IncidentResponseEnv(task_id=task_id, seed=42)
    obs = env.reset()

    config = TASK_CONFIG[task_id]
    max_steps = max_steps or config["max_steps"]

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    total_reward = 0.0
    step = 0
    done = False

    if verbose:
        print(f"\n{'='*60}")
        print(f"TASK {task_id}: {config['name']}")
        print(f"{'='*60}")

    while not done and step < max_steps:
        obs_dict = obs.model_dump()
        user_msg = obs_to_prompt(obs_dict, step + 1)
        messages.append({"role": "user", "content": user_msg})

        # LLM inference
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                max_tokens=200,
                temperature=0.1,
            )
            response_text = response.choices[0].message.content
            messages.append({"role": "assistant", "content": response_text})
        except Exception as e:
            print(f"  [ERROR] LLM call failed: {e}")
            break

        # Parse action
        try:
            action = parse_action(response_text)
        except Exception as e:
            print(f"  [ERROR] Failed to parse action: {e}\n  Raw: {response_text}")
            # Default safe action
            action = Action(action_type=ActionType.INSPECT, target="api-gateway")

        if verbose:
            print(f"\nStep {step+1}: {action.action_type} → {action.target}")

        # Execute
        obs, reward, done, info = env.step(action)
        total_reward += reward.value
        step += 1

        if verbose:
            print(f"  Reward: {reward.value:+.3f} | {reward.message}")
            print(f"  Health: {info['system_health']:.1%} | "
                  f"Alerts: {info['alerts_remaining']} | "
                  f"Budget left: {info['budget_remaining']}")

        if done:
            break

    # Grade
    final_score = grade(env)
    final_state = env.state()

    result = {
        "task_id": task_id,
        "task_name": config["name"],
        "steps_taken": step,
        "total_reward": round(total_reward, 4),
        "final_score": final_score,
        "services_restored": final_state.services_restored,
        "root_causes_found": final_state.root_causes_identified,
        "wrong_restarts": final_state.wrong_restarts,
        "destructive_actions": final_state.destructive_actions,
        "sla_breached": final_state.sla_breached,
        "system_crashed": final_state.system_crashed,
    }

    if verbose:
        print(f"\n{'─'*40}")
        print(f"TASK {task_id} RESULT:")
        print(f"  Final Score : {final_score:.4f} / 1.0000")
        print(f"  Steps taken : {step}")
        print(f"  Total reward: {total_reward:.4f}")
        print(f"  Restored    : {final_state.services_restored}")
        print(f"  SLA breached: {final_state.sla_breached}")

    return result


def main():
    print("Incident Response OpenEnv — Baseline Inference")
    print(f"Model: {MODEL_NAME}")
    print(f"API  : {API_BASE_URL}")

    results = []
    for task_id in [1, 2, 3]:
        try:
            result = run_task(task_id, verbose=True)
            results.append(result)
            time.sleep(1)  # rate limiting courtesy
        except Exception as e:
            print(f"\n[ERROR] Task {task_id} failed: {e}")
            results.append({
                "task_id": task_id,
                "final_score": 0.0,
                "error": str(e)
            })

    # Summary
    scores = [r.get("final_score", 0.0) for r in results]
    avg_score = sum(scores) / len(scores)

    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    for r in results:
        print(f"  Task {r['task_id']}: {r.get('final_score', 0.0):.4f}")
    print(f"  Average : {avg_score:.4f}")
    print(f"{'='*60}")

    # Save results
    with open("baseline_results.json", "w") as f:
        json.dump({
            "model": MODEL_NAME,
            "results": results,
            "average_score": round(avg_score, 4),
        }, f, indent=2)
    print("\nResults saved to baseline_results.json")

    return avg_score


if __name__ == "__main__":
    score = main()
    sys.exit(0 if score > 0 else 1)
