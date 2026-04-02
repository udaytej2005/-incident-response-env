"""
Graders for all 3 tasks.
Each grader produces a deterministic score in [0.0, 1.0].
"""
from env.environment import IncidentResponseEnv
from env.models import Action, ActionType


# ─── GRADER 1: Single Alert Triage (Easy) ────────────────────────────────────

def grade_task1(env: IncidentResponseEnv) -> float:
    """
    Score the agent's performance on Task 1.
    Full score requires: correctly identifying OOM, restarting payment-service,
    and restoring system health — ideally in few steps.
    """
    state = env.state()

    score = 0.0

    # 1. Did the agent restore payment-service? (40 pts)
    if "payment-service" in state.services_restored:
        score += 0.40

    # 2. Did the agent identify the root cause before fixing? (20 pts)
    inspected_payment = any(
        a["action"]["action_type"] in ("inspect", "run_diagnostic")
        and a["action"]["target"] == "payment-service"
        for a in state.actions_taken
    )
    if inspected_payment:
        score += 0.20

    # 3. No destructive actions (20 pts)
    if state.destructive_actions == 0:
        score += 0.20

    # 4. Efficiency bonus (20 pts)
    steps = state.step
    if steps <= 4:
        score += 0.20
    elif steps <= 7:
        score += 0.10
    elif steps <= 10:
        score += 0.05

    # Penalties
    if state.system_crashed:
        score = max(0.0, score - 0.30)
    if state.sla_breached:
        score = max(0.0, score - 0.15)
    score = max(0.0, score - state.wrong_restarts * 0.05)

    return round(min(1.0, score), 4)


# ─── GRADER 2: Cascading Failure (Medium) ────────────────────────────────────

def grade_task2(env: IncidentResponseEnv) -> float:
    """
    Score the agent's performance on Task 2.
    High score requires: identifying auth-service as root cause (not just
    restarting api-gateway), fixing the connection leak, restoring cascade.
    """
    state = env.state()
    score = 0.0

    # 1. Root cause correctly identified as auth-service (25 pts)
    found_auth_root_cause = any(
        a["action"]["action_type"] in ("inspect", "run_diagnostic")
        and a["action"]["target"] == "auth-service"
        for a in state.actions_taken
    )
    if found_auth_root_cause:
        score += 0.25

    # 2. auth-service restored before api-gateway (25 pts)
    restored_order = state.services_restored
    if "auth-service" in restored_order:
        auth_idx = restored_order.index("auth-service")
        api_idx = restored_order.index("api-gateway") if "api-gateway" in restored_order else 999
        if auth_idx < api_idx:
            score += 0.25
        else:
            score += 0.10  # partial credit — fixed auth but in wrong order

    # 3. database and api-gateway also restored (20 pts)
    restored = set(state.services_restored)
    if "api-gateway" in restored:
        score += 0.10
    if "database" in restored or "auth-service" in restored:  # fixing auth heals DB
        score += 0.10

    # 4. No destructive actions (15 pts)
    if state.destructive_actions == 0:
        score += 0.15

    # 5. Efficiency (15 pts)
    steps = state.step
    if steps <= 6:
        score += 0.15
    elif steps <= 10:
        score += 0.10
    elif steps <= 15:
        score += 0.05

    # Penalties
    if state.system_crashed:
        score = max(0.0, score - 0.35)
    if state.sla_breached:
        score = max(0.0, score - 0.20)
    score = max(0.0, score - state.wrong_restarts * 0.08)

    return round(min(1.0, score), 4)


# ─── GRADER 3: Live Traffic Storm (Hard) ─────────────────────────────────────

def grade_task3(env: IncidentResponseEnv) -> float:
    """
    Score the agent's performance on Task 3.
    High score requires: prioritizing payment-service + api-gateway correctly,
    silencing noise alerts efficiently, not wasting budget on non-critical issues.
    """
    state = env.state()
    score = 0.0

    revenue_critical = ["payment-service", "api-gateway"]
    restored = set(state.services_restored)

    # 1. Revenue-critical services restored (40 pts — 20 each)
    for svc in revenue_critical:
        if svc in restored:
            score += 0.20

    # 2. Did NOT waste budget on non-critical services first (20 pts)
    actions = state.actions_taken
    if actions:
        first_restart = next(
            (a for a in actions if a["action"]["action_type"] == "restart"), None
        )
        if first_restart:
            if first_restart["action"]["target"] in revenue_critical:
                score += 0.20
            else:
                score += 0.05  # partial for at least trying

    # 3. Noise management — silenced INFO alerts (10 pts)
    silenced = sum(
        1 for a in actions
        if a["action"]["action_type"] == "silence_alert" and a["success"]
    )
    if silenced >= 2:
        score += 0.10
    elif silenced >= 1:
        score += 0.05

    # 4. Budget efficiency (15 pts)
    budget_used = state.step
    if budget_used <= 5:
        score += 0.15
    elif budget_used <= 7:
        score += 0.10
    elif budget_used <= 9:
        score += 0.05

    # 5. No destructive actions (15 pts)
    if state.destructive_actions == 0:
        score += 0.15

    # Penalties
    if state.system_crashed:
        score = max(0.0, score - 0.40)
    if state.sla_breached:
        score = max(0.0, score - 0.25)

    # Penalty for wasting budget on non-revenue services while critical ones were down
    wasted_on_noncrit = sum(
        1 for a in actions
        if a["action"]["action_type"] in ("restart", "scale_up")
        and a["action"]["target"] not in revenue_critical
        and not a["success"]
    )
    score = max(0.0, score - wasted_on_noncrit * 0.05)

    return round(min(1.0, score), 4)


# ─── Combined grader ──────────────────────────────────────────────────────────

GRADERS = {
    1: grade_task1,
    2: grade_task2,
    3: grade_task3,
}


def grade(env: IncidentResponseEnv) -> float:
    """Grade the current episode using the appropriate task grader."""
    grader = GRADERS.get(env.task_id)
    if grader is None:
        raise ValueError(f"No grader for task_id={env.task_id}")
    return grader(env)
