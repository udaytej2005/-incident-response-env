import time
import copy
from typing import Dict, Any, Tuple, Optional

from env.models import (
    Observation, Action, Reward, EnvState,
    ActionType, ServiceStatus
)
from env.simulator import ServiceSimulator

# Task configuration
TASK_CONFIG = {
    1: {
        "name": "Single Alert Triage",
        "description": (
            "The payment-service is DOWN due to an OOM (out-of-memory) kill. "
            "The API Gateway is showing elevated error rates as a result. "
            "Identify the root cause, inspect the failing service, and restore it. "
            "You have 15 steps and 300s SLA."
        ),
        "max_steps": 15,
        "sla_seconds": 300,
        "budget": 15,
        "revenue_critical": ["payment-service"],
        "optimal_steps": 4,
    },
    2: {
        "name": "Cascading Failure",
        "description": (
            "Multiple services are degraded simultaneously: API Gateway (60% errors), "
            "Auth Service (DB timeouts), Database (connection pool 99% full), "
            "User Service (degraded). The root cause is a connection leak. "
            "Identify the chain, fix the root cause — do NOT just restart symptoms. "
            "You have 20 steps and 400s SLA."
        ),
        "max_steps": 20,
        "sla_seconds": 400,
        "budget": 20,
        "revenue_critical": ["api-gateway", "auth-service", "database"],
        "optimal_steps": 6,
    },
    3: {
        "name": "Live Traffic Storm",
        "description": (
            "Black Friday! 12 alerts are firing. You have only 10 action budget. "
            "Payment-service and API-Gateway are revenue-critical and DOWN/severely degraded. "
            "Many alerts are noise or non-critical. "
            "Prioritize ruthlessly — keep revenue services alive. "
            "You have 10 steps and 200s SLA."
        ),
        "max_steps": 10,
        "sla_seconds": 200,
        "budget": 10,
        "revenue_critical": ["payment-service", "api-gateway"],
        "optimal_steps": 5,
    },
}


class IncidentResponseEnv:
    """
    OpenEnv-compliant environment simulating real-world SRE incident response.

    An AI agent acts as an on-call Site Reliability Engineer,
    diagnosing and resolving production system failures before SLA breach.

    API:
        reset(task_id) -> Observation
        step(action)   -> (Observation, Reward, done, info)
        state()        -> EnvState
    """

    def __init__(self, task_id: int = 1, seed: int = 42):
        assert task_id in TASK_CONFIG, f"task_id must be 1, 2, or 3. Got {task_id}"
        self.task_id = task_id
        self.seed = seed
        self.config = TASK_CONFIG[task_id]
        self.sim: Optional[ServiceSimulator] = None
        self._state: Optional[EnvState] = None
        self._start_time: float = 0.0
        self._cumulative_reward: float = 0.0
        self._actions_taken = []
        self._root_causes_identified = []
        self._services_restored = []
        self._wrong_restarts = 0
        self._destructive_actions = 0
        self._sla_breached = False
        self._system_crashed = False
        self._done = False

    # ─── OpenEnv API ─────────────────────────────────────────────────────────

    def reset(self, task_id: Optional[int] = None) -> Observation:
        """Reset environment and return initial observation."""
        if task_id is not None:
            assert task_id in TASK_CONFIG
            self.task_id = task_id
            self.config = TASK_CONFIG[task_id]

        self.sim = ServiceSimulator(seed=self.seed)
        setup_fn = getattr(self.sim, f"setup_task{self.task_id}")
        setup_fn()

        self._start_time = time.time()
        self._cumulative_reward = 0.0
        self._actions_taken = []
        self._root_causes_identified = []
        self._services_restored = []
        self._wrong_restarts = 0
        self._destructive_actions = 0
        self._sla_breached = False
        self._system_crashed = False
        self._done = False

        return self._build_observation(step=0)

    def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        """
        Execute one action step.
        Returns: (observation, reward, done, info)
        """
        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        step_num = len(self._actions_taken) + 1
        elapsed = time.time() - self._start_time
        sla_remaining = self.config["sla_seconds"] - elapsed
        budget_remaining = self.config["budget"] - step_num

        # Execute action
        success, msg, immediate_reward = self.sim.execute_action(action, self.task_id)

        # Track action
        self._actions_taken.append({
            "step": step_num,
            "action": action.model_dump(),
            "success": success,
            "message": msg,
            "immediate_reward": immediate_reward,
        })

        # Track wrong restarts and destructive actions
        if not success and action.action_type == ActionType.RESTART:
            self._wrong_restarts += 1
        if immediate_reward <= -0.2:
            self._destructive_actions += 1

        # Track root cause identification
        if success and action.action_type in (ActionType.INSPECT, ActionType.RUN_DIAGNOSTIC):
            for alert in self.sim.alerts:
                if alert.is_root_cause and alert.service == action.target:
                    if alert.service not in self._root_causes_identified:
                        self._root_causes_identified.append(alert.service)
                        immediate_reward += 0.10  # bonus for finding root cause

        # Track restored services
        if success and action.action_type in (ActionType.RESTART, ActionType.SCALE_UP, ActionType.ROLLBACK):
            svc = self.sim.services.get(action.target)
            if svc and svc.status == ServiceStatus.HEALTHY:
                if action.target not in self._services_restored:
                    self._services_restored.append(action.target)
                    if action.target in self.config["revenue_critical"]:
                        immediate_reward += 0.15  # bonus for restoring critical service

        # Check termination conditions
        done = False
        terminal_bonus = 0.0

        # SLA breached
        if sla_remaining <= 0 and not self._sla_breached:
            self._sla_breached = True
            immediate_reward -= 0.30
            done = True

        # Budget exhausted
        if budget_remaining <= 0:
            done = True

        # Escalation
        if action.action_type == ActionType.ESCALATE:
            done = True
            immediate_reward -= 0.10  # small penalty for escalating

        # System crash (all revenue-critical down)
        critical_down = all(
            self.sim.services.get(s, None) is not None and
            self.sim.services[s].status == ServiceStatus.DOWN
            for s in self.config["revenue_critical"]
        )
        if critical_down and not self._system_crashed:
            self._system_crashed = True
            immediate_reward -= 0.40
            done = True

        # All resolved — episode success
        all_resolved = (
            len(self.sim.alerts) == 0 or
            all(a.severity.value == "info" for a in self.sim.alerts)
        )
        health = self.sim.get_system_health()

        if all_resolved and health >= 0.85:
            terminal_bonus = self._compute_terminal_bonus(step_num)
            immediate_reward += terminal_bonus
            done = True

        # Max steps
        if step_num >= self.config["max_steps"]:
            done = True

        total_step_reward = round(max(-1.0, min(1.0, immediate_reward)), 4)
        self._cumulative_reward += total_step_reward
        self._done = done

        # Build reward
        reward = Reward(
            value=total_step_reward,
            breakdown={
                "immediate": round(immediate_reward - terminal_bonus, 4),
                "terminal_bonus": round(terminal_bonus, 4),
            },
            message=msg,
            cumulative=round(self._cumulative_reward, 4),
        )

        obs = self._build_observation(step=step_num)
        info = {
            "success": success,
            "message": msg,
            "step": step_num,
            "system_health": health,
            "alerts_remaining": len(self.sim.alerts),
            "sla_remaining": max(0.0, sla_remaining),
            "budget_remaining": max(0, budget_remaining),
            "root_causes_found": len(self._root_causes_identified),
            "services_restored": self._services_restored,
        }

        return obs, reward, done, info

    def state(self) -> EnvState:
        """Return full internal environment state."""
        if self.sim is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        return EnvState(
            task_id=self.task_id,
            step=len(self._actions_taken),
            done=self._done,
            services=list(self.sim.services.values()),
            alerts=self.sim.alerts,
            actions_taken=self._actions_taken,
            root_causes_identified=self._root_causes_identified,
            services_restored=self._services_restored,
            wrong_restarts=self._wrong_restarts,
            destructive_actions=self._destructive_actions,
            cumulative_reward=round(self._cumulative_reward, 4),
            sla_breached=self._sla_breached,
            system_crashed=self._system_crashed,
        )

    # ─── Internal helpers ─────────────────────────────────────────────────────

    def _build_observation(self, step: int) -> Observation:
        elapsed = time.time() - self._start_time if self._start_time else 0.0
        sla_remaining = max(0.0, self.config["sla_seconds"] - elapsed)
        budget_remaining = max(0, self.config["budget"] - step)

        # Strip is_root_cause from alerts (agent shouldn't see ground truth)
        public_alerts = []
        for a in self.sim.alerts:
            public = a.model_copy()
            public.is_root_cause = False  # hidden
            public_alerts.append(public)

        return Observation(
            alerts=public_alerts,
            services=list(self.sim.services.values()),
            logs=copy.deepcopy(self.sim.logs),
            time_elapsed=round(elapsed, 2),
            sla_remaining=round(sla_remaining, 2),
            step_count=step,
            budget_remaining=budget_remaining,
            system_health_score=round(self.sim.get_system_health(), 3),
            task_description=self.config["description"],
        )

    def _compute_terminal_bonus(self, steps_taken: int) -> float:
        """Bonus reward for solving efficiently."""
        optimal = self.config["optimal_steps"]
        if steps_taken <= optimal:
            return 0.30
        elif steps_taken <= optimal * 1.5:
            return 0.20
        elif steps_taken <= optimal * 2:
            return 0.10
        else:
            return 0.05

    def get_task_info(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "name": self.config["name"],
            "description": self.config["description"],
            "max_steps": self.config["max_steps"],
            "sla_seconds": self.config["sla_seconds"],
            "budget": self.config["budget"],
        }


def make_env(task_id: int = 1, seed: int = 42) -> IncidentResponseEnv:
    """Factory function to create and reset environment."""
    env = IncidentResponseEnv(task_id=task_id, seed=seed)
    env.reset()
    return env
