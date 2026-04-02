from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum


class AlertSeverity(str, Enum):
    CRITICAL = "critical"
    WARNING = "warning"
    INFO = "info"


class ServiceStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    DOWN = "down"


class Alert(BaseModel):
    id: str
    service: str
    severity: AlertSeverity
    message: str
    timestamp: float
    is_root_cause: bool = False  # hidden from agent, used by grader


class ServiceMetrics(BaseModel):
    name: str
    status: ServiceStatus
    cpu_percent: float = Field(ge=0.0, le=100.0)
    memory_percent: float = Field(ge=0.0, le=100.0)
    latency_ms: float = Field(ge=0.0)
    error_rate: float = Field(ge=0.0, le=1.0)
    connections: int = Field(ge=0)
    depends_on: List[str] = []


class LogEntry(BaseModel):
    timestamp: float
    level: str
    message: str


class Observation(BaseModel):
    """What the agent sees at each step."""
    alerts: List[Alert]
    services: List[ServiceMetrics]
    logs: Dict[str, List[str]]
    time_elapsed: float
    sla_remaining: float
    step_count: int
    budget_remaining: int
    system_health_score: float = Field(ge=0.0, le=1.0)
    task_description: str


class ActionType(str, Enum):
    INSPECT = "inspect"
    RESTART = "restart"
    SCALE_UP = "scale_up"
    ROLLBACK = "rollback"
    SILENCE_ALERT = "silence_alert"
    ESCALATE = "escalate"
    RUN_DIAGNOSTIC = "run_diagnostic"


class Action(BaseModel):
    """What the agent can do."""
    action_type: ActionType
    target: str
    params: Optional[Dict[str, Any]] = {}


class Reward(BaseModel):
    """Reward signal with breakdown for transparency."""
    value: float = Field(ge=-1.0, le=1.0)
    breakdown: Dict[str, float]
    message: str
    cumulative: float = 0.0


class EnvState(BaseModel):
    """Full internal state (returned by state())."""
    task_id: int
    step: int
    done: bool
    services: List[ServiceMetrics]
    alerts: List[Alert]
    actions_taken: List[Dict[str, Any]]
    root_causes_identified: List[str]
    services_restored: List[str]
    wrong_restarts: int
    destructive_actions: int
    cumulative_reward: float
    sla_breached: bool
    system_crashed: bool
