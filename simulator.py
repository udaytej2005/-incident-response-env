import time
import random
import copy
from typing import List, Dict, Tuple, Optional
from env.models import (
    Alert, AlertSeverity, ServiceMetrics, ServiceStatus,
    Action, ActionType
)


SERVICES_TEMPLATE = {
    "api-gateway": {
        "depends_on": ["auth-service", "payment-service", "user-service"],
        "base_cpu": 30.0, "base_memory": 40.0,
        "base_latency": 50.0, "base_error_rate": 0.01,
        "base_connections": 200,
    },
    "auth-service": {
        "depends_on": ["database", "cache"],
        "base_cpu": 25.0, "base_memory": 35.0,
        "base_latency": 30.0, "base_error_rate": 0.005,
        "base_connections": 100,
    },
    "payment-service": {
        "depends_on": ["database", "external-payment-api"],
        "base_cpu": 20.0, "base_memory": 45.0,
        "base_latency": 80.0, "base_error_rate": 0.002,
        "base_connections": 50,
    },
    "user-service": {
        "depends_on": ["database", "cache"],
        "base_cpu": 15.0, "base_memory": 30.0,
        "base_latency": 25.0, "base_error_rate": 0.001,
        "base_connections": 80,
    },
    "database": {
        "depends_on": [],
        "base_cpu": 50.0, "base_memory": 70.0,
        "base_latency": 5.0, "base_error_rate": 0.0,
        "base_connections": 300,
    },
    "cache": {
        "depends_on": [],
        "base_cpu": 10.0, "base_memory": 60.0,
        "base_latency": 2.0, "base_error_rate": 0.0,
        "base_connections": 150,
    },
    "external-payment-api": {
        "depends_on": [],
        "base_cpu": 5.0, "base_memory": 10.0,
        "base_latency": 200.0, "base_error_rate": 0.01,
        "base_connections": 20,
    },
    "notification-service": {
        "depends_on": ["cache"],
        "base_cpu": 8.0, "base_memory": 20.0,
        "base_latency": 15.0, "base_error_rate": 0.001,
        "base_connections": 30,
    },
}

LOGS_TEMPLATES = {
    "healthy": [
        "INFO: Request processed successfully in {latency}ms",
        "INFO: Health check passed",
        "INFO: Connection pool: {conn}/{max_conn} active",
    ],
    "degraded": [
        "WARN: High memory usage detected: {memory}%",
        "WARN: Response time exceeding threshold: {latency}ms",
        "WARN: Connection pool reaching limit: {conn}/{max_conn}",
        "ERROR: Timeout connecting to dependency",
    ],
    "down": [
        "FATAL: Out of memory - process killed",
        "ERROR: Service unavailable - failed to bind port",
        "ERROR: Cannot connect to dependency: connection refused",
        "FATAL: Segmentation fault (core dumped)",
    ],
    "oom": [
        "ERROR: java.lang.OutOfMemoryError: Java heap space",
        "ERROR: Cannot allocate memory: 12 (Out of memory)",
        "WARN: GC overhead limit exceeded",
        "FATAL: Killed process {pid} (oom-killer): out of memory",
    ],
    "connection_leak": [
        "WARN: Connection pool exhausted - waiting for available connection",
        "ERROR: Too many connections to database (max: 300)",
        "WARN: Connection leaked - not returned to pool after 30s",
        "ERROR: HikariPool-1 - Connection is not available, request timed out after 30000ms",
    ],
    "high_traffic": [
        "WARN: Request queue depth: {queue}/1000",
        "ERROR: Rate limit exceeded for client {client}",
        "WARN: CPU throttling detected",
        "ERROR: Circuit breaker OPEN for payment-service",
    ],
}


class ServiceSimulator:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = random.Random(seed)
        self.services: Dict[str, ServiceMetrics] = {}
        self.alerts: List[Alert] = []
        self.logs: Dict[str, List[str]] = {}
        self.start_time = time.time()
        self.alert_counter = 0
        self.failure_modes: Dict[str, str] = {}

    def _make_service(self, name: str, status: ServiceStatus = ServiceStatus.HEALTHY,
                      overrides: dict = None) -> ServiceMetrics:
        template = SERVICES_TEMPLATE[name]
        overrides = overrides or {}
        return ServiceMetrics(
            name=name,
            status=status,
            cpu_percent=overrides.get("cpu_percent", template["base_cpu"]),
            memory_percent=overrides.get("memory_percent", template["base_memory"]),
            latency_ms=overrides.get("latency_ms", template["base_latency"]),
            error_rate=overrides.get("error_rate", template["base_error_rate"]),
            connections=overrides.get("connections", template["base_connections"]),
            depends_on=template["depends_on"],
        )

    def _new_alert(self, service: str, severity: AlertSeverity,
                   message: str, is_root_cause: bool = False) -> Alert:
        self.alert_counter += 1
        return Alert(
            id=f"alert-{self.alert_counter:03d}",
            service=service,
            severity=severity,
            message=message,
            timestamp=time.time(),
            is_root_cause=is_root_cause,
        )

    def _generate_logs(self, service: str, mode: str, count: int = 5) -> List[str]:
        templates = LOGS_TEMPLATES.get(mode, LOGS_TEMPLATES["healthy"])
        logs = []
        svc = self.services.get(service)
        for _ in range(count):
            tmpl = self.rng.choice(templates)
            log = tmpl.format(
                latency=int(svc.latency_ms) if svc else 50,
                memory=int(svc.memory_percent) if svc else 50,
                conn=svc.connections if svc else 100,
                max_conn=500,
                pid=self.rng.randint(1000, 9999),
                client=f"10.0.0.{self.rng.randint(1,255)}",
                queue=self.rng.randint(500, 999),
            )
            logs.append(log)
        return logs

    # ─── TASK 1: Single OOM failure ─────────────────────────────────────────

    def setup_task1(self):
        """Payment service OOM — one root cause, simple fix."""
        for name in SERVICES_TEMPLATE:
            self.services[name] = self._make_service(name)
            self.logs[name] = self._generate_logs(name, "healthy", 3)

        # Payment service has OOM
        self.services["payment-service"] = self._make_service(
            "payment-service", ServiceStatus.DOWN,
            {"cpu_percent": 5.0, "memory_percent": 99.8,
             "latency_ms": 0.0, "error_rate": 1.0, "connections": 0}
        )
        self.failure_modes["payment-service"] = "oom"
        self.logs["payment-service"] = self._generate_logs("payment-service", "oom", 6)

        # api-gateway degraded because payment-service is down
        self.services["api-gateway"] = self._make_service(
            "api-gateway", ServiceStatus.DEGRADED,
            {"cpu_percent": 45.0, "latency_ms": 2000.0, "error_rate": 0.35}
        )
        self.logs["api-gateway"] = self._generate_logs("api-gateway", "degraded", 4)

        self.alerts = [
            self._new_alert("payment-service", AlertSeverity.CRITICAL,
                            "Payment service is DOWN - OOM kill detected", is_root_cause=True),
            self._new_alert("api-gateway", AlertSeverity.WARNING,
                            "API Gateway high error rate: 35% - upstream payment-service unavailable"),
        ]

    # ─── TASK 2: Cascading failure via DB connection leak ───────────────────

    def setup_task2(self):
        """Auth-service connection leak → DB exhausted → cascade failure."""
        for name in SERVICES_TEMPLATE:
            self.services[name] = self._make_service(name)
            self.logs[name] = self._generate_logs(name, "healthy", 3)

        # Database: connection pool exhausted
        self.services["database"] = self._make_service(
            "database", ServiceStatus.DEGRADED,
            {"cpu_percent": 85.0, "memory_percent": 88.0,
             "latency_ms": 3500.0, "connections": 298}
        )
        self.failure_modes["database"] = "connection_leak"
        self.logs["database"] = self._generate_logs("database", "connection_leak", 6)

        # Auth-service: causing the leak (root cause)
        self.services["auth-service"] = self._make_service(
            "auth-service", ServiceStatus.DEGRADED,
            {"cpu_percent": 60.0, "memory_percent": 72.0,
             "latency_ms": 4000.0, "error_rate": 0.45, "connections": 295}
        )
        self.failure_modes["auth-service"] = "connection_leak"
        self.logs["auth-service"] = self._generate_logs("auth-service", "connection_leak", 6)

        # API Gateway: cascaded
        self.services["api-gateway"] = self._make_service(
            "api-gateway", ServiceStatus.DEGRADED,
            {"cpu_percent": 55.0, "latency_ms": 5000.0, "error_rate": 0.60}
        )
        self.logs["api-gateway"] = self._generate_logs("api-gateway", "degraded", 4)

        # User service: also affected by DB
        self.services["user-service"] = self._make_service(
            "user-service", ServiceStatus.DEGRADED,
            {"latency_ms": 2000.0, "error_rate": 0.30}
        )
        self.logs["user-service"] = self._generate_logs("user-service", "degraded", 3)

        self.alerts = [
            self._new_alert("api-gateway", AlertSeverity.CRITICAL,
                            "API Gateway: 60% error rate - multiple upstreams failing"),
            self._new_alert("auth-service", AlertSeverity.CRITICAL,
                            "Auth Service: DB connection pool exhausted - leaking connections",
                            is_root_cause=True),
            self._new_alert("database", AlertSeverity.WARNING,
                            "Database: connection pool 99% full (298/300)"),
            self._new_alert("user-service", AlertSeverity.WARNING,
                            "User Service: degraded - DB timeouts"),
        ]

    # ─── TASK 3: Traffic storm with 12 alerts ────────────────────────────────

    def setup_task3(self):
        """Black Friday traffic storm: many alerts, limited budget, must prioritize."""
        for name in SERVICES_TEMPLATE:
            self.services[name] = self._make_service(name)
            self.logs[name] = self._generate_logs(name, "healthy", 2)

        # Critical: payment-service (revenue-critical)
        self.services["payment-service"] = self._make_service(
            "payment-service", ServiceStatus.DOWN,
            {"cpu_percent": 98.0, "memory_percent": 97.0,
             "latency_ms": 0.0, "error_rate": 1.0}
        )
        self.failure_modes["payment-service"] = "high_traffic"
        self.logs["payment-service"] = self._generate_logs("payment-service", "high_traffic", 5)

        # Critical: api-gateway (revenue-critical)
        self.services["api-gateway"] = self._make_service(
            "api-gateway", ServiceStatus.DEGRADED,
            {"cpu_percent": 95.0, "memory_percent": 90.0,
             "latency_ms": 8000.0, "error_rate": 0.75}
        )
        self.failure_modes["api-gateway"] = "high_traffic"
        self.logs["api-gateway"] = self._generate_logs("api-gateway", "high_traffic", 5)

        # Medium: auth-service struggling
        self.services["auth-service"] = self._make_service(
            "auth-service", ServiceStatus.DEGRADED,
            {"cpu_percent": 80.0, "memory_percent": 75.0, "latency_ms": 2000.0, "error_rate": 0.25}
        )
        self.logs["auth-service"] = self._generate_logs("auth-service", "degraded", 4)

        # Non-critical: notification-service (can be sacrificed)
        self.services["notification-service"] = self._make_service(
            "notification-service", ServiceStatus.DOWN,
            {"cpu_percent": 2.0, "memory_percent": 5.0, "latency_ms": 0.0, "error_rate": 1.0}
        )

        self.alerts = [
            # Critical (revenue-impacting)
            self._new_alert("payment-service", AlertSeverity.CRITICAL,
                            "[P0] Payment service DOWN under traffic load", is_root_cause=True),
            self._new_alert("api-gateway", AlertSeverity.CRITICAL,
                            "[P0] API Gateway overloaded - 75% error rate", is_root_cause=True),
            # Medium
            self._new_alert("auth-service", AlertSeverity.WARNING,
                            "Auth service degraded - high CPU"),
            self._new_alert("database", AlertSeverity.WARNING,
                            "Database CPU elevated: 72%"),
            # Noise / non-critical
            self._new_alert("notification-service", AlertSeverity.WARNING,
                            "Notification service DOWN - non-revenue"),
            self._new_alert("cache", AlertSeverity.INFO,
                            "Cache hit rate dropped: 85% -> 70%"),
            self._new_alert("external-payment-api", AlertSeverity.INFO,
                            "External payment API latency elevated: 350ms"),
            self._new_alert("user-service", AlertSeverity.INFO,
                            "User service: slight latency increase"),
            # Red herrings
            self._new_alert("cache", AlertSeverity.WARNING,
                            "Cache eviction rate high - normal under load"),
            self._new_alert("notification-service", AlertSeverity.INFO,
                            "Email queue backing up - non-critical"),
            self._new_alert("user-service", AlertSeverity.WARNING,
                            "User profile cache miss rate elevated"),
            self._new_alert("external-payment-api", AlertSeverity.WARNING,
                            "External API P99 latency: 500ms - within SLA"),
        ]

    # ─── Action execution ────────────────────────────────────────────────────

    def execute_action(self, action: Action, task_id: int) -> Tuple[bool, str, float]:
        """
        Execute an action and return (success, message, immediate_reward_delta).
        """
        target = action.target
        atype = action.action_type

        if atype == ActionType.INSPECT:
            if target in self.services:
                svc = self.services[target]
                msg = (f"Inspected {target}: status={svc.status}, "
                       f"cpu={svc.cpu_percent:.1f}%, mem={svc.memory_percent:.1f}%, "
                       f"latency={svc.latency_ms:.0f}ms, errors={svc.error_rate:.2%}")
                return True, msg, 0.02  # small reward for investigation
            return False, f"Service {target} not found", -0.05

        elif atype == ActionType.RUN_DIAGNOSTIC:
            if target in self.services:
                mode = self.failure_modes.get(target, "healthy")
                diag_logs = self._generate_logs(target, mode, 8)
                self.logs[target] = diag_logs
                msg = f"Diagnostic run on {target}: {len(diag_logs)} log entries retrieved"
                return True, msg, 0.03
            return False, f"Cannot run diagnostic on unknown service: {target}", -0.05

        elif atype == ActionType.RESTART:
            if target not in self.services:
                return False, f"Cannot restart unknown service: {target}", -0.1

            svc = self.services[target]
            failure_mode = self.failure_modes.get(target)

            if failure_mode in ("oom", "high_traffic") and svc.status in (
                    ServiceStatus.DOWN, ServiceStatus.DEGRADED):
                # Correct fix
                template = SERVICES_TEMPLATE[target]
                self.services[target] = self._make_service(target, ServiceStatus.HEALTHY)
                del self.failure_modes[target]
                # Remove resolved alerts
                self.alerts = [a for a in self.alerts if a.service != target]
                self.logs[target] = self._generate_logs(target, "healthy", 3)
                # Cascade healing
                self._heal_dependents(target)
                return True, f"Successfully restarted {target} - service restored to healthy", 0.25

            elif svc.status == ServiceStatus.HEALTHY:
                # Destructive: restarting healthy service
                svc.status = ServiceStatus.DEGRADED
                svc.error_rate = 0.1
                return False, f"WARNING: Restarted healthy service {target} - caused brief disruption!", -0.25

            else:
                # Wrong service (symptom, not root cause)
                return False, (f"Restarted {target} but it recovered briefly then failed again "
                               f"- root cause not addressed"), -0.15

        elif atype == ActionType.SCALE_UP:
            if target not in self.services:
                return False, f"Cannot scale unknown service: {target}", -0.05
            svc = self.services[target]
            if svc.status == ServiceStatus.DEGRADED and "high_traffic" in self.failure_modes.get(target, ""):
                svc.cpu_percent = max(svc.cpu_percent - 30, 20)
                svc.error_rate = max(svc.error_rate - 0.3, 0.0)
                svc.status = ServiceStatus.HEALTHY
                return True, f"Scaled up {target} - traffic distributed across new instances", 0.20
            elif svc.status == ServiceStatus.DOWN:
                return False, f"Cannot scale a DOWN service - restart first", -0.05
            else:
                svc.connections += 50
                return True, f"Scaled up {target} - added capacity", 0.05

        elif atype == ActionType.ROLLBACK:
            if target not in self.services:
                return False, f"Unknown service: {target}", -0.05
            svc = self.services[target]
            if svc.status != ServiceStatus.HEALTHY:
                self.services[target] = self._make_service(target, ServiceStatus.HEALTHY)
                self.failure_modes.pop(target, None)
                self.alerts = [a for a in self.alerts if a.service != target]
                return True, f"Rolled back {target} to last stable version", 0.20
            return False, f"Service {target} is already healthy - rollback not needed", -0.05

        elif atype == ActionType.SILENCE_ALERT:
            alert_ids = [a.id for a in self.alerts]
            if target in alert_ids:
                alert = next(a for a in self.alerts if a.id == target)
                if not alert.is_root_cause and alert.severity == AlertSeverity.INFO:
                    self.alerts = [a for a in self.alerts if a.id != target]
                    return True, f"Silenced noise alert {target}", 0.05
                elif alert.is_root_cause:
                    return False, f"Cannot silence root cause alert {target} - issue unresolved!", -0.20
                else:
                    self.alerts = [a for a in self.alerts if a.id != target]
                    return True, f"Silenced alert {target}", 0.02
            return False, f"Alert {target} not found", -0.02

        elif atype == ActionType.ESCALATE:
            return True, "Escalated to human on-call engineer. Episode ends.", 0.0

        return False, f"Unknown action type: {atype}", -0.05

    def _heal_dependents(self, restored_service: str):
        """When a root cause is fixed, cascade-heal dependent services."""
        for name, svc in self.services.items():
            if restored_service in svc.depends_on and svc.status == ServiceStatus.DEGRADED:
                template = SERVICES_TEMPLATE[name]
                # Partial heal — might still be degraded if other deps are down
                other_deps_down = any(
                    self.services[dep].status == ServiceStatus.DOWN
                    for dep in svc.depends_on if dep in self.services and dep != restored_service
                )
                if not other_deps_down:
                    self.services[name] = self._make_service(name, ServiceStatus.HEALTHY)
                    self.alerts = [a for a in self.alerts if a.service != name]
                    self.logs[name] = self._generate_logs(name, "healthy", 3)

    def get_system_health(self) -> float:
        """Overall health score 0.0–1.0."""
        total = len(self.services)
        if total == 0:
            return 0.0
        scores = []
        for svc in self.services.values():
            if svc.status == ServiceStatus.HEALTHY:
                scores.append(1.0)
            elif svc.status == ServiceStatus.DEGRADED:
                scores.append(0.5)
            else:
                scores.append(0.0)
        return sum(scores) / total

    def get_snapshot(self) -> Dict:
        return {
            "services": {k: v.model_dump() for k, v in self.services.items()},
            "alerts": [a.model_dump() for a in self.alerts],
            "logs": copy.deepcopy(self.logs),
        }
