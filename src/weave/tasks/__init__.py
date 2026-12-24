"""Pluggable task specification framework and statistical grading helpers."""

from __future__ import annotations

from weave.tasks.base import (
    DatasetBundle,
    EvalReport,
    PreparedSplitFiles,
    SplitAuditReport,
    SplitCleanReport,
    TaskSpec,
    resolve_metric_direction,
)
from weave.tasks.registry import (
    TASK_ENTRY_POINT_GROUP,
    discover_tasks,
    get_task,
    get_task_entry_point,
    list_tasks,
)

__all__ = [
    "TASK_ENTRY_POINT_GROUP",
    "DatasetBundle",
    "EvalReport",
    "PreparedSplitFiles",
    "SplitAuditReport",
    "SplitCleanReport",
    "TaskSpec",
    "discover_tasks",
    "get_task",
    "get_task_entry_point",
    "list_tasks",
    "resolve_metric_direction",
]
