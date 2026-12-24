"""Lazy `importlib.metadata` entry-point discovery for pluggable domain tasks."""

from __future__ import annotations

from importlib.metadata import EntryPoint, entry_points

from weave.tasks.base import TaskSpec

TASK_ENTRY_POINT_GROUP = "weave.tasks"


def discover_tasks(*, group: str = TASK_ENTRY_POINT_GROUP) -> dict[str, EntryPoint]:
    """Inspect `entry_points(group=...)` lazily without importing task modules."""
    discovered: dict[str, EntryPoint] = {}
    for ep in entry_points(group=group):
        discovered.setdefault(ep.name, ep)
    return dict(sorted(discovered.items()))


def list_tasks(*, group: str = TASK_ENTRY_POINT_GROUP) -> list[str]:
    """Return sorted registered task names without eager module imports."""
    return list(discover_tasks(group=group).keys())


def get_task_entry_point(name: str, *, group: str = TASK_ENTRY_POINT_GROUP) -> EntryPoint:
    """Return the `EntryPoint` registered for `name`, raising `KeyError` if unknown."""
    discovered = discover_tasks(group=group)
    if name not in discovered:
        known = ", ".join(discovered) or "<none>"
        raise KeyError(f"Unknown task {name!r} (available: {known})")
    return discovered[name]


def get_task(name: str, *, group: str = TASK_ENTRY_POINT_GROUP) -> TaskSpec:
    """Lazily load and validate the `TaskSpec` registered under `name`."""
    ep = get_task_entry_point(name, group=group)
    loaded = ep.load()
    instance = loaded() if isinstance(loaded, type) else loaded
    if not isinstance(instance, TaskSpec):
        raise TypeError(
            f"Task entry point {name!r} ({ep.value}) does not implement TaskSpec"
        )
    return instance


__all__ = [
    "TASK_ENTRY_POINT_GROUP",
    "discover_tasks",
    "get_task",
    "get_task_entry_point",
    "list_tasks",
]
