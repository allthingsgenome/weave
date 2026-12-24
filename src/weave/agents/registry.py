"""Lazy `importlib.metadata` entry-point discovery for pluggable agent adapters."""

from __future__ import annotations

from importlib.metadata import EntryPoint, entry_points
from typing import Any

from weave.agents.base import AgentAdapter

AGENT_ENTRY_POINT_GROUP = "weave.agents"


def discover_agents(*, group: str = AGENT_ENTRY_POINT_GROUP) -> dict[str, EntryPoint]:
    """Inspect `entry_points(group=...)` lazily without importing agent modules."""
    discovered: dict[str, EntryPoint] = {}
    for ep in entry_points(group=group):
        discovered.setdefault(ep.name, ep)
    return dict(sorted(discovered.items()))


def list_agents(*, group: str = AGENT_ENTRY_POINT_GROUP) -> list[str]:
    """Return sorted registered agent adapter names without eager module imports."""
    return list(discover_agents(group=group).keys())


def get_agent_entry_point(name: str, *, group: str = AGENT_ENTRY_POINT_GROUP) -> EntryPoint:
    """Return the `EntryPoint` registered for `name`, raising `KeyError` if unknown."""
    discovered = discover_agents(group=group)
    if name not in discovered:
        known = ", ".join(discovered) or "<none>"
        raise KeyError(f"Unknown agent {name!r} (available: {known})")
    return discovered[name]


def load_agent_class(name: str, *, group: str = AGENT_ENTRY_POINT_GROUP) -> type[Any]:
    """Lazily import and return the agent adapter class registered for `name`."""
    ep = get_agent_entry_point(name, group=group)
    loaded = ep.load()
    if not isinstance(loaded, type):
        raise TypeError(f"Agent entry point {name!r} ({ep.value}) did not resolve to a class")
    return loaded


def get_agent(
    name: str,
    /,
    *args: Any,
    group: str = AGENT_ENTRY_POINT_GROUP,
    **kwargs: Any,
) -> AgentAdapter:
    """Lazily load and instantiate the agent adapter registered under `name`."""
    cls = load_agent_class(name, group=group)
    instance = cls(*args, **kwargs)
    if not isinstance(instance, AgentAdapter):
        raise TypeError(
            f"Agent {name!r} ({cls.__qualname__}) does not implement AgentAdapter"
        )
    return instance


__all__ = [
    "AGENT_ENTRY_POINT_GROUP",
    "discover_agents",
    "get_agent",
    "get_agent_entry_point",
    "list_agents",
    "load_agent_class",
]
