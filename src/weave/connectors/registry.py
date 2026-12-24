"""Lazy `importlib.metadata` entry-point discovery for compute connectors."""

from __future__ import annotations

from importlib.metadata import EntryPoint, entry_points
from typing import Any

from weave.connectors.base import ComputeConnector
from weave.types import CampaignPolicy

CONNECTOR_ENTRY_POINT_GROUP = "weave.connectors"


def discover_connectors(*, group: str = CONNECTOR_ENTRY_POINT_GROUP) -> dict[str, EntryPoint]:
    """Inspect `entry_points(group=...)` lazily without importing connector modules."""
    discovered: dict[str, EntryPoint] = {}
    for ep in entry_points(group=group):
        discovered.setdefault(ep.name, ep)
    return dict(sorted(discovered.items()))


def list_connectors(*, group: str = CONNECTOR_ENTRY_POINT_GROUP) -> list[str]:
    """Return sorted registered compute connector names without eager module imports."""
    return list(discover_connectors(group=group).keys())


def get_connector_entry_point(name: str, *, group: str = CONNECTOR_ENTRY_POINT_GROUP) -> EntryPoint:
    """Return the `EntryPoint` registered for `name`, raising `KeyError` if unknown."""
    discovered = discover_connectors(group=group)
    if name not in discovered:
        known = ", ".join(discovered) or "<none>"
        raise KeyError(f"Unknown compute connector {name!r} (available: {known})")
    return discovered[name]


def load_connector_class(name: str, *, group: str = CONNECTOR_ENTRY_POINT_GROUP) -> type[Any]:
    """Lazily import and return the connector class registered for `name`."""
    ep = get_connector_entry_point(name, group=group)
    loaded = ep.load()
    if not isinstance(loaded, type):
        raise TypeError(f"Connector entry point {name!r} ({ep.value}) did not resolve to a class")
    return loaded


def get_connector(
    name: str,
    /,
    *args: Any,
    group: str = CONNECTOR_ENTRY_POINT_GROUP,
    policy: CampaignPolicy | None = None,
    **kwargs: Any,
) -> ComputeConnector:
    """Lazily load and instantiate the connector registered under `name`."""
    cls = load_connector_class(name, group=group)
    from_policy = getattr(cls, "from_policy", None)
    if policy is not None and not args and not kwargs and callable(from_policy):
        instance = from_policy(policy)
    else:
        instance = cls(*args, **kwargs)
    if not isinstance(instance, ComputeConnector):
        raise TypeError(
            f"Connector {name!r} ({cls.__qualname__}) does not implement ComputeConnector"
        )
    return instance


__all__ = [
    "CONNECTOR_ENTRY_POINT_GROUP",
    "discover_connectors",
    "get_connector",
    "get_connector_entry_point",
    "list_connectors",
    "load_connector_class",
]
