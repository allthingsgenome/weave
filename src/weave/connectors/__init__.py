"""Compute connector abstractions, registry, chunked sync, supervisor, and built-in connectors."""

from weave.connectors.base import (
    CapacityQuote,
    CapacityUnavailableError,
    ComputeConnector,
    ConnectorCancelledError,
    ConnectorError,
    HeartbeatStatus,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    ProcessRegistry,
    StageManifest,
    SyncIntegrityError,
    VerifiedManifest,
    WorkerHandle,
    WorkerPreemptedError,
)
from weave.connectors.colab import AGY_STRIPPED_ENV_VARS, ColabConfig, ColabConnector
from weave.connectors.local import LocalConnector
from weave.connectors.local_gpu import GpuDeviceInfo, LocalMultiGpuConnector
from weave.connectors.registry import (
    CONNECTOR_ENTRY_POINT_GROUP,
    discover_connectors,
    get_connector,
    get_connector_entry_point,
    list_connectors,
    load_connector_class,
)
from weave.connectors.slurm import SlurmConfig, SlurmConnector
from weave.connectors.ssh import SshConnector, SshTarget
from weave.connectors.supervisor import render_remote_supervisor_script
from weave.connectors.sync import (
    DEFAULT_IGNORE_SUFFIXES,
    DEFAULT_MAX_CHUNK_BYTES,
    CheckpointMirrorWorker,
    RemoteCheckpointProbe,
    RemoteFileDigest,
    pack_chunked_archive,
    probe_checkpoint_directory,
    unpack_and_verify_chunks,
)

__all__ = [
    "AGY_STRIPPED_ENV_VARS",
    "CONNECTOR_ENTRY_POINT_GROUP",
    "DEFAULT_IGNORE_SUFFIXES",
    "DEFAULT_MAX_CHUNK_BYTES",
    "CapacityQuote",
    "CapacityUnavailableError",
    "CheckpointMirrorWorker",
    "ColabConfig",
    "ColabConnector",
    "ComputeConnector",
    "ConnectorCancelledError",
    "ConnectorError",
    "GpuDeviceInfo",
    "HeartbeatStatus",
    "JobRef",
    "JobSpec",
    "JobState",
    "JobStatus",
    "LocalConnector",
    "LocalMultiGpuConnector",
    "ProcessRegistry",
    "RemoteCheckpointProbe",
    "RemoteFileDigest",
    "SlurmConfig",
    "SlurmConnector",
    "SshConnector",
    "SshTarget",
    "StageManifest",
    "SyncIntegrityError",
    "VerifiedManifest",
    "WorkerHandle",
    "WorkerPreemptedError",
    "discover_connectors",
    "get_connector",
    "get_connector_entry_point",
    "list_connectors",
    "load_connector_class",
    "pack_chunked_archive",
    "probe_checkpoint_directory",
    "render_remote_supervisor_script",
    "unpack_and_verify_chunks",
]
