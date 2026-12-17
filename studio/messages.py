"""Shared message definitions between sim_plugin.py and viewer_plugin.py (Hari 4)."""

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class CrowdConfig(messages.Snapshot):
    """UI -> sim: parameter Force Field & skenario crowd."""

    num_humans: int = 6
    seed: int = 42
    a_rep: float = 3.0
    b_rep: float = 0.4
    sensor_noise: float = 0.03


@dataclasses.dataclass(frozen=True)
class ResetCrowdEvent(messages.Event):
    """UI -> sim: ulang episode dari awal."""


@dataclasses.dataclass(frozen=True)
class CrowdTelemetry(messages.Snapshot):
    """sim -> UI: status robot & metrik sementara."""

    sim_time: float = 0.0
    dist_goal: float = 0.0
    min_clearance: float = 0.0
    v_cmd: float = 0.0
    w_cmd: float = 0.0
    status: str = "Berjalan..."
