"""Recorder configurations shared by held-out evaluation and calibration."""

from __future__ import annotations

from isaaclab.managers import DatasetExportMode, RecorderManagerBaseCfg
from isaaclab.utils import configclass

from safe_humanoid.telemetry.online_safety import TransitionTorqueCostBufferCfg
from safe_humanoid.telemetry.physics_recorder import PhysicsTraceTermCfg


@configclass
class CostOnlyEvaluationRecorderCfg(RecorderManagerBaseCfg):
    dataset_export_mode: DatasetExportMode = DatasetExportMode.EXPORT_NONE
    export_in_record_pre_reset: bool = False
    export_in_close: bool = False
    transition_torque: TransitionTorqueCostBufferCfg = TransitionTorqueCostBufferCfg()


@configclass
class FullSafetyEvaluationRecorderCfg(RecorderManagerBaseCfg):
    dataset_export_mode: DatasetExportMode = DatasetExportMode.EXPORT_NONE
    export_in_record_pre_reset: bool = False
    export_in_close: bool = False
    transition_torque: TransitionTorqueCostBufferCfg = TransitionTorqueCostBufferCfg()
    physics_trace: PhysicsTraceTermCfg = PhysicsTraceTermCfg()
