"""Expose the legacy API-only workflow interface."""

from .api_contracts import PolicyContext, WorkflowSpec
from .api_only import AnalystSimulator, ApiOnlyPolicy, run_api_only
from .enrichment_plan import EnrichmentStep
from .errors import WorkflowError
from .experiment import (
    AnalystCostModel,
    AnalystRate,
    ExperimentCost,
    PolicyResult,
    ReviewSpec,
    ReviewStep,
    ScriptedAnalyst,
    ScriptedResolution,
    TriageResult,
    TriageStatus,
)
from .trace import StageSpan


WorkflowStatus = TriageStatus


WorkflowCost = ExperimentCost
WorkflowResult = TriageResult


__all__ = [
    "AnalystCostModel",
    "AnalystRate",
    "AnalystSimulator",
    "ApiOnlyPolicy",
    "EnrichmentStep",
    "ExperimentCost",
    "PolicyContext",
    "PolicyResult",
    "ReviewSpec",
    "ReviewStep",
    "ScriptedAnalyst",
    "ScriptedResolution",
    "StageSpan",
    "TriageResult",
    "WorkflowCost",
    "WorkflowResult",
    "WorkflowSpec",
    "WorkflowStatus",
    "run_api_only",
]
