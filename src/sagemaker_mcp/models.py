"""Pydantic v2 data models for all tool I/O across the three-tier architecture."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Tier 1 Models — Generic API Layer
# ---------------------------------------------------------------------------


class OperationSummary(BaseModel):
    """Summary of a SageMaker API operation for list_operations."""

    name: str = Field(..., description="PascalCase operation name")
    description: Optional[str] = Field(default=None, description="Operation documentation")
    input_shape: str = Field(..., description="Name of the input shape")
    output_shape: str = Field(..., description="Name of the output shape")


class OperationSchema(BaseModel):
    """Full resolved schema for a SageMaker operation."""

    name: str
    input_shape: dict[str, Any] = Field(..., description="Fully resolved input shape")
    output_shape: dict[str, Any] = Field(..., description="Fully resolved output shape")
    documentation: Optional[str] = None
    boto3_method: str = Field(..., description="snake_case boto3 client method name")


class ValidationError(BaseModel):
    """A single validation error."""

    field: str = Field(..., description="Dot-separated field path")
    message: str = Field(..., description="Human-readable error message")
    error_type: str = Field(
        ...,
        description="'missing_required', 'type_error', 'enum_error'",
    )
    expected: Optional[str] = None
    actual: Optional[str] = None


class ValidationResult(BaseModel):
    """Result of parameter validation."""

    is_valid: bool
    errors: list[ValidationError] = Field(default_factory=list)


class OperationResult(BaseModel):
    """Result of executing a SageMaker API operation."""

    status: str = Field(..., description="'success', 'validation_error', 'execution_error'")
    response: Optional[dict[str, Any]] = None
    errors: list[ValidationError] = Field(default_factory=list)
    error_code: Optional[str] = None
    error_message: Optional[str] = None


# ---------------------------------------------------------------------------
# Tier 2 Models — Workflow Layer
# ---------------------------------------------------------------------------


class WorkflowFormat(str, Enum):
    """Format type for workflows."""

    RECIPE = "recipe"
    SKILL = "skill"


class PollUntilConfig(BaseModel):
    """Polling configuration for a workflow step."""

    field: str = Field(..., description="Dot-path to the response field to monitor")
    terminal_values: list[str] = Field(..., description="Values that indicate completion")
    interval: int = Field(default=30, description="Seconds between polls")
    timeout: int = Field(default=3600, description="Max seconds to poll")


class WorkflowStep(BaseModel):
    """A single step in a workflow recipe."""

    name: str = Field(..., description="Unique step identifier within the workflow")
    operation: str = Field(..., description="SageMaker API operation name (PascalCase)")
    params_template: Optional[dict[str, Any]] = Field(
        default=None,
        description="Parameter template with {{step.output_key}} placeholders",
    )
    defaults: Optional[dict[str, Any]] = Field(
        default=None, description="Default parameter values (deep-merged)"
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Step names this step depends on",
    )
    output_keys: list[str] = Field(
        default_factory=list,
        description="Dot-paths to extract from the response",
    )
    poll_until: Optional[PollUntilConfig] = None


class WorkflowRecipe(BaseModel):
    """A deterministic multi-step workflow recipe."""

    name: str
    description: str
    steps: list[WorkflowStep]
    format: WorkflowFormat = WorkflowFormat.RECIPE


class AgenticSkill(BaseModel):
    """A markdown-based agentic skill for agent-guided workflows."""

    name: str
    description: str
    content: str = Field(..., description="Full markdown body")
    format: WorkflowFormat = WorkflowFormat.SKILL


class WorkflowSummary(BaseModel):
    """Summary for list_workflows."""

    name: str
    description: str
    format: WorkflowFormat


class StepResult(BaseModel):
    """Result of executing a single workflow step."""

    step_name: str
    status: str = Field(..., description="'completed', 'failed', 'skipped'")
    outputs: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class WorkflowResult(BaseModel):
    """Result of executing a complete workflow."""

    workflow_name: str
    status: str = Field(..., description="'completed', 'partial', 'failed'")
    step_results: list[StepResult] = Field(default_factory=list)
    skill_content: Optional[str] = None


# ---------------------------------------------------------------------------
# Tier 3 Models — Session History Layer
# ---------------------------------------------------------------------------


class DependencyLink(BaseModel):
    """Records how one session entry depends on a prior entry's output."""

    source_entry_id: str = Field(
        ..., description="UUID of the entry whose output was consumed"
    )
    field_used: str = Field(
        ..., description="Dot-path of the output field consumed"
    )
    injected_as: str = Field(
        ..., description="Dot-path where the value was injected in params"
    )


class SessionEntry(BaseModel):
    """A single record in the session history JSONL file."""

    entry_id: str = Field(..., description="UUID for this entry")
    timestamp: str = Field(..., description="ISO-format timestamp")
    entry_type: str = Field(..., description="'operation' or 'workflow'")
    operation_name: Optional[str] = None
    workflow_name: Optional[str] = None
    params: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(
        default_factory=dict,
        description="Extracted output values keyed by dot-paths",
    )
    response_summary: Optional[str] = Field(
        default=None, description="First 500 chars or key fields of the response"
    )
    status: str = Field(..., description="'success' or 'failure'")
    depends_on: list[DependencyLink] = Field(default_factory=list)
    session_tag: Optional[str] = None
    step_results: Optional[list[StepResult]] = Field(
        default=None, description="Per-step results for workflow entries"
    )
    replay_of: Optional[str] = Field(
        default=None, description="entry_id of the original entry being replayed"
    )
