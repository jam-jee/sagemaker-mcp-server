"""SageMaker MCP Server — exposes all SageMaker APIs via a three-tier architecture.

Tier 1: Generic API layer (service-model-driven discovery, validation, execution, code gen)
Tier 2: Workflow layer (agentic skills + optional YAML recipes)
Tier 3: Session history (recording, querying, replay, export)
"""

import logging
import sys

# Redirect SDK logging to stderr BEFORE importing any boto3/botocore modules.
# The SDK logs INFO messages to stdout on import, which corrupts the MCP
# JSON-RPC transport.
logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
for _name in ("sagemaker", "botocore", "boto3", "urllib3"):
    _logger = logging.getLogger(_name)
    _logger.setLevel(logging.WARNING)
    _logger.handlers = [logging.StreamHandler(sys.stderr)]

import copy
from typing import Any

from mcp.server.fastmcp import FastMCP

from sagemaker_mcp.code_generator import CodeGenerator
from sagemaker_mcp.schema_loader import SchemaLoader
from sagemaker_mcp.session import SessionExporter, SessionQuery, SessionRecorder
from sagemaker_mcp.validator import Validator
from sagemaker_mcp.workflow_engine import WorkflowEngine

# ---------------------------------------------------------------------------
# FastMCP instance
# ---------------------------------------------------------------------------

mcp = FastMCP("sagemaker-mcp-server")

# ---------------------------------------------------------------------------
# Eagerly-initialised service objects (no AWS credentials needed)
# ---------------------------------------------------------------------------

_schema_loader = SchemaLoader()
_validator = Validator(_schema_loader)
_code_generator = CodeGenerator(_schema_loader)
_workflow_engine = WorkflowEngine(_schema_loader, None)
_workflow_engine.load_workflows()
_session_recorder = SessionRecorder()
_session_query = SessionQuery()
_session_exporter = SessionExporter(_session_query)

# ---------------------------------------------------------------------------
# Lazy-initialised service objects (need a boto3 SageMaker client)
# ---------------------------------------------------------------------------

_executor = None


def _get_executor():
    """Lazy-initialize the OperationExecutor (requires AWS credentials)."""
    global _executor
    if _executor is None:
        import boto3

        from sagemaker_mcp.executor import OperationExecutor

        _executor = OperationExecutor(
            _schema_loader, _validator, boto3.client("sagemaker")
        )
        _workflow_engine._executor = _executor
    return _executor


# ---------------------------------------------------------------------------
# Tier 1: Generic API Layer
# ---------------------------------------------------------------------------


@mcp.tool()
def list_operations(category: str | None = None) -> dict:
    """List all SageMaker API operations, optionally filtered by category.

    Args:
        category: Optional filter string. Matches against operation names
                  and documentation (case-insensitive substring match).

    Returns:
        Dict with 'operations' key containing list of operation summaries.
    """
    try:
        ops = _schema_loader.get_operations(filter=category)
        return {"operations": [op.model_dump() for op in ops]}
    except Exception as exc:
        return {"error": str(exc), "error_type": type(exc).__name__}


@mcp.tool()
def describe_operation(operation_name: str) -> dict:
    """Get the full input/output schema for a SageMaker operation.

    Args:
        operation_name: PascalCase operation name (e.g., "CreateTrainingJob").

    Returns:
        Fully resolved schema with input_shape, output_shape, and docs.
    """
    try:
        schema = _schema_loader.get_operation_schema(operation_name)
        return schema.model_dump()
    except Exception as exc:
        return {"error": str(exc), "error_type": type(exc).__name__}


@mcp.tool()
def call_operation(
    operation_name: str, params: dict, session_tag: str | None = None
) -> dict:
    """Validate and execute any SageMaker API operation.

    Args:
        operation_name: PascalCase operation name.
        params: Parameter dict for the API call.
        session_tag: Optional tag for session history grouping.

    Returns:
        Operation result with status, response data, or error details.
    """
    try:
        executor = _get_executor()
        result = executor.execute(operation_name, params)
        # Record in session history
        _session_recorder.record_operation(
            operation_name=operation_name,
            params=params,
            response=result.response or {},
            status="success" if result.status == "success" else "failure",
            session_tag=session_tag,
        )
        return result.model_dump()
    except Exception as exc:
        return {"error": str(exc), "error_type": type(exc).__name__}


@mcp.tool()
def generate_code(operation_name: str, params: dict) -> dict:
    """Generate a standalone boto3 Python script for a single operation.

    Args:
        operation_name: PascalCase operation name.
        params: Parameter dict for the API call.

    Returns:
        Dict with 'script' key containing the generated Python code.
    """
    try:
        script = _code_generator.generate_operation_code(operation_name, params)
        return {"script": script}
    except Exception as exc:
        return {"error": str(exc), "error_type": type(exc).__name__}


# ---------------------------------------------------------------------------
# Tier 2: Workflow Layer
# ---------------------------------------------------------------------------


@mcp.tool()
def list_workflows() -> dict:
    """List all available workflow recipes and agentic skills.

    Returns:
        Dict with 'workflows' key containing list of workflow summaries.
    """
    try:
        workflows = _workflow_engine.list_workflows()
        return {"workflows": [w.model_dump() for w in workflows]}
    except Exception as exc:
        return {"error": str(exc), "error_type": type(exc).__name__}


@mcp.tool()
def describe_workflow(workflow_name: str) -> dict:
    """Get full details of a workflow recipe or agentic skill.

    Args:
        workflow_name: Name of the workflow to describe.

    Returns:
        Full workflow details including content for skills or steps for recipes.
    """
    try:
        workflow = _workflow_engine.describe_workflow(workflow_name)
        return workflow.model_dump()
    except Exception as exc:
        return {"error": str(exc), "error_type": type(exc).__name__}


@mcp.tool()
def run_workflow(
    workflow_name: str, params: dict, session_tag: str | None = None
) -> dict:
    """Execute a workflow recipe or return agentic skill guidance.

    Args:
        workflow_name: Name of the workflow to execute.
        params: User-provided parameters.
        session_tag: Optional tag for session history grouping.

    Returns:
        Workflow result with per-step status or skill content.
    """
    try:
        result = _workflow_engine.execute_workflow(
            workflow_name, params, session_tag=session_tag
        )
        # Record in session history
        _session_recorder.record_workflow(
            workflow_name=workflow_name,
            params=params,
            step_results=result.step_results,
            status=result.status,
            session_tag=session_tag,
        )
        return result.model_dump()
    except Exception as exc:
        return {"error": str(exc), "error_type": type(exc).__name__}


@mcp.tool()
def generate_workflow_code(workflow_name: str, params: dict) -> dict:
    """Generate a Python script for a complete workflow recipe.

    For agentic skills, returns an error — code generation is only
    supported for deterministic YAML recipes.

    Args:
        workflow_name: Name of the workflow.
        params: User-provided parameters.

    Returns:
        Dict with 'script' key or error dict for skills.
    """
    try:
        workflow = _workflow_engine.describe_workflow(workflow_name)
        # Skills don't support code generation
        if hasattr(workflow, "content"):
            return {
                "error": (
                    f"Code generation is not supported for agentic skills. "
                    f"'{workflow_name}' is a skill — use run_workflow to get "
                    f"guidance, then call Tier 1 tools directly."
                ),
                "error_type": "UnsupportedOperation",
            }
        # Recipe code generation (future)
        return {
            "error": "Workflow recipe code generation is not yet implemented.",
            "error_type": "NotImplementedError",
        }
    except Exception as exc:
        return {"error": str(exc), "error_type": type(exc).__name__}


# ---------------------------------------------------------------------------
# Tier 3: Session History
# ---------------------------------------------------------------------------


@mcp.tool()
def get_session_history(
    operation_name: str | None = None,
    workflow_name: str | None = None,
    session_tag: str | None = None,
    status: str | None = None,
    since: str | None = None,
    limit: int = 50,
) -> dict:
    """Query past operation and workflow executions.

    Args:
        operation_name: Filter by operation name.
        workflow_name: Filter by workflow name.
        session_tag: Filter by session tag.
        status: Filter by status ('success' or 'failure').
        since: ISO datetime string — return only entries after this time.
        limit: Maximum number of entries to return (default 50).

    Returns:
        Dict with 'entries' key containing list of session entries.
    """
    try:
        entries = _session_query.get_history(
            operation_name=operation_name,
            workflow_name=workflow_name,
            session_tag=session_tag,
            status=status,
            since=since,
            limit=limit,
        )
        return {"entries": [e.model_dump() for e in entries]}
    except Exception as exc:
        return {"error": str(exc), "error_type": type(exc).__name__}


@mcp.tool()
def export_session_as_workflow(
    workflow_name: str,
    entry_ids: list[str] | None = None,
    session_tag: str | None = None,
    export_format: str = "skill",
) -> dict:
    """Export session entries as a reusable workflow recipe or skill.

    Args:
        workflow_name: Name for the generated workflow.
        entry_ids: UUIDs of specific session entries to export.
        session_tag: Export all entries with this tag.
        export_format: 'skill' (default) or 'recipe'.

    Returns:
        The exported workflow definition.
    """
    try:
        if entry_ids:
            result = _session_exporter.export_as_skill(entry_ids, workflow_name)
        elif session_tag:
            result = _session_exporter.export_by_tag(
                session_tag, workflow_name, export_format=export_format
            )
        else:
            return {
                "error": "Either entry_ids or session_tag must be provided.",
                "error_type": "ValueError",
            }
        return result.model_dump()
    except Exception as exc:
        return {"error": str(exc), "error_type": type(exc).__name__}


@mcp.tool()
def replay_session(
    entry_id: str | None = None,
    session_tag: str | None = None,
    parameter_overrides: dict | None = None,
) -> dict:
    """Re-execute a past operation or session with optional parameter overrides.

    Args:
        entry_id: UUID of a single session entry to replay.
        session_tag: Replay all entries with this tag in chronological order.
        parameter_overrides: Dict of parameter overrides (deep-merged, overrides win).

    Returns:
        Result of the replayed operation(s).
    """
    try:
        if entry_id:
            return _replay_single_entry(entry_id, parameter_overrides)
        elif session_tag:
            return _replay_by_tag(session_tag, parameter_overrides)
        else:
            return {
                "error": "Either entry_id or session_tag must be provided.",
                "error_type": "ValueError",
            }
    except Exception as exc:
        return {"error": str(exc), "error_type": type(exc).__name__}


# ---------------------------------------------------------------------------
# Replay helpers
# ---------------------------------------------------------------------------


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge two dicts. Override values take precedence."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _replay_single_entry(
    entry_id: str, parameter_overrides: dict | None = None
) -> dict:
    """Replay a single session entry."""
    entry = _session_query.get_entry(entry_id)
    if entry is None:
        return {
            "error": f"Session entry '{entry_id}' not found.",
            "error_type": "ValueError",
        }

    # Deep-merge overrides with original params
    params = entry.params
    if parameter_overrides:
        params = _deep_merge(params, parameter_overrides)

    if entry.entry_type == "operation" and entry.operation_name:
        executor = _get_executor()
        result = executor.execute(entry.operation_name, params)
        # Record the replay
        _session_recorder.record_operation(
            operation_name=entry.operation_name,
            params=params,
            response=result.response or {},
            status="success" if result.status == "success" else "failure",
            session_tag=entry.session_tag,
        )
        return result.model_dump()
    elif entry.entry_type == "workflow" and entry.workflow_name:
        wf_result = _workflow_engine.execute_workflow(
            entry.workflow_name, params, session_tag=entry.session_tag
        )
        _session_recorder.record_workflow(
            workflow_name=entry.workflow_name,
            params=params,
            step_results=wf_result.step_results,
            status=wf_result.status,
            session_tag=entry.session_tag,
        )
        return wf_result.model_dump()
    else:
        return {
            "error": f"Cannot replay entry of type '{entry.entry_type}'.",
            "error_type": "ValueError",
        }


def _replay_by_tag(
    session_tag: str, parameter_overrides: dict | None = None
) -> dict:
    """Replay all entries with a given session tag in chronological order."""
    entries = _session_query.get_entries_by_tag(session_tag)
    if not entries:
        return {
            "error": f"No session entries found with tag '{session_tag}'.",
            "error_type": "ValueError",
        }

    results = []
    for entry in entries:
        result = _replay_single_entry(entry.entry_id, parameter_overrides)
        results.append(result)

    return {"replayed_entries": len(results), "results": results}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the MCP server."""
    mcp.run()


if __name__ == "__main__":
    main()
