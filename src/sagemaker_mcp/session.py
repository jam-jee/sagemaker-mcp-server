"""Session History — recording, querying, and exporting past operations.

Provides three components:
- SessionRecorder: appends entries to a JSONL history file
- SessionQuery: reads and filters session history entries
- SessionExporter: exports session entries as agentic skills
"""

from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from sagemaker_mcp.models import (
    AgenticSkill,
    DependencyLink,
    SessionEntry,
    StepResult,
    WorkflowFormat,
)


# ---------------------------------------------------------------------------
# Default history path
# ---------------------------------------------------------------------------

_DEFAULT_HISTORY_DIR = Path.home() / ".sagemaker-mcp"
_DEFAULT_HISTORY_PATH = _DEFAULT_HISTORY_DIR / "session_history.jsonl"


# ---------------------------------------------------------------------------
# SessionRecorder
# ---------------------------------------------------------------------------


class SessionRecorder:
    """Appends session entries to the JSONL history file after each operation."""

    def __init__(self, history_path: str | Path | None = None) -> None:
        self._history_path = Path(history_path) if history_path else _DEFAULT_HISTORY_PATH
        # Create parent dirs if needed
        self._history_path.parent.mkdir(parents=True, exist_ok=True)

    def record_operation(
        self,
        operation_name: str,
        params: dict[str, Any],
        response: dict[str, Any],
        status: str,
        output_keys: dict[str, Any] | None = None,
        depends_on: list[DependencyLink] | None = None,
        session_tag: str | None = None,
    ) -> str:
        """Record a call_operation execution.

        Args:
            operation_name: PascalCase operation name.
            params: Parameters used for the call.
            response: API response dict.
            status: 'success' or 'failure'.
            output_keys: Extracted output values keyed by dot-paths.
            depends_on: Dependency links to prior entries.
            session_tag: Optional grouping tag.

        Returns:
            The entry_id (UUID) of the recorded entry.
        """
        entry_id = str(uuid.uuid4())
        # Build response summary (first 500 chars of JSON)
        response_summary = json.dumps(response, default=str)[:500] if response else None

        entry = SessionEntry(
            entry_id=entry_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            entry_type="operation",
            operation_name=operation_name,
            params=params,
            outputs=output_keys or {},
            response_summary=response_summary,
            status=status,
            depends_on=depends_on or [],
            session_tag=session_tag,
        )
        self._append_entry(entry)
        return entry_id

    def record_workflow(
        self,
        workflow_name: str,
        params: dict[str, Any],
        step_results: list[StepResult],
        status: str,
        session_tag: str | None = None,
    ) -> str:
        """Record a run_workflow execution.

        Args:
            workflow_name: Name of the workflow.
            params: User-provided parameters.
            step_results: Per-step results.
            status: Overall status.
            session_tag: Optional grouping tag.

        Returns:
            The entry_id (UUID) of the recorded entry.
        """
        entry_id = str(uuid.uuid4())
        entry = SessionEntry(
            entry_id=entry_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            entry_type="workflow",
            workflow_name=workflow_name,
            params=params,
            status=status,
            session_tag=session_tag,
            step_results=step_results,
        )
        self._append_entry(entry)
        return entry_id

    def _append_entry(self, entry: SessionEntry) -> None:
        """Write one JSON line to the history file. Handle errors gracefully."""
        try:
            with open(self._history_path, "a", encoding="utf-8") as f:
                f.write(entry.model_dump_json() + "\n")
        except Exception as exc:
            print(
                f"Warning: failed to write session entry: {exc}",
                file=sys.stderr,
            )


# ---------------------------------------------------------------------------
# SessionQuery
# ---------------------------------------------------------------------------


class SessionQuery:
    """Reads and filters session history entries."""

    def __init__(self, history_path: str | Path | None = None) -> None:
        self._history_path = Path(history_path) if history_path else _DEFAULT_HISTORY_PATH

    def get_history(
        self,
        operation_name: str | None = None,
        workflow_name: str | None = None,
        session_tag: str | None = None,
        status: str | None = None,
        since: str | None = None,
        limit: int = 50,
    ) -> list[SessionEntry]:
        """Query session history with optional filters.

        Returns entries in reverse chronological order, capped at limit.
        """
        entries = self._read_all_entries()

        # Apply filters
        if operation_name is not None:
            entries = [e for e in entries if e.operation_name == operation_name]
        if workflow_name is not None:
            entries = [e for e in entries if e.workflow_name == workflow_name]
        if session_tag is not None:
            entries = [e for e in entries if e.session_tag == session_tag]
        if status is not None:
            entries = [e for e in entries if e.status == status]
        if since is not None:
            entries = [e for e in entries if e.timestamp >= since]

        # Reverse chronological order
        entries.sort(key=lambda e: e.timestamp, reverse=True)

        # Cap at limit
        return entries[:limit]

    def get_entry(self, entry_id: str) -> SessionEntry | None:
        """Get a single entry by its UUID."""
        for entry in self._read_all_entries():
            if entry.entry_id == entry_id:
                return entry
        return None

    def get_entries_by_tag(self, session_tag: str) -> list[SessionEntry]:
        """Get all entries with a given tag in chronological order."""
        entries = [
            e for e in self._read_all_entries() if e.session_tag == session_tag
        ]
        entries.sort(key=lambda e: e.timestamp)
        return entries

    def get_entries_by_ids(self, entry_ids: list[str]) -> list[SessionEntry]:
        """Get entries by a list of UUIDs, preserving the requested order."""
        all_entries = {e.entry_id: e for e in self._read_all_entries()}
        return [all_entries[eid] for eid in entry_ids if eid in all_entries]

    def _read_all_entries(self) -> list[SessionEntry]:
        """Read all entries from the JSONL file."""
        if not self._history_path.exists():
            return []

        entries: list[SessionEntry] = []
        try:
            with open(self._history_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        entries.append(SessionEntry(**data))
                    except Exception:
                        # Skip malformed lines
                        continue
        except Exception as exc:
            print(
                f"Warning: failed to read session history: {exc}",
                file=sys.stderr,
            )
        return entries


# ---------------------------------------------------------------------------
# SessionExporter
# ---------------------------------------------------------------------------


class SessionExporter:
    """Exports session entries as agentic skills."""

    def __init__(
        self,
        query: SessionQuery,
        workflows_dir: str = "workflows",
    ) -> None:
        self._query = query
        self._workflows_dir = Path(workflows_dir)

    def export_as_skill(
        self,
        entry_ids: list[str],
        workflow_name: str,
    ) -> AgenticSkill:
        """Generate a markdown AgenticSkill from session entries.

        Converts each operation to a natural language instruction.
        Saves to workflows/skills/{workflow_name}.md.

        Args:
            entry_ids: UUIDs of session entries to include.
            workflow_name: Name for the generated skill.

        Returns:
            The generated AgenticSkill.
        """
        entries = self._query.get_entries_by_ids(entry_ids)
        if not entries:
            raise ValueError(f"No session entries found for ids: {entry_ids}")

        # Build markdown content
        lines: list[str] = []
        lines.append(f"# {workflow_name}")
        lines.append("")
        lines.append("## Steps")
        lines.append("")

        for i, entry in enumerate(entries, 1):
            if entry.entry_type == "operation" and entry.operation_name:
                lines.append(f"### {i}. {entry.operation_name}")
                lines.append(
                    f"Use `call_operation(\"{entry.operation_name}\", ...)` with parameters:"
                )
                if entry.params:
                    for key, value in entry.params.items():
                        lines.append(f"- `{key}`: `{json.dumps(value, default=str)}`")
                lines.append("")
            elif entry.entry_type == "workflow" and entry.workflow_name:
                lines.append(f"### {i}. Run workflow: {entry.workflow_name}")
                lines.append(
                    f"Use `run_workflow(\"{entry.workflow_name}\", ...)` with parameters."
                )
                lines.append("")

        content = "\n".join(lines)
        description = f"Skill generated from {len(entries)} session entries"

        skill = AgenticSkill(
            name=workflow_name,
            description=description,
            content=content,
        )

        # Save to workflows/skills/
        skills_dir = self._workflows_dir / "skills"
        skills_dir.mkdir(parents=True, exist_ok=True)
        skill_path = skills_dir / f"{workflow_name}.md"

        front_matter = yaml.dump(
            {"name": workflow_name, "description": description},
            default_flow_style=False,
        ).strip()

        skill_path.write_text(
            f"---\n{front_matter}\n---\n\n{content}\n",
            encoding="utf-8",
        )

        return skill

    def export_by_tag(
        self,
        session_tag: str,
        workflow_name: str,
        export_format: str = "skill",
    ) -> AgenticSkill:
        """Export all entries with a tag as an agentic skill.

        Args:
            session_tag: Tag to filter entries by.
            workflow_name: Name for the generated skill.
            export_format: Export format (only 'skill' supported currently).

        Returns:
            The generated AgenticSkill.
        """
        entries = self._query.get_entries_by_tag(session_tag)
        if not entries:
            raise ValueError(
                f"No session entries found with tag: {session_tag}"
            )

        entry_ids = [e.entry_id for e in entries]
        return self.export_as_skill(entry_ids, workflow_name)
