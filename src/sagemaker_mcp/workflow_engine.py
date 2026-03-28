"""Workflow Engine — loads agentic skills and serves workflow guidance.

Loads markdown-based agentic skills from the workflows/skills/ directory.
Skills are returned as guidance for the agent to interpret, not executed
deterministically. Optional YAML recipe support can be added later.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

from sagemaker_mcp.models import (
    AgenticSkill,
    WorkflowFormat,
    WorkflowResult,
    WorkflowSummary,
)


class WorkflowLoadError(Exception):
    """Raised when a workflow recipe or skill cannot be loaded or validated."""


class WorkflowEngine:
    """Loads and serves agentic skills from the workflows directory.

    Skills are markdown files in workflows/skills/ with YAML front-matter.
    When run_workflow is called with a skill name, the engine returns the
    markdown content for the agent to interpret.
    """

    def __init__(
        self,
        schema_loader: Any,
        executor: Any,
        workflows_dir: str = "workflows",
    ) -> None:
        self._schema_loader = schema_loader
        self._executor = executor
        self._skills: dict[str, AgenticSkill] = {}

        # Resolve workflows_dir relative to the package location or cwd
        workflows_path = Path(workflows_dir)
        if not workflows_path.is_absolute():
            # Try relative to the package's parent (project root)
            package_dir = Path(__file__).resolve().parent
            project_root = package_dir.parent.parent  # src/sagemaker_mcp -> src -> project root
            candidate = project_root / workflows_dir
            if candidate.is_dir():
                self._workflows_dir = candidate
            else:
                # Fall back to cwd
                self._workflows_dir = Path.cwd() / workflows_dir
        else:
            self._workflows_dir = workflows_path

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_workflows(self) -> None:
        """Scan workflows/skills/ for .md files and load each as an AgenticSkill."""
        skills_dir = self._workflows_dir / "skills"
        if not skills_dir.is_dir():
            return

        for md_file in sorted(skills_dir.glob("*.md")):
            try:
                skill = self._load_skill(md_file)
                self._skills[skill.name] = skill
            except Exception as exc:
                print(f"Warning: failed to load skill {md_file}: {exc}", file=sys.stderr)

    def list_workflows(self) -> list[WorkflowSummary]:
        """Return all loaded skills as WorkflowSummary items."""
        return [
            WorkflowSummary(
                name=skill.name,
                description=skill.description,
                format=WorkflowFormat.SKILL,
            )
            for skill in self._skills.values()
        ]

    def describe_workflow(self, name: str) -> AgenticSkill:
        """Return the AgenticSkill with full markdown content.

        Raises:
            WorkflowLoadError: If the workflow name is not found.
        """
        if name in self._skills:
            return self._skills[name]

        available = sorted(self._skills.keys())
        raise WorkflowLoadError(
            f"Workflow '{name}' not found. Available workflows: {available}"
        )

    def execute_workflow(
        self,
        name: str,
        params: dict[str, Any],
        session_tag: str | None = None,
    ) -> WorkflowResult:
        """For skills, return the markdown content as guidance.

        Args:
            name: Workflow name.
            params: User-provided parameters (unused for skills).
            session_tag: Optional tag for session history grouping.

        Returns:
            WorkflowResult with skill_content set and empty step_results.

        Raises:
            WorkflowLoadError: If the workflow name is not found.
        """
        skill = self.describe_workflow(name)
        return WorkflowResult(
            workflow_name=name,
            status="skill_guidance",
            skill_content=skill.content,
            step_results=[],
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_skill(self, path: Path) -> AgenticSkill:
        """Parse a markdown file with YAML front-matter into an AgenticSkill.

        Expected format:
            ---
            name: skill-name
            description: A short description.
            ---
            # Markdown body here...

        Args:
            path: Path to the .md file.

        Returns:
            AgenticSkill with name, description, and content from the file.

        Raises:
            WorkflowLoadError: If the file cannot be parsed.
        """
        text = path.read_text(encoding="utf-8")

        # Split YAML front-matter from markdown body
        if not text.startswith("---"):
            raise WorkflowLoadError(
                f"Skill file {path.name} missing YAML front-matter (must start with '---')"
            )

        # Find the closing --- delimiter
        end_idx = text.index("---", 3)
        front_matter_str = text[3:end_idx].strip()
        content = text[end_idx + 3:].strip()

        # Parse YAML front-matter
        front_matter = yaml.safe_load(front_matter_str)
        if not isinstance(front_matter, dict):
            raise WorkflowLoadError(
                f"Skill file {path.name} has invalid YAML front-matter"
            )

        name = front_matter.get("name")
        description = front_matter.get("description", "")

        if not name:
            raise WorkflowLoadError(
                f"Skill file {path.name} missing 'name' in front-matter"
            )

        return AgenticSkill(
            name=name,
            description=description,
            content=content,
        )
