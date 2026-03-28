"""Schema Loader — reads and resolves shapes for ANY SageMaker operation from botocore's service-2.json.

Generalized from the boto3-mcp-server's SchemaLoader to work with all
SageMaker operations, not just CreateTrainingJob.
"""

from __future__ import annotations

import difflib
import re
from typing import Any

from sagemaker_mcp.models import OperationSchema, OperationSummary


class SchemaLoadError(Exception):
    """Raised when the botocore service model cannot be found or parsed."""


class SchemaLoader:
    """Loads and caches the SageMaker service model from botocore's service-2.json.

    Provides discovery, schema resolution, and utility methods for ANY
    SageMaker operation defined in the service model.
    """

    def __init__(self) -> None:
        self._service_model: dict[str, Any] | None = None
        self._resolved_cache: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_operations(self, filter: str | None = None) -> list[OperationSummary]:
        """Return all operations defined in the service model.

        Args:
            filter: Optional filter string. Matches against operation names
                    and documentation strings (case-insensitive substring match).

        Returns:
            List of OperationSummary with name, input_shape, output_shape, docs.
        """
        model = self._load_service_model()
        operations = model.get("operations", {})
        results: list[OperationSummary] = []

        for op_name, op_def in operations.items():
            doc = op_def.get("documentation")
            input_shape = op_def.get("input", {}).get("shape", "")
            output_shape = op_def.get("output", {}).get("shape", "")

            if filter is not None:
                filter_lower = filter.lower()
                name_match = filter_lower in op_name.lower()
                doc_match = doc is not None and filter_lower in doc.lower()
                if not (name_match or doc_match):
                    continue

            results.append(
                OperationSummary(
                    name=op_name,
                    description=doc,
                    input_shape=input_shape,
                    output_shape=output_shape,
                )
            )

        return results

    def get_operation_schema(self, operation_name: str) -> OperationSchema:
        """Return the fully resolved input and output shapes for an operation.

        Args:
            operation_name: PascalCase operation name (e.g., "CreateTrainingJob").

        Returns:
            OperationSchema with resolved input_shape, output_shape, and docs.

        Raises:
            SchemaLoadError: If the operation name is not found, with suggestions.
        """
        model = self._load_service_model()
        operations = model.get("operations", {})
        op_def = operations.get(operation_name)

        if op_def is None:
            similar = self.get_similar_operations(operation_name)
            suggestions = f" Did you mean: {', '.join(similar)}?" if similar else ""
            raise SchemaLoadError(
                f"Operation '{operation_name}' not found in the SageMaker service model.{suggestions}"
            )

        input_shape_name = op_def.get("input", {}).get("shape", "")
        output_shape_name = op_def.get("output", {}).get("shape", "")

        resolved_input = self._resolve_shape(input_shape_name, set()) if input_shape_name else {}
        resolved_output = self._resolve_shape(output_shape_name, set()) if output_shape_name else {}

        return OperationSchema(
            name=operation_name,
            input_shape=resolved_input,
            output_shape=resolved_output,
            documentation=op_def.get("documentation"),
            boto3_method=self.get_boto3_method_name(operation_name),
        )

    def operation_exists(self, operation_name: str) -> bool:
        """Check if an operation exists in the service model."""
        model = self._load_service_model()
        return operation_name in model.get("operations", {})

    def get_similar_operations(self, name: str, max_results: int = 5) -> list[str]:
        """Return operation names similar to the given name (for error suggestions).

        Uses ``difflib.get_close_matches()`` for fuzzy matching.
        """
        model = self._load_service_model()
        all_names = list(model.get("operations", {}).keys())
        return difflib.get_close_matches(name, all_names, n=max_results, cutoff=0.4)

    def get_boto3_method_name(self, operation_name: str) -> str:
        """Convert PascalCase operation name to snake_case boto3 method name.

        E.g., ``'CreateTrainingJob'`` → ``'create_training_job'``
        """
        return re.sub(r"(?<!^)(?=[A-Z])", "_", operation_name).lower()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_service_model(self) -> dict[str, Any]:
        """Locate and parse service-2.json from the installed botocore package.

        Uses ``botocore.loaders.Loader().load_service_model('sagemaker', 'service-2')``.
        Raises :class:`SchemaLoadError` if the file cannot be found or parsed.
        """
        if self._service_model is not None:
            return self._service_model

        try:
            from botocore.loaders import Loader

            loader = Loader()
            self._service_model = loader.load_service_model("sagemaker", "service-2")
        except Exception as exc:
            raise SchemaLoadError(
                f"Failed to load SageMaker service model from botocore: {exc}"
            ) from exc

        return self._service_model

    def _resolve_shape(self, shape_name: str, visited: set[str]) -> dict[str, Any]:
        """Recursively resolve a shape reference into a fully expanded dict.

        Handles structure, list, map, string (with enum), integer, boolean,
        long, float, double, timestamp, blob.  Uses *visited* to detect and
        break circular references.
        """
        # Break circular references
        if shape_name in visited:
            return {"type": "circular_ref", "shape_name": shape_name}

        # Return from cache when available
        if shape_name in self._resolved_cache:
            return self._resolved_cache[shape_name]

        model = self._load_service_model()
        shapes = model.get("shapes", {})
        shape_def = shapes.get(shape_name)
        if shape_def is None:
            return {"type": "unknown", "shape_name": shape_name}

        visited = visited | {shape_name}  # immutable copy so siblings don't interfere

        shape_type = shape_def.get("type", "string")
        result: dict[str, Any] = {"type": shape_type}

        # Copy optional metadata when present
        for key in ("documentation", "min", "max", "pattern"):
            if key in shape_def:
                result[key] = shape_def[key]

        if shape_type == "structure":
            members: dict[str, Any] = {}
            for member_name, member_ref in shape_def.get("members", {}).items():
                member_shape_name = member_ref["shape"]
                resolved_member = self._resolve_shape(member_shape_name, visited)
                # Carry over member-level documentation if present
                if "documentation" in member_ref and "documentation" not in resolved_member:
                    resolved_member = {
                        **resolved_member,
                        "documentation": member_ref["documentation"],
                    }
                members[member_name] = resolved_member
            result["members"] = members
            req = shape_def.get("required")
            if req:
                result["required"] = list(req)

        elif shape_type == "list":
            member_ref = shape_def.get("member", {})
            member_shape_name = member_ref.get("shape", "")
            if member_shape_name:
                result["member"] = self._resolve_shape(member_shape_name, visited)

        elif shape_type == "map":
            key_ref = shape_def.get("key", {})
            value_ref = shape_def.get("value", {})
            if key_ref.get("shape"):
                result["key"] = self._resolve_shape(key_ref["shape"], visited)
            if value_ref.get("shape"):
                result["value"] = self._resolve_shape(value_ref["shape"], visited)

        elif shape_type == "string":
            if "enum" in shape_def:
                result["enum"] = list(shape_def["enum"])

        # For integer, boolean, long, float, double, timestamp, blob — the
        # type key plus optional min/max/pattern (already copied above) is
        # sufficient.

        self._resolved_cache[shape_name] = result
        return result
