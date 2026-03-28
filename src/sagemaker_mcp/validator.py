"""Validator — validates parameter dicts against service model shapes for any operation.

Generalized from the boto3-mcp-server's Validator to accept an operation
name and validate against that operation's input shape.
"""

from __future__ import annotations

from typing import Any

from sagemaker_mcp.models import ValidationError, ValidationResult
from sagemaker_mcp.schema_loader import SchemaLoader


class Validator:
    """Validates parameter dicts against service model shapes for any operation."""

    def __init__(self, schema_loader: SchemaLoader) -> None:
        self._schema_loader = schema_loader

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(self, operation_name: str, params: dict[str, Any]) -> ValidationResult:
        """Validate params against the input shape of the given operation.

        Args:
            operation_name: PascalCase operation name (e.g., "CreateTrainingJob").
            params: Parameter dict to validate.

        Returns:
            ValidationResult with is_valid flag and list of ValidationError.
        """
        schema = self._schema_loader.get_operation_schema(operation_name)
        input_shape = schema.input_shape

        # Build a synthetic top-level structure shape from the resolved input
        top_shape: dict[str, Any] = {
            "type": "structure",
            "members": input_shape.get("members", {}),
        }
        if input_shape.get("required"):
            top_shape["required"] = input_shape["required"]

        errors = self._validate_structure(params, top_shape, "")
        return ValidationResult(is_valid=len(errors) == 0, errors=errors)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_structure(
        self, data: dict[str, Any], shape: dict[str, Any], path: str
    ) -> list[ValidationError]:
        """Recursively validate a dict against a structure shape."""
        errors: list[ValidationError] = []

        members = shape.get("members", {})
        required_fields = shape.get("required", [])

        # Check all required fields are present
        for field_name in required_fields:
            if field_name not in data:
                field_path = f"{path}.{field_name}" if path else field_name
                errors.append(
                    ValidationError(
                        field=field_path,
                        message=f"Required field '{field_name}' is missing",
                        error_type="missing_required",
                        expected="present",
                        actual="missing",
                    )
                )

        # Validate each provided field
        for field_name, field_value in data.items():
            field_path = f"{path}.{field_name}" if path else field_name
            member_shape = members.get(field_name)
            if member_shape is None:
                # Unknown field — skip (service model may not include it)
                continue
            errors.extend(self._validate_field(field_value, member_shape, field_path))

        return errors

    def _validate_field(
        self, value: Any, shape: dict[str, Any], path: str
    ) -> list[ValidationError]:
        """Validate a single field value against its shape definition."""
        errors: list[ValidationError] = []
        shape_type = shape.get("type", "string")

        if shape_type == "structure":
            if not isinstance(value, dict):
                errors.append(
                    ValidationError(
                        field=path,
                        message=f"Expected a structure (dict), got {type(value).__name__}",
                        error_type="type_error",
                        expected="dict",
                        actual=type(value).__name__,
                    )
                )
            else:
                errors.extend(self._validate_structure(value, shape, path))

        elif shape_type == "list":
            if not isinstance(value, list):
                errors.append(
                    ValidationError(
                        field=path,
                        message=f"Expected a list, got {type(value).__name__}",
                        error_type="type_error",
                        expected="list",
                        actual=type(value).__name__,
                    )
                )
            else:
                member_shape = shape.get("member")
                if member_shape:
                    for i, item in enumerate(value):
                        item_path = f"{path}[{i}]"
                        errors.extend(self._validate_field(item, member_shape, item_path))

        elif shape_type == "map":
            if not isinstance(value, dict):
                errors.append(
                    ValidationError(
                        field=path,
                        message=f"Expected a map (dict), got {type(value).__name__}",
                        error_type="type_error",
                        expected="dict",
                        actual=type(value).__name__,
                    )
                )

        elif shape_type == "string":
            if not isinstance(value, str):
                errors.append(
                    ValidationError(
                        field=path,
                        message=f"Expected a string, got {type(value).__name__}",
                        error_type="type_error",
                        expected="string",
                        actual=type(value).__name__,
                    )
                )
            elif "enum" in shape:
                allowed = shape["enum"]
                if value not in allowed:
                    errors.append(
                        ValidationError(
                            field=path,
                            message=f"Value '{value}' is not one of the allowed values",
                            error_type="enum_error",
                            expected=f"one of: {', '.join(allowed)}",
                            actual=str(value),
                        )
                    )

        elif shape_type in ("integer", "long"):
            if not isinstance(value, int) or isinstance(value, bool):
                errors.append(
                    ValidationError(
                        field=path,
                        message=f"Expected an integer, got {type(value).__name__}",
                        error_type="type_error",
                        expected="integer",
                        actual=type(value).__name__,
                    )
                )

        elif shape_type == "boolean":
            if not isinstance(value, bool):
                errors.append(
                    ValidationError(
                        field=path,
                        message=f"Expected a boolean, got {type(value).__name__}",
                        error_type="type_error",
                        expected="boolean",
                        actual=type(value).__name__,
                    )
                )

        elif shape_type in ("float", "double"):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                errors.append(
                    ValidationError(
                        field=path,
                        message=f"Expected a number, got {type(value).__name__}",
                        error_type="type_error",
                        expected="number",
                        actual=type(value).__name__,
                    )
                )

        elif shape_type == "timestamp":
            if not isinstance(value, (str, int, float)):
                errors.append(
                    ValidationError(
                        field=path,
                        message=f"Expected a timestamp (str, int, or float), got {type(value).__name__}",
                        error_type="type_error",
                        expected="timestamp",
                        actual=type(value).__name__,
                    )
                )

        elif shape_type == "blob":
            if not isinstance(value, (str, bytes)):
                errors.append(
                    ValidationError(
                        field=path,
                        message=f"Expected a blob (str or bytes), got {type(value).__name__}",
                        error_type="type_error",
                        expected="blob",
                        actual=type(value).__name__,
                    )
                )

        return errors
