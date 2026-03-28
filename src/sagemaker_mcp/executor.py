"""Operation Executor — executes any SageMaker API operation via boto3.

Maps PascalCase operation names to snake_case boto3 client methods,
validates parameters, and handles API errors uniformly.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from botocore.exceptions import ClientError

from sagemaker_mcp.models import OperationResult
from sagemaker_mcp.schema_loader import SchemaLoader
from sagemaker_mcp.validator import Validator


class OperationExecutor:
    """Executes any SageMaker API operation via boto3."""

    def __init__(
        self,
        schema_loader: SchemaLoader,
        validator: Validator,
        sagemaker_client: Any | None = None,
    ) -> None:
        self._schema_loader = schema_loader
        self._validator = validator
        self._sagemaker_client = sagemaker_client

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(
        self,
        operation_name: str,
        params: dict[str, Any],
        skip_validation: bool = False,
    ) -> OperationResult:
        """Validate and execute a SageMaker API operation.

        Args:
            operation_name: PascalCase operation name.
            params: Parameter dict for the API call.
            skip_validation: If True, skip parameter validation.

        Returns:
            OperationResult with status, response data, or error details.
        """
        # Check operation exists
        if not self._schema_loader.operation_exists(operation_name):
            similar = self._schema_loader.get_similar_operations(operation_name)
            suggestions = f" Did you mean: {', '.join(similar)}?" if similar else ""
            return OperationResult(
                status="execution_error",
                error_message=f"Operation '{operation_name}' not found.{suggestions}",
            )

        # Validate params unless skipped
        if not skip_validation:
            result = self._validator.validate(operation_name, params)
            if not result.is_valid:
                return OperationResult(
                    status="validation_error",
                    errors=result.errors,
                )

        # Map operation name to boto3 method
        method_name = self._schema_loader.get_boto3_method_name(operation_name)
        client = self._get_client()

        try:
            boto3_method = getattr(client, method_name)
        except AttributeError:
            return OperationResult(
                status="execution_error",
                error_message=f"boto3 SageMaker client has no method '{method_name}'.",
            )

        # Execute the API call
        try:
            response = boto3_method(**params)
            serialized = self._serialize_response(response)
            return OperationResult(status="success", response=serialized)
        except ClientError as exc:
            error_response = exc.response.get("Error", {})
            return OperationResult(
                status="execution_error",
                error_code=error_response.get("Code", "Unknown"),
                error_message=error_response.get("Message", str(exc)),
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_client(self) -> Any:
        """Lazy-initialize the boto3 SageMaker client."""
        if self._sagemaker_client is None:
            import boto3

            self._sagemaker_client = boto3.client("sagemaker")
        return self._sagemaker_client

    def _serialize_response(self, response: dict[str, Any]) -> dict[str, Any]:
        """Convert datetime objects to ISO strings and strip ResponseMetadata."""
        return self._serialize_value(
            {k: v for k, v in response.items() if k != "ResponseMetadata"}
        )

    def _serialize_value(self, value: Any) -> Any:
        """Recursively serialize a value, converting datetimes to ISO strings."""
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, dict):
            return {k: self._serialize_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._serialize_value(item) for item in value]
        return value
