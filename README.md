# sagemaker-mcp-server

A general-purpose MCP server that exposes the full breadth of SageMaker APIs (~200+ operations) to AI agents through a three-tier architecture. Unlike hardcoded tool servers, this server dynamically discovers, validates, executes, and generates code for ANY SageMaker operation by reading the botocore `service-2.json` service model at runtime. On top of this generic API layer, it provides curated multi-step workflows as agentic skills (markdown) and session history for recording, replaying, and exporting past operations.

## Prerequisites

- Python 3.9+
- AWS credentials configured (`aws configure` or environment variables)
- A SageMaker execution role ARN (for API calls)

## Installation

```bash
pip install -e ".[dev]"
```

## Running the Server

```bash
sagemaker-mcp-server
```

The server communicates over stdio using the MCP JSON-RPC protocol.

## MCP Client Configuration

### Kiro

Add to `.kiro/settings/mcp.json`:

```json
{
  "mcpServers": {
    "sagemaker": {
      "command": "sagemaker-mcp-server",
      "disabled": false,
      "autoApprove": []
    }
  }
}
```

### Claude Desktop

Add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "sagemaker": {
      "command": "sagemaker-mcp-server"
    }
  }
}
```

### Cursor

Add to `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "sagemaker": {
      "command": "sagemaker-mcp-server"
    }
  }
}
```

## Tools

The server exposes 11 tools across three tiers.

### Tier 1: Generic API Layer

| Tool | Description |
|------|-------------|
| `list_operations` | List all SageMaker API operations, optionally filtered by category (e.g., "Training", "Endpoint"). |
| `describe_operation` | Get the fully resolved input/output schema for any SageMaker operation. |
| `call_operation` | Validate parameters and execute any SageMaker API operation. Results are recorded in session history. |
| `generate_code` | Generate a standalone boto3 Python script for a single operation. |

### Tier 2: Workflow Layer

| Tool | Description |
|------|-------------|
| `list_workflows` | List all available agentic skills and workflow recipes. |
| `describe_workflow` | Get full details of a skill (markdown content) or recipe (steps and config). |
| `run_workflow` | Execute a workflow recipe step-by-step, or return agentic skill guidance for the agent to follow. |
| `generate_workflow_code` | Generate a Python script for a workflow recipe. Returns an error for agentic skills. |

### Tier 3: Session History

| Tool | Description |
|------|-------------|
| `get_session_history` | Query past operations and workflows with filters (operation name, tag, status, date range). |
| `export_session_as_workflow` | Export a sequence of session entries as a reusable agentic skill or workflow recipe. |
| `replay_session` | Re-execute a past operation or tagged session with optional parameter overrides. |

## Typical Workflow

An agent would use the tools in this order:

```
1. list_operations("Training")                    → discover available training APIs
2. describe_operation("CreateTrainingJob")         → understand required parameters
3. call_operation("CreateTrainingJob", {...})       → execute the API call
4. call_operation("DescribeTrainingJob", {...})     → check job status
5. generate_code("CreateTrainingJob", {...})        → get a standalone script
6. get_session_history(session_tag="experiment-1")  → review what you did
7. export_session_as_workflow("my-workflow", ...)   → turn it into a reusable skill
```

## Adding Agentic Skills

Drop a markdown file into `workflows/skills/` with YAML front-matter:

```markdown
---
name: my-custom-skill
description: A custom multi-step SageMaker workflow.
---

# My Custom Skill

## Steps

1. Use `call_operation("CreateTrainingJob", ...)` to start training.
2. Use `call_operation("DescribeTrainingJob", ...)` to monitor progress.
3. ...
```

The skill is available immediately via `list_workflows` and `run_workflow` without any code changes.

## Project Structure

```
sagemaker-mcp-server/
├── pyproject.toml                 # Package definition and dependencies
├── README.md                      # This file
├── src/sagemaker_mcp/
│   ├── __init__.py                # Package marker
│   ├── server.py                  # FastMCP server + 11 tool definitions
│   ├── schema_loader.py           # Reads service-2.json from botocore at runtime
│   ├── validator.py               # Validates params against service model shapes
│   ├── executor.py                # Maps operation names → boto3 methods, executes API calls
│   ├── code_generator.py          # Generates standalone boto3 Python scripts
│   ├── workflow_engine.py         # Loads agentic skills, serves workflow guidance
│   ├── session.py                 # Session recording, querying, export, and replay
│   └── models.py                  # Pydantic v2 data models for all tool I/O
├── workflows/
│   └── skills/
│       └── sft-fine-tuning.md     # Example SFT fine-tuning agentic skill
└── tests/
    └── __init__.py
```

## Zero-Maintenance SDK Upgrades

The server reads the service model from the installed botocore package at runtime. When you upgrade boto3/botocore:

- New SageMaker operations appear automatically in `list_operations`
- Updated parameters, enum values, and required fields are reflected in `describe_operation` and enforced by the validator
- No code changes needed in this server

## Running Tests

```bash
# All tests
python -m pytest sagemaker-mcp-server/tests/ -v

# Property-based tests only
python -m pytest sagemaker-mcp-server/tests/ -k "property" -v
```
