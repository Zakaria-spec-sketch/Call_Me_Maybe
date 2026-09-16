# ABOUTME: Pydantic data models describing the input/output schema of the project.
# ABOUTME: Covers function definitions, prompts and the resulting function calls.

from __future__ import annotations

from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field, ConfigDict


class ParameterSpec(BaseModel):
    """Type specification of a single function parameter."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["number", "integer", "string", "boolean"] = Field(
        ..., description="JSON-schema-like type of the parameter."
    )


class ReturnSpec(BaseModel):
    """Type specification of a function's return value."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["number", "integer", "string", "boolean"] = Field(
        ..., description="JSON-schema-like type of the return value."
    )


class FunctionDefinition(BaseModel):
    """A single callable function as declared in functions_definition.json."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, description="Unique function identifier.")
    description: str = Field(..., description="Human readable description of the function.")
    parameters: Dict[str, ParameterSpec] = Field(
        default_factory=dict, description="Mapping of parameter name to its type spec."
    )
    returns: ReturnSpec = Field(..., description="Type of the value returned by the function.")


class PromptEntry(BaseModel):
    """A single natural language request as declared in function_calling_tests.json."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1, description="Natural language request.")


class FunctionCallResult(BaseModel):
    """A resolved function call: which function, with which arguments."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., description="The original natural-language request.")
    name: str = Field(..., description="The name of the function to call.")
    parameters: Dict[str, Any] = Field(
        default_factory=dict, description="Required arguments with correct types."
    )


class FunctionDefinitions(BaseModel):
    """Root wrapper allowing convenient (de)serialization of a list of functions."""

    model_config = ConfigDict(extra="forbid")

    functions: List[FunctionDefinition] = Field(default_factory=list)
