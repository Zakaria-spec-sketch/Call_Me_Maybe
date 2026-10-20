# ABOUTME: Command line entry point for the function-calling project.
# ABOUTME: Reads prompts and function definitions, runs constrained decoding, writes results.

from __future__ import annotations
import time
import argparse
import json
import sys
from pathlib import Path
from typing import List, TYPE_CHECKING

from pydantic import ValidationError

from .function_calling import FunctionCaller, FunctionCallingError
from .models import FunctionCallResult, FunctionDefinition, PromptEntry

if TYPE_CHECKING:
    from llm_sdk.llm_sdk import Small_LLM_Model

DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"
DEFAULT_FUNCTIONS_FILE = Path("data/input/functions_definition.json")
DEFAULT_INPUT_FILE = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT_FILE = Path("data/output/function_calling_results.json")


def parse_args(argv: List[str]) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate natural language prompts into structured function calls.",
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=DEFAULT_FUNCTIONS_FILE,
        help="Path to the JSON file describing the available functions.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_FILE,
        help="Path to the JSON file containing the natural language prompts.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="Path to the JSON file the results will be written to.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Hugging Face model identifier to load (defaults to Qwen/Qwen3-0.6B).",
    )
    return parser.parse_args(argv)


def load_json_file(path: Path) -> object:
    """Read and parse a JSON file, raising a clear error on any failure."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise SystemExit(f"Error: input file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Error: invalid JSON in {path}: {exc}") from exc
    except OSError as exc:
        raise SystemExit(f"Error: could not read {path}: {exc}") from exc


def load_function_definitions(path: Path) -> List[FunctionDefinition]:
    """Load and validate the list of callable functions."""
    raw = load_json_file(path)
    if not isinstance(raw, list):
        raise SystemExit(f"Error: {path} must contain a JSON array of function definitions.")
    try:
        return [FunctionDefinition.model_validate(item) for item in raw]
    except ValidationError as exc:
        raise SystemExit(f"Error: invalid function definition in {path}:\n{exc}")


def load_prompts(path: Path) -> List[PromptEntry]:
    """Load and validate the list of natural language prompts."""
    raw = load_json_file(path)
    if not isinstance(raw, list):
        raise SystemExit(f"Error: {path} must contain a JSON array of prompts.")
    try:
        return [PromptEntry.model_validate(item) for item in raw]
    except ValidationError as exc:
        raise SystemExit(f"Error: invalid prompt entry in {path}:\n{exc}")


def write_results(path: Path, results: List[FunctionCallResult]) -> None:
    """Serialize results to disk as a pretty-printed JSON array."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [result.model_dump() for result in results]
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    except OSError as exc:
        raise SystemExit(f"Error: could not write output file {path}: {exc}") from exc


def load_model(model_name: str) -> "Small_LLM_Model":
    """Load the LLM SDK model, converting any failure into a clear error message."""
    try:
        from llm_sdk.llm_sdk import Small_LLM_Model
    except ImportError as exc:
        raise SystemExit(
            "Error: the llm_sdk package could not be imported. "
            "Make sure it is available next to the src/ directory and that "
            "dependencies were installed (see README.md)."
        ) from exc

    try:
        return Small_LLM_Model(model_name)
    except Exception as exc:  # noqa: BLE001 - surfaces any loading failure to the user
        raise SystemExit(f"Error: could not load model '{model_name}': {exc}") from exc


def main(argv: List[str] | None = None) -> int:
    """Run the full function-calling pipeline end to end."""
    args = parse_args(sys.argv[1:] if argv is None else argv)

    functions = load_function_definitions(args.functions_definition)
    prompts = load_prompts(args.input)

    if not functions:
        raise SystemExit(f"Error: {args.functions_definition} contains no function definitions.")
    if not prompts:
        print(f"Warning: {args.input} contains no prompts. Writing an empty result file.")

    model = load_model(args.model)
    caller = FunctionCaller(model)

    results: List[FunctionCallResult] = []
    start = time.perf_counter()
    for entry in prompts:
        try:
            result = caller.resolve(entry.prompt, functions)
            results.append(result)
        except FunctionCallingError as exc:
            print(f"Warning: could not resolve prompt {entry.prompt!r}: {exc}")
        except Exception as exc:  # noqa: BLE001 - one bad prompt must not stop the batch
            print(f"Warning: unexpected error resolving prompt {entry.prompt!r}: {exc}")
    elapsed = time.perf_counter() - start
    print(f"Loop completed in {elapsed:.2f} seconds")
    write_results(args.output, results)
    print(f"Wrote {len(results)}/{len(prompts)} function calls to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
