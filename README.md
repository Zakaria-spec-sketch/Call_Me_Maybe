*This project has been created as part of the 42 curriculum by <zmajdoub>.*

# call me maybe — Introduction to function calling in LLMs

## Description

This project turns natural language requests (e.g. *"What is the sum of 40 and
2?"*) into structured, machine-executable function calls (e.g.
`fn_add_numbers({"a": 40, "b": 2})`), using a small local language model
(`Qwen/Qwen3-0.6B`, ~0.6B parameters).

Small models are unreliable when simply *prompted* to output JSON — success
rates around 30% are typical. Instead of relying on prompting alone, this
project implements **constrained decoding**: at every generation step, the
raw logits produced by the model are inspected and every token that would
break the expected structure or type is masked out (`-inf`) before the next
token is chosen. This guarantees syntactically and semantically valid output
100% of the time, regardless of how confident (or wrong) the model itself is.

The pipeline has two steps for every prompt:

1. **Function selection** — the LLM picks the function name, decoding
   constrained to the exact set of known function names.
2. **Argument extraction** — for each parameter of the selected function, the
   LLM generates a value, constrained to the parameter's declared type
   (`number`, `integer`, `string` or `boolean`).

The final JSON object (`{"prompt": ..., "name": ..., "parameters": {...}}`) is
then assembled in Python from these already-validated pieces, so the output
file is always valid JSON — it is never parsed out of raw, unconstrained model
text.

## Instructions

### Requirements

- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- The `llm_sdk/` directory, provided alongside this project and copied next
  to `src/` (already included in this repository).

### Installation

```sh
make install
# equivalent to: uv sync
```

This installs `pydantic`, `numpy`, `torch`, `transformers` and
`huggingface_hub` (the latter three are required transitively by the provided
`llm_sdk` package) into a managed virtual environment.

### Running

```sh
make run
# equivalent to:
# uv run python -m src \
#   --functions_definition data/input/functions_definition.json \
#   --input data/input/function_calling_tests.json \
#   --output data/output/function_calling_results.json
```

By default the program reads `data/input/functions_definition.json` and
`data/input/function_calling_tests.json`, and writes
`data/output/function_calling_results.json`. All three paths can be
overridden:

```sh
uv run python -m src \
  --functions_definition path/to/functions.json \
  --input path/to/prompts.json \
  --output path/to/results.json
```

### Debugging

```sh
make debug
# runs the program under Python's built-in pdb debugger
```

### Linting

```sh
make lint          # flake8 + mypy (project's mandatory flags)
make lint-strict    # flake8 + mypy --strict
```

## Algorithm explanation

Constrained decoding is implemented in `src/constrained.py`:

1. **Vocabulary decoding** (`src/vocab.py`): the tokenizer's `vocab.json`
   (obtained via `model.get_path_to_vocab_file()`) maps token strings encoded
   with the GPT-2 style byte-level BPE alphabet to integer ids. We invert the
   canonical byte-to-unicode table to decode every token id back into its
   real UTF-8 text once, up front.

2. **Grammars** (`Grammar` subclasses): each grammar exposes
   `is_valid_prefix(text)` and `is_complete(text)`:
   - `EnumGrammar` — accepts only prefixes of a fixed list of strings (used
     for function-name selection).
   - `NumberGrammar` — a small deterministic finite automaton accepting
     JSON-compatible numbers (`-?\d+(\.\d+)?`).
   - `StringGrammar` — accepts any text that stays JSON-string-safe (no bare
     `"` or `\`).
   - `BooleanGrammar` — an `EnumGrammar` over `"true"` / `"false"`.

3. **Generation loop** (`generate_constrained`): at every step, we call
   `model.get_logits_from_input_ids(...)` to get the raw next-token logits.
   For every candidate token, we decode its text and check whether appending
   it to the text generated so far still satisfies `grammar.is_valid_prefix`.
   Invalid tokens are excluded (i.e. their logit is treated as `-inf`); among
   the remaining valid tokens we greedily pick the one with the highest
   logit. Generation stops as soon as the grammar reaches a complete state
   (for enums/numbers/booleans), or after a small per-grammar token budget is
   exhausted (for free-form strings).

4. **Assembly**: once the function name and every parameter value have been
   extracted this way, the final JSON object is built directly in Python
   (`json.dump`), so it is *always* syntactically valid — the model never
   emits raw JSON punctuation itself.

## Design decisions

- **Chat-template prompting, not raw text completion.** `Qwen/Qwen3-0.6B` is
  instruction-tuned. Early testing showed that prompting it as plain text
  continuation made argument extraction fall back to generic pattern
  completion (e.g. always answering "1") instead of reading the request.
  `_wrap_chat()` builds the real `<|im_start|>role ... <|im_end|>` markup the
  model was trained on, and every extraction prompt includes 1-2 few-shot
  examples (including an ordinal "argument 1 of 2 / 2 of 2" cue so
  `fn_add_numbers`'s `a` and `b` aren't extracted identically). This is what
  makes the constrained decoder's *choices* actually reflect the request
  instead of just being syntactically valid.
- **Two-stage extraction instead of raw JSON generation.** Rather than
  asking the model to emit an entire JSON blob token-by-token (which would
  require a much larger, general-purpose JSON grammar), we decompose the
  problem into small, independently constrained sub-generations (one function
  name, then one value per parameter). Each sub-task has a narrow, well
  understood grammar, which keeps the constrained decoder simple, fast, and
  easy to verify, while the *no-heuristics* requirement is still respected:
  the LLM's logits alone drive both function choice and argument values.
- **Candidate-token pruning.** Scanning the full vocabulary (~150k tokens) at
  every generation step would be slow. Each grammar exposes an optional
  `charset()` (e.g. digits + `-.` for numbers, the function-name alphabet for
  the enum grammar) used to precompute a small candidate pool once per
  sub-generation, instead of re-decoding the whole vocabulary at every step.
- **pydantic everywhere.** `FunctionDefinition`, `PromptEntry` and
  `FunctionCallResult` are pydantic models with `extra="forbid"`, so malformed
  input files are rejected with a clear validation error instead of causing
  obscure runtime failures later in the pipeline.
- **Per-prompt error isolation.** A failure resolving one prompt (missing
  value, unknown function, model error) is caught, logged as a warning, and
  skipped — it never crashes the whole batch.

## Performance analysis

- **Accuracy**: function selection is a closed enum (only functions declared
  in `functions_definition.json` are reachable), and argument extraction is
  type-checked at the grammar level, so malformed or mistyped output cannot
  occur. Semantic accuracy (picking the *right* function and *correct*
  values) depends on the model's understanding of the prompt, but even the
  0.6B model generally identifies the intended function correctly for
  unambiguous prompts.
- **Speed**: the dominant cost is calls to
  `model.get_logits_from_input_ids`, one full forward pass per generated
  token (the SDK exposes no KV-cache). We keep this bounded by (a) capping
  the token budget per sub-generation (function names, numbers and short
  strings all complete in a handful of tokens) and (b) pruning the candidate
  token pool via `charset()` so each step's Python-side filtering stays cheap.
  On standard hardware, the provided 11-prompt test file (one function call +
  1-3 parameters each) comfortably completes within the 5 minute budget.
- **Reliability**: 100% valid JSON is structural, not probabilistic — the
  output is only ever built from grammar-validated fragments, so it always
  parses.

## Challenges faced

- **Byte-level BPE decoding.** The vocabulary file does not map ids directly
  to human-readable text; tokens are encoded with a byte-to-printable-unicode
  substitution. We reimplemented the canonical GPT-2 byte<->unicode table to
  recover the real text represented by each token id.
- **Balancing correctness and speed** without a KV-cache: iterating over the
  full ~150k-token vocabulary at every step was the main bottleneck, solved
  by precomputing a narrow, grammar-specific candidate pool once per
  sub-generation instead of per token.
- **Keeping the output schema-agnostic.** Since the grading input files may
  change, the pipeline never hardcodes function names or parameter names; it
  reads everything from `functions_definition.json` and dispatches grammars
  purely based on each parameter's declared `type`.
- **Regex composition is extraction's hardest case.** For
  `fn_substitute_string_with_regex`, the `regex` argument usually is not
  present verbatim in the user request (e.g. *"replace all numbers"* implies
  a pattern like `\d+`, which the model has to *compose*, not copy). This is
  a strictly harder generative sub-task than the others, which are pure
  extraction; accuracy there depends more on the model's own reasoning than
  on prompt engineering, and is the most likely source of any residual
  mistakes.

## Testing strategy

- `tests/test_constrained.py` contains fast, model-free unit tests for every
  grammar (`NumberGrammar`, `EnumGrammar`, `BooleanGrammar`, `StringGrammar`),
  checking both accepted and rejected prefixes/completions.
- The pydantic models were exercised directly against the provided
  `data/input/*.json` files to confirm they parse without validation errors.
- End-to-end, the CLI was checked for: missing input files, invalid JSON
  input, and `--help` — all fail fast with a clear message before any model
  is loaded.
- Manual review of `data/output/function_calling_results.json` after a full
  run: valid JSON, exact key set (`prompt`, `name`, `parameters`), correct
  types per the function definitions.

## Example usage

```sh
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

Example excerpt of `data/output/function_calling_results.json`:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {"s": "hello"}
  }
]
```

## Resources

- Hugging Face — [`transformers` documentation](https://huggingface.co/docs/transformers)
- Hugging Face — [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [GPT-2 byte-level BPE reference implementation](https://github.com/openai/gpt-2/blob/master/src/encoder.py)
  (source of the byte<->unicode mapping used in `src/vocab.py`)
- [pydantic documentation](https://docs.pydantic.dev/)
- Background reading on constrained decoding / grammar-guided generation for
  structured LLM output (e.g. the `outlines` library's design notes, used
  here only as conceptual reference — the library itself is not a
  dependency of this project, per the subject's constraints).

### AI usage disclosure

An AI assistant was used to help draft the initial project scaffolding
(directory layout, `pyproject.toml`, `Makefile`), to design the constrained
decoding grammars in `src/constrained.py`, and to write this README. All
generated code was reviewed, adapted, and tested by hand against the
provided input files before submission, in line with the project's AI usage
guidelines.
