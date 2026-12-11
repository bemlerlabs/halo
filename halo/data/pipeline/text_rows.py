"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus, and the
batched raw-text encoder that tokenizes a whole Arrow batch and drops its rejected rows in the same pass."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


# The Arrow storage width of a text bake's ``input_ids``. The reference digest reads every id as little-endian int64
# whatever the stored width (scripts/benchmarks/reference/preparation.py ``_integer_lists``), so int32 halves the
# bytes the pack and the artifact write move without touching a single digested value.
TEXT_IDS_DTYPE = "int32"

# The largest flat value count one batch's list offsets can hold at int32; a 1000-row batch of documents cannot
# approach it, and the batch processor raises rather than overflow one silently.
_MAX_BATCH_VALUES_INT32 = 2**31 - 1


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    ids_dtype: str = TEXT_IDS_DTYPE,
) -> Callable[[pa.Table], pa.Table]:
    """Batched row map for raw-text (pretraining) documents: one Rust encode call per Arrow batch, a trailing EOS per
    document, and the rejected rows dropped in the same pass, so the separate rejected-row filter pass disappears.

    Emits only ``input_ids``: the packed artifact never stores an attention mask (the pack drops it before packing,
    :func:`~halo.data.pipeline.coordinated_map`), and the filter's only real predicate was that mask's ``any()`` — an
    all-ones mask says "kept", the
    rejection row's ``[0]`` mask says "dropped". Dropping the row here is therefore exactly the map-plus-filter pair's
    result: a row survives iff its text is a non-empty string and its ids are non-empty, the same predicate
    :func:`~halo.data.pipeline.rejected_rows.is_valid_example` applies to this processor's per-row output
    (:func:`build_text_row_processor`), where ``attention_mask`` is ``[1] * len(ids)`` for a computed row and ``[0]``
    for the rejection row. Rows keep their input order; encoding is per text, so batch boundaries cannot move an id.

    ``truncate`` mirrors the per-row processor: ``False`` when packing leaves the overflow to the strategy.
    """
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = max_length - 1 if (truncate and add_eos) else max_length
    arrow_type = pa.list_(pa.type_for_alias(ids_dtype))

    def empty_output() -> pa.Table:
        return pa.table({"input_ids": pa.array([], type=arrow_type)})

    def process_batch(batch: pa.Table) -> pa.Table:
        texts = batch.column(text_field).to_pylist()
        kept = [text for text in texts if isinstance(text, str) and text]
        if not kept:
            return empty_output()
        # K1: the shipped Rust encoder's fast batch call — same ids as the wrapper, offset tracking skipped.
        ids_per_row = [encoding.ids for encoding in tokenizer.backend_tokenizer.encode_batch_fast(kept, add_special_tokens=False)]
        lists = []
        for ids in ids_per_row:
            if truncate and len(ids) > cap:
                ids = ids[:cap]
            if add_eos:
                ids = ids + [eos_id]
            # An empty ids list is the row the filter would drop (its all-ones mask would be empty); emit nothing.
            if ids:
                lists.append(ids)
        if not lists:
            return empty_output()
        lengths = np.fromiter((len(ids) for ids in lists), dtype=np.int64, count=len(lists))
        total = int(lengths.sum())
        if total > _MAX_BATCH_VALUES_INT32:
            raise ValueError(f"a batch's {total} token ids exceed the int32 list-offset capacity")
        offsets = np.zeros(len(lists) + 1, dtype=np.int32)
        np.cumsum(lengths, dtype=np.int32, out=offsets[1:])
        values = np.concatenate([np.asarray(ids, dtype=ids_dtype) for ids in lists])
        input_ids = pa.ListArray.from_arrays(pa.array(offsets), pa.array(values, type=arrow_type.value_type))
        return pa.table({"input_ids": input_ids})

    return process_batch
