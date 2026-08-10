#!/usr/bin/env python
"""Extract inference-only SAM3 model weights from a Trainer checkpoint.

Edit the parameters below and run this file directly.  No command-line
arguments are used.  The source checkpoint is never modified.
"""

import gc
import os

import torch


# =============================================================================
# Directly edit these parameters
# =============================================================================

from project_paths import PRODUCTION_WEIGHT, TRAINING_CHECKPOINT

INPUT_CHECKPOINT = TRAINING_CHECKPOINT
OUTPUT_MODEL = PRODUCTION_WEIGHT

# Available values:
#   "float32"  Keep the original model precision.  Recommended; no accuracy loss.
#   "float16"  Halve ordinary floating-point tensors using IEEE FP16.
#   "bfloat16" Roughly halves the model-only file again, with slight quantization.
OUTPUT_PRECISION = "float32"

# Refuse accidental replacement by default.
OVERWRITE_OUTPUT = False


def tensor_bytes(state_dict):
    return sum(
        tensor.numel() * tensor.element_size()
        for tensor in state_dict.values()
        if torch.is_tensor(tensor)
    )


def format_size(number):
    return "{:.3f} GiB".format(number / (1024**3))


def load_checkpoint(path):
    try:
        # mmap keeps the ~9 GiB Trainer checkpoint on disk instead of eagerly
        # allocating model + AdamW states in RAM.  Only the model storages are
        # paged in later when torch.save writes the compact checkpoint.
        return torch.load(
            path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        return torch.load(path, map_location="cpu")


def convert_precision(model_state, precision):
    converted = {}
    for name, value in model_state.items():
        if not torch.is_tensor(value):
            converted[name] = value
            continue
        if precision == "float32":
            # SAM3 Trainer checkpoints normally already store FP32 master weights.
            # Convert any floating tensor explicitly so the output is predictable.
            converted[name] = value.float() if value.is_floating_point() else value
        elif precision in {"float16", "bfloat16"}:
            target_dtype = (
                torch.float16 if precision == "float16" else torch.bfloat16
            )
            converted[name] = (
                value.to(target_dtype) if value.is_floating_point() else value
            )
        else:
            raise RuntimeError("Unsupported OUTPUT_PRECISION: {!r}".format(precision))
    return converted


def main():
    input_path = INPUT_CHECKPOINT.resolve()
    output_path = OUTPUT_MODEL.resolve()
    temporary_path = output_path.with_name(output_path.name + ".tmp")

    if not input_path.is_file():
        raise RuntimeError("Input checkpoint does not exist: {}".format(input_path))
    if input_path == output_path:
        raise RuntimeError("Input and output paths must be different")
    if OUTPUT_PRECISION not in {"float32", "float16", "bfloat16"}:
        raise RuntimeError(
            "OUTPUT_PRECISION must be 'float32', 'float16', or 'bfloat16'"
        )
    if output_path.exists() and not OVERWRITE_OUTPUT:
        source = load_checkpoint(input_path)
        compact = load_checkpoint(output_path)
        source_state = source.get("model") if isinstance(source, dict) else None
        compact_state = compact.get("model") if isinstance(compact, dict) else None
        if not isinstance(source_state, dict) or not isinstance(compact_state, dict):
            raise RuntimeError("Existing compact checkpoint does not contain a model state")
        if list(source_state) != list(compact_state):
            raise RuntimeError("Existing compact checkpoint keys do not match the Trainer checkpoint")
        for name, expected in source_state.items():
            actual = compact_state[name]
            if not torch.is_tensor(actual) or actual.shape != expected.shape:
                raise RuntimeError("Existing compact checkpoint shape mismatch: {}".format(name))
            wanted = torch.float32 if expected.is_floating_point() else expected.dtype
            if actual.dtype != wanted:
                raise RuntimeError("Existing compact checkpoint dtype mismatch: {}".format(name))
        print("Existing production FP32 checkpoint verified: {} tensors".format(len(compact_state)))
        return
    if temporary_path.exists():
        raise RuntimeError(
            "A temporary output already exists. Inspect or remove it first: {}".format(
                temporary_path
            )
        )

    print(
        "Loading Trainer checkpoint: {} ({})".format(
            input_path, format_size(input_path.stat().st_size)
        ),
        flush=True,
    )
    checkpoint = load_checkpoint(input_path)
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Checkpoint root must be a dictionary")
    if "model" not in checkpoint or not isinstance(checkpoint["model"], dict):
        raise RuntimeError("Checkpoint does not contain a model state dictionary")

    epoch = checkpoint.get("epoch")
    steps = checkpoint.get("steps")
    model_state = checkpoint["model"]
    original_model_bytes = tensor_bytes(model_state)
    print(
        "Found model: epoch={}, steps={}, tensors={}, tensor_size={}".format(
            epoch, steps, len(model_state), format_size(original_model_bytes)
        ),
        flush=True,
    )

    # Drop optimizer, loss, scaler, and all other training-only state before
    # building/saving the compact checkpoint.
    del checkpoint
    gc.collect()

    compact_state = convert_precision(model_state, OUTPUT_PRECISION)
    del model_state
    gc.collect()

    compact_checkpoint = {
        "model": compact_state,
        "epoch": epoch,
        "steps": steps,
        "precision": OUTPUT_PRECISION,
        "source_checkpoint_name": input_path.name,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print("Saving temporary output: {}".format(temporary_path), flush=True)
    torch.save(compact_checkpoint, temporary_path)

    if output_path.exists():
        if not OVERWRITE_OUTPUT:
            raise RuntimeError("Output appeared while saving: {}".format(output_path))
        output_path.unlink()
    os.replace(temporary_path, output_path)

    # Read the finished artifact back through PyTorch and validate the complete
    # state-dict contract. This catches truncated files, missing keys, shape
    # changes, and an accidental conversion of complex RoPE buffers.
    saved = load_checkpoint(output_path)
    saved_state = saved.get("model") if isinstance(saved, dict) else None
    if not isinstance(saved_state, dict):
        raise RuntimeError("Saved output does not contain a model state dictionary")
    if list(saved_state) != list(compact_state):
        raise RuntimeError("Saved model keys or key order changed")
    for name, expected in compact_state.items():
        actual = saved_state[name]
        if not torch.is_tensor(actual) or actual.shape != expected.shape:
            raise RuntimeError("Saved tensor shape mismatch: {}".format(name))
        if actual.dtype != expected.dtype:
            raise RuntimeError(
                "Saved tensor dtype mismatch for {}: {} != {}".format(
                    name, actual.dtype, expected.dtype
                )
            )
    print("Reload verification passed for {} tensors".format(len(saved_state)), flush=True)

    output_size = output_path.stat().st_size
    print(
        "Finished: {} -> {} ({}, {:.1%} of original file)".format(
            input_path.name,
            output_path,
            format_size(output_size),
            output_size / input_path.stat().st_size,
        ),
        flush=True,
    )
    print(
        "This file is for inference/model initialization only; it cannot exactly "
        "resume the old optimizer state.",
        flush=True,
    )


if __name__ == "__main__":
    main()
