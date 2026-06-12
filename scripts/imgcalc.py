#!/usr/bin/env python3

import sys
import numpy as np
from PIL import Image


OPS = {"add", "sub", "mul", "div", "min", "max"}


def image_to_float(img):
    """Convert image to float32 array in range [0, 1]."""
    arr = np.asarray(img)

    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0, np.uint8
    elif arr.dtype == np.uint16:
        return arr.astype(np.float32) / 65535.0, np.uint16
    else:
        raise ValueError(f"Unsupported image dtype: {arr.dtype}")


def float_to_image(arr, out_dtype):
    """Convert float array in range [0, 1] back to image."""
    arr = np.clip(arr, 0.0, 1.0)

    if out_dtype == np.uint8:
        arr = (arr * 255.0 + 0.5).astype(np.uint8)
    elif out_dtype == np.uint16:
        arr = (arr * 65535.0 + 0.5).astype(np.uint16)
    else:
        raise ValueError(f"Unsupported output dtype: {out_dtype}")

    return Image.fromarray(arr)


def apply_op(result, arr, op):
    if op == "add":
        result += arr
    elif op == "sub":
        result -= arr
    elif op == "mul":
        result *= arr
    elif op == "div":
        # Avoid division by zero
        result /= np.maximum(arr, 1e-12)
    elif op == "min":
        result = np.minimum(result, arr)
    elif op == "max":
        result = np.maximum(result, arr)
    else:
        raise ValueError(f"Unknown operation: {op}")

    return result


def main():
    if len(sys.argv) < 5:
        print(
            f"Usage: {sys.argv[0]} "
            "OPERATION OUTPUT_IMAGE INPUT1 INPUT2 [INPUT3 ...]",
            file=sys.stderr,
        )
        print("Operations:", ", ".join(sorted(OPS)), file=sys.stderr)
        sys.exit(1)

    op = sys.argv[1].lower()

    if op not in OPS:
        print(f"Unknown operation: {op}", file=sys.stderr)
        sys.exit(1)

    output_file = sys.argv[2]
    input_files = sys.argv[3:]

    first_img = Image.open(input_files[0])
    result, out_dtype = image_to_float(first_img)

    shape = result.shape

    for filename in input_files[1:]:
        img = Image.open(filename)
        arr, dtype = image_to_float(img)

        if arr.shape != shape:
            raise ValueError(
                f"Image {filename} has shape {arr.shape}, "
                f"expected {shape}"
            )

        result = apply_op(result, arr, op)

    # Clamp final result to valid image range
    result = np.clip(result, 0.0, 1.0)

    output = float_to_image(result, out_dtype)
    output.save(output_file)

    print(f"Saved {output_file}")


if __name__ == "__main__":
    main()