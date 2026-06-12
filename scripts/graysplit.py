#!/usr/bin/env python3

import sys
from PIL import Image
import numpy as np


def main():
    if len(sys.argv) != 4:
        print(
            f"Usage: {sys.argv[0]} <input_image> <output_image> <threshold_0_to_1>",
            file=sys.stderr,
        )
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    try:
        threshold_fraction = float(sys.argv[3])
    except ValueError:
        print("Threshold must be a number between 0 and 1.", file=sys.stderr)
        sys.exit(1)

    if not (0.0 <= threshold_fraction <= 1.0):
        print("Threshold must be between 0 and 1.", file=sys.stderr)
        sys.exit(1)

    img = Image.open(input_path)

    # Convert to 16-bit grayscale if needed
    if img.mode != "I;16":
        img = img.convert("I")

    data = np.array(img)

    # Determine the maximum value for the image dtype
    max_value = np.iinfo(np.uint16).max  # 65535
    threshold = int(round(threshold_fraction * max_value))

    # Output remains 16-bit: pixels become either 0 or 65535
    result = np.where(data >= threshold, max_value, 0).astype(np.uint16)

    out_img = Image.fromarray(result, mode="I;16")
    out_img.save(output_path)


if __name__ == "__main__":
    main()