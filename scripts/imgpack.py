#!/usr/bin/env python3

import sys
from PIL import Image


def extract_channel(image, channel_num):
    """
    Extract a channel from an image and return it as an 'L' image.
    Channel numbers:
        1 = R
        2 = G
        3 = B
        4 = A
    For grayscale images, channel 1 returns the grayscale data.
    """

    if image.mode in ("L", "I", "F"):
        if channel_num != 1:
            raise ValueError(
                f"Grayscale image only supports channel 1, got {channel_num}"
            )
        return image.convert("L")

    if image.mode != "RGBA":
        image = image.convert("RGBA")

    channels = image.split()

    if not (1 <= channel_num <= 4):
        raise ValueError(f"Invalid channel number: {channel_num}")

    return channels[channel_num - 1]


def main():
    args = sys.argv[1:]

    if len(args) < 3 or (len(args) - 1) % 2 != 0:
        print(
            "Usage:\n"
            "  python file.py output.png "
            "img1 ch1 [img2 ch2] [img3 ch3] [img4 ch4]"
        )
        sys.exit(1)

    output_file = args[0]
    pairs = args[1:]

    if len(pairs) // 2 > 4:
        print("Error: Maximum of 4 input channels.")
        sys.exit(1)

    extracted = []
    size = None

    for i in range(0, len(pairs), 2):
        filename = pairs[i]
        channel_num = int(pairs[i + 1])

        img = Image.open(filename)
        ch = extract_channel(img, channel_num)

        if size is None:
            size = ch.size
        elif ch.size != size:
            raise ValueError(
                f"Image size mismatch: {filename} is {ch.size}, expected {size}"
            )

        extracted.append(ch)

    # Fill missing channels
    while len(extracted) < 4:
        if len(extracted) == 3:
            # Default alpha = 255
            extracted.append(Image.new("L", size, 255))
        else:
            # Default RGB channels = 0
            extracted.append(Image.new("L", size, 0))

    result = Image.merge("RGBA", extracted)
    result.save(output_file)

    print(f"Saved {output_file}")


if __name__ == "__main__":
    main()