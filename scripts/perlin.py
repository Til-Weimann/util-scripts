import argparse
import numpy as np
from PIL import Image


def generate_perlin_noise(width, height, scale=100.0, seed=None):
    if seed is not None:
        np.random.seed(seed)

    gradients = np.random.randn(height + 2, width + 2, 2)
    gradients /= np.linalg.norm(gradients, axis=2, keepdims=True)

    y, x = np.mgrid[0:height, 0:width]
    x = x / scale
    y = y / scale

    x0 = x.astype(int)
    y0 = y.astype(int)

    xf = x - x0
    yf = y - y0

    def fade(t):
        return t * t * t * (t * (t * 6 - 15) + 10)

    u = fade(xf)
    v = fade(yf)

    def dot_grid(ix, iy, dx, dy):
        g = gradients[iy % gradients.shape[0], ix % gradients.shape[1]]
        return g[..., 0] * dx + g[..., 1] * dy

    n00 = dot_grid(x0,     y0,     xf,     yf)
    n10 = dot_grid(x0 + 1, y0,     xf - 1, yf)
    n01 = dot_grid(x0,     y0 + 1, xf,     yf - 1)
    n11 = dot_grid(x0 + 1, y0 + 1, xf - 1, yf - 1)

    nx0 = n00 * (1 - u) + n10 * u
    nx1 = n01 * (1 - u) + n11 * u
    noise = nx0 * (1 - v) + nx1 * v

    noise -= noise.min()
    noise /= noise.max()

    return noise


def save_noise_image(filename, width, height, scale, seed=None):
    noise = generate_perlin_noise(width, height, scale, seed)

    # Convert to 16-bit grayscale
    image = (noise * 65535).astype(np.uint16)

    Image.fromarray(image, mode="I;16").save(filename)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a grayscale Perlin noise image."
    )

    parser.add_argument(
        "output",
        help="Output image filename (e.g. noise.png)"
    )

    parser.add_argument(
        "--scale",
        type=float,
        default=100.0,
        help="Noise scale. Larger values produce smoother noise (default: 80)"
    )

    parser.add_argument(
        "--width",
        type=int,
        default=4961,
        help="Image width (default: 4961)"
    )

    parser.add_argument(
        "--height",
        type=int,
        default=4961,
        help="Image height (default: 4961)"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed"
    )

    args = parser.parse_args()

    save_noise_image(
        filename=args.output,
        width=args.width,
        height=args.height,
        scale=args.scale,
        seed=args.seed,
    )

    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()