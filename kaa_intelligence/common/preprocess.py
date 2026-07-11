"""Reusable offline image preprocessing steps."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from PIL import Image


class PreprocessStep(ABC):
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def apply(self, image: Image.Image, rng: np.random.Generator) -> Image.Image:
        raise NotImplementedError


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    red = rgb[..., 0]
    green = rgb[..., 1]
    blue = rgb[..., 2]

    max_channel = np.max(rgb, axis=-1)
    min_channel = np.min(rgb, axis=-1)
    delta = max_channel - min_channel

    hue = np.zeros_like(max_channel)
    mask = delta > 1e-8

    red_max = (max_channel == red) & mask
    green_max = (max_channel == green) & mask
    blue_max = (max_channel == blue) & mask

    hue[red_max] = np.divide(green - blue, delta, where=red_max)[red_max] % 6
    hue[green_max] = np.divide(blue - red, delta, where=green_max)[green_max] + 2
    hue[blue_max] = np.divide(red - green, delta, where=blue_max)[blue_max] + 4
    hue = hue / 6.0

    saturation = np.zeros_like(max_channel)
    nonzero = max_channel > 1e-8
    saturation[nonzero] = delta[nonzero] / max_channel[nonzero]

    return np.stack([hue, saturation, max_channel], axis=-1)


def _hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    hue = hsv[..., 0] * 6.0
    saturation = hsv[..., 1]
    value = hsv[..., 2]

    sector = np.floor(hue).astype(np.int32) % 6
    fraction = hue - np.floor(hue)

    chroma = value * saturation
    second = chroma * (1.0 - np.abs(fraction * 2.0 - 1.0))
    match = value - chroma

    output = np.zeros(hsv.shape, dtype=np.float32)
    for index, (first, third) in enumerate(
        [
            (chroma, second),
            (second, chroma),
            (match, chroma),
            (match, second),
            (second, match),
            (chroma, match),
        ]
    ):
        mask = sector == index
        output[..., 0][mask] = (first + match)[mask]
        output[..., 1][mask] = (chroma + match)[mask]
        output[..., 2][mask] = (third + match)[mask]

    return output


@dataclass
class HueRandomizeStep(PreprocessStep):
    """Randomize image hue to reduce color-based overfitting."""

    max_shift: int = 30

    def name(self) -> str:
        return "hue"

    def apply(self, image: Image.Image, rng: np.random.Generator) -> Image.Image:
        if self.max_shift <= 0:
            return image

        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        hsv = _rgb_to_hsv(rgb)
        shift = rng.uniform(-self.max_shift / 360.0, self.max_shift / 360.0)
        hsv[..., 0] = (hsv[..., 0] + shift) % 1.0
        shifted = (_hsv_to_rgb(hsv) * 255.0).clip(0, 255).astype(np.uint8)
        return Image.fromarray(shifted, mode="RGB")