import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

def make_gr1_example() -> dict:
    """Creates a random input example for the GR1 policy (nut pouring)."""
    return {
        "observation/state": np.random.rand(18),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "Pick up the yellow bowl and place it onto the white scale.",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class Gr1Inputs(transforms.DataTransformFn):
    """
    Convert GR1 dataset/env inputs into the canonical model input format.

    Note: This mirrors `LiberoInputs` but keeps the naming separated for GR1-specific tweaks later.
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        state_input = np.asarray(data["observation/state"])

        inputs: dict = {
            "state": state_input,
            "image": {
                "base_0_rgb": base_image,
                # This dataset's `wrist_image` is a duplicate of `image` (or may be absent).
                # We intentionally keep only the base camera and pad wrist views with zeros.
                "left_wrist_0_rgb": np.zeros_like(base_image),
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                # We only mask padding images for pi0/pi05 model, not pi0-FAST. Do not change this pattern unless
                # you know what you're doing.
                "left_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        if "actions" in data:
            inputs["actions"] = data["actions"]

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class Gr1Outputs(transforms.DataTransformFn):
    """Convert model actions back to GR1 action dimension."""

    action_dim: int = 18

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}


