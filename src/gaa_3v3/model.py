"""Load the trained YOLOv8 model from Roboflow."""

from __future__ import annotations

import os

from gaa_3v3.config import MODEL_ID


def load_model(model_id: str = MODEL_ID):
    """Return the Roboflow-hosted detection model.

    Requires ``ROBOFLOW_API_KEY`` in the environment (see ``.env.example``).
    The model is private to the ESC Analytics Roboflow workspace.
    """
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError("Set the ROBOFLOW_API_KEY environment variable to load the model.")

    # Imported here so the rest of the package works without the GPU inference stack
    from inference import get_model

    return get_model(model_id=model_id, api_key=api_key)
