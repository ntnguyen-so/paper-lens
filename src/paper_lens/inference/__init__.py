"""Inference transports and provider selection shared across CLI and service."""

from .contracts import InferenceError, InferenceRequest, InferenceResponse
from .copilot import CopilotProvider
from .factory import provider_from_settings

__all__ = [
    "CopilotProvider",
    "InferenceError",
    "InferenceRequest",
    "InferenceResponse",
    "provider_from_settings",
]
