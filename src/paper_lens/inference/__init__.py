"""Copilot CLI transport reused from inspection-finding-triage."""

from .contracts import InferenceError, InferenceRequest, InferenceResponse
from .copilot import CopilotProvider

__all__ = ["CopilotProvider", "InferenceError", "InferenceRequest", "InferenceResponse"]
