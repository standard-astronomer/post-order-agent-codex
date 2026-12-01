"""Shared setup and local trace capture for the Codex workshop entry points."""

import os

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler

from codex_bridge import ROOT


def configure():
    load_dotenv(ROOT / ".env", override=True)
    if os.environ.get("OPENAI_BASE_URL") != "http://127.0.0.1:8766/v1":
        raise RuntimeError("The local workshop must point to the Codex adapter.")


class LocalTrace(BaseCallbackHandler):
    """Small inspectable trace: tool names/arguments and actual model token usage."""
    def __init__(self):
        self.tools = []
        self.models = []

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.tools.append({"name": serialized.get("name"), "input": input_str})

    def on_llm_end(self, response, **kwargs):
        for generation in response.generations:
            for item in generation:
                msg = getattr(item, "message", None)
                if msg is not None:
                    self.models.append({"model": msg.response_metadata.get("model_name"),
                                        "usage": msg.usage_metadata})

    def summary(self):
        return {"tool_calls": self.tools, "model_calls": len(self.models),
                "models": self.models,
                "input_tokens": sum((m["usage"] or {}).get("input_tokens", 0) for m in self.models),
                "output_tokens": sum((m["usage"] or {}).get("output_tokens", 0) for m in self.models)}
