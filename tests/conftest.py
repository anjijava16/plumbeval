import json
import threading

import pytest
from hypothesis import settings

from plumbeval import Completion, JudgeError, Usage

# The first example of a run also pays for imports, so timing limits only cause noise.
settings.register_profile("default", deadline=None)
settings.load_profile("default")


class FakeModel:
    """Replies from a list, or from a function of the prompt. Records every call."""

    name = "fake"

    def __init__(self, *replies, fn=None):
        self.replies = list(replies)
        self.fn = fn
        self.calls = []
        self._lock = threading.Lock()

    def complete(self, system, prompt, schema):
        with self._lock:
            self.calls.append((system, prompt, schema))
            reply = self.fn(prompt) if self.fn else self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return Completion(text, Usage(1, 10, 5))


def verdict(label, reason="because"):
    return {"reason": reason, "label": label}


@pytest.fixture
def fake_model():
    return FakeModel


__all__ = ["FakeModel", "JudgeError", "verdict"]
