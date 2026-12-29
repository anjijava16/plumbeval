"""Clients for the models that act as judges.

A judge accepts anything with a ``name`` and a ``complete`` method, so wrapping an
in-house gateway takes a few lines. See :class:`Model`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from plumbeval.errors import ConfigError, JudgeError
from plumbeval.types import Usage

DEFAULT_TIMEOUT = 60.0
DEFAULT_RETRIES = 4


@dataclass
class Completion:
    """Text returned by a model, and what it cost in tokens."""

    text: str
    usage: Usage = field(default_factory=lambda: Usage(calls=1))


@runtime_checkable
class Model(Protocol):
    """What a judge needs from a model.

    ``complete`` is called from several threads at once. It should return JSON matching
    ``schema`` and raise if it cannot. Set a ``cache_key`` attribute if two instances
    with the same name can behave differently.
    """

    name: str

    def complete(self, system: str, prompt: str, schema: dict[str, Any]) -> Completion: ...


def _missing(package: str, extra: str) -> ConfigError:
    return ConfigError(f"{package} is not installed; run: pip install 'plumbeval[{extra}]'")


def _cache_key(provider: str, name: str, base_url: Any, params: dict[str, Any]) -> str:
    return json.dumps([provider, name, str(base_url or ""), params], sort_keys=True, default=str)


def _response_format(schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {"name": "verdict", "schema": schema, "strict": True},
    }


def _read_chat_completion(response: Any) -> Completion:
    """Read an OpenAI-style response. LiteLLM returns the same shape."""
    reported = getattr(response, "usage", None)
    usage = Usage(
        1,
        getattr(reported, "prompt_tokens", 0) or 0,
        getattr(reported, "completion_tokens", 0) or 0,
    )
    if not response.choices:
        raise JudgeError("the model returned no choices", usage)
    choice = response.choices[0]
    if choice.finish_reason in ("length", "content_filter"):
        raise JudgeError(f"the model stopped early ({choice.finish_reason})", usage)
    refusal = getattr(choice.message, "refusal", None)
    if refusal:
        raise JudgeError("the model refused to answer", usage)
    return Completion(choice.message.content or "", usage)


class OpenAIModel:
    """Any OpenAI chat model, or a compatible server through ``base_url``.

    Extra keyword arguments go to ``chat.completions.create``. ``temperature`` is not set
    for you because reasoning models reject it.
    """

    def __init__(
        self,
        name: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_RETRIES,
        client: Any = None,
        **params: Any,
    ) -> None:
        if client is None:
            try:
                import openai
            except ImportError as exc:
                raise _missing("openai", "openai") from exc
            try:
                client = openai.OpenAI(
                    api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries
                )
            except openai.OpenAIError as exc:
                raise ConfigError(f"cannot create the OpenAI client: {exc}") from exc
        self.name = name
        self.params = params
        self.client = client
        self.cache_key = _cache_key("openai", name, base_url, params)

    def complete(self, system: str, prompt: str, schema: dict[str, Any]) -> Completion:
        response = self.client.chat.completions.create(
            model=self.name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            response_format=_response_format(schema),
            **self.params,
        )
        return _read_chat_completion(response)


class AnthropicModel:
    """Claude models. Extra keyword arguments go to ``messages.create``."""

    def __init__(
        self,
        name: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_RETRIES,
        max_tokens: int = 4096,
        client: Any = None,
        **params: Any,
    ) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise _missing("anthropic", "anthropic") from exc
            client = anthropic.Anthropic(
                api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries
            )
        self.name = name
        self.params = {"max_tokens": max_tokens, **params}
        self.client = client
        self.cache_key = _cache_key("anthropic", name, base_url, self.params)

    def complete(self, system: str, prompt: str, schema: dict[str, Any]) -> Completion:
        params = dict(self.params)
        output_config = {
            **params.pop("output_config", {}),
            "format": {"type": "json_schema", "schema": schema},
        }
        response = self.client.messages.create(
            model=self.name,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config=output_config,
            **params,
        )
        usage = Usage(1, response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason not in ("end_turn", "stop_sequence"):
            raise JudgeError(f"the model stopped early ({response.stop_reason})", usage)
        text = "".join(block.text for block in response.content if block.type == "text")
        return Completion(text, usage)


class LiteLLMModel:
    """Any provider LiteLLM supports, using LiteLLM's model names."""

    def __init__(
        self,
        name: str,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_RETRIES,
        **params: Any,
    ) -> None:
        try:
            import litellm
        except ImportError as exc:
            raise _missing("litellm", "litellm") from exc
        self.name = name
        self.params = params
        self._options = {"timeout": timeout, "num_retries": max_retries}
        self._completion: Callable[..., Any] = litellm.completion
        # An api_key does not change the answer and has no place in a cache key.
        visible = {key: value for key, value in params.items() if key != "api_key"}
        self.cache_key = _cache_key("litellm", name, params.get("base_url"), visible)

    def complete(self, system: str, prompt: str, schema: dict[str, Any]) -> Completion:
        response = self._completion(
            model=self.name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            response_format=_response_format(schema),
            **self._options,
            **self.params,
        )
        return _read_chat_completion(response)


_PROVIDERS: dict[str, Callable[..., Model]] = {
    "openai": OpenAIModel,
    "anthropic": AnthropicModel,
    "litellm": LiteLLMModel,
}


def get_model(spec: str | Model, **options: Any) -> Model:
    """Turn ``"provider/model"`` into a client. Existing models are returned as they are.

    ``"litellm/gemini/gemini-2.5-flash"`` passes everything after the first slash on.
    """
    if not isinstance(spec, str):
        if not isinstance(spec, Model):
            raise ConfigError(f"{spec!r} is not a model: it needs a name and a complete method")
        return spec
    provider, _, name = spec.partition("/")
    if provider not in _PROVIDERS or not name:
        raise ConfigError(
            f"cannot read model {spec!r}; write it as provider/model, "
            f"where provider is one of {sorted(_PROVIDERS)}"
        )
    return _PROVIDERS[provider](name, **options)
