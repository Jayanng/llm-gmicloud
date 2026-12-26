"""GMI Cloud models and media commands for the llm CLI.

Every model in the GMI Cloud catalog appears as ``gmicloud/<model-id>``
with zero YAML. The catalog ships as a snapshot, refreshes live with
``llm gmicloud refresh``, and lists with context and prices through
``llm gmicloud models``. Image and speech generation run through the
GMI Cloud request queue as ``llm gmicloud image`` and
``llm gmicloud speak``.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import os
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import click
import httpx
import llm
from pydantic import Field

API_BASE = "https://api.gmi-serving.com/v1"
QUEUE_BASE = "https://console.gmicloud.ai"
QUEUE_PATH = "/api/v1/ie/requestqueue/apikey/requests"
SNAPSHOT_PATH = Path(__file__).with_name("models.json")
MAX_MEDIA_BYTES = 25 * 1024 * 1024
POLL_INTERVAL_SECS = 3.0
POLL_ATTEMPTS = 100

# Capability flags follow live evidence only. These models answered
# image input live through GMI Cloud chat completions on 2026-12-26.
VISION_MODELS = frozenset(
    {
        "google/gemini-3.6-flash",
        "Qwen/Qwen3.8-27B",
        "Qwen/Qwen4-Max",
        "openai/gpt-6.2-sol",
        "deepseek-ai/deepseek-v4.1-flash-1214",
    }
)
# Audio input proven live 2026-12-26 with base64 WAV input_audio.
AUDIO_MODELS = frozenset({"google/gemini-3.1-flash-lite-preview"})

IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})
AUDIO_TYPES = frozenset({"audio/wav", "audio/mpeg"})


class GmicloudError(llm.ModelError):
    """Raised when GMI Cloud returns an unusable response."""


def cache_path() -> Path:
    return Path(llm.user_dir()) / "gmicloud-models.json"


def _read_catalog_file(path: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    models = data.get("models") if isinstance(data, dict) else data
    if not isinstance(models, list):
        return []
    return [m for m in models if isinstance(m, dict) and m.get("id")]


def load_catalog() -> list[dict[str, Any]]:
    """Cached catalog if refreshed, otherwise the bundled snapshot."""
    cached = _read_catalog_file(cache_path())
    if cached:
        return cached
    return _read_catalog_file(SNAPSHOT_PATH)


def price_per_million(model: dict[str, Any], key: str) -> float | None:
    pricing = model.get("pricing")
    if not isinstance(pricing, dict):
        return None
    try:
        return float(pricing.get(key)) * 1_000_000
    except (TypeError, ValueError):
        return None


def sort_cheapest(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def total(model: dict[str, Any]) -> float:
        prompt = price_per_million(model, "prompt")
        completion = price_per_million(model, "completion")
        if prompt is None or completion is None:
            return float("inf")
        return prompt + completion

    return sorted(models, key=lambda m: (total(m), m["id"]))


def format_context(context: Any) -> str:
    try:
        value = int(context)
    except (TypeError, ValueError):
        return "-"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M".replace(".0M", "M")
    if value >= 1_000:
        return f"{value // 1_000}K"
    return str(value)


def format_price(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}".rstrip("0").rstrip(".") or "0"


def get_api_key() -> str:
    key = llm.get_key(
        explicit_key=None, key_alias="gmicloud", env_var="GMI_CLOUD_API_KEY"
    )
    if not key:
        raise click.ClickException(
            "No key found - add one using 'llm keys set gmicloud' "
            "or set the GMI_CLOUD_API_KEY environment variable"
        )
    return key


def _proxy_kwargs() -> dict[str, Any]:
    """Explicit proxy from the environment, trust_env off.

    Some environments ship a NO_PROXY value httpx cannot parse
    (bracketed IPv6 entries), which breaks every request. Reading
    the proxy variables directly keeps proxied setups working.
    Our hosts are public APIs, so NO_PROXY bypass is not needed.
    """
    proxy = (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("ALL_PROXY")
        or os.environ.get("all_proxy")
    )
    kwargs: dict[str, Any] = {"trust_env": False}
    if proxy:
        kwargs["proxy"] = proxy
    ca_bundle = os.environ.get("SSL_CERT_FILE")
    if ca_bundle and Path(ca_bundle).exists():
        kwargs["verify"] = ca_bundle
    return kwargs


def _headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def fetch_catalog(key: str) -> list[dict[str, Any]]:
    response = httpx.get(
        f"{API_BASE}/models",
        headers=_headers(key),
        timeout=60,
        follow_redirects=False,
        **_proxy_kwargs(),
    )
    if response.status_code != 200:
        raise GmicloudError(
            f"GMI Cloud catalog error: HTTP {response.status_code} - {response.text[:500]}"
        )
    data = response.json()
    models = data.get("data") if isinstance(data, dict) else None
    if not isinstance(models, list) or not models:
        raise GmicloudError("GMI Cloud catalog returned no models")
    catalog = []
    for model in models:
        if not isinstance(model, dict) or not model.get("id"):
            continue
        pricing = model.get("pricing") if isinstance(model.get("pricing"), dict) else {}
        catalog.append(
            {
                "id": model["id"],
                "name": model.get("name"),
                "context_length": model.get("context_length"),
                "pricing": {
                    k: pricing.get(k)
                    for k in ("prompt", "completion", "input_cache_read")
                },
            }
        )
    return catalog


def save_catalog(models: list[dict[str, Any]]) -> Path:
    path = cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"models": models}, indent=1))
    os.replace(tmp, path)
    return path


def _attachment_part(attachment: llm.Attachment) -> dict[str, Any]:
    kind = attachment.resolve_type()
    if kind.startswith("image/"):
        url = attachment.url
        if not url:
            url = f"data:{kind};base64,{attachment.base64_content()}"
        return {"type": "image_url", "image_url": {"url": url}}
    if kind.startswith("audio/"):
        return {
            "type": "input_audio",
            "input_audio": {
                "data": attachment.base64_content(),
                "format": "wav" if kind == "audio/wav" else "mp3",
            },
        }
    raise GmicloudError(f"Unsupported attachment type: {kind}")


def build_messages(prompt: llm.Prompt, conversation: Any) -> list[dict[str, Any]]:
    """Translate an llm prompt plus history into chat completions messages."""
    from llm.parts import AttachmentPart, TextPart, ToolCallPart, ToolResultPart

    messages: list[dict[str, Any]] = []
    raw_messages = getattr(prompt, "messages", None)
    if raw_messages:
        for message in raw_messages:
            text_bits: list[str] = []
            parts: list[dict[str, Any]] = []
            tool_calls: list[dict[str, Any]] = []
            for part in message.parts:
                if isinstance(part, TextPart):
                    text_bits.append(part.text)
                elif isinstance(part, AttachmentPart) and part.attachment:
                    parts.append(_attachment_part(part.attachment))
                elif isinstance(part, ToolCallPart):
                    tool_calls.append(
                        {
                            "id": part.tool_call_id,
                            "type": "function",
                            "function": {
                                "name": part.name,
                                "arguments": json.dumps(part.arguments or {}),
                            },
                        }
                    )
                elif isinstance(part, ToolResultPart):
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": part.tool_call_id,
                            "content": part.output or "",
                        }
                    )
            if message.role == "tool":
                continue
            if parts:
                content: list[dict[str, Any]] = []
                if text_bits:
                    content.append({"type": "text", "text": "".join(text_bits)})
                content.extend(parts)
                entry: dict[str, Any] = {"role": message.role, "content": content}
            else:
                entry = {
                    "role": message.role,
                    "content": "".join(text_bits) if text_bits else None,
                }
            if tool_calls:
                entry["tool_calls"] = tool_calls
            messages.append(entry)
        if messages:
            return messages

    if prompt.system:
        messages.append({"role": "system", "content": prompt.system})
    if conversation is not None:
        for previous in conversation.responses:
            if previous.prompt.prompt:
                messages.append({"role": "user", "content": previous.prompt.prompt})
            text = previous.text()
            if text:
                messages.append({"role": "assistant", "content": text})
    for result in prompt.tool_results or []:
        messages.append(
            {
                "role": "tool",
                "tool_call_id": result.tool_call_id,
                "content": result.output or "",
            }
        )
    if prompt.attachments:
        content = []
        if prompt.prompt:
            content.append({"type": "text", "text": prompt.prompt})
        content.extend(_attachment_part(a) for a in prompt.attachments)
        messages.append({"role": "user", "content": content})
    elif prompt.prompt:
        messages.append({"role": "user", "content": prompt.prompt})
    return messages


def build_payload(
    model_id: str, prompt: llm.Prompt, conversation: Any, stream: bool
) -> dict[str, Any]:
    options = prompt.options
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": build_messages(prompt, conversation),
        "stream": stream,
        # Reasoning models can spend a small budget thinking and
        # return empty content, so default to a roomy cap.
        "max_completion_tokens": options.max_tokens or 1000,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if options.temperature is not None:
        payload["temperature"] = options.temperature
    if options.top_p is not None:
        payload["top_p"] = options.top_p
    if prompt.tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema or {"type": "object"},
                },
            }
            for tool in prompt.tools
            if isinstance(tool, llm.Tool)
        ]
    if prompt.schema:
        schema = prompt.schema
        if not isinstance(schema, dict):
            schema = schema.model_json_schema()
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "schema": _strict_schema(schema),
                "strict": True,
            },
        }
    elif options.json_object:
        payload["response_format"] = {"type": "json_object"}
    return payload


def _strict_schema(schema: Any) -> Any:
    """Normalize a JSON schema for strict structured outputs."""
    if isinstance(schema, dict):
        normalized = {k: _strict_schema(v) for k, v in schema.items()}
        if normalized.get("type") == "object" and isinstance(
            normalized.get("properties"), dict
        ):
            normalized["additionalProperties"] = False
            normalized["required"] = list(normalized["properties"])
        return normalized
    if isinstance(schema, list):
        return [_strict_schema(item) for item in schema]
    return schema


def _parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except ValueError:
        return {"_raw": raw}
    return parsed if isinstance(parsed, dict) else {"_raw": parsed}


def _record_usage(response: llm.Response, usage: Any) -> None:
    if not isinstance(usage, dict):
        return
    details = {
        k: v
        for k, v in usage.items()
        if k not in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    response.set_usage(
        input=usage.get("prompt_tokens"),
        output=usage.get("completion_tokens"),
        details=details or None,
    )


class _Shared:
    needs_key = "gmicloud"
    key_env_var = "GMI_CLOUD_API_KEY"
    can_stream = True
    supports_tools = True
    supports_schema = True

    class Options(llm.Options):
        temperature: float | None = Field(
            description="Sampling temperature", default=None
        )
        top_p: float | None = Field(description="Nucleus sampling cutoff", default=None)
        max_tokens: int | None = Field(
            description="Maximum completion tokens, default 1000", default=None
        )
        json_object: bool | None = Field(
            description="Output a valid JSON object. Prompt must mention JSON.",
            default=None,
        )

    def __init__(self, model_id: str, catalog_entry: dict[str, Any] | None = None):
        self.model_id = f"gmicloud/{model_id}"
        self._gmi_model_id = model_id
        self.catalog_entry = catalog_entry or {}
        types: set[str] = set()
        if model_id in VISION_MODELS:
            types.update(IMAGE_TYPES)
        if model_id in AUDIO_MODELS:
            types.update(AUDIO_TYPES)
        self.attachment_types = frozenset(types)

    def __str__(self) -> str:
        return f"GMI Cloud: {self.model_id}"


def _events_from_delta(
    delta: dict[str, Any],
    tool_accumulator: dict[int, dict[str, Any]],
    hide_reasoning: bool,
) -> Iterator[Any]:
    from llm.parts import StreamEvent

    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
    if reasoning and not hide_reasoning:
        yield StreamEvent(type="reasoning", chunk=reasoning)
    content = delta.get("content")
    if content:
        yield content
    for call in delta.get("tool_calls") or []:
        try:
            index = int(call.get("index", 0))
        except (TypeError, ValueError):
            index = len(tool_accumulator)
        slot = tool_accumulator.setdefault(
            index, {"id": None, "name": "", "arguments": ""}
        )
        if call.get("id"):
            slot["id"] = call["id"]
        function = call.get("function") or {}
        if function.get("name"):
            slot["name"] += function["name"]
        if function.get("arguments"):
            slot["arguments"] += function["arguments"]


def _flush_tool_calls(
    response: llm.Response, accumulator: dict[int, dict[str, Any]]
) -> None:
    for index in sorted(accumulator):
        slot = accumulator[index]
        if slot["name"]:
            response.add_tool_call(
                llm.ToolCall(
                    name=slot["name"],
                    arguments=_parse_tool_arguments(slot["arguments"]),
                    tool_call_id=slot["id"],
                )
            )


class GmicloudModel(_Shared, llm.KeyModel):
    def execute(self, prompt, stream, response, conversation, key):
        payload = build_payload(self._gmi_model_id, prompt, conversation, stream)
        url = f"{API_BASE}/chat/completions"
        if not stream:
            result = httpx.post(
                url,
                json=payload,
                headers=_headers(key),
                timeout=300,
                follow_redirects=False,
                **_proxy_kwargs(),
            )
            if result.status_code != 200:
                raise GmicloudError(
                    f"GMI Cloud API error: HTTP {result.status_code} - {result.text[:500]}"
                )
            data = result.json()
            response.response_json = data
            _record_usage(response, data.get("usage"))
            choices = data.get("choices") or []
            if not choices:
                raise GmicloudError("GMI Cloud returned no choices")
            message = choices[0].get("message") or {}
            accumulator: dict[int, dict[str, Any]] = {}
            yield from _events_from_delta(message, accumulator, prompt.hide_reasoning)
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                response.add_tool_call(
                    llm.ToolCall(
                        name=function.get("name", ""),
                        arguments=_parse_tool_arguments(function.get("arguments")),
                        tool_call_id=call.get("id"),
                    )
                )
            return

        accumulator = {}
        with httpx.stream(
            "POST",
            url,
            json=payload,
            headers=_headers(key),
            timeout=300,
            follow_redirects=False,
            **_proxy_kwargs(),
        ) as result:
            if result.status_code != 200:
                body = result.read().decode("utf-8", "replace")
                raise GmicloudError(
                    f"GMI Cloud API error: HTTP {result.status_code} - {body[:500]}"
                )
            for line in result.iter_lines():
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    data = json.loads(chunk)
                except ValueError:
                    continue
                _record_usage(response, data.get("usage"))
                for choice in data.get("choices") or []:
                    delta = choice.get("delta") or {}
                    yield from _events_from_delta(
                        delta, accumulator, prompt.hide_reasoning
                    )
        _flush_tool_calls(response, accumulator)


class AsyncGmicloudModel(_Shared, llm.AsyncKeyModel):
    async def execute(self, prompt, stream, response, conversation, key):
        payload = build_payload(self._gmi_model_id, prompt, conversation, stream)
        url = f"{API_BASE}/chat/completions"
        async with httpx.AsyncClient(
            timeout=300, follow_redirects=False, **_proxy_kwargs()
        ) as client:
            if not stream:
                result = await client.post(url, json=payload, headers=_headers(key))
                if result.status_code != 200:
                    raise GmicloudError(
                        f"GMI Cloud API error: HTTP {result.status_code} - {result.text[:500]}"
                    )
                data = result.json()
                response.response_json = data
                _record_usage(response, data.get("usage"))
                choices = data.get("choices") or []
                if not choices:
                    raise GmicloudError("GMI Cloud returned no choices")
                message = choices[0].get("message") or {}
                accumulator: dict[int, dict[str, Any]] = {}
                for event in _events_from_delta(
                    message, accumulator, prompt.hide_reasoning
                ):
                    yield event
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    response.add_tool_call(
                        llm.ToolCall(
                            name=function.get("name", ""),
                            arguments=_parse_tool_arguments(function.get("arguments")),
                            tool_call_id=call.get("id"),
                        )
                    )
                return

            accumulator = {}
            async with client.stream(
                "POST", url, json=payload, headers=_headers(key)
            ) as result:
                if result.status_code != 200:
                    body = (await result.aread()).decode("utf-8", "replace")
                    raise GmicloudError(
                        f"GMI Cloud API error: HTTP {result.status_code} - {body[:500]}"
                    )
                async for line in result.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == "[DONE]":
                        break
                    try:
                        data = json.loads(chunk)
                    except ValueError:
                        continue
                    _record_usage(response, data.get("usage"))
                    for choice in data.get("choices") or []:
                        delta = choice.get("delta") or {}
                        for event in _events_from_delta(
                            delta, accumulator, prompt.hide_reasoning
                        ):
                            yield event
            _flush_tool_calls(response, accumulator)


@llm.hookimpl
def register_models(register):
    for entry in load_catalog():
        register(
            GmicloudModel(entry["id"], entry),
            AsyncGmicloudModel(entry["id"], entry),
        )


def _queue_submit(key: str, model: str, payload: dict[str, Any]) -> dict[str, Any]:
    result = httpx.post(
        f"{QUEUE_BASE}{QUEUE_PATH}",
        json={"model": model, "payload": payload},
        headers=_headers(key),
        timeout=120,
        follow_redirects=False,
        **_proxy_kwargs(),
    )
    if result.status_code != 200:
        raise click.ClickException(
            f"GMI Cloud queue error: HTTP {result.status_code} - {result.text[:500]}"
        )
    data = result.json()
    if not isinstance(data, dict):
        raise click.ClickException("GMI Cloud queue returned a non-object response")
    return data


def _queue_resolve(key: str, data: dict[str, Any]) -> dict[str, Any]:
    attempts = 0
    while data.get("status") not in ("success", "failed"):
        request_id = data.get("request_id")
        if not request_id or attempts >= POLL_ATTEMPTS:
            break
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(request_id)):
            raise click.ClickException("GMI Cloud returned an invalid request id")
            break
        time.sleep(POLL_INTERVAL_SECS)
        attempts += 1
        result = httpx.get(
            f"{QUEUE_BASE}{QUEUE_PATH}/{request_id}",
            headers=_headers(key),
            timeout=60,
            follow_redirects=False,
            **_proxy_kwargs(),
        )
        if result.status_code != 200:
            if result.status_code in (401, 403, 404):
                raise click.ClickException(
                    f"GMI Cloud polling error: HTTP {result.status_code}"
                )
            continue
        polled = result.json()
        if isinstance(polled, dict):
            data = polled
    if data.get("status") != "success":
        raise click.ClickException(
            f"GMI Cloud request did not succeed: status={data.get('status')!r}"
        )
    return data


def _outcome(data: dict[str, Any]) -> dict[str, Any]:
    outcome = data.get("outcome")
    return outcome if isinstance(outcome, dict) else {}


def extract_media_urls(data: dict[str, Any]) -> list[str]:
    outcome = _outcome(data)
    urls: list[str] = []
    audio_url = outcome.get("audio_url")
    if isinstance(audio_url, str) and audio_url:
        urls.append(audio_url)
    for field in ("media_urls", "medias", "media"):
        items = outcome.get(field)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, str) and item:
                    urls.append(item)
                elif isinstance(item, dict):
                    for nested in ("url", "audio_url", "image_url"):
                        value = item.get(nested)
                        if isinstance(value, str) and value:
                            urls.append(value)
                            break
    return urls


def extract_inline_image(data: dict[str, Any]) -> bytes | None:
    candidates = _outcome(data).get("candidates")
    if not isinstance(candidates, list):
        return None
    for candidate in candidates:
        parts = (
            candidate.get("content", {}).get("parts", [])
            if isinstance(candidate, dict)
            else []
        )
        for part in parts:
            inline = part.get("inlineData") or part.get("inline_data") or {}
            encoded = inline.get("data") if isinstance(inline, dict) else None
            if isinstance(encoded, str) and encoded:
                if len(encoded) > MAX_MEDIA_BYTES * 4 // 3 + 4:
                    raise click.ClickException("Inline media exceeds the 25 MiB limit")
                try:
                    return base64.b64decode(encoded, validate=True)
                except ValueError:
                    return None
    return None


def download_media(url: str) -> bytes:
    """Download generated media. The API key never reaches the media host."""
    if not url.startswith("https://"):
        raise click.ClickException(f"Refusing non-HTTPS media URL: {url}")
    host = httpx.URL(url).host
    if host in ("localhost",) or host.endswith((".local", ".internal")):
        raise click.ClickException(f"Refusing local media URL: {url}")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        raise click.ClickException(f"Refusing non-public media URL: {url}")
    with httpx.stream(
        "GET", url, timeout=120, follow_redirects=False, **_proxy_kwargs()
    ) as result:
        if result.status_code != 200:
            raise click.ClickException(
                f"Media download error: HTTP {result.status_code}"
            )
        chunks: list[bytes] = []
        total = 0
        for chunk in result.iter_bytes():
            total += len(chunk)
            if total > MAX_MEDIA_BYTES:
                raise click.ClickException("Media exceeds the 25 MiB download limit")
            chunks.append(chunk)
    return b"".join(chunks)


def _save_media(data: dict[str, Any], output: str) -> None:
    inline = extract_inline_image(data)
    if inline is not None:
        Path(output).write_bytes(inline)
        return
    urls = extract_media_urls(data)
    if not urls:
        raise click.ClickException("GMI Cloud returned no media in the outcome")
    Path(output).write_bytes(download_media(urls[0]))


@llm.hookimpl
def register_commands(cli):
    @cli.group(name="gmicloud")
    def gmicloud_group():
        "GMI Cloud catalog and media commands"

    @gmicloud_group.command(name="models")
    @click.option("--cheapest", is_flag=True, help="Sort cheapest first by total price")
    @click.option("--json", "as_json", is_flag=True, help="Output JSON")
    def models_command(cheapest, as_json):
        "List GMI Cloud models with context and prices per 1M tokens"
        catalog = load_catalog()
        if cheapest:
            catalog = sort_cheapest(catalog)
        else:
            catalog = sorted(catalog, key=lambda m: m["id"])
        if as_json:
            click.echo(json.dumps(catalog, indent=2))
            return
        click.echo(f"{'MODEL':<52} {'CTX':>7} {'$/1M IN':>10} {'$/1M OUT':>10}")
        for model in catalog:
            click.echo(
                f"{'gmicloud/' + model['id']:<52} "
                f"{format_context(model.get('context_length')):>7} "
                f"{format_price(price_per_million(model, 'prompt')):>10} "
                f"{format_price(price_per_million(model, 'completion')):>10}"
            )
        click.echo(f"{len(catalog)} models")

    @gmicloud_group.command(name="refresh")
    def refresh_command():
        "Refresh the model catalog and prices from GMI Cloud"
        catalog = fetch_catalog(get_api_key())
        save_catalog(catalog)
        click.echo(f"catalog refreshed · {len(catalog)} models · prices updated")

    @gmicloud_group.command(name="image")
    @click.argument("prompt")
    @click.option("-o", "--output", default="gmicloud-image.png", show_default=True)
    @click.option(
        "-m",
        "--model",
        default="gemini-2.5-flash-image",
        show_default=True,
        help="GMI Cloud image model",
    )
    def image_command(prompt, output, model):
        "Generate an image from a text prompt"
        data = _queue_resolve(
            get_api_key(), _queue_submit(get_api_key(), model, {"prompt": prompt})
        )
        _save_media(data, output)
        click.echo(f"saved {output} · {model}")

    @gmicloud_group.command(name="speak")
    @click.argument("text")
    @click.option("-o", "--output", default="gmicloud-voice.wav", show_default=True)
    @click.option(
        "-m",
        "--model",
        default="inworld-tts-2",
        show_default=True,
        help="GMI Cloud speech model",
    )
    @click.option("--voice", default="Dennis", show_default=True)
    def speak_command(text, output, model, voice):
        "Generate speech audio from text"
        if model.startswith("minimax"):
            payload: dict[str, Any] = {"text": text, "voice_id": voice, "format": "wav"}
        elif model.startswith("chatterbox"):
            payload = {"data": text, "voice_uuid": voice, "output_format": "wav"}
        else:
            payload = {"text": text, "voice_id": voice, "audio_encoding": "WAV"}
        data = _queue_resolve(
            get_api_key(), _queue_submit(get_api_key(), model, payload)
        )
        _save_media(data, output)
        click.echo(f"saved {output} · {model} · {voice}")
