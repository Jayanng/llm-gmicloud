import json

import llm
import pytest
from click.testing import CliRunner

import llm_gmicloud as plugin


def test_snapshot_catalog_loads():
    catalog = plugin.load_catalog()
    assert len(catalog) >= 50
    assert all(entry["id"] for entry in catalog)


def test_price_and_context_formatting():
    model = {"pricing": {"prompt": "0.000000150", "completion": "0.000000500"}}
    assert plugin.price_per_million(model, "prompt") == pytest.approx(0.15)
    assert plugin.format_price(0.15) == "0.15"
    assert plugin.format_price(None) == "-"
    assert plugin.format_context(1048576) == "1M"
    assert plugin.format_context(131072) == "131K"
    assert plugin.format_context(None) == "-"


def test_sort_cheapest():
    models = [
        {"id": "b", "pricing": {"prompt": "0.000002", "completion": "0.000002"}},
        {"id": "a", "pricing": {"prompt": "0.000001", "completion": "0.000001"}},
        {"id": "c", "pricing": {}},
    ]
    assert [m["id"] for m in plugin.sort_cheapest(models)] == ["a", "b", "c"]


def test_register_models_names_and_capabilities():
    registered = []
    plugin.register_models(lambda sync, async_=None: registered.append((sync, async_)))
    assert len(registered) == len(plugin.load_catalog())
    by_id = {sync.model_id: sync for sync, _ in registered}
    vision = by_id["gmicloud/google/gemini-3.6-flash"]
    assert "image/png" in vision.attachment_types
    audio = by_id["gmicloud/google/gemini-3.1-flash-lite-preview"]
    assert "audio/wav" in audio.attachment_types
    plain = by_id["gmicloud/zai-org/GLM-5.3-Flash"]
    assert plain.attachment_types == frozenset()
    assert plain.supports_tools and plain.supports_schema and plain.can_stream
    assert plain.needs_key == "gmicloud"
    assert plain.key_env_var == "GMI_CLOUD_API_KEY"


def _prompt(model, text="hi", **kwargs):
    return llm.Prompt(text, model, **kwargs)


def test_build_payload_defaults_and_tools():
    model = plugin.GmicloudModel("zai-org/GLM-5.3-Flash")
    tool = llm.Tool(
        name="get_weather",
        description="Weather",
        input_schema={"type": "object", "properties": {"city": {"type": "string"}}},
    )
    prompt = _prompt(model, tools=[tool])
    prompt.options = model.Options(temperature=0.5)
    payload = plugin.build_payload(model._gmi_model_id, prompt, None, True)
    assert payload["model"] == "zai-org/GLM-5.3-Flash"
    assert payload["max_completion_tokens"] == 1000
    assert payload["stream_options"] == {"include_usage": True}
    assert payload["temperature"] == 0.5
    assert payload["tools"][0]["function"]["name"] == "get_weather"
    assert payload["messages"][-1] == {"role": "user", "content": "hi"}


def test_build_payload_schema():
    model = plugin.GmicloudModel("zai-org/GLM-5.3-Flash")
    schema = {"type": "object", "properties": {"name": {"type": "string"}}}
    prompt = _prompt(model, schema=schema)
    prompt.options = model.Options()
    payload = plugin.build_payload(model._gmi_model_id, prompt, None, False)
    assert payload["response_format"]["type"] == "json_schema"
    assert (
        payload["response_format"]["json_schema"]["schema"]["additionalProperties"]
        is False
    )


def test_attachment_parts():
    image = llm.Attachment(type="image/png", content=b"\x89PNG")
    part = plugin._attachment_part(image)
    assert part["image_url"]["url"].startswith("data:image/png;base64,")
    audio = llm.Attachment(type="audio/wav", content=b"RIFF")
    part = plugin._attachment_part(audio)
    assert part["input_audio"]["format"] == "wav"


class FakeResponse:
    status_code = 200
    text = ""

    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


def test_execute_non_stream(monkeypatch):
    data = {
        "choices": [
            {
                "message": {
                    "content": "hello",
                    "reasoning_content": "thinking",
                    "tool_calls": [
                        {
                            "id": "call1",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Paris"}',
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
    }
    monkeypatch.setattr(plugin.httpx, "post", lambda *a, **k: FakeResponse(data))
    model = plugin.GmicloudModel("zai-org/GLM-5.3-Flash")
    response = model.prompt("hi", key="test", stream=False)
    assert response.text() == "hello"
    assert response.input_tokens == 3
    assert response.output_tokens == 5
    calls = response.tool_calls()
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == {"city": "Paris"}


class FakeStream:
    status_code = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_lines(self):
        lines = [
            {"choices": [{"delta": {"reasoning_content": "think"}}]},
            {"choices": [{"delta": {"content": "hel"}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "content": "lo",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c1",
                                    "function": {
                                        "name": "get_",
                                        "arguments": '{"ci',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "name": "weather",
                                        "arguments": 'ty": "Paris"}',
                                    },
                                }
                            ]
                        }
                    }
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 4},
            },
        ]
        for line in lines:
            yield "data: " + json.dumps(line)
        yield "data: [DONE]"


def test_execute_stream(monkeypatch):
    monkeypatch.setattr(plugin.httpx, "stream", lambda *a, **k: FakeStream())
    model = plugin.GmicloudModel("zai-org/GLM-5.3-Flash")
    response = model.prompt("hi", key="test")
    assert response.text() == "hello"
    assert response.input_tokens == 2
    calls = response.tool_calls()
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == {"city": "Paris"}


def test_execute_http_error(monkeypatch):
    class Bad(FakeResponse):
        status_code = 401
        text = "bad key"

    monkeypatch.setattr(plugin.httpx, "post", lambda *a, **k: Bad({}))
    model = plugin.GmicloudModel("zai-org/GLM-5.3-Flash")
    with pytest.raises(plugin.GmicloudError):
        model.prompt("hi", key="test", stream=False).text()


def test_extract_media():
    data = {"outcome": {"media_urls": ["https://example.com/a.png"]}}
    assert plugin.extract_media_urls(data) == ["https://example.com/a.png"]
    data = {"outcome": {"audio_url": "https://example.com/a.wav"}}
    assert plugin.extract_media_urls(data) == ["https://example.com/a.wav"]
    import base64

    encoded = base64.b64encode(b"PNGDATA").decode()
    data = {
        "outcome": {
            "candidates": [{"content": {"parts": [{"inlineData": {"data": encoded}}]}}]
        }
    }
    assert plugin.extract_inline_image(data) == b"PNGDATA"


def test_download_media_rejects_http():
    with pytest.raises(plugin.click.ClickException):
        plugin.download_media("http://example.com/a.png")


def test_models_command():
    import click

    @click.group()
    def cli():
        pass

    plugin.register_commands(cli)
    result = CliRunner().invoke(cli, ["gmicloud", "models", "--cheapest"])
    assert result.exit_code == 0
    assert "MODEL" in result.output
    assert "models" in result.output


def test_fetch_catalog(monkeypatch):
    data = {
        "data": [
            {
                "id": "a/b",
                "name": "B",
                "context_length": 1000,
                "pricing": {"prompt": "0.1", "completion": "0.2", "extra": "x"},
            },
            {"name": "no id"},
        ]
    }
    monkeypatch.setattr(plugin.httpx, "get", lambda *a, **k: FakeResponse(data))
    catalog = plugin.fetch_catalog("key")
    assert catalog == [
        {
            "id": "a/b",
            "name": "B",
            "context_length": 1000,
            "pricing": {
                "prompt": "0.1",
                "completion": "0.2",
                "input_cache_read": None,
            },
        }
    ]


def test_strict_schema_normalization():
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "nested": {"type": "object", "properties": {"x": {"type": "integer"}}},
        },
    }
    normalized = plugin._strict_schema(schema)
    assert normalized["additionalProperties"] is False
    assert normalized["required"] == ["name", "nested"]
    assert normalized["properties"]["nested"]["additionalProperties"] is False


def test_download_media_rejects_private():
    with pytest.raises(plugin.click.ClickException):
        plugin.download_media("https://127.0.0.1/a.png")
    with pytest.raises(plugin.click.ClickException):
        plugin.download_media("https://localhost/a.png")
