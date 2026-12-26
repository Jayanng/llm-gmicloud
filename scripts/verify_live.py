"""Live verification for llm-gmicloud. Needs GMI_CLOUD_API_KEY set.

Runs catalog refresh, streaming chat, tool calling, JSON schema,
vision attachment, image generation and speech generation against
the real GMI Cloud API and prints one JSON summary.
"""

import json
import os
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import llm


def make_png(path: Path) -> None:
    width, height = 200, 100
    rows = []
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            if (x - 50) ** 2 + (y - 50) ** 2 < 30**2:
                row += bytes([255, 0, 0])
            elif 130 < x < 180 and 25 < y < 75:
                row += bytes([0, 0, 255])
            else:
                row += bytes([255, 255, 255])
        rows.append(bytes(row))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(b"".join(rows)))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def run_cli(*args: str) -> str:
    result = subprocess.run(
        [sys.executable, "-m", "llm", *args],
        capture_output=True,
        check=False,
        text=True,
        timeout=600,
        env=os.environ,
    )
    if result.returncode != 0:
        raise SystemExit(f"llm {' '.join(args)} failed: {result.stderr[-1000:]}")
    return result.stdout.strip()


def main() -> None:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    start = time.time()
    summary["refresh"] = run_cli("gmicloud", "refresh")
    summary["refresh_secs"] = round(time.time() - start, 2)
    models = run_cli("gmicloud", "models", "--cheapest")
    summary["models_head"] = models.splitlines()[:4]
    summary["models_tail"] = models.splitlines()[-1]

    model = llm.get_model("gmicloud/zai-org/GLM-5.3-Flash")
    start = time.time()
    response = model.prompt("Reply with exactly: harbour lights")
    summary["chat"] = response.text().strip()
    summary["chat_secs"] = round(time.time() - start, 2)
    summary["chat_usage"] = [response.input_tokens, response.output_tokens]

    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        return f"sunny in {city}"

    response = model.prompt(
        "What is the weather in Paris? Use the tool.",
        tools=[llm.Tool.function(get_weather)],
    )
    calls = response.tool_calls()
    summary["tool_calls"] = [{"name": c.name, "arguments": c.arguments} for c in calls]
    if calls:
        follow = response.reply(
            tool_results=[
                llm.ToolResult(
                    name=calls[0].name,
                    output="sunny in Paris",
                    tool_call_id=calls[0].tool_call_id,
                )
            ]
        )
        summary["tool_followup"] = follow.text().strip()[:200]

    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}, "temp": {"type": "integer"}},
        "required": ["city", "temp"],
        "additionalProperties": False,
    }
    response = model.prompt(
        "Return JSON for Paris at 21 degrees.", schema=schema, stream=False
    )
    summary["schema"] = response.text().strip()[:200]

    png = out_dir / "shapes.png"
    make_png(png)
    vision = llm.get_model("gmicloud/google/gemini-3.6-flash")
    start = time.time()
    response = vision.prompt(
        "What shapes and colours are in this image? One short sentence.",
        attachments=[llm.Attachment(path=str(png))],
    )
    summary["vision"] = response.text().strip()
    summary["vision_secs"] = round(time.time() - start, 2)

    image_out = out_dir / "generated.png"
    start = time.time()
    summary["image"] = run_cli(
        "gmicloud",
        "image",
        "harbour lights before rain, flat illustration",
        "-o",
        str(image_out),
    )
    summary["image_bytes"] = image_out.stat().st_size
    summary["image_secs"] = round(time.time() - start, 2)

    voice_out = out_dir / "voice.wav"
    start = time.time()
    summary["speak"] = run_cli(
        "gmicloud",
        "speak",
        "The harbour lights came on before the rain.",
        "-o",
        str(voice_out),
    )
    summary["speak_bytes"] = voice_out.stat().st_size
    summary["speak_secs"] = round(time.time() - start, 2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
