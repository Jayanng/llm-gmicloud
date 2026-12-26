# llm-gmicloud

Every GMI Cloud model in the [llm](https://llm.datasette.io/) CLI. One terminal for chat, vision, image and speech.

```bash
llm install llm-gmicloud
llm keys set gmicloud
```

## Models with prices

The full GMI Cloud catalog registers as `gmicloud/<model-id>` with zero YAML. Prices and context come from the live catalog endpoint.

```bash
llm gmicloud models --cheapest
llm gmicloud refresh
llm models | grep gmicloud
```

## Chat

```bash
llm -m gmicloud/zai-org/GLM-5.3-Flash "Explain tides in one line"
llm chat -m gmicloud/google/gemini-3.1-flash-lite-preview
```

Streaming, tool calling, JSON schema output and usage logging work through the standard llm interfaces. Reasoning text streams as reasoning events, separate from the answer.

## Vision and audio attachments

Models proven live with image input accept image attachments:

```bash
llm -m gmicloud/google/gemini-3.6-flash -a harbour.jpg "What is this?"
```

`gmicloud/google/gemini-3.1-flash-lite-preview` accepts WAV and MP3 audio attachments. Capability flags follow live evidence only, other catalog models register without attachment types until proven.

## Image and speech commands

```bash
llm gmicloud image "harbour lights before rain" -o harbour.png
llm gmicloud speak "The harbour lights came on" -o voice.wav
```

Both run through the GMI Cloud request queue and save the generated file locally. Image defaults to `gemini-2.5-flash-image`, speech defaults to `inworld-tts-2` voice Dennis. Pass `-m` for another GMI Cloud media model.

## Options

- `-o temperature 0.7`
- `-o top_p 0.9`
- `-o max_tokens 2000` (default 1000, reasoning models need headroom)
- `-o json_object true`

## Key

Set the key with `llm keys set gmicloud` or the `GMI_CLOUD_API_KEY` environment variable. Get a key from the [GMI Cloud console](https://console.gmicloud.ai/).

## Live verification

Verified live on 2026-12-26 against the GMI Cloud API: catalog refresh with 71 models, contexts and prices, streaming chat, tool calling, vision attachment, image generation and speech generation. Exact results are recorded in the repository release notes.

Community-maintained by Jayanng, GMI Cloud Ambassador. Not an official GMI Cloud or llm project. Apache-2.0.
