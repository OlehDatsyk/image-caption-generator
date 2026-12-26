"""VisionCaptionClient through the real OpenAI SDK, with HTTP served by a mock transport.

The API tests replace the whole caption service with a fake, so these are
the tests that would notice the SDK and the Responses API calls disagreeing.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

from config import Settings
from exceptions import VisionServiceError
from openai_client import VisionCaptionClient
from schemas import CaptionMode, CaptionTone

CAPTION = {
    "caption": "A red square.",
    "detailed_description": "A single red square on a plain background.",
    "alt_text": "Red square",
    "tags": ["red", "square"],
    "mood": "calm",
}
IMAGE = "data:image/png;base64,iVBORw0KGgo="


def _response(text: str) -> dict:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "gpt-4o-mini",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


def _sse(*events: dict) -> bytes:
    lines = []
    for number, event in enumerate(events):
        event = {**event, "sequence_number": number}
        lines.append(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n")
    return "".join(lines).encode()


def _client(handler) -> tuple[VisionCaptionClient, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    client = VisionCaptionClient(Settings(OPENAI_API_KEY="sk-test"))
    client._client = AsyncOpenAI(  # noqa: SLF001 - swap in the mock transport
        api_key="sk-test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(record)),
        max_retries=0,
    )
    return client, requests


def _caption(client: VisionCaptionClient) -> dict:
    return asyncio.run(
        client.generate_caption(
            image_data_url=IMAGE,
            mode=CaptionMode.STANDARD,
            tone=CaptionTone.NEUTRAL,
            language="en",
        )
    )


def test_generate_caption_returns_structured_fields():
    client, requests = _client(lambda r: httpx.Response(200, json=_response(json.dumps(CAPTION))))

    assert _caption(client) == CAPTION

    sent = json.loads(requests[0].content)
    assert requests[0].url.path == "/v1/responses"
    assert sent["text"]["format"]["type"] == "json_schema"
    assert sent["input"][0]["content"][1] == {"type": "input_image", "image_url": IMAGE}


def test_generate_caption_wraps_api_errors():
    client, _ = _client(
        lambda r: httpx.Response(
            401, json={"error": {"message": "Incorrect API key", "type": "invalid_request_error"}}
        )
    )

    with pytest.raises(VisionServiceError):
        _caption(client)


def test_stream_caption_yields_text_deltas():
    final = _response("A red square.")
    body = _sse(
        {"type": "response.created", "response": {**final, "status": "in_progress", "output": []}},
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {**final["output"][0], "status": "in_progress", "content": []},
        },
        {
            "type": "response.content_part.added",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "output_text", "text": "", "annotations": []},
        },
        *(
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": piece,
                "logprobs": [],
            }
            for piece in ["A red", " square."]
        ),
        {"type": "response.completed", "response": final},
    )
    client, _ = _client(
        lambda r: httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
    )

    async def collect() -> list[str]:
        return [
            chunk
            async for chunk in client.stream_caption(
                image_data_url=IMAGE,
                mode=CaptionMode.DETAILED,
                tone=CaptionTone.CREATIVE,
                language="en",
            )
        ]

    assert asyncio.run(collect()) == ["A red", " square."]


def test_client_can_be_created_without_an_api_key():
    # The app builds this client at startup; without a key it must still
    # start, so that /api/health reports configured=false and the caption
    # routes answer 503 instead of the server failing to boot.
    VisionCaptionClient(Settings(OPENAI_API_KEY=""))
