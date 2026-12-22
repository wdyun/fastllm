#!/usr/bin/env python3
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_API_DIR = Path(__file__).resolve().parent
ORIGINAL_SYS_PATH = list(sys.path)
sys.path = [
    path for path in sys.path
    if Path(path or os.getcwd()).resolve() != TEST_API_DIR
]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.fastllm_pytools.chat_template import normalize_conversation  # noqa: E402
from tools.fastllm_pytools.openai_server.fastllm_completion import (  # noqa: E402
    FastLLmCompletion,
)
from tools.fastllm_pytools.openai_server.protocal.openai_protocol import (  # noqa: E402
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from tools.fastllm_pytools.openai_server.tool_parsers import (  # noqa: E402
    MuseToolParser,
    ToolParserManager,
)
from tools.fastllm_pytools.openai_server.toolcall_parser import (  # noqa: E402
    FunctionCallParser,
)
sys.path[:] = ORIGINAL_SYS_PATH


class _Tokenizer:
    def get_vocab(self):
        return {}


def _weather_tool():
    return {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }


TOOL_WIRE = (
    "正在为您查询北京现在的天气。"
    "<atem:function_calls>\n"
    '<atem:invoke name="get_weather">\n'
    '<atem:parameter name="city">北京</atem:parameter>\n'
    "</atem:invoke>\n"
    "</atem:function_calls>"
)
CHANNEL_WIRE = (
    " to=self<|message|>need weather<|eom|>"
    "<|start|>assistant to=commentary<|message|>"
    + TOOL_WIRE +
    "<|eom|><|start|>assistant to=get_weather<|message|>"
    "<|eom|>"
)


class FakeMuseToolModel:
    default_generation_config = {
        "repetition_penalty": 1.0,
        "top_p": 0.8,
        "top_k": 1,
        "temperature": 1.0,
    }
    force_chat_template = False
    tool_call_parser = "auto"
    hf_tokenizer = _Tokenizer()

    def __init__(self, output=CHANNEL_WIRE):
        self.output = output

    def get_type(self):
        return "muse_glimmer"

    def _is_deepseek_v4(self):
        return False

    def get_input_token_len(self, messages, **kwargs):
        return 17

    def launch_stream_response(self, query, **kwargs):
        return 101

    def stream_response_handle_async(self, handle):
        async def generator():
            yield self.output

        return generator()

    def abort_handle(self, handle):
        raise AssertionError("abort_handle should not be called")


class RawRequest:
    async def is_disconnected(self):
        return False


def completion(model=None):
    instance = FastLLmCompletion.__new__(FastLLmCompletion)
    instance.model_name = "muse-glimmer"
    instance.model = model or FakeMuseToolModel()
    instance.think = False
    instance.enable_thinking = True
    instance.hide_input = True
    instance.conversation_handles = {}
    return instance


def request(**kwargs):
    values = {
        "model": "muse-glimmer",
        "messages": [{"role": "user", "content": "北京天气"}],
        "tools": [_weather_tool()],
        "max_tokens": 128,
    }
    values.update(kwargs)
    return ChatCompletionRequest(**values)


class MuseToolParserTest(unittest.IsolatedAsyncioTestCase):
    def test_auto_detection_selects_muse(self):
        self.assertIs(
            ToolParserManager.get_tool_parser_auto(
                "muse_glimmer", "<atem:function_calls>"),
            MuseToolParser,
        )
        self.assertIs(
            ToolParserManager.get_tool_parser_auto(
                "unknown", "<atem:function_calls>"),
            MuseToolParser,
        )

    def test_non_stream_extracts_commentary_and_typed_arguments(self):
        response = ChatCompletionRequest(
            model="muse", messages=[{"role": "user", "content": "x"}],
            tools=[{
                "type": "function",
                "function": {
                    "name": "tool",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "count": {"type": "integer"},
                            "enabled": {"type": "boolean"},
                            "options": {"type": "object"},
                            "text": {"type": "string"},
                        },
                    },
                },
            }],
        )
        wire = (
            "<atem:function_calls>\n"
            '<atem:invoke name="tool">\n'
            '<atem:parameter name="count">42</atem:parameter>\n'
            '<atem:parameter name="enabled">true</atem:parameter>\n'
            '<atem:parameter name="options">{"a": 1}</atem:parameter>\n'
            '<atem:parameter name="text">  padded  </atem:parameter>\n'
            "</atem:invoke>\n"
            "</atem:function_calls>"
        )
        result = MuseToolParser(_Tokenizer()).extract_tool_calls(
            "prefix " + wire, response)

        self.assertTrue(result.tools_called)
        self.assertEqual(result.content, "prefix ")
        call = result.tool_calls[0]
        self.assertEqual(call.function.name, "tool")
        self.assertEqual(
            json.loads(call.function.arguments),
            {"count": 42, "enabled": True, "options": {"a": 1},
             "text": "  padded  "},
        )

    def test_streaming_is_safe_at_every_chunk_boundary(self):
        response = ChatCompletionRequest(
            model="muse", messages=[{"role": "user", "content": "x"}],
            tools=[_weather_tool()],
        )
        for chunk_size in (1, 2, 5, 13, len(TOOL_WIRE)):
            with self.subTest(chunk_size=chunk_size):
                parser = MuseToolParser(_Tokenizer())
                parser_wrapper = FunctionCallParser.from_request(
                    response, tool_parser_name="muse", parser=parser)
                previous = current = ""
                content = ""
                calls = []
                for offset in range(0, len(TOOL_WIRE), chunk_size):
                    delta = TOOL_WIRE[offset:offset + chunk_size]
                    current += delta
                    parsed = parser_wrapper.parse_stream_chunk(
                        previous_text=previous,
                        current_text=current,
                        delta_text=delta,
                        previous_token_ids=[],
                        current_token_ids=[],
                        delta_token_ids=[],
                    )
                    content += parsed.content or ""
                    calls.extend(parsed.valid_tool_calls)
                    previous = current

                self.assertEqual(content, "正在为您查询北京现在的天气。")
                self.assertEqual(len(calls), 1)
                call = calls[0]
                self.assertEqual(call.function.name, "get_weather")
                self.assertEqual(json.loads(call.function.arguments),
                                 {"city": "北京"})
                self.assertNotIn("<atem", content)

    async def test_chat_completion_returns_native_tool_calls(self):
        response = await completion().create_chat_completion(
            request(), RawRequest())

        self.assertIsInstance(response, ChatCompletionResponse)
        choice = response.choices[0]
        self.assertEqual(choice.finish_reason, "tool_calls")
        self.assertEqual(choice.message.reasoning_content, "need weather")
        self.assertEqual(choice.message.content,
                         "正在为您查询北京现在的天气。")
        self.assertEqual(len(choice.message.tool_calls), 1)
        call = choice.message.tool_calls[0]
        self.assertEqual(call.function.name, "get_weather")
        self.assertEqual(json.loads(call.function.arguments),
                         {"city": "北京"})

    async def test_streaming_chat_completion_emits_tool_delta(self):
        stream, _ = await completion().create_chat_completion(
            request(stream=True), RawRequest())
        payloads = []
        async for chunk in stream:
            for line in chunk.splitlines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                payloads.append(json.loads(line[6:]))

        tool_calls = [
            call
            for payload in payloads
            for call in (payload.get("choices", [{}])[0]
                         .get("delta", {}).get("tool_calls") or [])
        ]
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["function"]["name"], "get_weather")
        self.assertEqual(
            json.loads(tool_calls[0]["function"]["arguments"]),
            {"city": "北京"})
        self.assertEqual(payloads[-1]["choices"][0]["finish_reason"],
                         "tool_calls")
        visible = "".join(
            payload.get("choices", [{}])[0].get("delta", {}).get("content") or ""
            for payload in payloads)
        self.assertNotIn("<atem", visible)

    def test_muse_tool_history_arguments_are_deserialized(self):
        conversation = [{
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"city": "北京"}',
                },
            }],
        }]
        normalized = normalize_conversation("muse_glimmer", conversation)
        self.assertEqual(
            normalized[0]["tool_calls"][0]["function"]["arguments"],
            {"city": "北京"})
        # Input conversation must not be mutated in place.
        self.assertEqual(
            conversation[0]["tool_calls"][0]["function"]["arguments"],
            '{"city": "北京"}')


if __name__ == "__main__":
    unittest.main()
