#!/usr/bin/env python3
import copy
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

from tools.fastllm_pytools.openai_server.fastllm_completion import (  # noqa: E402
    FastLLmCompletion,
)
from tools.fastllm_pytools.openai_server.fastllm_model import (  # noqa: E402
    FastLLmModel,
)
from tools.fastllm_pytools.openai_server.protocal.openai_protocol import (  # noqa: E402
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from tools.fastllm_pytools.webui_reasoning import split_reasoning  # noqa: E402
sys.path[:] = ORIGINAL_SYS_PATH


THINKING = "to=self"
REPLY = "to=user"


class FakeMuseModel:
    default_generation_config = {
        "repetition_penalty": 1.0,
        "top_p": 0.8,
        "top_k": 1,
        "temperature": 1.0,
    }
    force_chat_template = False
    tool_call_parser = "auto"
    hf_tokenizer = None

    def __init__(
        self,
        output=(
            " to=self<|message|>brief thought<|eom|>"
            "<|start|>assistant to=user<|message|>42"
        ),
    ):
        self.output = output
        self.input_kwargs = None
        self.launch_kwargs = None
        self.input_messages = None

    def get_type(self):
        return "muse_glimmer"

    def _is_deepseek_v4(self):
        return False

    def get_input_token_len(
        self,
        messages,
        enable_thinking=False,
        tools=None,
        thinking_effort=None,
        tool_choice=None,
        chat_template_kwargs=None,
    ):
        self.input_messages = copy.deepcopy(messages)
        self.input_kwargs = {
            "enable_thinking": enable_thinking,
            "chat_template_kwargs": copy.deepcopy(chat_template_kwargs),
        }
        return 17

    def launch_stream_response(
        self,
        query,
        max_length=8192,
        min_length=0,
        do_sample=True,
        top_p=0.8,
        top_k=1,
        temperature=1.0,
        repeat_penalty=1.0,
        tools=None,
        one_by_one=True,
        enable_thinking=None,
        images=None,
        videos=None,
        stop_token_ids=None,
        chat_template_kwargs=None,
    ):
        self.launch_kwargs = {
            "enable_thinking": enable_thinking,
            "chat_template_kwargs": copy.deepcopy(chat_template_kwargs),
        }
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
    instance.model = model or FakeMuseModel()
    instance.think = False
    instance.enable_thinking = True
    instance.hide_input = True
    instance.conversation_handles = {}
    return instance


def request(**kwargs):
    values = {
        "model": "muse-glimmer",
        "messages": [{"role": "user", "content": "answer"}],
        "max_tokens": 128,
    }
    values.update(kwargs)
    return ChatCompletionRequest(**values)


class MuseReasoningTest(unittest.IsolatedAsyncioTestCase):
    def test_native_channels_are_always_parsed(self):
        instance = completion()
        self.assertTrue(instance._uses_tagged_reasoning_response(True))
        self.assertTrue(instance._uses_tagged_reasoning_response(False))

    def test_non_stream_splits_reasoning_and_content(self):
        wire = (
            " to=self<|message|>brief thought<|eom|>"
            "<|start|>assistant to=user<|message|>42"
        )
        content, reasoning = completion()._split_reasoning_response(wire, True)

        self.assertEqual(reasoning, "brief thought")
        self.assertEqual(content, "42")
        self.assertNotIn("<|", reasoning + content)

    def test_truncated_thinking_is_reasoning_only(self):
        content, reasoning = completion()._split_reasoning_response(
            " to=self<|message|>unfinished thought", True)

        self.assertEqual(content, "")
        self.assertEqual(reasoning, "unfinished thought")

    def test_plain_output_without_channels_is_content(self):
        content, reasoning = completion()._split_reasoning_response(
            "plain answer", True)

        self.assertEqual(content, "plain answer")
        self.assertIsNone(reasoning)

    def test_streaming_is_safe_at_every_byte_boundary(self):
        wire = (
            " to=self<|message|>think step<|eom|>"
            "<|start|>assistant to=user<|message|>final answer"
        )
        for chunk_size in (1, 2, 7, len(wire)):
            with self.subTest(chunk_size=chunk_size):
                state = completion()._new_reasoning_state(True)
                reasoning = ""
                content = ""
                for offset in range(0, len(wire), chunk_size):
                    messages, content_delta = (
                        completion()._consume_tagged_reasoning_delta(
                            wire[offset:offset + chunk_size], state))
                    reasoning += "".join(
                        message.reasoning_content or ""
                        for message in messages)
                    content += content_delta
                tail = completion()._finish_reasoning_delta(state)
                if tail is not None:
                    reasoning += tail.reasoning_content or ""
                    content += tail.content or ""

                self.assertEqual(reasoning, "think step")
                self.assertEqual(content, "final answer")
                self.assertNotIn("<|", reasoning + content)

    def test_plain_streaming_is_safe_at_every_byte_boundary(self):
        wire = "plain answer"
        for chunk_size in (1, 2, 5, len(wire)):
            with self.subTest(chunk_size=chunk_size):
                state = completion()._new_reasoning_state(True)
                content = ""
                for offset in range(0, len(wire), chunk_size):
                    messages, content_delta = (
                        completion()._consume_tagged_reasoning_delta(
                            wire[offset:offset + chunk_size], state))
                    self.assertEqual(messages, [])
                    content += content_delta
                tail = completion()._finish_reasoning_delta(state)
                if tail is not None:
                    content += tail.content or ""

                self.assertEqual(content, "plain answer")

    def test_effort_defaults_to_xhigh_and_falls_back(self):
        instance = completion()
        self.assertEqual(
            instance._resolve_muse_reasoning_effort(request()), "xhigh")
        for effort in ("low", "medium", "high", "xhigh"):
            with self.subTest(effort=effort):
                self.assertEqual(
                    instance._resolve_muse_reasoning_effort(
                        request(reasoning_effort=effort)),
                    effort,
                )
        for effort in ("none", "minimal", "max"):
            with self.subTest(effort=effort):
                self.assertEqual(
                    instance._resolve_muse_reasoning_effort(
                        request(reasoning_effort=effort)),
                    "xhigh",
                )
        with self.subTest(effort=75):
            self.assertEqual(
                instance._resolve_muse_reasoning_effort(
                    SimpleNamespace(reasoning_effort=75,
                                    chat_template_kwargs=None)),
                "xhigh",
            )

    def test_template_kwargs_precedence_and_default(self):
        instance = completion()
        options = {"reasoning_effort": "medium", "custom": "kept"}
        chat_request = request(reasoning_effort="low",
                               chat_template_kwargs=options)
        effort = instance._resolve_muse_reasoning_effort(chat_request)
        resolved = instance._resolve_chat_template_kwargs(
            chat_request, None, None, True,
            muse_reasoning_effort=effort)

        self.assertEqual(resolved, {
            "reasoning_effort": "low",
            "custom": "kept",
        })
        self.assertEqual(options["reasoning_effort"], "medium")
        default_effort = instance._resolve_muse_reasoning_effort(request())
        self.assertEqual(
            instance._resolve_chat_template_kwargs(
                request(), None, None, True,
                muse_reasoning_effort=default_effort),
            {"reasoning_effort": "xhigh"},
        )

    async def test_chat_completion_separates_channels(self):
        model = FakeMuseModel()
        response = await completion(model).create_chat_completion(
            request(reasoning_effort="low"), RawRequest())

        self.assertIsInstance(response, ChatCompletionResponse)
        self.assertEqual(response.choices[0].message.reasoning_content,
                         "brief thought")
        self.assertEqual(response.choices[0].message.content, "42")
        for kwargs in (model.input_kwargs, model.launch_kwargs):
            self.assertEqual(
                kwargs["chat_template_kwargs"],
                {"reasoning_effort": "low"})

    async def test_reasoning_history_is_forwarded_for_template(self):
        model = FakeMuseModel()
        await completion(model).create_chat_completion(
            request(messages=[
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "42",
                 "reasoning_content": "remember this"},
                {"role": "user", "content": "second"},
            ]),
            RawRequest())

        assistant = model.input_messages[1]
        self.assertEqual(assistant["content"], "42")
        self.assertEqual(assistant["reasoning_content"], "remember this")

    async def test_leaked_history_is_sanitized_before_rendering(self):
        model = FakeMuseModel()
        await completion(model).create_chat_completion(
            request(messages=[
                {"role": "user", "content": "first"},
                {"role": "assistant",
                 "content": ("to=self<|message|>old thought<|eom|>"
                             "<|start|>assistant to=user<|message|>42")},
                {"role": "user", "content": "second"},
            ]),
            RawRequest())

        assistant = model.input_messages[1]
        self.assertEqual(assistant["content"], "42")
        self.assertEqual(assistant["reasoning_content"], "old thought")

    def test_webui_fallback_splits_muse_channels(self):
        wire = (
            " to=self<|message|>work<|eom|>"
            "<|start|>assistant to=user<|message|>answer"
        )
        self.assertEqual(split_reasoning(wire), ("work", "answer"))

    def test_model_metadata_advertises_native_efforts(self):
        class Native:
            def get_max_input_len(self):
                return 131072

            def get_kv_cache_token_limit(self):
                return 131072

            def get_type(self):
                return "muse_glimmer"

        metadata = FastLLmModel("muse-glimmer", Native()).response["data"][0]
        self.assertEqual(
            metadata["supported_reasoning_efforts"],
            ["low", "medium", "high", "xhigh"])
        self.assertEqual(metadata["supportedReasoningEfforts"],
                         ["low", "medium", "high", "xhigh"])
        self.assertEqual(metadata["default_reasoning_effort"], "xhigh")
        self.assertEqual(metadata["defaultReasoningEffort"], "xhigh")


if __name__ == "__main__":
    unittest.main()
