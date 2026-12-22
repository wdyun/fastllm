# SPDX-License-Identifier: Apache-2.0
"""Parser for Muse-Glimmer's ATEM XML function-call protocol.

The canonical wire format is::

    <atem:function_calls>
    <atem:invoke name="get_weather">
    <atem:parameter name="city">Beijing</atem:parameter>
    </atem:invoke>
    </atem:function_calls>

Muse may also emit user-visible ``commentary`` before the block in the same
assistant turn. The inherited extraction logic keeps that normal text while
removing the tool-call markup from assistant content.
"""

import regex as re

from ..protocal.openai_protocol import ChatCompletionRequest
from ..tool_schema import decode_xml_parameter
from .abstract_tool_parser import ToolParserManager
from .dots_tool_parser import DotsToolParser


@ToolParserManager.register_module(["muse", "muse_glimmer", "muse_glimmer_text"])
class MuseToolParser(DotsToolParser):
    tool_call_start_token = "<atem:function_calls>"
    tool_call_end_token = "</atem:function_calls>"

    _block_regex = re.compile(
        rf"{re.escape(tool_call_start_token)}\s*(.*?)\s*"
        rf"{re.escape(tool_call_end_token)}",
        re.DOTALL,
    )
    _invoke_regex = re.compile(
        r"<atem:invoke\s+name\s*=\s*(?P<name>[^>]+)>"
        r"(?P<body>.*?)</atem:invoke>",
        re.DOTALL,
    )
    _parameter_regex = re.compile(
        r"<atem:parameter\s+name\s*=\s*(?P<name>[^>]+)>"
        r"(?P<value>.*?)</atem:parameter>",
        re.DOTALL,
    )

    @staticmethod
    def _resolved_parameter_type(parameter_type):
        if isinstance(parameter_type, list):
            parameter_type = next(
                (item for item in parameter_type if item != "null"), "string")
        if parameter_type is None:
            return "string"
        return str(parameter_type).strip().lower()

    def _parse_xml_invoke(self, match, tools):
        name = self._extract_name(match.group("name"))
        properties, definitions = self._tool_schema(name, tools)
        arguments = {}
        for parameter in self._parameter_regex.finditer(match.group("body")):
            parameter_name = self._extract_name(parameter.group("name"))
            raw_value = decode_xml_parameter(parameter.group("value"))
            parameter_type = "string"
            if parameter_name in properties:
                parameter_type = (
                    self._resolve_param_type(
                        properties[parameter_name], definitions)
                    or "string"
                )
            resolved_type = self._resolved_parameter_type(parameter_type)
            if resolved_type in {"string", "str", "text"}:
                # Muse's template keeps string values verbatim, including
                # leading/trailing spaces and newlines.
                value = raw_value
            elif resolved_type in {"object", "array"}:
                value = self._convert_param_value(raw_value, parameter_type)
            else:
                value = self._convert_param_value(
                    raw_value.strip(), parameter_type)
            arguments[parameter_name] = value
        return {"name": name, "arguments": arguments}

    def _parse_block(self, content, tools):
        calls = [
            self._parse_xml_invoke(match, tools)
            for match in self._invoke_regex.finditer(content)
        ]
        if not calls:
            raise ValueError("Muse tool-call block contains no atem invoke")
        return calls

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ):
        return super().extract_tool_calls(model_output, request)
