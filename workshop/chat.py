"""Render native Qwen and Liquid chat turns and parse their complete tool calls."""

from __future__ import annotations

import ast
import json
import re

from .environment import TOOLS


_QWEN_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_LFM2_BLOCK = re.compile(r"<\|tool_call_start\|>(.*?)<\|tool_call_end\|>", re.DOTALL)


def parse_qwen_calls(text):
    """Parse closed tool-call blocks in order, using None for invalid JSON."""
    calls = []
    for raw in _QWEN_BLOCK.findall(text):
        try:
            calls.append(json.loads(raw))
        except ValueError:
            calls.append(None)
    return calls


def parse_lfm2_calls(text):
    """Read Liquid’s Python-style tool calls as syntax without executing them."""
    calls = []
    for block in _LFM2_BLOCK.findall(text):
        try:
            nodes = ast.parse(block.strip(), mode="eval").body
            if not isinstance(nodes, ast.List):
                raise ValueError
            for node in nodes.elts:
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
                    calls.append(None)
                    continue
                arguments = {}
                for kw in node.keywords:
                    if kw.arg is None or kw.arg in arguments or not isinstance(kw.value, ast.Constant):
                        break
                    arguments[kw.arg] = kw.value.value
                else:
                    calls.append(dict(name=node.func.id, arguments=arguments))
                    continue
                calls.append(None)
        except (ValueError, SyntaxError):
            calls.append(None)
    return calls


class Chat:
    """Encode the initial prompt and append later turns while preserving previously sampled tokens."""

    _MARK = "\x00assistant turn\x00"

    def __init__(self, tokenizer, chat_template=None):
        from transformers import PretrainedConfig

        config, _ = PretrainedConfig.get_config_dict(tokenizer.name_or_path)
        family = config.get("model_type")
        if family == "lfm2":
            self.tools = [tool["function"] for tool in TOOLS]
            self._parse_calls = parse_lfm2_calls
        elif family == "qwen3":
            self.tools = TOOLS
            self._parse_calls = parse_qwen_calls
        else:
            raise ValueError(f"Unsupported model_type {family!r}. Use Qwen3 or an LFM2 instruct checkpoint.")
        self.tok, self.template = tokenizer, chat_template
        self._close_text = self._after([], add_generation_prompt=False)
        self.close = self.tok.encode(self._close_text, add_special_tokens=False)

    def _render(self, messages, add_generation_prompt):
        return self.tok.apply_chat_template(
            messages,
            tools=self.tools,
            chat_template=self.template,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
            enable_thinking=False,
        )

    def _after(self, messages, add_generation_prompt=True):
        """Use a placeholder assistant turn to isolate the suffix rendered by the native template."""
        turn = [{"role": "user", "content": "."}, {"role": "assistant", "content": self._MARK}]
        return self._render(turn + messages, add_generation_prompt).split(self._MARK, 1)[1]

    def prompt(self, messages) -> list[int]:
        return self.tok.encode(self._render(messages, True), add_special_tokens=False)

    def then(self, messages, last_token) -> list[int]:
        """Encode the next messages, adding only the turn delimiter tokens still missing."""
        text = self._after(messages)
        if not text.startswith(self._close_text):
            raise ValueError("the chat template does not render messages after an assistant turn as an append")
        close = self.close[1:] if self.close and last_token == self.close[0] else self.close
        return close + self.tok.encode(text[len(self._close_text) :], add_special_tokens=False)

    def tool_calls(self, ids):
        """Read complete tool calls from one sampled response in the checkpoint’s native format."""
        return self._parse_calls(self.tok.decode(ids, skip_special_tokens=False))
