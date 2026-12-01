"""Contract tests: reject invalid requests and preserve LangGraph tool semantics."""

import json
import unittest
from unittest.mock import patch

from codex_bridge.server import BridgeError, cli_environment, completion, decode_response, prepare_request, stream_chunks

TOOL = {"type": "function", "function": {"name": "get_order", "description": "Read an order",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                       "required": ["order_id"], "additionalProperties": False}}}


class BridgeContractTests(unittest.TestCase):
    def body(self, **extra):
        return {"model": "workshop-local", "messages": [{"role": "user", "content": "Where is my order?"}], **extra}

    def decode(self, output, **extra):
        body = self.body(**extra)
        _, schema, mode, tools, names = prepare_request(body)
        if mode == "schema_envelope":
            output = {"content": json.dumps(output)}
        return decode_response(json.dumps(output), body, schema, mode, tools, names)

    def test_function_arguments_are_validated(self):
        with self.assertRaises(BridgeError):
            self.decode({"content": "", "tool_calls": [{"name": "get_order", "arguments": '{"order_id": 42}'}]}, tools=[TOOL])

    def test_function_round_trip_preserves_id_and_arguments(self):
        message, reason = self.decode({"content": "", "tool_calls": [{"name": "get_order", "arguments": '{"order_id":"ORD-1"}'}]}, tools=[TOOL])
        self.assertEqual(reason, "tool_calls")
        call = message["tool_calls"][0]
        self.assertTrue(call["id"].startswith("call_"))
        self.assertEqual(json.loads(call["function"]["arguments"]), {"order_id": "ORD-1"})
        history = self.body(tools=[TOOL])
        history["messages"] += [message, {"role": "tool", "tool_call_id": call["id"], "content": "Delivered"}]
        prompt = prepare_request(history)[0]
        self.assertIn(call["id"], prompt)
        self.assertIn("Delivered", prompt)

    def test_forced_function_cannot_be_skipped(self):
        with self.assertRaises(BridgeError):
            self.decode({"content": "I guessed it", "tool_calls": []}, tools=[TOOL], tool_choice="required")

    def test_none_and_parallel_constraints(self):
        call = {"name": "get_order", "arguments": '{"order_id":"ORD-1"}'}
        for extra in ({"tool_choice": "none"}, {"parallel_tool_calls": False}):
            with self.subTest(extra=extra), self.assertRaises(BridgeError):
                self.decode({"content": "", "tool_calls": [call, call]}, tools=[TOOL], **extra)

    def test_json_judge_has_boolean_score(self):
        fmt = {"type": "json_schema", "json_schema": {"name": "score", "schema": {
            "type": "object", "properties": {"score": {"type": "boolean"}}, "required": ["score"]}}}
        result, reason = self.decode({"score": True}, response_format=fmt)
        self.assertIs(json.loads(result["content"])["score"], True)
        with self.assertRaises(BridgeError):
            self.decode({"score": "true"}, response_format=fmt)

    def test_optional_schema_fields_stay_optional(self):
        fmt = {"type": "json_schema", "json_schema": {"name": "optional", "schema": {
            "type": "object", "properties": {"email": {"type": "string"}}, "required": []}}}
        message, _ = self.decode({}, response_format=fmt)
        self.assertEqual(json.loads(message["content"]), {})

    def test_unsupported_controls_fail_instead_of_being_ignored(self):
        for extra in ({"n": 2}, {"temperature": 0.9}, {"max_tokens": 10}, {"tools": [{"type": "web_search"}]}):
            with self.subTest(extra=extra), self.assertRaises(BridgeError):
                prepare_request(self.body(**extra))

    def test_no_provider_auth_or_proxy_recursion_in_child_environment(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "secret", "CODEX_API_KEY": "secret", "OPENAI_BASE_URL": "local"}):
            child = cli_environment()
        self.assertFalse({"OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"} & child.keys())

    def test_response_reports_actual_backend_and_usage(self):
        class Backend:
            model = "test-backend"
            def complete(self, *_):
                return '{"content":"Hello","tool_calls":[]}', {"input_tokens": 20, "output_tokens": 3, "cached_input_tokens": 10}
        response = completion(self.body(), Backend())
        self.assertEqual(response["model"], "test-backend")
        self.assertEqual(response["usage"]["total_tokens"], 23)
        chunks = list(stream_chunks(response, True))
        self.assertEqual(chunks[0]["choices"][0]["delta"]["content"], "Hello")
        self.assertEqual(chunks[-1]["usage"], response["usage"])
        with self.assertRaises(BridgeError):
            completion(self.body(model="a-different-provider-model"), Backend())


if __name__ == "__main__":
    unittest.main()
