"""Loopback-only OpenAI Chat Completions subset backed by `codex exec`.

Function calls are generated as constrained JSON and returned to LangGraph;
Codex never executes the workshop's tools. There is no provider API fallback.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from dotenv import dotenv_values
from jsonschema import Draft202012Validator, ValidationError, SchemaError

from codex_bridge import DEFAULT_CODEX_MODEL, ROOT, RUNTIME

ALIAS = "workshop-local"
MAX_BODY = 2 * 1024 * 1024
JSON_ENVELOPE = {"type": "object", "properties": {"content": {"type": "string"}},
                 "required": ["content"], "additionalProperties": False}
DISABLED_FEATURES = (
    "shell_tool", "apps", "plugins", "hooks", "browser_use", "computer_use",
    "multi_agent", "multi_agent_v2", "image_generation", "view_image", "skill_search",
    "sleep_tool", "in_app_browser",
)


class BridgeError(Exception):
    def __init__(self, message, status=400, code="unsupported_request"):
        super().__init__(message)
        self.status, self.code = status, code


def prepare_request(body: dict):
    """Validate supported API semantics and make a constrained inference request."""
    if not isinstance(body, dict):
        raise BridgeError("Request must be an object.")
    allowed = {"model", "messages", "tools", "tool_choice", "parallel_tool_calls",
               "response_format", "stream", "stream_options", "temperature", "n"}
    unsupported = set(body) - allowed
    if unsupported:
        raise BridgeError("Unsupported fields: " + ", ".join(sorted(unsupported)))
    if body.get("n", 1) != 1:
        raise BridgeError("Only n=1 is supported.")
    # LangChain's configurable wrapper emits temperature=0. No sampling parameter
    # is silently sent to Codex: this legacy value is explicitly a no-op here.
    if body.get("temperature") not in (None, 0):
        raise BridgeError("Sampling temperature is not supported; omit it or use 0.")
    if not isinstance(body.get("stream", False), bool):
        raise BridgeError("stream must be a boolean.")
    options = body.get("stream_options") or {}
    if not isinstance(options, dict) or set(options) - {"include_usage"}:
        raise BridgeError("Only stream_options.include_usage is supported.")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BridgeError("messages must be a nonempty array.")
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in {"system", "developer", "user", "assistant", "tool"}:
            raise BridgeError("Unsupported message role.")
        content = msg.get("content")
        if isinstance(content, list):
            if any(not isinstance(p, dict) or p.get("type") != "text" or not isinstance(p.get("text"), str) for p in content):
                raise BridgeError("This adapter accepts text-only messages.")
        elif content is not None and not isinstance(content, str):
            raise BridgeError("Unsupported message content.")
    tools = {}
    for spec in body.get("tools") or []:
        if not isinstance(spec, dict) or spec.get("type") != "function":
            raise BridgeError("Only function tools are supported; hosted tools need a different integration.")
        fn = spec.get("function", {})
        name = fn.get("name")
        if not isinstance(name, str) or not name or name in tools:
            raise BridgeError("Tool names must be unique nonempty strings.")
        Draft202012Validator.check_schema(fn.get("parameters", {"type": "object"}))
        tools[name] = fn
    choice = body.get("tool_choice", "auto")
    if isinstance(choice, dict):
        if choice.get("type") != "function" or choice.get("function", {}).get("name") not in tools:
            raise BridgeError("The requested function is not in tools.")
        names = [choice["function"]["name"]]
    elif choice in ("auto", "required", "none"):
        names = [] if choice == "none" else list(tools)
    else:
        raise BridgeError("Unsupported tool_choice.")
    if choice == "required" and not names:
        raise BridgeError("tool_choice=required needs at least one tool.")
    response_format = body.get("response_format") or {"type": "text"}
    if not isinstance(response_format, dict) or response_format.get("type") not in {"text", "json_schema", "json_object"}:
        raise BridgeError("Unsupported response_format.")
    if response_format["type"] != "text" and names:
        raise BridgeError("Use either JSON response_format or function tools in one request, not both.")
    if response_format["type"] == "json_schema":
        schema = response_format.get("json_schema", {}).get("schema")
        if not isinstance(schema, dict):
            raise BridgeError("response_format.json_schema.schema is required.")
        Draft202012Validator.check_schema(schema)
        # TypedDict and optional-field schemas are not always in Codex's strict
        # output-schema dialect. Preserve their original semantics by generating
        # a JSON string, then validating it locally against the exact schema.
        mode = "schema_envelope"
    else:
        # A string for arguments avoids rewriting optional fields or recursive
        # function schemas to fit the backend's strict schema dialect. Validate
        # the decoded arguments against the original schema before returning.
        call = {"type": "object", "properties": {
            "name": {"type": "string", "enum": names or ["unused"]},
            "arguments": {"type": "string", "description": "JSON-encoded function arguments"}},
            "required": ["name", "arguments"], "additionalProperties": False}
        schema = {"type": "object", "properties": {
            "content": {"type": "string"},
            "tool_calls": {"type": "array", "items": call}},
            "required": ["content", "tool_calls"], "additionalProperties": False}
        mode = "json_object" if response_format["type"] == "json_object" else "envelope"
    request = {"messages": messages, "functions": [tools[n] for n in names],
               "tool_choice": choice, "parallel_tool_calls": body.get("parallel_tool_calls", True)}
    instruction = (
        "Return the next assistant message in the required envelope. content is the customer-facing answer, "
        "or an empty string while requesting a function. tool_calls is empty for a final answer. "
        "Each arguments value must be a JSON-encoded object matching that function's parameters. "
        "Honor tool_choice: required means call a tool; a specified function means call that function; "
        "none means do not call tools. If parallel_tool_calls is false return at most one call. "
        "Never execute tools yourself."
    )
    if mode == "schema_envelope":
        request["response_schema"] = schema
        instruction = ("Return an envelope with one field, content. Its value must be a JSON-encoded "
                       "response matching response_schema in the request. Preserve boolean, number, "
                       "null and string types. Do not put Markdown fences in content.")
    elif mode == "json_object":
        instruction += " content must itself be a JSON-encoded object."
    return instruction + "\n\nREQUEST:\n" + json.dumps(request, ensure_ascii=False), schema, mode, tools, names


def decode_response(text, body, schema, mode, tools, names):
    try:
        data = json.loads(text)
        if mode == "schema_envelope":
            Draft202012Validator(JSON_ENVELOPE).validate(data)
            value = json.loads(data["content"])
            Draft202012Validator(schema).validate(value)
            return {"role": "assistant", "content": json.dumps(value), "refusal": None}, "stop"
        Draft202012Validator(schema).validate(data)
        calls = data["tool_calls"]
        choice = body.get("tool_choice", "auto")
        if (choice == "required" or isinstance(choice, dict)) and not calls:
            raise ValueError("A required tool call was missing.")
        if body.get("parallel_tool_calls") is False and len(calls) > 1:
            raise ValueError("Parallel tool calls were disabled.")
        result_calls = []
        for call in calls:
            if call["name"] not in names:
                raise ValueError("The model requested an unavailable tool.")
            args = json.loads(call["arguments"])
            if not isinstance(args, dict):
                raise ValueError("Tool arguments must be an object.")
            Draft202012Validator(tools[call["name"]].get("parameters", {})).validate(args)
            result_calls.append({"id": "call_" + secrets.token_hex(12), "type": "function",
                                 "function": {"name": call["name"], "arguments": json.dumps(args)}})
        if mode == "json_object" and not isinstance(json.loads(data["content"]), dict):
            raise ValueError("Expected a JSON object.")
        msg = {"role": "assistant", "content": data["content"] or None, "refusal": None}
        if result_calls:
            msg["tool_calls"] = result_calls
        return msg, "tool_calls" if result_calls else "stop"
    except (ValueError, KeyError, TypeError, ValidationError) as exc:
        raise BridgeError("Codex returned invalid structured output; retry the request.", 502, "invalid_model_output") from exc


def cli_environment():
    env = os.environ.copy()
    # Never pass the local proxy's API variables back into Codex or select API auth.
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "CODEX_API_KEY",
                 "ANTHROPIC_API_KEY", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
        env.pop(name, None)
    return env


class CodexBackend:
    def __init__(self, model, executable, runtime, timeout=180):
        self.model, self.executable, self.runtime, self.timeout = model, executable, runtime, timeout
        self.lock = threading.Lock()
        self.runtime.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.count = 0

    def check_login(self):
        result = subprocess.run([self.executable, "login", "status"], capture_output=True,
                                text=True, timeout=15, env=cli_environment())
        if result.returncode or "Logged in using ChatGPT" not in result.stdout + result.stderr:
            raise RuntimeError("Codex must be signed in with ChatGPT. Run: codex login")

    def complete(self, prompt, schema):
        if not self.lock.acquire(timeout=5):
            raise BridgeError("The local Codex adapter is busy. Use evaluation concurrency=1.", 429, "bridge_busy")
        try:
            with tempfile.TemporaryDirectory(prefix="request-", dir=self.runtime) as directory:
                schema_file = Path(directory) / "schema.json"
                schema_file.write_text(json.dumps(schema))
                command = [self.executable, "exec", "--ignore-user-config", "--ephemeral",
                           "--skip-git-repo-check", "--sandbox", "read-only", "--model", self.model,
                           "--json", "--color", "never", "--output-schema", str(schema_file)]
                for feature in DISABLED_FEATURES:
                    command.extend(["--disable", feature])
                for key, value in {"forced_login_method": "chatgpt", "model_provider": "openai",
                                   "web_search": "disabled", "project_doc_max_bytes": 0,
                                   "model_instructions_file": str(Path(__file__).with_name("instructions.txt"))}.items():
                    command.extend(["-c", key + "=" + json.dumps(value)])
                command.append("-")
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=subprocess.PIPE, text=True, cwd=directory,
                                           env=cli_environment(), start_new_session=True)
                try:
                    stdout, stderr = process.communicate(prompt, timeout=self.timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.communicate(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.communicate()
                    raise BridgeError("Codex request timed out.", 504, "codex_timeout")
                answer, usage, completed, error = None, {}, False, ""
                for line in stdout.splitlines():
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if event.get("type") == "item.completed":
                        item = event.get("item", {})
                        if item.get("type") == "agent_message":
                            answer = item.get("text")
                        elif item.get("type") not in {"reasoning"}:
                            raise BridgeError("Codex attempted a native tool instead of returning a model response.", 502, "unexpected_native_tool")
                    if event.get("type") == "turn.completed":
                        completed, usage = True, event.get("usage", {})
                    if event.get("type") in {"error", "turn.failed"}:
                        error = str(event.get("message") or event.get("error") or "")
                if process.returncode or not completed or answer is None:
                    combined = (error + stderr).lower()
                    if any(s in combined for s in ("usage limit", "rate limit", "quota")):
                        raise BridgeError("Codex subscription usage limit reached; wait for its reset.", 429, "codex_usage_limit")
                    if any(s in combined for s in ("unauthorized", "not logged", "refresh token", "401")):
                        raise BridgeError("Codex login needs attention. Run: codex login", 401, "codex_authentication")
                    # Do not leak prompts, secrets, or complete backend logs over HTTP.
                    raise BridgeError("Codex could not complete the request. Check its login, connectivity and model availability.", 502, "codex_failed")
                self.count += 1
                return answer, usage
        finally:
            self.lock.release()


def completion(body, backend):
    if body.get("model") not in {ALIAS, backend.model}:
        raise BridgeError(f"Use model '{ALIAS}' or '{backend.model}'. Other model names are not silently remapped.")
    prompt, schema, mode, tools, names = prepare_request(body)
    text, usage = backend.complete(prompt, JSON_ENVELOPE if mode == "schema_envelope" else schema)
    message, reason = decode_response(text, body, schema, mode, tools, names)
    input_tokens, output_tokens = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    return {"id": "chatcmpl-" + secrets.token_hex(12), "object": "chat.completion",
            "created": int(time.time()), "model": backend.model,
            "choices": [{"index": 0, "message": message, "finish_reason": reason}],
            "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens,
                      "total_tokens": input_tokens + output_tokens,
                      "prompt_tokens_details": {"cached_tokens": usage.get("cached_input_tokens", 0)},
                      "completion_tokens_details": {"reasoning_tokens": usage.get("reasoning_output_tokens", 0)}}}


def stream_chunks(response, include_usage=False):
    base = {k: response[k] for k in ("id", "created", "model")}
    base["object"] = "chat.completion.chunk"
    message = response["choices"][0]["message"]
    delta = {"role": "assistant"}
    if message.get("content") is not None:
        delta["content"] = message["content"]
    if message.get("tool_calls"):
        delta["tool_calls"] = [dict(call, index=i) for i, call in enumerate(message["tool_calls"])]
    yield {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
    yield {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": response["choices"][0]["finish_reason"]}]}
    if include_usage:
        yield {**base, "choices": [], "usage": response["usage"]}


class BridgeHandler(BaseHTTPRequestHandler):
    server_version = "WorkshopCodexBridge/1.0"

    def log_message(self, *_):
        pass  # Never log request bodies or Authorization headers.

    def send_json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if status == 429:
            self.send_header("Retry-After", "5")
        self.end_headers()
        self.wfile.write(data)

    def authorize(self, health=False):
        if self.headers.get("Origin"):
            raise BridgeError("Browser-origin requests are not supported.", 403, "origin_rejected")
        if self.headers.get("Host") not in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}:
            raise BridgeError("Use the loopback address.", 403, "host_rejected")
        expected = "Bearer " + self.server.bridge_token
        if not health and not hmac.compare_digest(self.headers.get("Authorization", ""), expected):
            raise BridgeError("Local bridge credential required.", 401, "invalid_local_key")

    def fail(self, exc):
        self.send_json(exc.status, {"error": {"message": str(exc), "type": "bridge_error", "code": exc.code}})

    def do_GET(self):
        try:
            self.authorize(health=self.path == "/health")
            backend = self.server.backend
            if self.path == "/health":
                self.send_json(200, {"status": "ok", "service": "workshop-codex-bridge", "authentication": "chatgpt",
                                     "model": backend.model, "completed_requests": backend.count})
            elif self.path == "/v1/models":
                self.send_json(200, {"object": "list", "data": [{"id": ALIAS, "object": "model", "owned_by": "local-codex"}]})
            else:
                raise BridgeError("Endpoint not supported.", 404)
        except BridgeError as exc:
            self.fail(exc)

    def do_POST(self):
        try:
            self.authorize()
            if self.path != "/v1/chat/completions":
                raise BridgeError("Only /v1/chat/completions is supported. Use local embeddings; hosted Responses tools are not available.", 404)
            if self.headers.get("Transfer-Encoding"):
                raise BridgeError("Chunked request bodies are not supported.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise BridgeError("Request body missing or too large.", 413)
            self.connection.settimeout(15)
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise BridgeError("Request must be an object.")
            response = completion(body, self.server.backend)
            if not body.get("stream"):
                self.send_json(200, response)
            else:
                # Buffered SSE compatibility: no fabricated incremental generation.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                for chunk in stream_chunks(response, (body.get("stream_options") or {}).get("include_usage", False)):
                    self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
        except BridgeError as exc:
            self.fail(exc)
        except (ValueError, TypeError, ValidationError, SchemaError):
            self.fail(BridgeError("Invalid request JSON or schema."))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            self.fail(BridgeError("Local adapter error.", 500, "internal_error"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    settings = dotenv_values(ROOT / ".env")
    token = settings.get("OPENAI_API_KEY", "")
    if not token.startswith("local-workshop-"):
        raise SystemExit("Configure the local-workshop credential in .env first. Never use a real OpenAI API key here.")
    bundled = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
    executable = os.environ.get("CODEX_BRIDGE_BIN") or shutil.which("codex") or bundled
    model = settings.get("CODEX_BRIDGE_MODEL") or DEFAULT_CODEX_MODEL
    backend = CodexBackend(model, executable, RUNTIME)
    backend.check_login()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), BridgeHandler)
    server.backend, server.bridge_token = backend, token
    print(f"Codex adapter ready: http://127.0.0.1:{args.port}/v1 | ChatGPT login | {model}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
