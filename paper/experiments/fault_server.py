"""An OpenAI-compatible judge that fails on request.

Prompts that contain the word FAULTY get the configured fault. All others get a valid,
favourable verdict, built from whatever JSON schema or tool the client sent.
Usage: python fault_server.py PORT FAULT, where FAULT is none, http, text or label.
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FAULT = sys.argv[2]
GOOD = ("faithful", "factual", "correct", "yes", "pass", "C", "grounded", "true")


def fill(schema, defs, bad):
    if "$ref" in schema:
        return fill(defs[schema["$ref"].split("/")[-1]], defs, bad)
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            return fill(schema[key][0], defs, bad)
    if "enum" in schema:
        if bad:
            return "UNDECIDED"
        return next((g for g in GOOD if g in schema["enum"]), schema["enum"][0])
    kind = schema.get("type", "string")
    if kind == "object":
        return {k: fill(v, defs, bad) for k, v in schema.get("properties", {}).items()}
    if kind == "array":
        return [fill(schema.get("items", {}), defs, bad)]
    if bad and kind in ("integer", "number", "boolean"):
        return "UNDECIDED"
    if bad:  # keeps the marker in multi-step judges, whose next prompt quotes this reply
        return "FAULTY"
    return {"integer": 1, "number": 1, "boolean": True}.get(kind, "yes")


def schema_in_text(messages):
    """Some clients put the schema in the prompt instead of response_format."""
    decoder = json.JSONDecoder()
    for message in messages or []:
        text = message.get("content")
        for i, char in enumerate(text if isinstance(text, str) else ""):
            if char == "{":
                try:
                    found, _ = decoder.raw_decode(text[i:])
                except ValueError:
                    continue
                if isinstance(found, dict) and "properties" in found:
                    return found
    return {"type": "object", "properties": {}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        text = json.dumps(body.get("messages") or body.get("input") or "")
        faulty = "FAULTY" in text
        if faulty and FAULT == "http":
            return self.reply(400, {"error": {"message": "rejected", "type": "invalid_request_error"}})
        bad = faulty and FAULT == "label"
        message = {"role": "assistant", "content": None}
        if body.get("tools"):
            fn = body["tools"][0].get("function") or body["tools"][0]
            params = fn["parameters"]
            arguments = json.dumps(fill(params, params.get("$defs", {}), bad))
            if faulty and FAULT == "text":
                arguments = "I am not able to assess this."
            message["tool_calls"] = [{"id": "c", "type": "function",
                                      "function": {"name": fn["name"], "arguments": arguments}}]
        else:
            schema = ((body.get("response_format") or {}).get("json_schema") or {}).get("schema")
            schema = schema or schema_in_text(body.get("messages"))
            message["content"] = json.dumps(fill(schema, schema.get("$defs", {}), bad))
            if faulty and FAULT == "text":
                message["content"] = "I am not able to assess this."
        finish = "tool_calls" if message.get("tool_calls") else "stop"
        self.reply(200, {"id": "x", "object": "chat.completion", "created": 0, "model": body.get("model"),
                         "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    def do_GET(self):
        self.reply(200, {"data": []})

    def reply(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        with open(f"/tmp/fault_{FAULT}.log", "a") as log:
            log.write(f"{status} {self.path}\n")

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
