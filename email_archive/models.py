"""Structured inference through local Ollama, OpenAI, or OpenRouter."""

import http.client
import json
import math
import os
import re
import ssl
import time

from .storage import ArchiveError, json_text


CHAT_MODEL = "qwen3:14b"
EMBED_MODEL = "qwen3-embedding:0.6b"
EMBED_DIMENSIONS = 256
# Standard uncached USD per million tokens. Output usage includes reasoning tokens.
OPENAI_RATES = {"gpt-6.2-sol": (2, 10), "gpt-6.2-astra": (8, 40), "gpt-6-luna": (0.1, 0.5)}


def _ssl_context():
    trust_paths = ssl.get_default_verify_paths()
    if trust_paths.cafile is None and trust_paths.capath is None:
        from requests.certs import where

        return ssl.create_default_context(cafile=where())
    return ssl.create_default_context()


def _strip_code_fences(text):
    stripped = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else stripped


def model_client(model):
    if model in OPENAI_RATES:
        return OpenAI()
    if "/" in model:
        return OpenRouter()
    return Ollama()


def estimated_cost(model, input_tokens, output_tokens):
    input_rate, output_rate = OPENAI_RATES.get(model, (0, 0))
    return round((input_rate * input_tokens + output_rate * output_tokens) / 1_000_000, 4)


class OpenAI:
    def __init__(self):
        self.key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not self.key:
            raise ArchiveError("Set OPENAI_API_KEY in your terminal to use the selected OpenAI model.")

    def model_digest(self, model):
        return f"openai:{model}"

    def request(self, payload):
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        body = json_text(payload).encode()
        context = _ssl_context()
        for attempt in range(4):
            conn = http.client.HTTPSConnection("api.openai.com", timeout=180, context=context)
            delay = 0
            try:
                conn.request("POST", "/v1/responses", body, headers)
                with conn.getresponse() as response:
                    if response.status == 200:
                        return json.loads(response.read())
                    error = f"OpenAI returned HTTP {response.status}."
                    if response.status in {401, 403}:
                        raise ArchiveError(f"{error} Check your API key and its project’s model access.")
                    if response.status not in {408, 429, 500, 502, 503, 504}:
                        raise ArchiveError(error)
                    retry_after = response.getheader("Retry-After", "")
                    delay = int(retry_after) if retry_after.isdecimal() else 0
            except (OSError, http.client.HTTPException, ValueError):
                error = "Could not read a response from OpenAI. Check your connection and retry."
            finally:
                conn.close()
            if attempt < 3:
                time.sleep(max(delay, 2 ** attempt))
        raise ArchiveError(error)

    def chat_json(self, model, instruction, data, schema, thinking, max_tokens=384):
        response = self.request({
            "model": model, "instructions": instruction, "input": json_text(data),
            "store": False, "reasoning": {"effort": "high" if thinking else "medium"},
            "max_output_tokens": max_tokens + (4000 if thinking else 2000),
            "text": {"format": {"type": "json_schema", "name": "email_archive_result",
                                "strict": True, "schema": schema}},
        })
        try:
            if response["status"] != "completed":
                raise ValueError
            text = "".join(part["text"] for item in response["output"] if item["type"] == "message"
                           for part in item["content"] if part["type"] == "output_text")
            return json.loads(text), {key: int(response["usage"][key]) for key in ("input_tokens", "output_tokens")}
        except (KeyError, TypeError, ValueError):
            raise ArchiveError("OpenAI did not return a complete structured result.") from None


class OpenRouter:
    def __init__(self):
        self.key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not self.key:
            raise ArchiveError("Set OPENROUTER_API_KEY in your terminal to use the selected OpenRouter model.")

    def model_digest(self, model):
        return f"openrouter:{model}"

    def request(self, payload):
        headers = {
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
            "X-Title": "email-archive",
        }
        body = json_text(payload).encode()
        context = _ssl_context()
        for attempt in range(4):
            conn = http.client.HTTPSConnection("openrouter.ai", timeout=180, context=context)
            delay = 0
            try:
                conn.request("POST", "/api/v1/chat/completions", body, headers)
                with conn.getresponse() as response:
                    raw = response.read()
                    if response.status == 200:
                        return json.loads(raw)
                    detail = ""
                    try:
                        msg = json.loads(raw).get("error", {}).get("message")
                        if isinstance(msg, str) and msg.strip():
                            detail = f" ({msg.strip()[:200]})"
                    except (ValueError, AttributeError):
                        pass
                    error = f"OpenRouter returned HTTP {response.status}{detail}."
                    if response.status in {401, 403}:
                        raise ArchiveError(f"{error} Check your OPENROUTER_API_KEY and account credits.")
                    if response.status not in {408, 429, 500, 502, 503, 504}:
                        raise ArchiveError(error)
                    retry_after = response.getheader("Retry-After", "")
                    delay = int(retry_after) if retry_after.isdecimal() else 0
            except (OSError, http.client.HTTPException, ValueError):
                error = "Could not read a response from OpenRouter. Check your connection and retry."
            finally:
                conn.close()
            if attempt < 3:
                time.sleep(max(delay, 2 ** attempt))
        raise ArchiveError(error)

    def chat_json(self, model, instruction, data, schema, thinking, max_tokens=384):
        payload = {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens + (4000 if thinking else 2000),
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": json_text(data)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "email_archive_result",
                    "strict": True,
                    "schema": schema,
                },
            },
            "provider": {"data_collection": "deny"},
            "usage": {"include": True},
        }
        if thinking:
            payload["reasoning"] = {"effort": "high"}
        try:
            response = self.request(payload)
        except ArchiveError as exc:
            if "HTTP 404" not in str(exc) and "HTTP 400" not in str(exc):
                raise
            fallback = {
                **payload,
                "messages": [
                    {"role": "system", "content": instruction + "\nReturn ONLY valid JSON matching this schema:\n" + json_text(schema)},
                    {"role": "user", "content": json_text(data)},
                ],
                "response_format": {"type": "json_object"},
            }
            response = self.request(fallback)
        try:
            choice = response["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError
            usage_info = response.get("usage") or {}
            usage = {
                "input_tokens": int(usage_info.get("prompt_tokens", 0)),
                "output_tokens": int(usage_info.get("completion_tokens", 0)),
            }
            cost = usage_info.get("cost")
            if isinstance(cost, (int, float)) and math.isfinite(cost):
                usage["cost_usd"] = float(cost)
            return json.loads(_strip_code_fences(content)), usage
        except (KeyError, IndexError, TypeError, ValueError):
            raise ArchiveError("OpenRouter did not return a complete structured result.") from None


class Ollama:
    def __init__(self):
        try:
            self.port = int(os.environ.get("EMAIL_ARCHIVE_OLLAMA_PORT", "11434"))
        except ValueError:
            raise ArchiveError("Set EMAIL_ARCHIVE_OLLAMA_PORT to a local port number.") from None
        if not 1 <= self.port <= 65535:
            raise ArchiveError("Set EMAIL_ARCHIVE_OLLAMA_PORT to a local port number.")

    def request(self, path, payload=None):
        for attempt in range(3):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
            try:
                if payload is None:
                    conn.request("GET", path)
                else:
                    conn.request("POST", path, json_text(payload).encode("utf-8"),
                                 {"Content-Type": "application/json"})
                with conn.getresponse() as response:
                    if response.status == 200:
                        return json.loads(response.read())
                    error = f"Ollama returned HTTP {response.status} for {path}."
                    if response.status not in {429, 500, 502, 503, 504}:
                        raise ArchiveError(error)
            except (OSError, http.client.HTTPException, ValueError):
                error = "Could not read a response from local Ollama. Check that it is running."
            finally:
                conn.close()
            if attempt < 2:
                time.sleep(2 ** attempt)
        raise ArchiveError(error)

    def model_digest(self, model):
        if model.casefold().endswith("-cloud") or ":cloud" in model.casefold() or "/" in model:
            raise ArchiveError("Choose an installed local Ollama model.")
        name = model if ":" in model else f"{model}:latest"
        for entry in self.request("/api/tags").get("models", []):
            if entry.get("name") == name and entry.get("digest"):
                details = self.request("/api/show", {"model": name})
                if details.get("remote_model") or details.get("remote_host"):
                    break
                return entry["digest"]
        raise ArchiveError(f"Local Ollama model {name} is unavailable. Pull a local model first.")

    def chat_json(self, model, instruction, data, schema, thinking, max_tokens=384):
        response = self.request("/api/chat", {
            "model": model, "stream": False, "format": schema, "think": thinking,
            "options": {"temperature": 0, "num_ctx": 16384, "num_predict": max_tokens + (2000 if thinking else 0)},
            "messages": [{"role": "system", "content": instruction},
                         {"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
        })
        try:
            if response.get("done_reason") == "length":
                raise ValueError
            return json.loads(response["message"]["content"]), {
                "input_tokens": int(response.get("prompt_eval_count", 0)),
                "output_tokens": int(response.get("eval_count", 0)),
            }
        except (KeyError, TypeError, ValueError):
            raise ArchiveError("Ollama did not produce a complete structured result.") from None

    def embed(self, model, texts):
        response = self.request("/api/embed", {
            "model": model, "input": texts, "truncate": True, "dimensions": EMBED_DIMENSIONS,
        })
        try:
            vectors = response["embeddings"]
            if len(vectors) != len(texts):
                raise ValueError
            normalized = []
            for vector in vectors:
                if len(vector) != EMBED_DIMENSIONS:
                    raise ValueError
                norm = math.sqrt(math.fsum(value * value for value in vector))
                if not math.isfinite(norm) or norm == 0:
                    raise ValueError
                normalized.append([value / norm for value in vector])
            return normalized
        except (KeyError, TypeError, ValueError):
            raise ArchiveError("Ollama returned invalid embeddings. Use a model that supports 256 dimensions.") from None
