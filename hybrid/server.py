"""NOVE AI hybrid chat server.

Primary engine: an OpenAI-compatible hosted model configured through environment
variables. Experimental fallback: the locally trained NOVE Core checkpoint.
Never expose provider API keys in browser JavaScript or commit them to Git.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import os
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))
UI_FILE = Path(__file__).resolve().parent / "index.html"
MAX_BODY = 64_000
SYSTEM_PROMPT = (
    "You are NOVE AI, a helpful, clear, honest AI assistant. "
    "Explain uncertainty, do not invent sources or claim to have used tools you did not use. "
    "Keep answers age-appropriate and do not request sensitive personal information."
)


def external_chat(messages):
    endpoint = os.environ.get("NOVE_CHAT_COMPLETIONS_URL", "").strip()
    api_key = os.environ.get("NOVE_API_KEY", "").strip()
    model = os.environ.get("NOVE_MODEL", "").strip()
    if not endpoint or not api_key or not model:
        return None

    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        "temperature": 0.7,
        "max_tokens": 700,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
        answer = result["choices"][0]["message"]["content"]
        if isinstance(answer, str) and answer.strip():
            return answer.strip()
        raise ValueError("The model provider returned an empty response.")
    except urllib.error.HTTPError as exc:
        detail = exc.read(1000).decode("utf-8", errors="replace")
        raise RuntimeError(f"Model provider returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Could not reach the model provider: {exc}") from exc
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("The model provider returned an unexpected response format.") from exc



def cloudflare_chat(messages):
    """Call Cloudflare Workers AI using server-side credentials."""
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    model = os.environ.get("CLOUDFLARE_MODEL", "@cf/zai-org/glm-4.7-flash").strip()
    if not account_id or not api_token:
        return None

    endpoint = (
        "https://api.cloudflare.com/client/v4/accounts/"
        + account_id + "/ai/run/" + model
    )
    payload = {
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        "max_tokens": 700,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_token}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
        answer = result.get("result", {}).get("response")
        if isinstance(answer, str) and answer.strip():
            return answer.strip()
        errors = result.get("errors") or []
        detail = errors[0].get("message") if errors and isinstance(errors[0], dict) else None
        raise RuntimeError(detail or "Cloudflare returned an unexpected response.")
    except urllib.error.HTTPError as exc:
        detail = exc.read(1000).decode("utf-8", errors="replace")
        raise RuntimeError(f"Cloudflare AI returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Could not reach Cloudflare AI: {exc}") from exc
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Cloudflare AI returned an unexpected response format.") from exc

def core_chat(messages):
    checkpoint_path = ROOT / "checkpoints" / "nove-small.pt"
    if not checkpoint_path.exists():
        return None
    try:
        import torch
        from model import NoveTransformer
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        vocab = checkpoint["vocab"]
        stoi = {ch: i for i, ch in enumerate(vocab)}
        prompt = messages[-1]["content"]
        prompt = "".join(ch for ch in prompt if ch in stoi)
        if not prompt:
            prompt = "Hello!"
        config = checkpoint["config"]
        model = NoveTransformer(
            vocab_size=len(vocab),
            block_size=config["block_size"],
            n_embd=config["n_embd"],
            n_head=config["n_head"],
            n_layer=config["n_layer"],
        )
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        tokens = torch.tensor([[stoi[ch] for ch in prompt[-config["block_size"]:]]])
        generated = tokens
        with torch.no_grad():
            for _ in range(180):
                context = generated[:, -config["block_size"]:]
                logits, _ = model(context)
                logits = logits[:, -1, :] / 0.8
                probabilities = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
                generated = torch.cat((generated, next_token), dim=1)
        output = "".join(vocab[i] for i in generated[0].tolist())
        return (
            "NOVE Core (experimental fallback):\n\n" + output
            + "\n\nThis is the small character-level model, not the main NOVE Intelligence engine."
        )
    except Exception as exc:
        raise RuntimeError(f"NOVE Core could not load its checkpoint: {exc}") from exc


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            if not UI_FILE.exists():
                self.send_error(404, "NOVE AI interface not found")
                return
            body = UI_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/api/health":
            configured = (
                all(os.environ.get(k) for k in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"))
                or all(os.environ.get(k) for k in ("NOVE_CHAT_COMPLETIONS_URL", "NOVE_API_KEY", "NOVE_MODEL"))
            )
            self.send_json(200, {
                "status": "ready" if configured else "setup_required",
                "primary_engine": "NOVE Intelligence" if configured else "not_configured",
                "core_checkpoint": (ROOT / "checkpoints" / "nove-small.pt").exists(),
            })
            return
        self.send_error(404)

    def do_POST(self):
        if self.path != "/api/chat":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > MAX_BODY:
                self.send_json(413, {"error": "Message payload is empty or too large."})
                return
            data = json.loads(self.rfile.read(length))
            raw_messages = data.get("messages", [])
            if not isinstance(raw_messages, list) or not raw_messages:
                self.send_json(400, {"error": "Send at least one message."})
                return
            messages = []
            for item in raw_messages[-20:]:
                if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
                    continue
                content = item.get("content")
                if isinstance(content, str) and content.strip():
                    messages.append({"role": item["role"], "content": content[:8000]})
            if not messages or messages[-1]["role"] != "user":
                self.send_json(400, {"error": "The last message must be a user message."})
                return

            answer = cloudflare_chat(messages)
            engine = "NOVE Intelligence · Cloudflare AI"
            if answer is None:
                answer = external_chat(messages)
                engine = "NOVE Intelligence"
            if answer is None:
                answer = core_chat(messages)
                engine = "NOVE Core (experimental)"
            if answer is None:
                self.send_json(503, {
                    "error": "NOVE Intelligence is not configured yet. Add a compatible model endpoint and keep its API key on the server. The NOVE Core checkpoint is not present here."
                })
                return
            self.send_json(200, {"reply": answer, "engine": engine})
        except json.JSONDecodeError:
            self.send_json(400, {"error": "Invalid JSON request."})
        except RuntimeError as exc:
            self.send_json(502, {"error": str(exc)})
        except Exception:
            self.send_json(500, {"error": "Unexpected server error."})

    def log_message(self, fmt, *args):
        print("[NOVE]", fmt % args)


if __name__ == "__main__":
    host = os.environ.get("NOVE_HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", os.environ.get("NOVE_PORT", "8000")))
    print(f"NOVE AI hybrid server running at http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()
