# NOVE AI Hybrid Prototype

This folder contains the first hybrid chat application scaffold.

## Architecture

- **NOVE Intelligence:** a stronger pre-trained model reached through a server-side OpenAI-compatible Chat Completions endpoint.
- **NOVE Core:** the small PyTorch character-level model trained in this repository. It is an experimental fallback, not a capable general-purpose assistant.
- **Chat UI:** a mobile-friendly web interface served by the Python server.

## Important: credentials and costs

The model API key must remain on the server. Never put it in `index.html`, browser JavaScript, a public repository, or a screenshot.

This project does not include a provider key and does not assume that hosted inference is free. Check a provider's current terms, age requirements, data handling, and free limits before using it. If an account must be managed by an adult, ask a parent or guardian to handle that step. Do not add a payment method or enable paid usage for this project.

Hugging Face's current Inference Providers pricing page says Free users have no included monthly inference credits; Ollama cloud is pay-as-you-go. Do not assume either is a permanent free API.

## Run locally or in Colab

From the repository root:

```bash
python hybrid/server.py
```

Open the local address printed by the server. If the model endpoint is not configured, the server can use `checkpoints/nove-small.pt` as an experimental fallback when PyTorch is installed.

To use a compatible hosted model, set these environment variables on the server only:

- `NOVE_CHAT_COMPLETIONS_URL` — full Chat Completions endpoint URL.
- `NOVE_API_KEY` — secret API key.
- `NOVE_MODEL` — exact model identifier accepted by that endpoint.
- `PORT` — optional server port (defaults to 8000).

Never commit real values. The endpoint must accept an OpenAI-compatible `/chat/completions` request and return `choices[0].message.content`.

## Current limitations

- This is a prototype, not a production deployment.
- The server uses Python's built-in HTTP server; add production-grade hosting, authentication, rate limiting, request logging controls, and abuse protections before public release.
- Chat history currently lives only in the open browser tab.
- NOVE Core does not yet have a dedicated conversation-tuned architecture.
- A provider connection is required for the stronger primary engine.


## Deploy a prototype on Render

The repository includes a `render.yaml` Blueprint for a free web service.

1. A parent or guardian should manage the hosting account if the provider's age terms require it. Do not enter false age details.
2. In Render, choose **New → Blueprint** and connect this GitHub repository.
3. Review the service settings from `render.yaml` and deploy the `nove-ai` service.
4. Once deployment finishes, open the generated `.onrender.com` URL.

The app can serve its interface without a model provider configured. Chat replies will remain unavailable until a compatible model endpoint is added securely as server environment variables. Do not add a payment method or paid usage. The free service may sleep when idle and take time to wake up.

The free deployment is a prototype, not production-ready: it has no user accounts, persistent chat storage, or production-grade abuse protection. Never enter private or sensitive information.

