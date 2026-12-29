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



## Pollinations API setup (NOVE Intelligence)

The server defaults to the Pollinations OpenAI-compatible endpoint:
`https://gen.pollinations.ai/v1/chat/completions`.

1. Review the current [Pollinations Terms](https://pollinations.ai/terms) and [Privacy Policy](https://pollinations.ai/privacy). The privacy policy says the service is for users aged 16+.
2. Create a Pollinations account only if eligible under the current terms, then create a server-side secret API key at [Pollinations key dashboard](https://enter.pollinations.ai/keys).
3. In the model catalogue, select a text model that is explicitly marked **Free**. Model prices and availability can change.
4. Pollinations says creating a first API key automatically adds $0.25 in Quest balance; free models still require a positive eligible balance. Free model requests are zero-generation-cost, with limits of 20 requests per minute and 2,000 per rolling 24 hours. Do not add a payment method, buy credits, or choose a paid model.
5. Store the key in the backend host's secret environment settings as `NOVE_API_KEY`; set `NOVE_MODEL` to the exact ID of the model marked Free. The endpoint variable is already defaulted and usually does not need changing.

Never put the secret key in `index.html`, browser JavaScript, a public repository, or this chat. If the free model catalogue shows no eligible model or the account has no eligible Quest balance, stop rather than enabling paid usage.

The API is now wired into the backend, but it will not answer until the key and a currently Free model ID are configured. Hosting is still a separate requirement.
