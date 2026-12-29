"""Generate text with a trained NOVE AI character-level Transformer."""
import argparse
import torch
from model import NoveTransformer


def main():
    parser = argparse.ArgumentParser(description="Generate text with NOVE AI.")
    parser.add_argument("--checkpoint", default="checkpoints/nove-small.pt")
    parser.add_argument("--prompt", default="Hello!")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    if args.temperature <= 0:
        raise SystemExit("--temperature must be greater than zero.")
    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be at least 1.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    except TypeError:
        # Compatibility with older PyTorch versions. Only load checkpoints you created.
        checkpoint = torch.load(args.checkpoint, map_location=device)

    vocab = checkpoint["vocab"]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    missing = sorted(set(ch for ch in args.prompt if ch not in stoi))
    if missing:
        printable = ", ".join(repr(ch) for ch in missing)
        raise SystemExit(
            f"Prompt contains characters absent from the training vocabulary: {printable}. "
            "Try a simpler prompt using characters from the training text."
        )

    config = checkpoint["config"]
    model = NoveTransformer(
        vocab_size=len(vocab),
        block_size=config["block_size"],
        n_embd=config["n_embd"],
        n_head=config["n_head"],
        n_layer=config["n_layer"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    generated = torch.tensor(
        [[stoi[ch] for ch in args.prompt]], dtype=torch.long, device=device
    )

    with torch.no_grad():
        for _ in range(args.max_new_tokens):
            context = generated[:, -config["block_size"]:]
            logits, _ = model(context)
            logits = logits[:, -1, :] / args.temperature

            if args.top_k > 0:
                k = min(args.top_k, logits.size(-1))
                values, _ = torch.topk(logits, k)
                cutoff = values[:, [-1]]
                logits[logits < cutoff] = float("-inf")

            probabilities = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            generated = torch.cat((generated, next_token), dim=1)

    output = "".join(vocab[i] for i in generated[0].tolist())
    print("\n--- NOVE AI output ---\n")
    print(output)


if __name__ == "__main__":
    main()
