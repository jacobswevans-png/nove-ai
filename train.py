"""Train the NOVE AI educational character-level Transformer from scratch."""
import argparse
import json
import os
import random
import torch
from torch.nn import functional as F
from model import NoveTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/training.txt")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not os.path.isfile(args.input):
        raise SystemExit(f"Training file not found: {args.input}. Create it using your own or licensed text.")
    text = open(args.input, "r", encoding="utf-8").read()
    if len(text) < args.block_size + 2:
        raise SystemExit(f"Training text is too short. Add at least {args.block_size + 2} characters.")

    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    encoded = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    split = max(args.block_size + 1, int(0.9 * len(encoded)))
    split = min(split, len(encoded) - 1)
    train_data, val_data = encoded[:split], encoded[split:]
    if len(val_data) <= args.block_size:
        val_data = train_data

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = NoveTransformer(len(chars), block_size=args.block_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    def batch(source):
        ix = torch.randint(0, len(source) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([source[i:i + args.block_size] for i in ix]).to(device)
        y = torch.stack([source[i + 1:i + args.block_size + 1] for i in ix]).to(device)
        return x, y

    os.makedirs("checkpoints", exist_ok=True)
    for step in range(1, args.steps + 1):
        model.train()
        x, y = batch(train_data)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vx, vy = batch(val_data)
                _, val_loss = model(vx, vy)
            print(f"step {step}/{args.steps} | train loss {loss.item():.4f} | validation loss {val_loss.item():.4f}")

    checkpoint = {
        "model_state": model.cpu().state_dict(),
        "vocab": chars,
        "config": {"block_size": args.block_size, "n_embd": 128, "n_head": 4, "n_layer": 4},
    }
    path = "checkpoints/nove-small.pt"
    torch.save(checkpoint, path)
    with open("checkpoints/vocab.json", "w", encoding="utf-8") as f:
        json.dump(chars, f, ensure_ascii=False)
    print(f"Saved model checkpoint to {path}")


if __name__ == "__main__":
    main()
