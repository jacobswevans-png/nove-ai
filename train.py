"""Train the NOVE AI educational character-level Transformer from scratch.

Use varied, original or licensed text. Repeating a tiny file many times does not
create new knowledge; it mostly encourages memorisation.
"""
import argparse
import json
import os
import random
import torch
from model import NoveTransformer


def main():
    parser = argparse.ArgumentParser(description="Train NOVE AI from a plain-text corpus.")
    parser.add_argument("--input", default="data/training.txt")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.block_size < 8:
        raise SystemExit("steps and batch-size must be positive; block-size must be at least 8.")
    if args.eval_interval < 1 or args.eval_batches < 1:
        raise SystemExit("eval-interval and eval-batches must be positive.")
    if args.learning_rate <= 0 or not 0 <= args.min_learning_rate <= args.learning_rate:
        raise SystemExit("Use a positive learning rate and a min-learning-rate no greater than it.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    if not os.path.isfile(args.input):
        raise SystemExit(f"Training file not found: {args.input}. Add your own or licensed UTF-8 text.")

    with open(args.input, "r", encoding="utf-8") as file:
        text = file.read()
    if len(text) < (args.block_size * 2 + 2):
        raise SystemExit(
            f"Training text has {len(text)} characters. Add more varied text; "
            f"at least {args.block_size * 2 + 2} characters are needed for a basic split."
        )

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if paragraphs:
        duplicate_ratio = 1 - (len(set(paragraphs)) / len(paragraphs))
        if duplicate_ratio > 0.25:
            print(
                f"DATA WARNING: {duplicate_ratio:.0%} of paragraphs are duplicates. "
                "Add varied examples instead of repeating the same text."
            )

    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    encoded = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)

    split = int(0.9 * len(encoded))
    split = max(args.block_size + 1, min(split, len(encoded) - args.block_size - 1))
    train_data = encoded[:split]
    val_data = encoded[split:]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | characters: {len(encoded):,} | vocabulary: {len(chars)}")
    print(f"Train characters: {len(train_data):,} | validation characters: {len(val_data):,}")

    model = NoveTransformer(len(chars), block_size=args.block_size).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps, eta_min=args.min_learning_rate
    )

    def get_batch(source):
        max_start = len(source) - args.block_size - 1
        starts = torch.randint(0, max_start + 1, (args.batch_size,))
        x = torch.stack([source[i:i + args.block_size] for i in starts]).to(device)
        y = torch.stack([source[i + 1:i + args.block_size + 1] for i in starts]).to(device)
        return x, y

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        results = {}
        for name, source in (("train", train_data), ("validation", val_data)):
            losses = []
            for _ in range(args.eval_batches):
                x, y = get_batch(source)
                _, loss = model(x, y)
                losses.append(loss.item())
            results[name] = sum(losses) / len(losses)
        model.train()
        return results

    os.makedirs("checkpoints", exist_ok=True)
    best_val = float("inf")
    for step in range(1, args.steps + 1):
        model.train()
        x, y = get_batch(train_data)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            metrics = estimate_loss()
            lr = scheduler.get_last_lr()[0]
            print(
                f"step {step}/{args.steps} | "
                f"train {metrics['train']:.4f} | "
                f"validation {metrics['validation']:.4f} | lr {lr:.2e}"
            )

            if metrics["validation"] < best_val:
                best_val = metrics["validation"]
                checkpoint = {
                    "model_state": model.state_dict(),
                    "vocab": chars,
                    "config": {
                        "block_size": args.block_size,
                        "n_embd": 128,
                        "n_head": 4,
                        "n_layer": 4,
                    },
                    "step": step,
                    "train_loss": metrics["train"],
                    "validation_loss": metrics["validation"],
                }
                torch.save(checkpoint, "checkpoints/nove-small.pt")
                with open("checkpoints/vocab.json", "w", encoding="utf-8") as file:
                    json.dump(chars, file, ensure_ascii=False)
                print("Saved best validation checkpoint to checkpoints/nove-small.pt")

    print(f"Training finished. Best validation loss: {best_val:.4f}")
    print("Use generate.py to sample text from the saved checkpoint.")


if __name__ == "__main__":
    main()
