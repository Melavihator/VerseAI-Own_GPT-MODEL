
import torch
import json
import os
import matplotlib.pyplot as plt

from model import GPTLanguageModel, block_size, batch_size


# DEVICE

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# HYPERPARAMETERS

max_iters = 10000
eval_interval = 500
eval_iters = 100
learning_rate = 3e-4


# LOAD DATA

with open("dataset/train.txt", "r", encoding="utf-8") as f:
    train_text = f.read()

with open("dataset/val.txt", "r", encoding="utf-8") as f:
    val_text = f.read()


# CREATE VOCABULARY

chars = sorted(list(set(train_text + val_text)))

vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}

itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]

# ENCODE DATA

train_data = torch.tensor(
    encode(train_text), dtype=torch.long
)

val_data = torch.tensor(
    encode(val_text), dtype=torch.long
)


# BATCH GENERATION

def get_batch(split):

    data = train_data if split == "train" else val_data

    ix = torch.randint(
        len(data) - block_size - 1,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size] for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1] for i in ix
    ])

    return x.to(device), y.to(device)


# LOSS EVALUATION

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            X, Y = get_batch(split)

            logits, loss = model(X, Y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# CREATE MODEL

model = GPTLanguageModel(vocab_size).to(device)

print("Model loaded successfully!")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# LOSS HISTORY

train_losses = []

val_losses = []

steps = []


# TRAINING LOOP

for iteration in range(max_iters):

    if iteration % eval_interval == 0:

        losses = estimate_loss()

        print(
            f"Step {iteration}: "
            f"Train Loss: {losses['train']:.4f}, "
            f"Val Loss: {losses['val']:.4f}"
        )

        steps.append(iteration)

        train_losses.append(losses["train"])

        val_losses.append(losses["val"])

    xb, yb = get_batch("train")

    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()


# SAVE MODEL

os.makedirs("models", exist_ok=True)

torch.save(
    model.state_dict(),
    "models/poetry_gpt.pth"
)


# SAVE VOCABULARY

with open("models/vocab.json", "w", encoding="utf-8") as f:

    json.dump(chars, f, ensure_ascii=False)


# SAVE LOSS HISTORY

history = {
    "steps": steps,
    "train_loss": train_losses,
    "val_loss": val_losses
}

with open("models/loss_history.json", "w") as f:

    json.dump(history, f)


# PLOT LOSS

plt.figure(figsize=(9, 5))

plt.plot(steps, train_losses, label="Training Loss")

plt.plot(steps, val_losses, label="Validation Loss")

plt.xlabel("Iterations")

plt.ylabel("Loss")

plt.title("GPT Training Performance")

plt.legend()

plt.grid()

plt.savefig("models/loss_graph.png")

plt.close()


print("\nTraining completed!")

print("Model saved successfully!")

print("Vocabulary saved successfully!")

print("Loss graph saved successfully!")
