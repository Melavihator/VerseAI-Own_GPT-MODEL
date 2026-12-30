
import json
import random
import os

# LOAD DATASET

with open("dataset/poems.json", "r", encoding="utf-8") as f:
    poems = json.load(f)

# HANDLE DIFFERENT JSON STRUCTURES

if isinstance(poems, dict):

    if "poems" in poems:
        poems = poems["poems"]

    elif "data" in poems:
        poems = poems["data"]

    else:
        poems = list(poems.values())

# EXTRACT POEM TEXT

all_poems = []

for poem in poems:

    if not isinstance(poem, dict):
        continue

    title = poem.get("Title", poem.get("title", "Untitled"))

    author = poem.get("Author", poem.get("author", "Unknown"))

    text = poem.get(
        "text",
        poem.get("Poem", poem.get("poem", ""))
    )

    if not isinstance(text, str):
        continue

    text = text.strip()

    if len(text) < 80:
        continue

    formatted_poem = (
        f"Title: {title}\n"
        f"Author: {author}\n\n"
        f"{text}\n\n"
        f"<ENDPOEM>\n"
    )

    all_poems.append(formatted_poem)


# SHUFFLE POEMS

random.seed(42)

random.shuffle(all_poems)

# TRAIN AND VALIDATION SPLIT

split = int(0.9 * len(all_poems))

train_poems = all_poems[:split]

val_poems = all_poems[split:]


# SAVE TRAINING DATA

os.makedirs("dataset", exist_ok=True)

with open("dataset/train.txt", "w", encoding="utf-8") as f:

    f.write("\n".join(train_poems))


# SAVE VALIDATION DATA

with open("dataset/val.txt", "w", encoding="utf-8") as f:

    f.write("\n".join(val_poems))


print("Dataset preprocessing completed!")

print("Total poems:", len(all_poems))

print("Training poems:", len(train_poems))

print("Validation poems:", len(val_poems))

print("Training and validation files saved.")
