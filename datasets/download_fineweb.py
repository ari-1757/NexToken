
from datasets import load_dataset
from pathlib import Path
from tqdm import tqdm
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = PROJECT_ROOT / "configs" / "corpus_config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

output_dir = PROJECT_ROOT / config["output_directory"]
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / config["output_filename"]

target_bytes = config["target_size_mb"] * 1024 * 1024
total_bytes = 0
document_count = 0

print("Loading FineWeb in streaming mode...")

dataset = load_dataset(
    config["dataset"],
    name=config["dataset_config"],
    split=config["split"],
    streaming=True
)

with open(output_path, "w", encoding="utf-8") as output:

    for item in tqdm(dataset, desc="Collecting text"):

        text = item.get("text", "")

        if not isinstance(text, str) or not text.strip():
            continue

        encoded = text.encode("utf-8")

        if total_bytes + len(encoded) > target_bytes:
            break

        output.write(text + "\n\n")

        total_bytes += len(encoded)
        document_count += 1

print("\nCollection completed!")
print(f"Documents: {document_count}")
print(f"Raw text size: {total_bytes / (1024 * 1024):.2f} MB")
print(f"Saved to: {output_path}")
