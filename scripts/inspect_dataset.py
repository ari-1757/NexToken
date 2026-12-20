
from pathlib import Path
import re
import os
import unicodedata

DATA_PATH = Path("data/raw/fineweb_english.txt")

print("Loading FineWeb dataset...")

text = DATA_PATH.read_text(encoding="utf-8")

# Basic statistics
print("\n========== DATASET STATISTICS ==========")

print("File size:", round(os.path.getsize(DATA_PATH) / (1024 * 1024), 2), "MB")
print("Characters:", len(text))
print("Words:", len(text.split()))
print("Lines:", len(text.splitlines()))
print("Unique characters:", len(set(text)))

# Unicode inspection
print("\n========== UNICODE INSPECTION ==========")

non_ascii = sorted(set(c for c in text if ord(c) > 127))

print("Non-ASCII characters:", len(non_ascii))
print("Examples:", non_ascii[:100])

# Whitespace inspection
print("\n========== WHITESPACE INSPECTION ==========")

print("Spaces:", text.count(" "))
print("Newlines:", text.count("\n"))
print("Tabs:", text.count("\t"))
print("Carriage returns:", text.count("\r"))

# Sample text
print("\n========== SAMPLE TEXT ==========")

print(text[:3000])

# Character frequency
print("\n========== MOST COMMON CHARACTERS ==========")

from collections import Counter

for char, count in Counter(text).most_common(30):
    print(repr(char), count)

print("\nInspection completed!")
