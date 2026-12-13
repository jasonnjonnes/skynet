"""Build a language-first corpus from local story, foundation and SmolTalk data."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


SCIENCE = re.compile(
    r"\b(science|scientific|scientists|physics|chemistry|biology|organisms|ecology|energy|cells|gravity|"
    r"planets|solar|genetics|atoms|molecules|ecosystem|evolution|earth|astronomy|photosynthesis|chemical|"
    r"electricity|magnetic|geology|temperature)\b", re.IGNORECASE)


def prepare(stories, foundation, parquet, output):
    import duckdb

    def read(path):
        return path.read_text(encoding="utf8").splitlines()

    seen = set()

    def unique(lines):
        for row in lines:
            text = " ".join(row.split())
            if text and text.casefold() not in seen:
                seen.add(text.casefold())
                yield text

    output.mkdir(parents=True, exist_ok=False)
    report = {}
    # Give validation priority over training for exact normalized duplicates.
    for split, tag in (("validation", "test"), ("train", "train")):
        rows = duckdb.read_parquet(str(parquet / f"{tag}.parquet")).project("messages").fetchall()
        dialogues = list(unique(" ".join(m["role"].title() + ": " + m["content"] for m in messages)
                                for (messages,) in rows))
        narrative = read(stories / f"{split}.txt")
        if split == "train":
            narrative.extend(read(stories / "new-stories.txt"))
        narrative = list(unique(narrative))
        educational = []
        counts = Counter()
        for text, metadata in zip(read(foundation / f"{split}.txt"),
                                  read(foundation / f"{split}-prose-sources.jsonl"), strict=True):
            source = json.loads(metadata)["source"]
            if source == "fineweb" and not SCIENCE.search(text):
                continue
            for item in unique([text]):
                educational.append(item)
                counts[source] += 1
        for suffix, items in (("", narrative + educational), ("-dialogue", dialogues)):
            (output / f"{split}{suffix}.txt").write_text("\n".join(items) + "\n", encoding="utf8")
        report[split] = dict(dialogue=len(dialogues), stories=len(narrative), **counts)
    (output / "counts.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stories", type=Path, default=Path(".serna/language-data"))
    parser.add_argument("--foundation", type=Path, default=Path(".serna/foundation-data-001"))
    parser.add_argument("--parquet", type=Path, required=True,
                        help="Everyday Conversations train.parquet and test.parquet")
    parser.add_argument("--output", type=Path, required=True)
    print(prepare(**vars(parser.parse_args())))
