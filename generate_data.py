"""Seeded workshop problems for training and evaluation."""

from __future__ import annotations

import argparse
import random
from collections import Counter
from itertools import combinations_with_replacement, zip_longest

from datasets import Dataset, DatasetDict

from workshop.environment import MATERIALS, PRODUCTS, RECIPES

def minimum_transfers(stocks, pair):
    """Minimize missing material units over all worker assignments for the two items. Return None if supplies fall short."""
    first, second = (Counter(RECIPES[p]) for p in pair)
    total = first + second
    stocks = [Counter(stock) for stock in stocks]
    if total - sum(stocks, Counter()):
        return None
    return min(
        (total - a).total() if i == j else (first - a).total() + (second - b).total()
        for i, a in enumerate(stocks)
        for j, b in enumerate(stocks)
    )


def generate() -> DatasetDict:
    """Reproduce the original problems, including their split, order and worker assignments."""
    rng = random.Random(42)
    stocks = [
        (wood, metal, size - wood - metal)
        for size in (3, 4)
        for wood in range(size + 1)
        for metal in range(size - wood + 1)
    ]
    groups = {1: [], 2: [], 3: []}
    for inventories in combinations_with_replacement(stocks, 3):
        named_stocks = [{m: n for m, n in zip(MATERIALS, stock) if n} for stock in inventories]
        for pair in combinations_with_replacement(PRODUCTS, 2):
            transfers = minimum_transfers(named_stocks, pair)
            if transfers in groups:
                groups[transfers].append({
                    "inventories": rng.sample(named_stocks, 3),
                    "order": dict(Counter(pair)),
                    "min_transfers": transfers,
                })

    per_group = min(map(len, groups.values()))
    train, test = [], []
    for transfers, rows in groups.items():
        selected = rng.sample(rows, per_group)
        test_count = 34 if transfers == 1 else 33
        test.extend(selected[:test_count])
        train.extend(selected[test_count:])
    dataset = DatasetDict()
    for split, rows in (("test", test), ("train", train)):
        rng.shuffle(rows)
        offset = 0 if split == "test" else len(test)
        if split == "train":
            by_level = [[row for row in rows if row["min_transfers"] == level] for level in groups]
            rows = []
            for block in zip_longest(*by_level):
                block = [row for row in block if row is not None]
                rng.shuffle(block)
                rows.extend(block)
        for index, row in enumerate(rows, start=offset):
            row["id"] = index
            row["inventories"] = [{m: stock.get(m, 0) for m in MATERIALS} for stock in row["inventories"]]
            row["order"] = {p: row["order"].get(p, 0) for p in PRODUCTS}
        dataset[split] = Dataset.from_list(rows)
    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--push-to-hub", metavar="OWNER/DATASET", help="publish the splits to a private dataset")
    args = parser.parse_args()
    dataset = generate()
    print(dataset)
    print(dataset["test"][0])
    if args.push_to_hub:
        print(dataset.push_to_hub(args.push_to_hub, private=True).commit_url)
