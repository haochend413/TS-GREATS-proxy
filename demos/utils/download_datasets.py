#!/usr/bin/env python3

from pathlib import Path
from datasets import get_dataset_config_names, load_dataset


REPO = "thuml/Time-Series-Library"
OUT_DIR = Path("./dataset")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    configs = get_dataset_config_names(REPO)
    print(f"Found {len(configs)} configs:")
    print(configs)

    for name in configs:
        print(f"\nDownloading {name}...")

        try:
            ds = load_dataset(REPO, name)
        except Exception as e:
            print(f"Failed to load {name}: {e}")
            continue

        for split in ds.keys():
            try:
                df = ds[split].to_pandas()

                if split == "train":
                    path = OUT_DIR / f"{name}.csv"
                else:
                    path = OUT_DIR / f"{name}_{split}.csv"

                df.to_csv(path, index=False)
                print(f"Saved {path} shape={df.shape}")

            except Exception as e:
                print(f"Failed to save {name}/{split}: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()