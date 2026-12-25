import argparse
import os
from pathlib import Path

import numpy as np

SEED = 2357
TOTAL_SAMPLES = 1_000_000
TEST_RATIO = 0.0001
REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"


def get_wiki_data(datasets_base_dir, num_proc=4):
    root = Path(datasets_base_dir) / "wikipedia"
    files = {split: root / f"{split}.bin" for split in ("train", "val")}
    if all(path.is_file() for path in files.values()):
        return files

    import tiktoken
    from datasets import Dataset, load_dataset
    from tqdm import tqdm

    root.mkdir(parents=True, exist_ok=True)
    parquet = sorted(str(path) for path in (root / "parquet_raw").glob("*.parquet"))
    if parquet:
        stream = load_dataset("parquet", data_files=parquet, split="train", streaming=True)
    else:
        stream = load_dataset(
            "wikimedia/wikipedia", "20231101.en", revision=REVISION, split="train", streaming=True
        )
    raw_dataset = Dataset.from_generator(
        lambda: iter(stream.take(TOTAL_SAMPLES)), cache_dir=str(root)
    )
    tknzr = tiktoken.get_encoding("gpt2")
    split_dataset = raw_dataset.train_test_split(test_size=TEST_RATIO, seed=SEED, shuffle=True)
    split_dataset["val"] = split_dataset.pop("test")
    del raw_dataset

    def process(example):
        ids = tknzr.encode_ordinary(example["text"])
        ids.append(tknzr.eot_token)
        return {"ids": ids, "len": len(ids)}

    print("Tokenizing splits...")
    tokenized = split_dataset.map(
        process,
        remove_columns=split_dataset["train"].column_names,
        desc="tokenizing",
        num_proc=num_proc,
        batched=False,
    )

    del split_dataset

    for split, dset in tokenized.items():
        arr_len = np.sum(dset["len"])
        filename = files[split]
        dtype = np.uint16
        print(f"Writing {filename} (total tokens: {arr_len:,})...")

        arr = np.memmap(filename.with_suffix(".partial"), dtype=dtype, mode="w+", shape=(arr_len,))
        idx = 0

        total_batches = min(1024, len(dset))
        for batch_idx in tqdm(range(total_batches), desc=f"Writing {split}"):
            batch = dset.shard(
                num_shards=total_batches, index=batch_idx, contiguous=True
            ).with_format("numpy")
            arr_batch = np.concatenate(batch["ids"])
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)
            del batch, arr_batch

        arr.flush()
        del arr
        filename.with_suffix(".partial").replace(filename)

    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the English Wikipedia dataset")
    parser.add_argument("--datasets_dir", default=os.getenv("DATASETS_DIR", "./datasets"))
    parser.add_argument("--num_proc", type=int, default=4)
    args = parser.parse_args()
    print(get_wiki_data(args.datasets_dir, args.num_proc))
