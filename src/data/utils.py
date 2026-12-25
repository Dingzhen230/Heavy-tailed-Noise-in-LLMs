from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.distributed as dist


def get_dataset(args) -> Dict[str, np.ndarray]:
    """Fetch the right dataset given by the args.dataset parameter. The logic for each dataset is
    contained in its own python file. The expected format at the moment is a dictionary of np.memmap
    containing two keys: 'train' and 'val', corresponding to the tokenized training and validation data.
    """
    if args.dataset == "wikitext":
        from .wikitext import get_wikitext_data

        return get_wikitext_data(args.datasets_dir)
    if args.dataset == "shakespeare-char":
        from .shakespeare import get_shakespeare_data

        return get_shakespeare_data(args.datasets_dir)
    if args.dataset == "arxiv2000":
        from .arxiv import get_arxiv_2000

        return get_arxiv_2000(args.datasets_dir)
    if args.dataset == "arxiv":
        from .arxiv import get_arxiv_full

        return get_arxiv_full(args.datasets_dir)
    if args.dataset == "arxiv+wiki":
        from .arxiv import get_arxiv_full

        arxiv_data = get_arxiv_full(args.datasets_dir)
        from .wikitext import get_wikitext_data

        wiki_data = get_wikitext_data(args.datasets_dir)
        train_data = np.concatenate((arxiv_data["train"], wiki_data["train"]))
        val_data = np.concatenate((arxiv_data["val"], wiki_data["val"]))
        return {"train": train_data, "val": val_data}
    if args.dataset == "openwebtext2":
        from .openwebtext2 import get_openwebtext2_data

        return get_openwebtext2_data(args.datasets_dir)
    if args.dataset == "redpajama":
        from .redpajama import get_redpajama_data

        return get_redpajama_data(args.datasets_dir)
    if args.dataset == "redpajamav2":
        from .redpajama import get_redpajamav2_data

        return get_redpajamav2_data(args.datasets_dir)
    if args.dataset == "slimpajama":
        from .slimpajama import get_slimpajama_data

        return get_slimpajama_data(args.datasets_dir)
    if args.dataset == "fineweb":
        from .fineweb import get_fineweb_data

        return get_fineweb_data(args.datasets_dir)
    if args.dataset == "finewebedu":
        from .fineweb_edu import get_fineweb_edu_data

        return get_fineweb_edu_data(args.datasets_dir)
    if args.dataset == "c4":
        from .c4 import get_c4_data

        return get_c4_data(args.datasets_dir)
    if args.dataset == "wikipedia":
        from .wikipedia import get_wiki_data

        return get_wiki_data(args.datasets_dir)
    from .benchmarks import SUPPORTED_TASK_MAP

    if args.dataset in SUPPORTED_TASK_MAP:
        return get_benchmark_task(args.dataset)
    else:
        raise NotImplementedError(f"Unknown dataset key '{args.dataset}'")


def get_benchmark_task(name, **kwargs):
    """Fetch the right benchmark task given by the name parameter. The logic for each task is
    contained in its own python file.
    """
    from .benchmarks import SUPPORTED_TASK_MAP

    try:
        fn = SUPPORTED_TASK_MAP[name]
    except KeyError:
        raise ValueError(
            f"Unknown dataset '{name}'. Supported: {sorted(SUPPORTED_TASK_MAP.keys())}"
        )
    return fn(**kwargs)


class DataReader:
    def __init__(
        self,
        data_src,
        batch_size,
        sequence_length,
        seed=42,
        with_replacement=False,
        auto_shard=True,
        keep_in_ram=False,
    ):
        if isinstance(data_src, (str, Path)):
            self.data_path = Path(data_src)
            self.keep_in_ram = keep_in_ram
            if keep_in_ram:
                self.data = np.array(np.memmap(self.data_path, dtype=np.uint16, mode="r"))
            else:
                self.data = None
        elif isinstance(data_src, (np.ndarray, np.memmap)):
            self.data_path = None
            self.data = data_src
            self.keep_in_ram = True
        else:
            raise TypeError("Expected a token array or the path to a binary token file")

        if batch_size < 1 or sequence_length < 1:
            raise ValueError("batch_size and sequence_length must be positive")
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.seed = seed
        self.with_replacement = with_replacement

        self.num_tokens = len(self._get_data())
        if self.num_tokens < self.sequence_length + 1:
            raise ValueError("Dataset is shorter than one input sequence and its targets")

        if auto_shard and dist.is_initialized():
            self.world_size = dist.get_world_size()
            self.rank = dist.get_rank()
            print(f"Distributed DataReader Initialized for Worker {self.rank}/{self.world_size}")
        else:
            self.world_size = 1
            self.rank = 0

        # Sampling without replacement
        self.last_epoch = None
        self.order = None
        self.epoch_offset = None
        self.step = 0
        self.num_batches_of_seqlen = 0
        if not with_replacement:
            self._shuffle_epoch(0)
            if not self.num_batches_of_seqlen:
                raise ValueError(
                    "Dataset has no complete batch; reduce batch_size or sequence_length"
                )

    def __len__(self):
        # Each input needs one additional token for its final target.
        return self.num_tokens - self.sequence_length

    def _get_data(self):
        if self.data is not None:
            return self.data
        else:
            # Construct the memmap each time to avoid a memory leak per NanoGPT
            # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
            return np.memmap(self.data_path, dtype=np.uint16, mode="r")

    def __getitem__(self, idx):
        # Return the underlying datapoint, no random sampling, no worker sharding
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        data = self._get_data()
        x = torch.from_numpy(data[idx : idx + self.sequence_length].astype(np.int64))
        y = torch.from_numpy(data[idx + 1 : idx + self.sequence_length + 1].astype(np.int64))
        return x, y

    def set_step(self, step):
        self.step = step

    def sample_batch(self):
        data = self._get_data()

        if self.with_replacement:
            idxs = self._sample_with_replacement(self.step)
        else:
            idxs = self._sample_without_replacement(self.step)
        self.step += 1

        xy = np.stack([data[i : i + self.sequence_length + 1] for i in idxs]).astype(np.int64)
        x = torch.from_numpy(xy[:, :-1]).contiguous()
        y = torch.from_numpy(xy[:, 1:]).contiguous()

        return x, y

    def _sample_with_replacement(self, idx):
        # Return an array of token indices of length self.batch_size
        # Sampled with replacement, can get repeats at any time
        seed = self.seed + idx * self.world_size + self.rank
        rng = np.random.default_rng(seed)
        return rng.integers(len(self), size=self.batch_size)

    def _shuffle_epoch(self, epoch):
        seed = self.seed + epoch
        rng = np.random.default_rng(seed)
        available = (self.num_tokens - 1) // self.sequence_length
        self.num_batches_of_seqlen = available // self.batch_size
        self.order = rng.permutation(available)
        # Shift only within the spare tokens, keeping the last target in range.
        spare = self.num_tokens - 1 - available * self.sequence_length
        self.epoch_offset = rng.integers(min(self.sequence_length, spare + 1))
        self.last_epoch = epoch

    def _sample_without_replacement(self, step):
        # Return an array of token indices of length self.batch_size
        # Sampled without replacement, cycle all sequences before potential repeats
        # Sequences are randomly offset in every epoch as well
        batch_idx = self.world_size * step + self.rank
        epoch_length = self.num_batches_of_seqlen

        epoch = batch_idx // epoch_length
        if epoch != self.last_epoch:
            self._shuffle_epoch(epoch)
        epoch_idx = batch_idx % epoch_length

        start = epoch_idx * self.batch_size
        end = start + self.batch_size
        return self.order[start:end] * self.sequence_length + self.epoch_offset

    def num_batches(self):
        if self.with_replacement:
            return self.num_tokens // self.batch_size
        return self.num_batches_of_seqlen
