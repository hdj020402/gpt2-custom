from datasets import load_dataset, Dataset, DatasetDict
from src.utils.utils import hash_files


# Map dataset key → config key(s) holding its file path(s).
_DATASET_SPECS: dict[str, list[str]] = {
    "train_val":     ["train_file", "val_file"],
    "test":          ["test_file"],
    "corpus":        ["corpus_file"],
    "custom_tokens": ["custom_tokens_file"],
}


def _load_one(param: dict, key: str) -> DatasetDict | Dataset | None:
    """Load one dataset.  Returns None if any file path is not set.

    ``train_val`` loads two files into a DatasetDict; every other key loads a
    single file into a plain Dataset (no artificial split name).
    """
    paths = [param.get(k) for k in _DATASET_SPECS[key]]
    if any(p is None for p in paths):
        return None

    if key == "train_val":
        return load_dataset("csv", data_files={"train": paths[0], "val": paths[1]})
    return load_dataset("csv", data_files=paths[0])


def gen_dataset(param: dict) -> dict[str, DatasetDict | Dataset | None]:
    """Load all configured datasets.  Returns a dict keyed by dataset name,
    with None for any dataset whose file path was not provided."""
    return {key: _load_one(param, key) for key in _DATASET_SPECS}


def hash_dataset(param: dict) -> dict[str, str | None]:
    """Hash the data files for each dataset, for cache key generation."""
    result = {}
    for key, keys in _DATASET_SPECS.items():
        paths = [param.get(k) for k in keys]
        result[key] = hash_files(*paths) if all(paths) else None
    return result
