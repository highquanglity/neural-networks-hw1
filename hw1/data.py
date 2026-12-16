"""Download and load the official MNIST training and test splits."""

from __future__ import annotations

from gzip import open as gzip_open
from hashlib import md5
from http.client import HTTPException
from pathlib import Path
from struct import unpack_from
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np


MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)
CHECKSUMS = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def _cached_archive(data_dir: Path, filename: str) -> Path:
    destination = data_dir / filename
    expected = CHECKSUMS[filename]
    if destination.is_file() and md5(destination.read_bytes()).hexdigest() == expected:
        return destination

    errors = []
    for mirror in MIRRORS:
        try:
            with urlopen(f"{mirror}{filename}", timeout=20) as response:
                content = response.read()
        except (OSError, HTTPException) as error:
            errors.append(f"{mirror} {error}")
            continue

        if md5(content).hexdigest() != expected:
            errors.append(f"{mirror} checksum mismatch")
            continue

        with NamedTemporaryFile(dir=data_dir, prefix=f".{filename}.", delete=False) as cache:
            temporary_path = Path(cache.name)
            try:
                cache.write(content)
                cache.close()
                temporary_path.replace(destination)
            finally:
                temporary_path.unlink(missing_ok=True)
        return destination

    raise RuntimeError(f"Could not download verified MNIST file {filename}. {'; '.join(errors)}")


def _load_split(
    data_dir: Path, split: str, expected_count: int, cutoff: int
) -> tuple[np.ndarray, np.ndarray]:
    image_path = _cached_archive(data_dir, f"{split}-images-idx3-ubyte.gz")
    label_path = _cached_archive(data_dir, f"{split}-labels-idx1-ubyte.gz")
    with gzip_open(image_path, "rb") as archive:
        image_data = archive.read()
    with gzip_open(label_path, "rb") as archive:
        label_data = archive.read()

    if unpack_from(">IIII", image_data) != (2051, expected_count, 28, 28):
        raise ValueError(f"Unexpected MNIST image header in {image_path}")
    if unpack_from(">II", label_data) != (2049, expected_count):
        raise ValueError(f"Unexpected MNIST label header in {label_path}")

    pixels = np.frombuffer(image_data, dtype=np.uint8, offset=16).reshape(expected_count, 784)
    labels = np.frombuffer(label_data, dtype=np.uint8, offset=8).astype(np.int64)
    if labels.shape != (expected_count,):
        raise ValueError(f"Unexpected MNIST label count in {label_path}")
    return pixels > cutoff, labels


def load_mnist(
    data_dir: Path, cutoff: int = 32
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return binary images and integer labels in original MNIST split order."""
    if not 0 <= cutoff <= 255:
        raise ValueError("MNIST pixel cutoff must be between 0 and 255")
    data_dir.mkdir(parents=True, exist_ok=True)
    train_x, train_y = _load_split(data_dir, "train", 60_000, cutoff)
    test_x, test_y = _load_split(data_dir, "t10k", 10_000, cutoff)
    return train_x, train_y, test_x, test_y
