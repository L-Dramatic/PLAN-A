"""为锁定版 dattri 准备 MNIST 和 LDS，校验压缩包并跳过无关的 LOO。"""
import gzip
import hashlib
import subprocess
import zipfile
from pathlib import Path

from capture_dattri import HF_REV, SHA, check, digest

CACHE = Path("cache")
ROOT = CACHE / ".dattri"
BASE = ROOT / "benchmark" / "mnist_mlp"
HF = f"https://huggingface.co/datasets/trais-lab/dattri-benchmark/resolve/{HF_REV}/mnist_mlp/"
WEIGHTS = {
    "full": "ff8354a3f72e5fa94c441c65a9acf5e4570f4963bb7c7cc199cef0d892755869",
    "half": "76d0144a9dd99cca83c9bc4604eeaf6700cf8c0759d7afc501607895b62e0382",
}
# torchvision 0.21 MNIST.resources
MNIST = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def fetch(url, name, expected):
    path = CACHE / name
    temp = path.with_suffix(path.suffix + ".part")
    source = path if path.exists() else temp
    if source == temp:
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "180",
                        "-o", str(temp), url], check=True)
    actual = digest(source) if len(expected) == 64 else hashlib.md5(source.read_bytes()).hexdigest()
    check(actual == expected, f"校验失败 {name}")
    if source == temp:
        temp.rename(path)
    print(name, digest(path))
    return path


def put(dest, data):
    if dest.exists():
        check(dest.read_bytes() == data, f"本地文件与锁定版本不同 {dest}")
    else:
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(data)


def main():
    CACHE.mkdir(exist_ok=True)
    for name, md5 in MNIST.items():
        path = fetch("https://ossci-datasets.s3.amazonaws.com/mnist/" + name, name, md5)
        put(ROOT / "dataset" / "MNIST" / "raw" / path.stem, gzip.decompress(path.read_bytes()))
    for mode, sha in WEIGHTS.items():
        name = f"mnist_mlp_{mode}.zip"
        path = fetch(HF + name + "?download=true", name, sha)
        with zipfile.ZipFile(path) as z:
            for i in range(50):
                for key in ("indices.txt", "model_weights_0.pt"):
                    put(BASE / f"models_{mode}" / str(i) / key, z.read(f"{i}/{key}"))
    for name, sha in SHA.items():
        path = fetch(HF + "lds/" + name + "?download=true", name, sha)
        put(BASE / "lds" / name, path.read_bytes())


if __name__ == "__main__":
    main()
