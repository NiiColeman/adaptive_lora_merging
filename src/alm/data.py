"""PACS and OfficeHome as domain-incremental benchmarks.

Images are stored as <root>/<domain>/<class>/<image>. Neither dataset has an official train/test
split, so each class of each domain is split at random (80% train, 20% test), as in the original
code. Images are resized to 224x224 and normalised with the ImageNet statistics, without
augmentation; the resized images are cached on disk as uint8.
"""
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@dataclass
class Domain:
    name: str
    images: torch.Tensor  # uint8 [N, 3, 224, 224]
    labels: torch.Tensor  # int64 [N]
    train: torch.Tensor   # indices of the training images
    test: torch.Tensor    # indices of the test images


def seed_for(*parts):
    """A fixed seed derived from the given values."""
    return zlib.crc32("/".join(map(str, parts)).encode())


def load_domains(cfg, seed, log=print):
    """The classes and the domains of a benchmark, in the configured order, split with `seed`."""
    root = Path(cfg["root"])
    classes = sorted({c.name for d in cfg["domains"] for c in (root / d).iterdir() if c.is_dir()})
    domains = []
    for name in cfg["domains"]:
        paths, labels = [], []
        for label, cls in enumerate(classes):
            files = sorted((root / name / cls).glob("*"))[:cfg.get("max_per_class")]
            paths += files
            labels += [label] * len(files)
        images = cached_images(paths, Path(cfg["cache"]) / f"{cfg['name']}_{name}_{len(paths)}.pt", log)
        labels = torch.tensor(labels)
        train, test = split(labels, cfg["train_fraction"], seed_for(seed, cfg["name"], name))
        domains.append(Domain(name, images, labels, train, test))
    return classes, domains


def cached_images(paths, cache, log=print):
    paths = [str(p) for p in paths]
    if cache.exists():
        stored = torch.load(cache)
        if stored["paths"] == paths:
            return stored["images"]
    log(f"loading {len(paths)} images into {cache}")
    resize = transforms.Resize((224, 224))

    def load(path):
        with Image.open(path) as image:
            return torch.from_numpy(np.array(resize(image.convert("RGB")))).permute(2, 0, 1)

    with ThreadPoolExecutor(32) as pool:
        images = torch.stack(list(pool.map(load, paths)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"paths": paths, "images": images}, cache)
    return images


def split(labels, train_fraction, seed):
    """Random split of each class: the first int(train_fraction * n) images train."""
    generator = torch.Generator().manual_seed(seed)
    train, test = [], []
    for c in labels.unique(sorted=True):
        index = (labels == c).nonzero().flatten()
        index = index[torch.randperm(len(index), generator=generator)]
        n = int(train_fraction * len(index))
        train.append(index[:n])
        test.append(index[n:])
    return torch.cat(train).sort().values, torch.cat(test).sort().values


def buffer(domains, samples_per_class, seed):
    """The balanced buffer of Algorithm 1: `samples_per_class` training images of every class of
    every given domain. The draw is fixed per domain, so a smaller buffer is part of a larger one."""
    images, labels = [], []
    for d in domains:
        generator = torch.Generator().manual_seed(seed_for(seed, "buffer", d.name))
        train_labels = d.labels[d.train]
        for c in train_labels.unique(sorted=True):
            index = d.train[train_labels == c]
            index = index[torch.randperm(len(index), generator=generator)[:samples_per_class]]
            images.append(d.images[index])
            labels.append(d.labels[index])
    return torch.cat(images), torch.cat(labels)


def batches(images, labels, batch_size, generator=None):
    """Mini-batches in order, or shuffled with `generator`."""
    order = torch.arange(len(labels)) if generator is None else torch.randperm(len(labels), generator=generator)
    for start in range(0, len(order), batch_size):
        index = order[start:start + batch_size]
        yield images[index], labels[index]


def to_input(images, device):
    """uint8 images to normalised float tensors on `device`."""
    x = images.to(device).float() / 255
    return (x - MEAN.to(device)) / STD.to(device)
