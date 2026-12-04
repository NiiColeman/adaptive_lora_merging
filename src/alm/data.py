"""Benchmarks as a sequence of steps, each a `Domain` with its own training and test images.

Domain-incremental (`domains` in the config): every step is one domain with all the classes, stored
as <root>/<domain>/<class>/<image>. PACS and OfficeHome have no official split, so each class of each
domain is split at random (80% train, 20% test), as in the original code; DomainNet uses its official
lists <root>/<domain>_train.txt and <root>/<domain>_test.txt (`split: official`).

Class-incremental (`tasks` in the config): the classes, in a random order fixed by the seed, are cut
into `tasks` groups of equal size, and every step is one group. ImageNet-R (<root>/<class>/<image>) is
split 80/20 per class; CIFAR-100 uses its official split.

Images are resized to 224x224 and normalised with the ImageNet statistics, without augmentation; the
resized images are cached on disk as uint8 and memory-mapped when read back.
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
    """One step of the sequence: a domain, or in class-incremental runs a task (a group of classes)."""
    name: str
    images: torch.Tensor  # uint8 [N, 3, 224, 224]
    labels: torch.Tensor  # int64 [N], indices into the benchmark's list of classes
    train: torch.Tensor   # indices of the training images
    test: torch.Tensor    # indices of the test images


def seed_for(*parts):
    """A fixed seed derived from the given values."""
    return zlib.crc32("/".join(map(str, parts)).encode())


def load_domains(cfg, seed, log=print):
    """The classes and the steps of a benchmark, in order, split with `seed`."""
    if "tasks" in cfg:
        return class_incremental(cfg, seed, log)
    root = Path(cfg["root"])
    classes = sorted({c.name for d in cfg["domains"] for c in (root / d).iterdir() if c.is_dir()})
    index = {c: i for i, c in enumerate(classes)}
    domains = []
    for name in cfg["domains"]:
        if cfg.get("split") == "official":
            paths, is_train = [], []
            for part in ("train", "test"):
                files = [line.split()[0] for line in (root / f"{name}_{part}.txt").read_text().splitlines() if line.strip()]
                paths += [root / f for f in files]
                is_train += [part == "train"] * len(files)
            labels = torch.tensor([index[p.parent.name] for p in paths])
            is_train = torch.tensor(is_train)
            train, test = is_train.nonzero().flatten(), (~is_train).nonzero().flatten()
        else:
            paths, labels = [], []
            for label, cls in enumerate(classes):
                files = sorted((root / name / cls).glob("*"))[:cfg.get("max_per_class")]
                paths += files
                labels += [label] * len(files)
            labels = torch.tensor(labels)
            train, test = split(labels, cfg["train_fraction"], seed_for(seed, cfg["name"], name))
        images = cached_images(paths, Path(cfg["cache"]) / f"{cfg['name']}_{name}_{len(paths)}.pt", log)
        domains.append(Domain(name, images, labels, train, test))
    return classes, domains


def class_incremental(cfg, seed, log=print):
    """The classes and the tasks of a class-incremental benchmark."""
    root, name = Path(cfg["root"]), cfg["name"]
    if name == "CIFAR-100":
        from torchvision.datasets import CIFAR100
        parts = [CIFAR100(root, train=train, download=False) for train in (True, False)]
        classes = parts[0].classes
        arrays = np.concatenate([p.data for p in parts])
        images = cached_images([Image.fromarray(a) for a in arrays], Path(cfg["cache"]) / f"{name}_{len(arrays)}.pt", log)
        labels = torch.tensor(parts[0].targets + parts[1].targets)
        is_train = torch.arange(len(labels)) < len(parts[0].targets)
    else:
        classes = sorted(c.name for c in root.iterdir() if c.is_dir())
        paths, labels = [], []
        for label, cls in enumerate(classes):
            files = sorted((root / cls).glob("*"))[:cfg.get("max_per_class")]
            paths += files
            labels += [label] * len(files)
        images = cached_images(paths, Path(cfg["cache"]) / f"{name}_{len(paths)}.pt", log)
        labels = torch.tensor(labels)
        is_train = torch.zeros(len(labels), dtype=torch.bool)
        is_train[split(labels, cfg["train_fraction"], seed_for(seed, name))[0]] = True

    order = torch.randperm(len(classes), generator=torch.Generator().manual_seed(seed_for(seed, name, "classes")))
    domains = []
    for k, group in enumerate(order.chunk(cfg["tasks"])):
        members = torch.isin(labels, group).nonzero().flatten()
        domains.append(Domain(f"task {k + 1}", images[members], labels[members],
                              is_train[members].nonzero().flatten(), (~is_train[members]).nonzero().flatten()))
    return classes, domains


def cached_images(sources, cache, log=print):
    """224x224 uint8 images of `sources` (paths or PIL images), cached in `cache` and memory-mapped."""
    key = [str(s) for s in sources] if sources and not isinstance(sources[0], Image.Image) else len(sources)
    if cache.exists():
        stored = torch.load(cache, mmap=True)
        if stored["paths"] == key:
            return stored["images"]
    log(f"loading {len(sources)} images into {cache}")
    resize = transforms.Resize((224, 224))
    images = torch.empty(len(sources), 3, 224, 224, dtype=torch.uint8)

    def load(i):
        source = sources[i]
        image = source if isinstance(source, Image.Image) else Image.open(source)
        with image:
            images[i] = torch.from_numpy(np.array(resize(image.convert("RGB")))).permute(2, 0, 1)

    with ThreadPoolExecutor(32) as pool:
        list(pool.map(load, range(len(sources))))
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"paths": key, "images": images}, cache)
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


def batches(images, labels, batch_size, generator=None, index=None):
    """Mini-batches of the images at `index` (default: all), in order or shuffled with `generator`.
    Only one batch at a time is copied out of `images`, which may be memory-mapped."""
    index = torch.arange(len(labels)) if index is None else index
    order = index if generator is None else index[torch.randperm(len(index), generator=generator)]
    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]
        yield images[batch], labels[batch]


def to_input(images, device):
    """uint8 images to normalised float tensors on `device`."""
    x = images.to(device).float() / 255
    return (x - MEAN.to(device)) / STD.to(device)
