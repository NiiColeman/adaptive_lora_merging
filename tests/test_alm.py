import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alm.data import Domain, batches, buffer, load_domains, split  # noqa: E402
from alm.model import MERGED, CoefficientLearner, add_adapter, lora_layers, merged, weighted  # noqa: E402
from alm.train import masked_cross_entropy  # noqa: E402

LORA = {"r": 2, "alpha": 4, "dropout": 0.0, "target_modules": ["qkv"]}


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.qkv = nn.Linear(dim, dim)

    def forward(self, x):
        return x + torch.tanh(self.qkv(x))


class Tiny(nn.Module):
    """A stand-in for timm's ViT: blocks with a `qkv` layer and a classifier `head`."""

    def __init__(self, dim=6, classes=3):
        super().__init__()
        self.blocks = nn.Sequential(Block(dim), Block(dim))
        self.head = nn.Linear(dim, classes)

    def forward(self, x):
        return self.head(self.blocks(x))


def with_adapters(n, lora=LORA):
    torch.manual_seed(0)
    model = Tiny()
    for i in range(n):
        model = add_adapter(model, f"a{i}", lora)
        for m in lora_layers(model):  # a non-zero update for every adapter
            nn.init.normal_(m.lora_B[f"a{i}"].weight)
    return model, [f"a{i}" for i in range(n)]


def delta(layer, name):
    return layer.scaling[name] * layer.lora_B[name].weight @ layer.lora_A[name].weight


def task_arithmetic_forward(model, names, alphas, x):
    """W0 x + sum_i alpha_i s B_i A_i x, written out."""
    base = model.get_base_model()
    for block in base.blocks:
        layer = block.qkv
        weight = layer.base_layer.weight + sum(a * delta(layer, n) for a, n in zip(alphas, names))
        x = x + torch.tanh(nn.functional.linear(x, weight, layer.base_layer.bias))
    return base.head(x)


def test_coefficients_start_at_b_max_plus_one_over_four_stay_bounded_and_carry_over():
    for b_max in [1.0, 3.0, 5.0]:
        learner = CoefficientLearner(b_max)
        learner.grow()
        assert torch.allclose(learner(), torch.tensor([(b_max + 1) / 4]))
        with torch.no_grad():
            learner.c.fill_(0.7)
            learner.b_raw.fill_(30.0)
        learner.grow()
        assert torch.allclose(learner(), torch.sigmoid(torch.tensor([0.7, 0.0])) * b_max, atol=1e-6)
        with torch.no_grad():
            learner.c.copy_(torch.tensor([50.0, -50.0]))
        assert 0 < learner().min() and learner().max() <= b_max


def test_weighted_forward_is_task_arithmetic_with_gradients_and_restores_the_model():
    model, names = with_adapters(3)
    model.set_adapter("a2")
    x = torch.randn(5, 6)
    before = model(x).detach()
    flags = {n: p.requires_grad for n, p in model.named_parameters()}
    alphas = torch.tensor([0.3, 1.7, 0.9], requires_grad=True)

    with weighted(model, names, alphas):
        out = model(x)
        assert not any(p.requires_grad for p in model.parameters())
    reference = task_arithmetic_forward(model, names, alphas, x)
    assert torch.allclose(out, reference, atol=1e-5)
    grad, = torch.autograd.grad(out.square().sum(), alphas)
    expected, = torch.autograd.grad(reference.square().sum(), alphas)
    assert torch.allclose(grad, expected, atol=1e-4)

    assert torch.equal(model(x).detach(), before)
    assert {n: p.requires_grad for n, p in model.named_parameters()} == flags
    for m in lora_layers(model):
        assert m.active_adapters == ["a2"] and all(isinstance(v, float) for v in m.scaling.values())


def test_task_arithmetic_merges_a_and_b_separately_with_sqrt_weights():
    """PEFT 'linear': B_m A_m = (sum_i sqrt(w_i s) B_i)(sum_j sqrt(w_j s) A_j), with cross terms."""
    model, names = with_adapters(3)
    weights = [1.0, 3.0, 0.5]
    with merged(model, names, weights, "task_arithmetic", 0.2, seed=0):
        for m in lora_layers(model):
            s = m.scaling["a0"]
            b = sum((w * s) ** 0.5 * m.lora_B[n].weight for w, n in zip(weights, names))
            a = sum((w * s) ** 0.5 * m.lora_A[n].weight for w, n in zip(weights, names))
            assert torch.allclose(delta(m, MERGED), b @ a, atol=1e-5)
            exact = sum(w * delta(m, n) for w, n in zip(weights, names))
            assert not torch.allclose(delta(m, MERGED), exact, atol=1e-3)
    with merged(model, names[:1], [2.0], "ties", 0.2, seed=0):  # one adapter: always linear, exact
        for m in lora_layers(model):
            assert torch.allclose(delta(m, MERGED), 2.0 * delta(m, "a0"), atol=1e-5)
    assert MERGED not in model.peft_config and model.active_adapter == "a2"


def test_dare_is_seeded_and_does_not_rescale_the_kept_weights():
    model, names = with_adapters(2)
    for m in lora_layers(model):  # two identical adapters: every kept weight has the same sign
        m.lora_A["a1"].weight.data.copy_(m.lora_A["a0"].weight)
        m.lora_B["a1"].weight.data.copy_(m.lora_B["a0"].weight)
    results = []
    for _ in range(2):
        with merged(model, names, [1.0, 1.0], "dare_ties", 0.2, seed=7):
            results.append([m.lora_A[MERGED].weight.detach().clone() for m in lora_layers(model)])
    assert all(torch.equal(a, b) for a, b in zip(*results))
    for m, a in zip(lora_layers(model), results[0]):
        kept = a != 0
        assert kept.any() and not kept.all()
        assert torch.allclose(a[kept], m.scaling["a0"] ** 0.5 * m.lora_A["a0"].weight[kept])


def test_head_is_shared_and_trained_unless_it_is_a_lora_target():
    model, _ = with_adapters(2)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert {n for n in trainable if "lora" not in n} == {"base_model.model.head.weight", "base_model.model.head.bias"}
    assert all(".a1." in n for n in trainable if "lora" in n)

    model, _ = with_adapters(2, LORA | {"target_modules": ["qkv", "head"]})
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(".a1." in n for n in trainable)
    assert any("head.lora_A.a1" in n for n in trainable)


def test_training_mask_ignores_classes_outside_the_domain_and_is_exact_when_all_are_present():
    torch.manual_seed(0)
    logits, targets = torch.randn(4, 5, requires_grad=True), torch.tensor([0, 1, 1, 0])
    masked_cross_entropy(logits, targets, torch.tensor([0, 1])).backward()
    assert logits.grad[:, 2:].abs().max() == 0 and logits.grad[:, :2].abs().max() > 0
    full = masked_cross_entropy(logits.detach(), targets, torch.arange(5))
    assert torch.equal(full, F.cross_entropy(logits.detach(), targets))


def make_domain(name, per_class, seed=0):
    labels = torch.tensor(sum([[c] * n for c, n in enumerate(per_class)], []))
    images = torch.arange(len(labels)).view(-1, 1, 1, 1).expand(-1, 3, 2, 2).to(torch.uint8)
    train, test = split(labels, 0.8, seed)
    return Domain(name, images, labels, train, test)


def test_split_is_stratified_and_disjoint():
    d = make_domain("a", [10, 7, 21])
    assert set(d.train.tolist()).isdisjoint(d.test.tolist())
    assert len(d.train) + len(d.test) == 38
    assert torch.bincount(d.labels[d.train]).tolist() == [8, 5, 16]


@pytest.mark.parametrize("spc", [1, 5])
def test_buffer_is_balanced_drawn_from_training_images_and_nested(spc):
    domains = [make_domain("a", [10, 7, 21]), make_domain("b", [9, 30, 12], seed=1)]
    images, labels = buffer(domains, spc, seed=3)
    assert torch.bincount(labels).tolist() == [2 * spc] * 3
    index = images[:, 0, 0, 0].long()  # each test image stores its own index
    first = index[:3 * spc]
    assert set(first.tolist()) <= set(domains[0].train.tolist())
    larger = buffer(domains[:1], 5, seed=3)[0][:, 0, 0, 0].long().view(3, 5)
    assert torch.equal(larger[:, :spc].flatten(), first)


def test_batches_at_an_index_match_batches_of_the_copied_subset():
    images, labels = torch.arange(50).view(-1, 1, 1, 1).to(torch.uint8), torch.arange(50) % 3
    index = torch.tensor([3, 7, 8, 20, 21, 30, 44, 45, 49])
    for seed in (None, 4):
        g = lambda: None if seed is None else torch.Generator().manual_seed(seed)  # noqa: E731
        ours = list(batches(images, labels, 4, g(), index))
        copied = list(batches(images[index], labels[index], 4, g()))
        assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(ours, copied))


def write_images(folder, names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        Image.new("RGB", (8, 8), color=(len(name), 0, 0)).save(folder / name)


def test_official_split_follows_the_lists(tmp_path):
    for domain in ("clipart", "real"):
        for cls in ("cat", "dog"):
            write_images(tmp_path / domain / cls, [f"{domain}_{cls}_{i}.png" for i in range(3)])
        (tmp_path / f"{domain}_train.txt").write_text(
            "\n".join(f"{domain}/{c}/{domain}_{c}_{i}.png 0" for c in ("cat", "dog") for i in (0, 1)) + "\n")
        (tmp_path / f"{domain}_test.txt").write_text(f"{domain}/dog/{domain}_dog_2.png 1\n")
    cfg = {"name": "toy", "root": str(tmp_path), "domains": ["real", "clipart"], "split": "official",
           "cache": str(tmp_path / "cache")}
    classes, domains = load_domains(cfg, seed=0)
    assert classes == ["cat", "dog"] and [d.name for d in domains] == ["real", "clipart"]
    for d in domains:
        assert d.images.shape == (5, 3, 224, 224)
        assert len(d.train) == 4 and d.labels[d.train].tolist() == [0, 0, 1, 1] and d.labels[d.test].tolist() == [1]
    again = load_domains(cfg, seed=0)[1]  # from the cache, memory-mapped
    assert torch.equal(again[0].images, domains[0].images)


def test_class_incremental_tasks_split_the_classes_and_keep_global_labels(tmp_path):
    for c in range(6):
        write_images(tmp_path / "data" / f"class{c}", [f"{i}.png" for i in range(5)])
    cfg = {"name": "toy", "root": str(tmp_path / "data"), "tasks": 3, "train_fraction": 0.8, "cache": str(tmp_path / "cache")}
    classes, tasks = load_domains(cfg, seed=1)
    assert len(classes) == 6 and [t.name for t in tasks] == ["task 1", "task 2", "task 3"]
    groups = [set(t.labels.tolist()) for t in tasks]
    assert all(len(g) == 2 for g in groups) and set().union(*groups) == set(range(6))
    for t in tasks:
        assert torch.bincount(t.labels[t.train], minlength=6).max() == 4 and len(t.test) == 2
    other = [set(t.labels.tolist()) for t in load_domains(cfg, seed=2)[1]]
    assert other != groups  # the seed sets the class order
