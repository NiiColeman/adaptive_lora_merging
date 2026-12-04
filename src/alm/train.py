"""One continual-learning run (Algorithm 1 of the paper) on one benchmark with one seed.

For each step in order (a domain, or in class-incremental runs a task): train a LoRA adapter on
it, then merge all the adapters so far and test on every step seen, over all classes. Every
setting of the paper's tables uses the same trained adapters:

- fixed coefficients: every adapter gets the same weight W (Table 1, left);
- adaptive coefficients: for each buffer size (samples per class) and b_max, a coefficient
  learner kept across domains is fitted on the buffer, and its alphas weight the merge.

Each setting is merged with Task Arithmetic, TIES and DARE-TIES.
"""
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import batches, buffer, load_domains, seed_for, to_input
from .model import CoefficientLearner, add_adapter, create, merged, weighted


def autocast(device):
    """bfloat16 on GPU, full precision on CPU."""
    device = torch.device(device)
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def masked_cross_entropy(logits, targets, classes):
    """Cross-entropy with the logits of every class outside `classes` masked out (L2P's training mask)."""
    keep = torch.zeros(logits.size(1), dtype=torch.bool, device=logits.device)
    keep[classes] = True
    return F.cross_entropy(logits.masked_fill(~keep, float("-inf")), targets)


def train_adapter(model, images, labels, index, cfg, device, generator, log=print):
    """Train the active adapter (and the shared head, if any) on the images at `index`, with AdamW
    and cross-entropy.

    As in L2P, classes that do not occur in this step are masked out of the loss during training (not
    at test time). In domain-incremental runs every domain has every class, so there it changes nothing.
    """
    classes = labels[index].unique().to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(cfg["lr"]))
    model.train()
    for epoch in range(cfg["epochs"]):
        losses = []
        for x, y in batches(images, labels, cfg["batch_size"], generator, index):
            with autocast(device):
                loss = masked_cross_entropy(model(to_input(x, device)).float(), y.to(device), classes)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        log(f"  epoch {epoch + 1}: loss {np.mean(losses):.4f}")


def fit_coefficients(model, learner, names, images, labels, cfg, device, generator):
    """Learn the merging coefficients on the buffer with Adam (Algorithm 1, line 5)."""
    optimizer = torch.optim.Adam(learner.parameters(), lr=float(cfg["lr"]))
    model.eval()
    for _ in range(cfg["epochs"]):
        for x, y in batches(images, labels, cfg["batch_size"], generator):
            with weighted(model, names, learner()), autocast(device):
                loss = F.cross_entropy(model(to_input(x, device)).float(), y.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return learner().tolist()


@torch.no_grad()
def accuracy(model, images, labels, index, device):
    """Accuracy (%) on the images at `index`, over all classes."""
    model.eval()
    correct = 0
    for x, y in batches(images, labels, 256, index=index):
        with autocast(device):
            correct += (model(to_input(x, device)).argmax(1).cpu() == y).sum().item()
    return 100 * correct / len(index)


def run(config, seed, device, log=print):
    """Returns the per-experience accuracies (one list per domain seen) of every setting."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    start = time.time()
    coefficients, merging = config["coefficients"], config["merging"]
    classes, domains = load_domains(config["data"], seed, log)
    log(f"{config['data']['name']}: {len(classes)} classes; "
        + ", ".join(f"{d.name} {len(d.train)}/{len(d.test)}" for d in domains))

    model = create(config["model"], len(classes)).to(device)
    learners = {(spc, b): CoefficientLearner(b).to(device)
                for spc in coefficients["samples_per_class"] for b in coefficients["b_max"]}
    result = {"config": config, "seed": seed, "domains": [d.name for d in domains], "classes": classes,
              "individual": [], "fixed": {}, "adaptive": {}}
    generator = torch.Generator().manual_seed(seed)
    names = []

    def evaluate(weights, method):
        with merged(model, names, weights, method, merging["density"], seed_for(seed, "merge", len(names) - 1)):
            return [accuracy(model, d.images, d.labels, d.test, device) for d in domains[:len(names)]]

    for domain in domains:
        log(f"domain {len(names) + 1}: {domain.name}")
        names.append(f"lora_{len(names)}")
        model = add_adapter(model, names[-1], config["lora"]).to(device)
        train_adapter(model, domain.images, domain.labels, domain.train, config["training"], device, generator, log)
        result["individual"].append(accuracy(model, domain.images, domain.labels, domain.test, device))
        log(f"  adapter alone: {result['individual'][-1]:.2f}")

        for w in merging["fixed_weights"]:
            for method in merging["methods"]:
                accs = evaluate([w] * len(names), method)
                result["fixed"].setdefault(f"W={w}", {}).setdefault(method, []).append(accs)
                log(f"  W={w} {method}: {np.mean(accs):.2f}")

        for (spc, b_max), learner in learners.items():
            learner.grow()
            x, y = buffer(domains[:len(names)], spc, seed)
            alphas = fit_coefficients(model, learner, names, x, y, coefficients, device, generator)
            entry = result["adaptive"].setdefault(f"SPC={spc},b_max={b_max}", {"alphas": []})
            entry["alphas"].append(alphas)
            for method in merging["methods"]:
                entry.setdefault(method, []).append(evaluate(alphas, method))
            log(f"  SPC={spc} b_max={b_max}: alphas {np.round(alphas, 2).tolist()}, "
                + ", ".join(f"{m} {np.mean(entry[m][-1]):.2f}" for m in merging["methods"]))

    result["minutes"] = (time.time() - start) / 60
    return result
