"""LoRA adapters on a timm ViT, the adaptive merging coefficients, and the merges.

The merges are PEFT's `add_weighted_adapter`, as in the paper: Task Arithmetic is PEFT's
"linear" combination, plus "ties" and "dare_ties". Two PEFT behaviours shape the paper's numbers:

- for LoRA, PEFT merges the A and the B matrices separately, each weighted by sqrt(w * scaling),
  so a linear merge of several adapters also contains the cross terms B_i A_j;
- DARE drops weights without rescaling the kept ones (`random_pruning` discards the result of
  `torch.div`; PEFT 0.12 to 0.15).
"""
import contextlib

import timm
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import LoraLayer

MERGES = {"task_arithmetic": "linear", "ties": "ties", "dare_ties": "dare_ties"}
MERGED = "merged"


class CoefficientLearner(nn.Module):
    """alpha_i = sigmoid(c_i) * b, with b = 1 + (b_max - 1) * sigmoid(b_raw) (paper, eqs. 2-3).

    So 0 < alpha_i < b_max. c and b_raw start at 0, i.e. alpha_i = (b_max + 1) / 4. When a domain
    arrives its c_i is appended at 0; earlier coefficients keep their learned values.
    """

    def __init__(self, b_max):
        super().__init__()
        self.b_max = float(b_max)
        self.c = nn.Parameter(torch.zeros(0))
        self.b_raw = nn.Parameter(torch.zeros(()))

    def grow(self):
        self.c = nn.Parameter(torch.cat([self.c.detach(), self.c.new_zeros(1)]))

    def forward(self):
        b = 1 + (self.b_max - 1) * torch.sigmoid(self.b_raw)
        return torch.sigmoid(self.c) * b


def create(name, num_classes):
    return timm.create_model(name, pretrained=True, num_classes=num_classes)


def add_adapter(model, name, lora):
    """Attach a new LoRA adapter and make it the only trainable one.

    If the classifier `head` is a LoRA target, the head keeps its random initialisation and every
    adapter carries its own update of it (the paper's setting). Otherwise the head is one shared
    layer, trained with every adapter (the setting of the original exploration scripts).
    """
    config = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                        target_modules=list(lora["target_modules"]))
    if isinstance(model, PeftModel):
        model.add_adapter(name, config)
        model.set_adapter(name)
    else:
        model = get_peft_model(model, config, adapter_name=name)
    if "head" not in config.target_modules:
        model.get_base_model().head.requires_grad_(True)
    return model


def lora_layers(model):
    return [m for m in model.modules() if isinstance(m, LoraLayer)]


@contextlib.contextmanager
def weighted(model, names, alphas):
    """Inside the block every LoRA layer computes W0 x + sum_i alphas[i] * s * B_i A_i x.

    This is M(x; sum_i alpha_i A_i) of Algorithm 1, differentiable in `alphas`; all weights of the
    model are frozen inside the block and restored afterwards.
    """
    flags = [(p, p.requires_grad) for p in model.parameters()]
    saved = [(m, dict(m.scaling), list(m.active_adapters)) for m in lora_layers(model)]
    try:
        for m, scaling, _ in saved:
            m.set_adapter(list(names))
            for alpha, name in zip(alphas, names):
                m.scaling[name] = scaling[name] * alpha
        for p, _ in flags:
            p.requires_grad_(False)
        yield model
    finally:
        for m, scaling, active in saved:
            m.scaling.clear()
            m.scaling.update(scaling)
            m.set_adapter(active)
        for p, flag in flags:
            p.requires_grad_(flag)


@contextlib.contextmanager
def merged(model, names, weights, method, density, seed):
    """Inside the block the active adapter is the PEFT merge of `names` with `weights`."""
    previous = model.active_adapter
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)  # DARE drops weights at random
        model.add_weighted_adapter(list(names), [float(w) for w in weights], MERGED,
                                   combination_type=MERGES[method], density=density)
    model.set_adapter(MERGED)
    try:
        yield model
    finally:
        model.set_adapter(previous)
        model.delete_adapter(MERGED)
