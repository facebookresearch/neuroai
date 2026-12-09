# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Losses, metrics and optimizers
==============================

Losses, metrics, optimizers and learning-rate schedulers are configs too, chosen by
``name``, so a whole training recipe is one serializable, sweepable object. Each
family registers every class of the library it wraps (``torch.nn`` losses,
``torchmetrics`` metrics, ``torch.optim`` optimizers and schedulers) next to
neuraltrain's own.
"""

# %%
# Losses
# ------
#
# A wrapped class takes its constructor arguments in ``kwargs``; ``build()`` returns
# the module.

import torch

from neuraltrain import BaseLoss

loss = BaseLoss(name="CrossEntropyLoss", kwargs={"label_smoothing": 0.1}).build()
logits, labels = torch.randn(8, 4), torch.randint(0, 4, (8,))
print(loss(logits, labels))

# %%
# neuraltrain's own losses (``neuraltrain.losses.losses``), such as the
# contrastive :class:`~neuraltrain.losses.losses.ClipLoss` and
# :class:`~neuraltrain.losses.losses.SigLipLoss`, expose their arguments as fields.
# :class:`~neuraltrain.losses.base.MultiLoss` sums weighted terms and returns each
# of them with their ``total``:

multi = BaseLoss.model_validate(
    {
        "name": "MultiLoss",
        "losses": {"clip": {"name": "ClipLoss"}, "mse": {"name": "MSELoss"}},
        "weights": {"clip": 1.0, "mse": 0.5},
    }
).build()
brain_embeddings, image_embeddings = torch.randn(8, 32), torch.randn(8, 32)
with torch.no_grad():
    terms = multi(brain_embeddings, image_embeddings)
print({name: round(float(value), 3) for name, value in terms.items()})

# %%
# Metrics
# -------
#
# A metric config adds ``log_name``, the name the training loop logs it under, and
# ``splits``, the splits it is computed on. The built object is a stateful
# ``torchmetrics.Metric``: ``update`` per batch, ``compute`` at the end of the epoch.

from neuraltrain import BaseMetric

accuracy = BaseMetric(
    name="Accuracy", log_name="acc", kwargs={"task": "multiclass", "num_classes": 4}
).build()
accuracy.update(logits, labels)
print(accuracy.compute())

# %%
# Among neuraltrain's metrics (``neuraltrain.metrics.metrics``),
# :class:`~neuraltrain.metrics.metrics.OnlinePearsonCorr` correlates predictions over
# samples (``dim=0``) or within each sample (``dim=1``), and
# :class:`~neuraltrain.metrics.metrics.TopkAcc` scores retrieval of the true
# candidate among the batch's:

pearson = BaseMetric(name="OnlinePearsonCorr", log_name="pearson", dim=0).build()
target = torch.randn(64, 10)
pearson.update(target + torch.randn(64, 10), target)
print(pearson.compute())

top5 = BaseMetric(name="TopkAcc", log_name="top5", topk=5).build()
top5.update(image_embeddings + 0.5 * torch.randn(8, 32), image_embeddings)
print(top5.compute())

# %%
# Optimizers and schedulers
# -------------------------
#
# Optimizer configs take ``lr`` as a field and the other arguments in ``kwargs``.
# :class:`~neuraltrain.optimizers.base.LightningOptimizer` pairs one with an optional
# scheduler and builds the dict Lightning's ``configure_optimizers`` returns. Arguments
# known only once the trainer runs, such as the number of steps, are passed to
# ``build``:

from neuraltrain import LightningOptimizer

optim = LightningOptimizer(
    optimizer={"name": "AdamW", "lr": 1e-3, "kwargs": {"weight_decay": 0.05}},
    scheduler={"name": "OneCycleLR", "kwargs": {"max_lr": 1e-3, "pct_start": 0.1}},
)
params = [torch.nn.Parameter(torch.zeros(1))]
built = optim.build(params, total_steps=1000)
print(type(built["optimizer"]).__name__, built["lr_scheduler"])

# %%
# Besides ``torch.optim.lr_scheduler``, neuraltrain provides
# :class:`~neuraltrain.optimizers.base.WarmupStableDecay` (constant learning rate after
# warmup, then a decay at the end, so a run can be resumed into a longer one) and
# :class:`~neuraltrain.optimizers.base.TwoPhaseCosine` (one cosine cycle for a linear
# probe, then another once the encoder is unfrozen). Stepping each scheduler shows its
# shape:

import matplotlib.pyplot as plt

n_steps = 1000
schedules = {
    "OneCycleLR": (
        {"name": "OneCycleLR", "kwargs": {"max_lr": 1e-3}},
        {"total_steps": n_steps},
    ),
    "CosineAnnealingLR": (
        {"name": "CosineAnnealingLR", "kwargs": {"T_max": n_steps}},
        {},
    ),
    "WarmupStableDecay": (
        {"name": "WarmupStableDecay", "warmup_steps": 100, "decay_start": 800},
        {"total_steps": n_steps},
    ),
    "TwoPhaseCosine": (
        {"name": "TwoPhaseCosine", "probe_lr": 3e-4},
        {"total_steps": n_steps, "unfreeze_step": 300},
    ),
}
fig, ax = plt.subplots(figsize=(8, 3.5))
for label, (scheduler, build_kwargs) in schedules.items():
    config = LightningOptimizer(
        optimizer={"name": "AdamW", "lr": 1e-3}, scheduler=scheduler
    )
    built = config.build([torch.nn.Parameter(torch.zeros(1))], **build_kwargs)
    optimizer, sched = built["optimizer"], built["lr_scheduler"]["scheduler"]
    lrs = []
    for _ in range(n_steps):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        sched.step()
    ax.plot(lrs, label=label)
ax.set_xlabel("Optimizer step")
ax.set_ylabel("Learning rate")
ax.set_title("Learning-rate schedulers, for an optimizer lr of 1e-3")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
fig.tight_layout()

# %%
# Everything above serializes to plain data, which is what lets an experiment hash its
# whole recipe into a cache folder, and a grid sweep any of it by key
# (``"optim.optimizer.lr"``, ``"loss.name"``, ...):

print(optim.model_dump())
