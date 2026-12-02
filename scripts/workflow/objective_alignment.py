"""Objective-aligned GRU and causal origin indexing for the TRACE benchmark."""
import numpy as np
import torch
from torch import nn

from trace.physionet2019.internal import generated_row, prior
from trace.physionet2019.models import build_model
from trace.physionet2019.scoring import masked_training_nll


def eligible_origins(length, followup, history=4):
    if min(followup, history) < 1:
        raise ValueError("Positive history and follow-up are required")
    return range(history - 1, length - followup)


def validate_partition_ids(train, validation, evaluation):
    sets = [set(ids) for ids in (train, validation, evaluation)]
    if any(len(ids) != len(group) or not group
           for ids, group in zip((train, validation, evaluation), sets)):
        raise ValueError("Empty split or repeated patient")
    if len(set.union(*sets)) != sum(map(len, sets)):
        raise ValueError("Patients cross split boundaries")


def aligned_origin(context_features, outcomes, observed, origin, followup, history=4):
    if not len(context_features) == len(outcomes) == len(observed) or outcomes.shape != observed.shape:
        raise ValueError("Unaligned patient arrays")
    if origin not in eligible_origins(len(outcomes), followup, history):
        raise ValueError("Origin cannot support the requested window")
    return (context_features[origin-history+1:origin+1],
            outcomes[origin+1:origin+followup+1],
            observed[origin+1:origin+followup+1])


def recursive_forecast(model, context, horizon):
    """Differentiable reset-window recurrence with generated mean feedback."""
    if context.ndim != 3 or context.shape[1] != 4 or context.shape[-1] != 99 or horizon < 1:
        raise ValueError("Expected batch by four rows by 99 inputs")
    means, logvars = [], []
    for lead in range(horizon):
        mu, lv = prior(model, context)
        means.append(mu)
        logvars.append(lv)
        if lead + 1 < horizon:
            row = generated_row(mu, context[:, -1])
            context = torch.cat((context[:, 1:], row[:, None]), dim=1)
    return torch.stack(means, dim=1), torch.stack(logvars, dim=1)


class DirectGRU(nn.Module):
    """Same historical recurrent encoder and shared hidden head, with hourly outputs."""
    def __init__(self):
        super().__init__()
        self.gru = historical_gru()
        self.gru.head[-1] = nn.Linear(64, 48 * 66)

    def forward(self, context):
        if context.ndim != 3 or context.shape[1:] != (4, 99):
            raise ValueError("Expected four rows of frozen features")
        encoded, _ = self.gru.net(context)
        raw = self.gru.head(encoded[:, -1]).reshape(len(context), 48, 66)
        return self.gru.split_output(raw)


def historical_gru():
    return build_model("gru", 33, hidden_size=64, num_layers=2, dropout=0.1)


def objective(model, variant, context, target, mask):
    if variant == "direct48":
        mu, lv = model(context)
    elif variant in ("control1", "recursive6", "recursive12"):
        horizon = {"control1": 1, "recursive6": 6, "recursive12": 12}[variant]
        mu, lv = recursive_forecast(model, context, horizon)
    else:
        raise ValueError("Unknown frozen objective")
    return masked_training_nll(mu, lv, target[:, :mu.shape[1]], mask[:, :mu.shape[1]])

def verify_common_support(expected_keys, expected_mask, candidate_keys, candidate_mask):
    """Match origin order and exact observed cells before paired scoring."""
    if not np.array_equal(expected_keys, candidate_keys) or not np.array_equal(expected_mask, candidate_mask):
        raise ValueError("Candidate and control use different observed supports")


def matched_schedule(size, *, seed, updates, batch_size):
    """Shared origin order at the same update count, without using outcomes."""
    if min(size, updates, batch_size) < 1:
        raise ValueError("Positive schedule sizes required")
    generator = np.random.default_rng(seed)
    for _ in range(updates):
        yield generator.integers(0, size, size=batch_size)


def fit_objective(model, variant, batch_at, *, size, seed, updates, batch_size):
    """Run a bounded series of updates over a caller-supplied, prevalidated split."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    model.train()
    losses = []
    for ids in matched_schedule(size, seed=seed, updates=updates, batch_size=batch_size):
        context, target, mask = batch_at(ids)
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, variant, context, target, mask)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses
