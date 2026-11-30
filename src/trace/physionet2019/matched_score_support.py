"""Paired evaluation primitives for use after the locked authorization gate."""

import math

import numpy as np
import torch


def score_terms(paths, target, mask):
    """Return patient-local observation and spread terms for the finite V-score."""
    k, patients = paths.shape[:2]
    result = np.zeros((patients, 5))
    for i in range(patients):
        keep = mask[i]
        n = int(keep.sum())
        if not n:
            continue
        values = paths[:, i, keep].double()
        residual = values - target[i, keep].double()
        rank = 2*torch.arange(k, dtype=torch.float64, device=values.device) - k + 1
        pair = torch.cdist(values.contiguous(), values.contiguous())
        pair.diagonal().zero_()
        result[i] = (float(residual.abs().sum(1).mean()),
                     float((rank @ values.sort(dim=0).values).sum()/k**2),
                     float(residual.norm(dim=1).mean())/math.sqrt(n),
                     float(pair.mean())/(2*math.sqrt(n)), n)
    return result


def deterministic_summary(prediction, target, mask):
    """Summarize one representation on exactly the stochastic prefix support."""
    error = prediction - target
    adj = mask[:, 1:] & mask[:, :-1]
    d_truth = target.diff(dim=1).double()
    d_pred = prediction.diff(dim=1).double()
    obs = mask.sum(dim=(1, 2))
    endpoints = mask[:, -1]
    endpoint_count = endpoints.sum(dim=0)
    endpoint_sum = torch.where(endpoints, error[:, -1].abs(), 0).sum(dim=0)
    valid = endpoint_count > 0
    def average(array):
        return float(array.double().mean()) if array.numel() else math.nan

    pair_count = adj.sum(dim=(0, 1))
    dynamic_sum = torch.where(adj, (d_pred-d_truth).abs(), 0).sum(dim=(0, 1))
    dynamic_valid = pair_count > 0
    denominator = pair_count.clamp_min(1)
    def variance(values):
        mean = torch.where(adj, values, 0).sum(dim=(0, 1)) / denominator
        return torch.where(adj, (values-mean).square(), 0).sum(dim=(0, 1)) / denominator

    truth_variance = variance(d_truth)
    ratio_valid = (pair_count > 1) & (truth_variance > 1e-12)
    return {
        "endpoint_state_macro_mae": average(endpoint_sum[valid]/endpoint_count[valid]),
        "prefix_mae": average(error[mask].abs()),
        "dynamic_mae": average(dynamic_sum[dynamic_valid]/pair_count[dynamic_valid]),
        "first_difference_variance_ratio": average(variance(d_pred)[ratio_valid]/truth_variance[ratio_valid]),
        "masked_trajectory_rmse": average((torch.where(mask, error, 0).double().square().sum((1, 2))[obs > 0]
                                          /obs[obs > 0]).sqrt()),
        "endpoint_cells": int(endpoints.sum()),
        "prefix_cells": int(obs.sum()),
        "adjacent_cells": int(adj.sum()),
        "endpoint_variables": int(valid.sum()),
        "dynamic_variables": int(dynamic_valid.sum()),
        "variance_ratio_variables": int(ratio_valid.sum()),
    }


def paired_bootstrap(learned, baseline, counts, *, draws, seed):
    """Common patient draws; learned seed labels sampled and baseline held seed-free.

    Inputs are stream-averaged patient numerators. Counts are observed cells
    for CRPS and contributing-patient indicators for masked Energy Score.
    """
    if learned.ndim != 2 or baseline.shape != counts.shape or learned.shape[1:] != counts.shape:
        raise ValueError("Expected a learned seed grid and one matched baseline vector")
    if np.any(counts < 0) or not np.isfinite(learned).all() or not np.isfinite(baseline).all():
        raise ValueError("Invalid paired sufficient statistics")
    rng = np.random.default_rng(seed)
    n_seeds, n_patients = learned.shape
    result = np.full(draws, np.nan)
    for start in range(0, draws, 512):
        size = min(512, draws-start)
        patients = rng.integers(n_patients, size=(size, n_patients))
        seeds = rng.integers(n_seeds, size=(size, n_seeds))
        denominator = counts[patients].sum(axis=1)
        numerators = learned[seeds[:, :, None], patients[:, None, :]].sum(2).mean(1)
        diff = numerators-baseline[patients].sum(1)
        np.divide(diff, denominator, out=result[start:start+size], where=denominator > 0)
    return result
