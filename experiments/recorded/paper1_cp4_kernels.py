"""Execution-only variants for Paper1 checkpoint 4; no new approximation space."""
from __future__ import annotations

import math
import numpy as np
import torch


def cached_fft_plan(ns, model, domain, M, sample_limit=50):
    """Cache unchanged image destinations/weights when a complete query fits."""
    device = ns["DEVICE"]
    available = torch.cuda.mem_get_info(device)[0]
    budget = min(7 * 2**30, int(.90 * available))
    # The builder covers its working subbatch, but the public apply function
    # retains the complete source/output batch and concatenates its outputs.
    full_batch_reserve = 50 * int(M)**2 * 8 * 4
    fraction = max(1, budget - full_batch_reserve) / available
    builder = ns["build_merged_image_fft_plan"]
    kwargs = dict(dtype=torch.float64, device=device, self_scheme="square",
                  memory_fraction=fraction, mapping_cache_bytes=7 * 2**30)
    fallback = ""
    try:
        plan = builder(model, domain, int(M), **kwargs)
    except (MemoryError, torch.OutOfMemoryError) as error:
        fallback = str(error)
        torch.cuda.empty_cache()
        kwargs["mapping_cache_bytes"] = 0
        plan = builder(model, domain, int(M), **kwargs)
    plan["max_sample_batch"] = min(int(plan["max_sample_batch"]), int(sample_limit))
    map_bytes = sum(plan[k].numel() * plan[k].element_size()
                    for k in ("destination", "weights") if k in plan)
    plan["cp4_mapping_bytes"] = map_bytes
    plan["cp4_budget_bytes"] = budget
    plan["cp4_full_batch_reserve_bytes"] = full_batch_reserve
    plan["cp4_cache_fallback_reason"] = fallback
    return plan


def point_plan(ns, model, targets, source_limit=8):
    domain = model.domain
    target = torch.as_tensor(domain.normalize(np.asarray(targets)),
                             dtype=torch.float64, device=ns["DEVICE"])
    lattice = ns["lattice_metadata_qK"](model.q, model.K, device=ns["DEVICE"],
                                      domain=domain)["m"]
    length = target.new_tensor(domain.L)
    if target.device.type == "cuda":
        available = torch.cuda.mem_get_info(target.device)[0]
    else:
        available = 2**30
    # Three full (source, receiver, image) real arrays plus source positions.
    per_source = max(1, len(target) * max(1, len(lattice)) * 8 * 4)
    source_batch = max(1, min(int(source_limit), int(.8 * available // per_source)))
    return dict(target=target, lattice=lattice, lengths=length,
                source_batch=source_batch, domain=domain, q=int(model.q),
                a0=model.a0, image_alpha=model._image_alpha_cell,
                phi=ns["phi_laplace_torch"], receiver_count=len(target),
                image_count=len(lattice))


@torch.inference_mode()
def point_predict(plan, sources):
    """All receivers and images in each source subbatch, one batched GEMV.

    There is no image loop, receiver loop or loop of per-source matrix products.
    Source subbatching only bounds peak memory and does not omit any term.
    """
    target, lattice = plan["target"], plan["lattice"]
    outputs = []
    q = plan["q"]
    for begin in range(0, len(sources), plan["source_batch"]):
        physical = np.asarray(sources[begin:begin + plan["source_batch"]])
        source = torch.as_tensor(plan["domain"].normalize(physical),
                                 dtype=target.dtype, device=target.device)
        scaled = q * source
        cell = scaled.floor().long().clamp(0, q - 1)
        theta = scaled - cell
        even = (lattice[None] - cell[:, None]).remainder(2) == 0
        image = torch.where(even, lattice[None] + theta[:, None],
                            lattice[None] + 1 - theta[:, None]) / q
        alpha = plan["image_alpha"][cell[:, 1], cell[:, 0]]
        dx = (target[None, :, None, 0] - image[:, None, :, 0]) * plan["lengths"][0]
        dy = (target[None, :, None, 1] - image[:, None, :, 1]) * plan["lengths"][1]
        dx.square_().addcmul_(dy, dy).sqrt_()
        del dy, image
        basis = plan["phi"](dx)
        del dx
        correction = torch.bmm(basis, alpha.unsqueeze(-1)).squeeze(-1)
        del basis
        delta = (target[None] - source[:, None]) * plan["lengths"]
        free = plan["phi"](torch.linalg.vector_norm(delta, dim=-1))
        outputs.append((free + correction + plan["a0"]).cpu())
    return torch.cat(outputs)


def orcid_checksum(identifier):
    digits = identifier.replace("-", "")
    if len(digits) != 16 or not digits[:15].isdigit():
        return False
    total = 0
    for character in digits[:15]:
        total = (total + int(character)) * 2
    result = (12 - total % 11) % 11
    return digits[-1] == ("X" if result == 10 else str(result))


def crossing(A_left, b_left, A_right, b_right):
    """Crossing of measured mean cost models; not a significance assertion."""
    denominator = b_left - b_right
    if denominator == 0:
        return math.nan, "parallel cost lines"
    number = (A_right - A_left) / denominator
    if number < 1:
        return number, "no crossing in N_query >= 1"
    return number, "positive crossing; ceil gives first integer at/after crossing"
