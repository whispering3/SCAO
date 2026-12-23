"""Regression tests for the Phase 1 correctness/adoption fixes.

Covers:
- curvature EMA bias correction accounting for the identity prior,
- opt-in ``normalize_factors`` scale invariance (and the default's lack of it),
- checkpoint keying by stable parameter index, loading into a fresh
  optimizer, snapshot cloning, diagonal bias-factor restore, and legacy
  checkpoint compatibility.
"""

from __future__ import annotations

import copy

import pytest
import torch

from scao import SCAO
from scao.preconditioner import SparsePreconditioner


def _precond(shape=(8, 8), **kwargs):
    param = torch.zeros(shape)
    defaults = {"k_min": 2, "k_max": 4, "rho": 0.999}
    defaults.update(kwargs)
    return SparsePreconditioner(param, **defaults)


class TestBiasCorrection:
    def test_first_update_reflects_observed_curvature_not_prior(self):
        """At t=1 the spectrum must be eig(GG^T) + damping, not ~0.1 * I.

        Regression: the EMA starts at 1e-4 * I but was debiased as if it
        started at zero, amplifying the prior ~1000x at rho=0.999.
        """
        precond = _precond()
        grad = torch.diag(torch.tensor([2.0, 1.0] + [0.0] * 6))
        precond.update_curvature(grad)
        # GG^T eigenvalues are 4 and 1; damping floor adds 1e-4.
        assert torch.allclose(
            precond.S_l, torch.tensor([4.0001, 1.0001]), atol=1e-5
        )
        assert torch.allclose(
            precond.S_r, torch.tensor([4.0001, 1.0001]), atol=1e-5
        )

    def test_zero_gradient_spectrum_is_damping_floor(self):
        precond = _precond()
        precond.update_curvature(torch.zeros(8, 8))
        assert torch.allclose(
            precond.S_l, torch.full_like(precond.S_l, 1e-4), atol=1e-7
        )
        # S**(-1/4) is therefore capped at 10, not ~100.
        assert precond.S_l_inv4.max() <= 10.0 + 1e-4

    def test_repeated_same_gradient_converges_to_curvature(self):
        precond = _precond(rho=0.9)
        grad = torch.diag(torch.tensor([2.0, 1.0] + [0.0] * 6))
        for _ in range(50):
            precond.update_curvature(grad)
        assert torch.allclose(
            precond.S_l, torch.tensor([4.0001, 1.0001]), atol=1e-4
        )


class TestNormalizeFactors:
    def _pair(self, normalize: bool):
        torch.manual_seed(0)
        grad = torch.randn(16, 16) * 2.0
        kwargs = {"k_min": 4, "k_max": 8, "normalize_factors": normalize}
        small = SparsePreconditioner(torch.zeros(16, 16), **kwargs)
        large = SparsePreconditioner(torch.zeros(16, 16), **kwargs)
        small.update_curvature(grad)
        large.update_curvature(grad * 10.0)
        return grad, small, large

    def test_normalized_spectrum_is_scale_invariant(self):
        grad, small, large = self._pair(normalize=True)
        assert torch.allclose(small.S_l, large.S_l, rtol=1e-4, atol=1e-6)
        assert torch.allclose(small.S_r, large.S_r, rtol=1e-4, atol=1e-6)
        # Same factors => preconditioning is linear in the gradient scale.
        assert torch.allclose(
            large.precondition(grad * 10.0),
            small.precondition(grad) * 10.0,
            rtol=1e-4,
            atol=1e-5,
        )

    def test_default_spectrum_scales_with_gradient(self):
        _grad, small, large = self._pair(normalize=False)
        ratio = (large.S_l[0] / small.S_l[0]).item()
        assert ratio == pytest.approx(100.0, rel=0.01)

    def test_normalize_mismatch_rejected_on_load(self):
        _grad, small, _large = self._pair(normalize=True)
        plain = SparsePreconditioner(torch.zeros(16, 16), k_min=4, k_max=8)
        with pytest.raises(ValueError, match="normalize_factors"):
            plain.load_state_dict(small.state_dict())


def _optimizer(params, **kwargs):
    defaults = {
        "lr": 1e-3,
        "weight_decay": 0.0,
        "warmup_steps": 0,
        "blend_steps": 0,
        "min_precond_updates": 0,
        "precond_freq": 1,
        "tau": None,
        "k_min": 2,
        "k_max": 4,
    }
    defaults.update(kwargs)
    return SCAO(params, **defaults)


def _step_with_grads(optimizer, params, grads):
    for param, grad in zip(params, grads, strict=True):
        param.grad = None if grad is None else grad.clone()
    optimizer.step()


class TestCheckpointRobustness:
    def test_param_without_gradient_does_not_shift_keys(self):
        torch.manual_seed(1)
        params = [torch.randn(8, 8, requires_grad=True) for _ in range(3)]
        optimizer = _optimizer(params)
        grads = [torch.randn(8, 8), None, torch.randn(8, 8) * 5.0]
        for _ in range(3):
            _step_with_grads(optimizer, params, grads)

        saved = copy.deepcopy(optimizer.state_dict())
        # Keyed by stable parameter index: 0 and 2, never renumbered to 0, 1.
        assert set(saved["_scao_precond"]) == {0, 2}

        # Simulate a checkpoint whose base state carries no preconditioner
        # objects, loaded into a fresh optimizer before its first step.
        for state in saved["state"].values():
            state.pop("preconditioner", None)
        restored_params = [
            p.detach().clone().requires_grad_(True) for p in params
        ]
        restored = _optimizer(restored_params)
        restored.load_state_dict(saved)

        assert "preconditioner" in restored.state[restored_params[0]]
        assert "preconditioner" not in restored.state[restored_params[1]]
        assert "preconditioner" in restored.state[restored_params[2]]
        for original, clone in ((params[0], restored_params[0]),
                                (params[2], restored_params[2])):
            original_s = optimizer.state[original]["preconditioner"].S_l
            restored_s = restored.state[clone]["preconditioner"].S_l
            assert torch.equal(original_s, restored_s)

        # Continuing both with identical gradients gives identical parameters,
        # including the parameter that only now receives its first gradient.
        continuation = [torch.randn(8, 8) for _ in range(3)]
        _step_with_grads(optimizer, params, continuation)
        _step_with_grads(restored, restored_params, continuation)
        for original, clone in zip(params, restored_params, strict=True):
            assert torch.allclose(original, clone, atol=1e-7)

    def test_legacy_checkpoint_keys_still_load(self):
        torch.manual_seed(2)
        params = [torch.randn(8, 8, requires_grad=True) for _ in range(3)]
        optimizer = _optimizer(params)
        grads = [torch.randn(8, 8), None, torch.randn(8, 8) * 5.0]
        for _ in range(2):
            _step_with_grads(optimizer, params, grads)

        saved = copy.deepcopy(optimizer.state_dict())
        # Rewrite as a pre-fix checkpoint: keys are positions in the saved
        # state dict (params 0 and 2 occupied positions 0 and 1), no version.
        saved["_scao_precond"] = {
            0: saved["_scao_precond"][0],
            1: saved["_scao_precond"][2],
        }
        del saved["_scao_precond_version"]
        for state in saved["state"].values():
            state.pop("preconditioner", None)

        restored_params = [
            p.detach().clone().requires_grad_(True) for p in params
        ]
        restored = _optimizer(restored_params)
        restored.load_state_dict(saved)
        original_s = optimizer.state[params[2]]["preconditioner"].S_l
        restored_s = restored.state[restored_params[2]]["preconditioner"].S_l
        assert torch.equal(original_s, restored_s)

    def test_state_dict_is_a_snapshot_not_a_view(self):
        param = torch.randn(8, 8, requires_grad=True)
        optimizer = _optimizer([param])
        _step_with_grads(optimizer, [param], [torch.randn(8, 8)])
        saved = optimizer.state_dict()
        snapshot = saved["_scao_precond"][0]["S_l"].clone()
        optimizer.state[param]["preconditioner"].S_l.fill_(999.0)
        assert torch.equal(saved["_scao_precond"][0]["S_l"], snapshot)

    def test_roundtrip_continues_identically_with_lookahead_and_1d(self):
        torch.manual_seed(3)
        params = [
            torch.randn(8, 8, requires_grad=True),
            torch.randn(8, requires_grad=True),
        ]
        optimizer = _optimizer(params, lookahead_k=2)
        grads = [torch.randn(8, 8), torch.randn(8)]
        for _ in range(4):
            _step_with_grads(optimizer, params, grads)

        saved = copy.deepcopy(optimizer.state_dict())
        restored_params = [
            p.detach().clone().requires_grad_(True) for p in params
        ]
        restored = _optimizer(restored_params, lookahead_k=2)
        restored.load_state_dict(saved)

        # Diagonal bias factor and lookahead slow weights survived the trip.
        original_diag = optimizer.state[params[1]]["preconditioner"]
        restored_diag = restored.state[restored_params[1]]["preconditioner"]
        assert restored_diag._diag_bias_factor == original_diag._diag_bias_factor
        assert len(restored._slow_weights) == len(optimizer._slow_weights) == 2

        for _ in range(3):
            _step_with_grads(optimizer, params, grads)
            _step_with_grads(restored, restored_params, grads)
        for original, clone in zip(params, restored_params, strict=True):
            assert torch.allclose(original, clone, atol=1e-7)
