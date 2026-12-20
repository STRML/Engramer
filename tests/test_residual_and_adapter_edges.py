"""Regression tests for residual KKT bounds, padded LM heads, small-l1 guards and Hub loading."""

import json

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file
from torch import nn

from engramer import EngramAdapter
from engramer.residual import solve_residual


def test_residual_ignores_masked_unobserved_logits_and_checks_infeasible_support():
    clean = solve_residual(np.array([0.0, 0.0, -60.0], dtype=np.float32), [0], [10], 0.05)
    f32_masked = solve_residual(
        np.array([0.0, 0.0, np.finfo(np.float32).min], dtype=np.float32), [0], [10], 0.05
    )
    inf_masked = solve_residual(np.array([0.0, 0.0, -np.inf]), [0], [10], 0.05)
    np.testing.assert_allclose(f32_masked, clean, atol=1e-5)
    np.testing.assert_allclose(inf_masked, clean, atol=1e-5)

    # Multi-target -1e38 convergence, huge counts and float32 finite clamping.
    w_deep = solve_residual(
        np.array([0.0, -1e38, -1e38, -1e38]), [0, 1, 2], [1.0, 9.5, 9.5], 0.08
    )
    assert np.isfinite(w_deep).all()
    w_huge_counts = solve_residual(np.array([0.0, 0.0]), [0, 1], [1e308, 1e308], 0.05)
    np.testing.assert_allclose(w_huge_counts, [0.0, 0.0], atol=1e-6)
    w_clip = solve_residual(
        np.array([np.finfo(np.float32).min, 3.0e38], dtype=np.float32), [0], [1], 0.1
    )
    assert np.isfinite(w_clip).all()

    # Exact feasible boundary vs infeasible -inf support.
    w_bound = solve_residual([2.0, 0.0, -np.inf, -np.inf], [0, 1, 2, 3], [1, 1, 4, 4], 0.4)
    assert np.isfinite(w_bound).all()
    with pytest.raises(ValueError):
        solve_residual(np.array([0.0, -np.inf, -np.inf]), [0, 1, 2], [1, 4, 4], 0.5)
    with pytest.raises(ValueError):
        solve_residual(np.array([0.0, 0.0]), [0, 0], [5, 5], 0.05)
    with pytest.raises(ValueError):
        solve_residual(np.array([-np.inf, 0.0]), [0], [10], 0.05)


def test_residual_fit_preserves_kkt_over_full_padded_output_vocabulary():
    class PaddedCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Cfg", (), {"is_encoder_decoder": False})()
            self.embed = nn.Embedding(32, 8)
            self.head = nn.Linear(8, 32, bias=False)
            with torch.no_grad():
                self.head.weight.fill_(0.0)

        def get_input_embeddings(self):
            return self.embed

        def forward(self, input_ids, use_cache=False):
            logits = self.head(self.embed(input_ids))
            logits[..., 20:] = 2.0
            return type("Out", (), {"logits": logits})()

    model = PaddedCausalLM().eval()
    adapter = EngramAdapter.fit([[1, 2, 5]], vocab_size=20, l1=0.05, model=model)
    with torch.no_grad():
        base_logits = model(torch.tensor([[1, 2]])).logits[0, -1].clone()
    base_logits[5] += adapter.lookup([1, 2])[5]
    probs = torch.softmax(base_logits, dim=-1)
    assert float(probs[5]) == pytest.approx(0.95, abs=1e-5)


@pytest.mark.parametrize("bad_l1", [1e-20, 1e-16, True, False])
def test_reject_sub_ulp_or_boolean_l1_during_fit(bad_l1):
    with pytest.raises(ValueError):
        EngramAdapter.fit([[0, 1, 0], [0, 1, 1]], vocab_size=2, l1=bad_l1)


def test_backward_compatible_checkpoint_reload_and_local_path_safety(tmp_path, monkeypatch):
    def fail_hub(*args, **kwargs):
        raise AssertionError("hf_hub_download should not be called for local paths")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fail_hub)
    (tmp_path / "checkpoints").mkdir()
    monkeypatch.chdir(tmp_path)
    for local_path in (
        "./missing-memory",
        "../missing-memory",
        "missing_local_dir",
        "checkpoints/run1",
        "保存先/メモリ",
    ):
        with pytest.raises(FileNotFoundError):
            EngramAdapter.from_pretrained(local_path)

    # Pre-existing engramer-v1 checkpoint with l1 < 1e-12 must still load cleanly.
    legacy_cfg = {
        "vocab_size": 6,
        "min_order": 2,
        "max_order": 2,
        "l1": 1e-15,
        "min_count": 1,
        "vocab_hash": None,
    }
    contexts = np.array([[1, 2]], dtype=np.int32)
    meta = {"format": "engramer-v1", "config": json.dumps(legacy_cfg)}
    save_file(
        {
            "contexts": contexts,
            "offsets": np.array([0, 1], dtype=np.int64),
            "tokens": np.array([3], dtype=np.int32),
            "weights": np.array([1.5], dtype=np.float32),
        },
        tmp_path / "legacy.safetensors",
        metadata=meta,
    )
    legacy = EngramAdapter.from_pretrained(tmp_path / "legacy.safetensors")
    assert legacy.lookup([1, 2]) == {3: pytest.approx(1.5)}

    # Missing tensor raises ValueError instead of uncaught SafetensorError.
    save_file({"contexts": contexts}, tmp_path / "missing_tensor.safetensors", metadata=meta)
    with pytest.raises(ValueError):
        EngramAdapter.from_pretrained(tmp_path / "missing_tensor.safetensors")

    # Duplicate token in CSR row raises ValueError.
    save_file(
        {
            "contexts": contexts,
            "offsets": np.array([0, 2], dtype=np.int64),
            "tokens": np.array([3, 3], dtype=np.int32),
            "weights": np.array([1.0, 2.0], dtype=np.float32),
        },
        tmp_path / "dup.safetensors",
        metadata=meta,
    )
    with pytest.raises(ValueError, match="duplicate"):
        EngramAdapter.from_pretrained(tmp_path / "dup.safetensors")
