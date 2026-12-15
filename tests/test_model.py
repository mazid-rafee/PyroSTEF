import torch
import torch.nn.functional as F

from pyrostef.model import (
    GlobalTemporalFusion,
    PyroSTEF,
    SpatialEncoderDecoder,
    backbone_state_dict,
    build_model,
    count_params,
    freeze_fusion_uniform,
    load_backbone_state_dict,
)


def test_parameter_counts():
    assert count_params(SpatialEncoderDecoder()) == 24_279_561
    assert count_params(PyroSTEF(max_t=6)) == 24_279_568


def test_fusion_uniform_at_init():
    w = GlobalTemporalFusion(max_t=6).weights(6, torch.device("cpu"), torch.float32)
    assert torch.allclose(w, torch.full((6,), 1.0 / 6.0), atol=1e-6)


def test_recency_prior_favours_newest():
    w = GlobalTemporalFusion(max_t=6, init_recency_scale=2.0).weights(6, torch.device("cpu"), torch.float32)
    assert w[-1] > w[0]
    assert torch.isclose(w.sum(), torch.tensor(1.0), atol=1e-6)


def test_forward_shapes():
    model = PyroSTEF(max_t=6).eval()
    with torch.no_grad():
        for ts in (2, 6):
            assert model(torch.randn(1, 27, ts, 64, 64)).shape == (1, 1, 64, 64)


def test_backward_reaches_fusion():
    model = PyroSTEF(max_t=6)
    target = torch.zeros(1, 1, 64, 64)
    target[:, :, 10:20, 10:20] = 1.0
    F.binary_cross_entropy_with_logits(model(torch.randn(1, 27, 6, 64, 64)), target).backward()
    assert model.temporal_fusion.logits.grad is not None
    assert model.temporal_fusion.recency_scale.grad is not None


def test_uniform_fusion_equals_mean_pooling():
    torch.manual_seed(0)
    model = PyroSTEF(max_t=6)
    mean_model = SpatialEncoderDecoder()
    load_backbone_state_dict(mean_model, backbone_state_dict(model))
    weights = freeze_fusion_uniform(model)
    assert max(abs(w - 1.0 / 6) for w in weights) < 1e-6
    assert count_params(model) == 24_279_561
    x = torch.randn(1, 27, 6, 32, 32)
    with torch.no_grad():
        assert torch.allclose(model.eval()(x), mean_model.eval()(x), atol=1e-5)


def test_build_model_variants():
    assert type(build_model("mean", ts=2)) is SpatialEncoderDecoder
    learned = build_model("learned", ts=6)
    assert learned.temporal_fusion.logits.requires_grad
    uniform = build_model("uniform", ts=6)
    assert not uniform.temporal_fusion.logits.requires_grad
