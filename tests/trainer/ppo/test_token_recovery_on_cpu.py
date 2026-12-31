import pytest
import torch
from omegaconf import OmegaConf

from verl.trainer.ppo.core_algos import get_policy_loss_fn


@pytest.mark.parametrize(
    ("mode", "derivatives"),
    [
        ("vanilla", [0, -0.6, 0, 1.4, 0, 0]),
        ("token_recovery_baseline", [0, -0.6, 0, 1.4, 0, 0]),
        ("token_recovery_clipped", [0, -0.6, 0, 1.4, 0, 0]),
        ("token_recovery_positive_only", [0, -0.6, -1, 1.4, 0, 0]),
        ("token_recovery_negative_only", [1, -0.6, 0, 1.4, 0, 0]),
        ("token_recovery_both", [1, -0.6, -1, 1.4, 0, 0]),
        ("token_recovery_detach", [1, -1, -1, 1, 1, 0]),
        ("up_dapo", [0, -1, -1, 1.4, 0, 0]),
    ],
)
@pytest.mark.parametrize("collect_counts", [False, True])
def test_policy_gradients_and_real_ratio_metrics(mode, derivatives, collect_counts):
    old = torch.full((1, 6), -4.0, dtype=torch.float64)
    ratios = old.new_tensor([[0.6, 0.6, 1.4, 1.4, 12.0, 1.4]])
    current = (old + ratios.log()).requires_grad_()
    adv = old.new_tensor([[-1, 1, 1, -1, -1, 1]])
    mask = old.new_tensor([[1, 1, 1, 1, 1, 0]])
    weights = old.new_tensor([[2, 1, 3, 1, 1, 1]])
    counts = torch.zeros(4, dtype=torch.int64) if collect_counts else None
    config = OmegaConf.create(dict(clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.28, clip_ratio_c=10))
    config.policy_loss = {"loss_mode": mode}
    loss, clip, kl, dual = get_policy_loss_fn(mode)(
        old, current, adv, mask, config=config, rollout_is_weights=weights, clip_counts=counts
    )
    loss.backward()
    torch.testing.assert_close(current.grad, old.new_tensor([derivatives]) * weights / mask.sum())
    if collect_counts:
        assert counts.tolist() == [5, 1, 1, 1]
    assert clip.item() == pytest.approx(2 / 5)
    assert dual.item() == pytest.approx(1 / 5)
    assert kl.item() == pytest.approx(-ratios.log()[mask.bool()].mean().item())
    expected_tokens = -adv if mode.endswith("detach") else old.new_tensor([[0.8, -0.6, -1.28, 1.4, 10, 0]])
    if mode == "up_dapo":
        expected_tokens = torch.where(adv > 0, -adv * current.detach(), expected_tokens)
    assert loss.item() == pytest.approx((expected_tokens * weights * mask).sum().item() / 5)
