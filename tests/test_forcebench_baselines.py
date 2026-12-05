import torch
from diffusion_policy.training.policy_models import make_policy


def metadata():
    return dict(model_config=dict(n_emb=16, n_head=4, n_layer=1, n_cond_layers=1),
                horizon=9, action_start_index=1, n_action_steps=8, action_dim=7,
                action_scale=torch.ones(7), action_offset=torch.zeros(7),
                wrench_scale=torch.ones(6), wrench_offset=torch.ones(6)*.25,
                force_encoder_dropout=.1)


def test_visual_baselines_cannot_read_wrench_and_have_the_same_action_architecture():
    torch.manual_seed(42)
    one = make_policy(metadata(), 'dp-t').eval()
    torch.manual_seed(42)
    two = make_policy(metadata(), 'dino-dp').eval()
    patches = torch.randn(1, 2, 2, 196, 768)
    for name, value in one.state_dict().items():
        torch.testing.assert_close(value, two.state_dict()[name])
    a = one.context(patches, wrench=torch.zeros(1, 2, 20, 6))
    b = one.context(patches, wrench=torch.ones(1, 2, 20, 6)*100)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert a.shape == (1, 784, 16)


def test_force_baseline_uses_real_cls_and_twenty_wrench_tokens_per_observation():
    policy = make_policy(metadata(), 'dp-force').eval()
    cls = torch.randn(1, 2, 2, 1, 768)
    with torch.no_grad():
        a = policy.context(cls, torch.zeros(1, 2, 20, 6))
        b = policy.context(cls, torch.ones(1, 2, 20, 6))
    assert a.shape == (1, 44, 16)
    assert not torch.allclose(a, b)
    for start in (0, 22):
        torch.testing.assert_close(a[:, start:start+2], b[:, start:start+2])
