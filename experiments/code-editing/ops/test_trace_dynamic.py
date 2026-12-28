"""Counterfactual readouts must not alter any move or change an eligibility mask."""
import torch

from trace_dynamic import choices, trajectory
from edit_world import observe
from dynamic_policy import DynamicActor
from test_response_policy import fake


@torch.no_grad()
def test():
    torch.manual_seed(57)
    torch.set_num_threads(1)
    bank = fake(1, 36)
    bank['rate'] = torch.randn_like(bank['rate'])*4
    obs = observe(bank, torch.arange(36))
    actor = DynamicActor().eval()
    actor.stop[-1].bias.fill_(-40.)
    actor.slope.weight.zero_()
    actor.slope.bias.zero_()
    for variant in ['fixed', 'error', 'budget', 'stop']:
        actor.slope.bias.zero_()
        if variant == 'error':
            actor.slope.bias[0] = 12.
        if variant == 'budget':
            actor.slope.bias[9] = -4.
        if variant == 'stop':
            actor.stop[-1].bias.fill_(40.)
        trace, form = trajectory(obs, actor, 24)
        result = choices(obs, form, trace, 24)
        assert [r['choice'] for r in result] == [int(x.choice) for x in trace]
        assert len(result) == (1 if variant == 'stop' else 24)
        assert all(r['valid'] >= r['rank']-1 for r in result)
        assert all((r['rank'] == 1) == (r['choice'] == r['freeze']) for r in result)
        if variant in ('fixed','stop'):
            assert all(r['rank'] == 1 for r in result)
        elif variant == 'error':
            assert any(r['rank'] > 1 for r in result[1:])
            assert all(r['no_budget'] == r['choice'] and r['no_error'] == r['freeze'] for r in result)
        else:
            assert any(r['rank'] > 1 for r in result[1:])
            assert all(r['no_error'] == r['choice'] and r['no_budget'] == r['freeze'] for r in result)
    print('Counterfactual rankings, masks, distortion, budget, and STOP verified')


if __name__ == '__main__':
    test()
