"""CPU synthetic tests. Run with PYTHONPATH=src from experiments/code-editing."""
import torch
from test_dynamic_codec import Coder, Scene, Options, State, correct
from test_dynamic_rounds import Net
from dynamic_policy import DynamicActor
from dynamic_spatial import SpatialWorld
from reduced_dynamic import correct_reduced


class CountNet(Net):
    calls = 0

    def g_s(self, q):
        self.calls += 1
        return super().g_s(q)


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.manual_seed(301)
    q = torch.ones(1, 4, 16, 16)
    core = torch.zeros(1, 1, 256, 256)
    core[:, :, 42:68, 42:68] = 1
    s = State(q+.4, q, q*0, q, torch.ones(1, 3, 256, 256), core, core)
    scene = Scene(b'FLX1'+bytes(8), s, q, q, q*0, 1., 0.)
    actor = DynamicActor()
    for p in actor.parameters():
        p.zero_()
    actor.move.bias.fill_(2)
    maps = torch.full((4, 64, 64), .1)
    templates = maps, torch.zeros_like(maps), SpatialWorld().eval()
    for rounds in (1, 2, 4):
        opts = Options(steps=24 if rounds == 1 else 32, rounds=rounds, spatial=True)
        for mode, limit in [('zero', 0), ('initial', 1), ('endpoints', 2)]:
            for excess in (0, 1):
                net, coder = CountNet(), Coder(excess)
                pkt, edited, stats = correct_reduced(net, coder, scene, actor, opts, templates, mode=mode)
                print(rounds, mode, excess, stats['reason'], stats['passes'], net.calls)
                assert net.calls == stats['reconstructions'] <= limit
                assert net.calls == limit and coder.count == 1
                assert stats["reason"] == ("bytes" if excess else "accepted")
                assert stats['passes'] == rounds and stats['decisions'] <= opts.steps
                assert len(pkt) <= len(scene.packet) and coder.count <= 1
                assert (edited-q).abs().max() <= 1
                if excess:
                    assert edited.equal(q) and pkt == scene.packet
                if mode == 'endpoints' and rounds == 1:
                    expected = correct(Net(), Coder(excess), scene, actor, opts, templates)
                    assert expected[1].equal(edited) and expected[2]['reason'] == stats['reason']
    class NoImprovement(CountNet):
        def g_s(self, latent):
            return super().g_s(q)

    coder = Coder(0)
    result = correct_reduced(NoImprovement(), coder, scene, actor, opts, templates, mode="endpoints")
    assert result[2]["reason"] == "quality" and not coder.count and result[1].equal(q)
    empty = scene._replace(state=s._replace(core=core*0))
    net = CountNet()
    assert correct_reduced(net, Coder(0), empty, actor, opts, templates, mode='initial')[0] == scene.packet
    assert not net.calls
    # Empty final block and a STOP following a nonempty safe prefix.
    from dynamic_rounds import one_block
    from response_policy import Trace
    class StopActor:
        def __init__(self, final_edits):
            self.calls = 0
            self.final_edits = final_edits

        def block(self, obs, period, offset):
            self.calls += 1
            seq = one_block(obs, actor, 'dynamic', period, offset)[0]
            if self.calls != 4:
                return seq
            if self.final_edits:
                last = seq[0]
                return [last, last._replace(choice=torch.zeros_like(last.choice))]
            return [Trace(torch.zeros_like(seq[0].choice),obs.distortion.initial[:,None],offset)]

    for n in (0,1):
        for schedule in ((),(1,),(2,),(1,3),(1,2,3)):
            net = CountNet()
            policy = StopActor(n)
            out = correct_reduced(net,Coder(0),scene,policy,opts,templates,
                                  mode='initial',refresh=schedule)
            assert policy.calls == 4 and net.calls == 1+len(schedule)
            assert out[2]['planned'] == 24+n
            assert out[2]['attempted'] <= 24+n
    for invalid in ((0,),(4,),(2,1),(1,1)):
        try:
            correct_reduced(net,Coder(0),scene,actor,opts,templates,mode='initial',refresh=invalid)
        except ValueError:
            continue
        raise AssertionError('Invalid refresh schedule accepted')
    print('OK')


if __name__ == '__main__':
    run()
