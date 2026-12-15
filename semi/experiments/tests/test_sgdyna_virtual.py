# Test 4 of Research Task SGDyna: virtual state isolation. CPU, double
# precision, no dataset mounted.
#
#   the real AdamW virtual step (sgdyna/optimizer_counterfactual.py) is made
#   on a deep copy with a copy of the saved optimiser state; after several
#   virtual steps from the same state the student parameters and every
#   optimiser tensor are bit-identical, every step gives the same result, and
#   the update equals the AdamW update written out from the saved moments.
import copy
import sys

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW

sys.path.insert(0, __file__.rsplit('/semi/', 1)[0])

from semi.experiments.sgdyna import optimizer_counterfactual as OC  # noqa: E402

NCLASS = 4


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv3d(1, 4, 3, padding=1), nn.InstanceNorm3d(4), nn.LeakyReLU(0.1),
                                 nn.Dropout3d(0.3))
        self.out = nn.Conv3d(4, NCLASS, 1)

    def forward(self, x):
        return self.out(self.enc(x))


def _same_state(a, b):
    return all(torch.equal(a['state'][i][k], v) for i in b['state'] for k, v in b['state'][i].items()
               if torch.is_tensor(v)) and a['state'][0]['step'] == b['state'][0]['step']


def test_virtual_state_isolation():
    torch.manual_seed(0)
    model = Net().double()
    params = list(model.parameters())
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 1, 8, 8, 8, generator=g, dtype=torch.float64)
    y = torch.randint(0, NCLASS, (2, 8, 8, 8), generator=g)
    opt = AdamW(params, lr=0.01, betas=(0.9, 0.999), weight_decay=0.001)
    for _ in range(3):                                   # a real optimizer history (moments, step)
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
    opt_state = copy.deepcopy(opt.state_dict())
    lr = float(opt_state['param_groups'][0]['lr'])
    guard = {k: v.clone() for k, v in model.state_dict().items()}
    opt_guard = copy.deepcopy(opt_state)
    grads = torch.autograd.grad(F.cross_entropy(model(x), y), params)
    outs = [OC.virtual_step(model, opt_state, lr, grads) for _ in range(3)]
    rep, delta = outs[0]
    # 1) the common state is untouched: parameters and every optimiser tensor
    assert all(torch.equal(v, guard[k]) for k, v in model.state_dict().items()), 'student changed'
    assert _same_state(opt_state, opt_guard) and _same_state(opt.state_dict(), opt_guard), 'optimizer state changed'
    # 2) every virtual step starts from the same state -> identical result
    for rep2, delta2 in outs[1:]:
        assert all(torch.equal(a, b) for a, b in zip(delta, delta2)), 'steps differ'
        assert all(a.data_ptr() != b.data_ptr() for a, b in zip(rep2.parameters(), params)), 'not a copy'
    # 3) the copy moved
    assert any(not torch.equal(p, q) for p, q in zip(rep.parameters(), params))
    # 4) the update IS the AdamW update with the saved moments (written out independently)
    t = int(opt_state['state'][0]['step']) + 1
    for i, (p, gr, d) in enumerate(zip(params, grads, delta)):
        st = opt_state['state'][i]
        m2 = 0.9 * st['exp_avg'] + 0.1 * gr
        v2 = 0.999 * st['exp_avg_sq'] + 0.001 * gr * gr
        want = (p.detach() - lr * 0.001 * p.detach()
                - lr * (m2 / (1 - 0.9 ** t)) / ((v2 / (1 - 0.999 ** t)).sqrt() + 1e-8))
        assert torch.allclose(p.detach() + d, want, rtol=1e-9, atol=1e-12), f'AdamW formula, tensor {i}'
    # 5) the offline evaluator: the common state compared with itself changes nothing
    model.eval()
    with torch.no_grad():
        pred = model(x)
    del pred
    val = [dict(img=torch.randn(2, 1, 8, 8, 8, generator=g, dtype=torch.float64), mask=y, names=['a', 'b'])]
    ev = OC.Evaluator(val, NCLASS, n_samp=16, device='cpu')
    was_training = model.training
    base = ev.set_baseline(model)
    m0 = ev.compare(ev.evaluate(model))
    assert model.training == was_training
    assert abs(m0['d_ce']) < 1e-12 and m0['corrected'] == 0 and m0['regressed'] == 0
    assert m0['functional_update_norm'] < 1e-6 and m0['n_initially_wrong'] + m0['n_initially_correct'] == 2 * 8 ** 3
    m1 = ev.compare(ev.evaluate(rep))
    assert m1['net_correction'] == m1['corrected'] - m1['regressed']
    assert m1['n_initially_wrong'] + m1['n_initially_correct'] == 2 * 8 ** 3
    assert len(m1['util_case']) == 2 and len(ev.hard) >= 1
    # 6) a geometric displacement leaves the original untouched and is not an optimizer step
    half = OC.displaced_copy(model, delta, 0.5)
    for p, q, d in zip(half.parameters(), params, delta):
        assert torch.allclose(p.detach(), q.detach() + 0.5 * d, rtol=1e-12, atol=1e-14)
    assert all(torch.equal(v, guard[k]) for k, v in model.state_dict().items())
    return ('virtual AdamW steps leave student and optimizer state bit-identical, are deterministic from the '
            'same state, equal the AdamW update from the saved moments, and the evaluator changes nothing')


if __name__ == '__main__':
    print('PASS:', test_virtual_state_isolation())
    print('test_sgdyna_virtual: ALL PASS')
