"""Use a measured checkpoint and two empirical margins before omitting a last check."""
import math
import torch

from edit_world import weighted


def goal(points,base,reserve,bits):
    # The caller has already handled a terminal point outside the reserve when
    # some earlier checkpoint meets it. A point with the reserve only competes
    # with other valid points meeting that same reserve.
    target=weighted(base)
    if not points:
        return target
    energies=torch.stack([p[1] for p in points])
    spent=torch.stack([p[2].reshape(()) for p in points])
    allowed=(energies[:,3]<=1.01*base[3]) & ((bits.reshape(()) > -reserve) | (spent<=-reserve))
    return torch.minimum(target,weighted(energies).masked_fill(~allowed,torch.inf).min())


def margins(estimate,var,masks,target,base):
    """Dimensionless ROI and full-image headroom, not hard error bounds."""
    pred=(masks*estimate.square()[:,None]).sum((0,2,3))
    v=(masks*var[:,None]).sum((0,2,3))
    amp=(var*estimate.square()).sum().sqrt()
    area=(target.sqrt()-weighted(pred).sqrt())/weighted(v).clamp_min(1e-8).sqrt()
    full=(1.01*base[3]-pred[3])/(2*v[3]+4*amp).clamp_min(1e-8)
    return pred,float(area),float(full)


def decide(a,b,minimum):
    if minimum is not None and (not math.isfinite(minimum) or minimum<1.25):
        raise ValueError('Expected the calibrated minimum margin or None to force measurement')
    return minimum is not None and math.isfinite(a) and math.isfinite(b) and min(a,b)>minimum
