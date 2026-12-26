"""Verify the SSE cross term on linear perturbations, in float64 and float32."""
from joint import pair_proxy,priority,torch
torch.manual_seed(20261226)
for dtype in (torch.float64,torch.float32):
    num=18
    values=torch.randn(num,23,32,dtype=dtype)
    weight=torch.rand(1,23,32,dtype=dtype)
    e=torch.randn(1,23,32,dtype=dtype)
    v=(e+values).square()
    rates=200.+torch.randn(num,dtype=dtype)
    d=(weight*v).sum((1,2));b=v.sum((1,2))
    base=((e.square()*weight).sum(),e.square().sum(),200.)
    dp,bp,rp=pair_proxy(values,weight,d,b,rates,base)
    actual=(e+values[:,None]+values[None,:]).square()
    expected=(actual*weight).sum((2,3))
    for x,y in ((expected,dp),(actual.sum((2,3)),bp),(rates[:,None]+rates[None,:]-200.,rp)):
        torch.testing.assert_close(x,y)
    print(dtype,'double-move max absolute SSE discrepancy',float((dp-expected).abs().max()))
dr=torch.tensor([-10.,-2.,1.,8.,15.])
expected=[2.+.075*a+.3*max(0.,a+2)+1.8*max(a-8,0.)for a in dr.tolist()]
torch.testing.assert_close(priority(2.,dr),torch.tensor(expected))
print('pair proxy and price verified')
