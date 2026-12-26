import run,torch
plan=run.plan
run.plan=lambda *args:plan(*args)[:2]
with torch.no_grad():run.main()
