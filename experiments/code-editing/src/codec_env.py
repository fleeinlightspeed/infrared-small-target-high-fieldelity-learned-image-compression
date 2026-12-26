"""Human-readable runtime identifiers for the nonportable arithmetic-coding stack."""
import platform,importlib.metadata
import torch

def current():
    return dict(python=platform.python_version(),torch=str(torch.__version__),
      device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
      cuda=torch.version.cuda,threads=torch.get_num_threads(),system=platform.machine(),
      deterministic=torch.are_deterministic_algorithms_enabled(),
      cudnn=torch.backends.cudnn.version(),compressai=importlib.metadata.version('compressai'))

def confirm(given):
    now=current()
    keys=[k for k in now if given.get(k)!=now[k]]
    if keys:
        if keys==['threads']:
            raise RuntimeError(f"Check CE_THREADS. The original run used {given['threads']} threads.")
        raise RuntimeError('Match the original coding environment. Differences: '+', '.join(keys))
