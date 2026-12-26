def resolve_training_device(use_cuda: bool, cuda_available: bool) -> str:
    return "cuda" if use_cuda and cuda_available else "cpu"
