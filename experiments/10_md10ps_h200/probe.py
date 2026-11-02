import torch,importlib.util,json
print(json.dumps(dict(torch=torch.__version__,cuda_build=torch.version.cuda,cuda_available=torch.cuda.is_available(),device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,gpu4pyscf=bool(importlib.util.find_spec("gpu4pyscf"))),indent=2),flush=True)
