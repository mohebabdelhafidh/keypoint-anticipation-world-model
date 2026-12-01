import importlib, os, platform, sys
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import torch

print("python  :", sys.version.split()[0], "|", platform.platform())
print("torch   :", torch.__version__, "| cuda build:", torch.version.cuda)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"gpu     : {p.name} | {p.total_memory / 2**30:.1f} GiB | capability {torch.cuda.get_device_capability(0)}")
    print("arch list:", torch.cuda.get_arch_list(), "(need sm_120 for RTX 50-series)")
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    (x @ x).sum().item()
    print("bf16 matmul OK")
else:
    print("CUDA NOT available: check `nvidia-smi` in WSL and that torch is a cu128 build")
for m in ("numpy", "PIL", "cv2", "pygame", "scipy", "sklearn", "einops", "transformers", "yaml"):
    try:
        mod = importlib.import_module(m)
        print(f"{m:13s} OK", getattr(mod, "__version__", ""))
    except Exception as e:
        print(f"{m:13s} FAIL: {e}")
