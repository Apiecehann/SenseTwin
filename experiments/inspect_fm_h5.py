import h5py, torch, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/root/gpufree-data/dzh/runs/charger-action-heads/fm/ODE-POLICY-992bf3be9af744eaa36c5c2bac6cba4450d1586a")

p_fm = torch.load("/root/gpufree-data/dzh/runs/charger-action-heads/fm/policy.pt", map_location="cpu", weights_only=True)
print("FM keys:", list(p_fm.keys()), "method:", p_fm["method"], "format:", p_fm["format"])
print("FM config:", {k: p_fm["config"][k] for k in ["vision_model", "cameras", "history_frames", "execute_steps", "projection_dim", "state_dim"] if k in p_fm["config"]})

p_v7 = torch.load("/root/gpufree-data/dzh/runs/charger-action-heads/dinov3-ode-v7/policy.pt", map_location="cpu", weights_only=True)
print("V7 keys:", list(p_v7.keys()), "method:", p_v7["method"], "format:", p_v7["format"])
print("V7 config:", {k: p_v7["config"][k] for k in ["vision_model", "cameras", "history_frames", "execute_steps", "projection_dim", "state_dim", "spatial_neck"] if k in p_v7["config"]})

with h5py.File("/root/gpufree-data/dzh/runs/charger-experts-60/dataset/franka_panda.h5", "r") as f:
    eps = sorted([k for k in f.keys() if k.startswith("episode_")])
    print("H5 num eps:", len(eps), "ep0:", eps[0])
    g = f[eps[0]]
    def walk(grp, pfx=""):
        for k, v in grp.items():
            if isinstance(v, h5py.Dataset):
                print(" ", pfx + k, v.shape, v.dtype)
            elif isinstance(v, h5py.Group):
                walk(v, pfx + k + "/")
    walk(g)
