"""Export a PPO-format checkpoint (PPO, DAgger, DAgger then PPO) to the NumPy arrays time_onboard.py reads, and
check the NumPy forward pass against PyTorch on observations of the task.

    python export_policy.py CHECKPOINT OUT.npz
"""
import sys

import numpy as np
import torch

from rocketsim.learn import load_policy
from rocketsim.tasks import make

ck, out = sys.argv[1], sys.argv[2]
agent = load_policy(ck)
pi = agent.model.pi
lin = [m for m in pi if isinstance(m, torch.nn.Linear)]
arr = {"mean": agent.norm.mean, "var": agent.norm.var}
for i, m in enumerate(lin):
    arr[f"W{i}"] = m.weight.detach().numpy().T.astype(np.float32)
    arr[f"b{i}"] = m.bias.detach().numpy().astype(np.float32)
np.savez(out, **arr)
meta = agent.meta
task = make(meta["task"], num_envs=16, seed=101, preset=meta["preset"], config=meta.get("config"))
obs, _ = task.reset(seed=101)
x = np.clip((obs - arr["mean"]) / np.sqrt(arr["var"] + 1e-8), -10, 10).astype(np.float32)
x = np.tanh(x @ arr["W0"] + arr["b0"])
x = np.tanh(x @ arr["W1"] + arr["b1"])
a_np = np.clip(x @ arr["W2"] + arr["b2"], -1, 1)
print(out, "max |numpy - torch| =", float(np.abs(a_np - agent.act(obs)).max()))
