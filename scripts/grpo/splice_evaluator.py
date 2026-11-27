import os
import sys

import torch

from src.navsim.train_model import is_evaluator_parameter

policy_path, donor_path, out_path = sys.argv[1:4]
policy = torch.load(policy_path, map_location="cpu", mmap=True, weights_only=False)
donor = torch.load(donor_path, map_location="cpu", mmap=True, weights_only=False)
assert sorted(policy["model"]) == sorted(donor["model"]), "the two checkpoints have different keys"
names = [key for key in policy["model"] if is_evaluator_parameter(key)]
assert names and all(policy["model"][k].shape == donor["model"][k].shape for k in names)
model = dict(policy["model"])
model.update({key: donor["model"][key] for key in names})
changed = sum(not torch.equal(policy["model"][key], donor["model"][key]) for key in names)
torch.save({**{k: v for k, v in policy.items() if k != "model"}, "model": model, "evaluator_from": donor_path}, out_path + ".partial")
os.replace(out_path + ".partial", out_path)
print(f"{len(names)} evaluator tensors from {donor_path} ({changed} differ from the policy's), the other "
      f"{len(model) - len(names)} from {policy_path}: written {out_path}")
