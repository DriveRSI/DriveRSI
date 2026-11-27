from __future__ import annotations

import random


class ModeRouter:

    def __init__(self, config) -> None:
        self.stage = int(getattr(config, "stage", 1))
        if self.stage == 2:
            self.ratios = {
                "wam": float(config.stage2_wam_ratio),
                "acwm": float(config.stage2_acwm_ratio),
                "vm": float(config.stage2_vm_ratio),
            }
        else:
            self.ratios = {
                "wam": float(config.wam_ratio),
                "acwm": float(config.acwm_ratio),
                "vm": float(config.vm_ratio),
            }
        total = sum(self.ratios.values())
        self.cumulative = []
        running = 0.0
        for mode in ("wam", "acwm", "vm"):
            running += self.ratios[mode] / total
            self.cumulative.append((running, mode))

    def sample(self) -> str:
        value = random.random()
        for boundary, mode in self.cumulative:
            if value < boundary:
                return mode
        return "vm"
