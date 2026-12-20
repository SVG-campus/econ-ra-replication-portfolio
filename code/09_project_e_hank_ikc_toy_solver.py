#!/usr/bin/env python3
"""
PROJECT E (Auclert, Rognlie, & Straub 2024, JPE — Intertemporal Keynesian Cross Solver):
Solves Y = M @ (Y - T) + dG via Neumann/Banach fixed point for the iMPC matrix M.
"""

import json
import numpy as np


def build_stylized_impc_matrix(T: int = 20, mpc0: float = 0.42, rho: float = 0.55) -> np.ndarray:
    M = np.zeros((T, T), dtype=np.float64)
    for s in range(T):
        rem = 1.0 - mpc0
        for t in range(s, T):
            if t == s:
                M[t, s] = mpc0
            else:
                spend = (1.0 - rho) * rem
                M[t, s] = spend
                rem -= spend
    return M


def solve_ikc(M: np.ndarray, dG: np.ndarray, dT: np.ndarray) -> dict:
    T = len(dG)
    rhs = dG - M @ dT
    dY = np.linalg.solve(np.eye(T) - M, rhs)
    y_iter = np.zeros(T)
    for _ in range(80):
        y_next = rhs + M @ y_iter
        res = float(np.max(np.abs(y_next - y_iter)))
        y_iter = y_next
        if res < 1e-10:
            break
    return {"dY_t0": round(float(dY[0]), 4), "cumulative_multiplier": round(float(dY.sum() / max(1e-9, dG.sum())), 4), "banach_res": round(res, 12)}


if __name__ == "__main__":
    M = build_stylized_impc_matrix()
    dG = np.zeros(20); dG[0] = 1.0
    dT_def = np.zeros(20); dT_def[4:12] = 1.0 / 8.0
    print(json.dumps({"balanced_budget": solve_ikc(M, dG, dG.copy()), "deficit_financed_delayed_tax": solve_ikc(M, dG, dT_def)}, indent=2))
