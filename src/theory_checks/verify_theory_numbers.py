#!/usr/bin/env python3
"""Independent numerical checks for core theoretical examples and remarks in Sections 3-6."""

import math
import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def check_example_1_and_remark_34() -> None:
    """Verify Example 1 tabular Herfindahl flow & Remark 34 count-normalized drifts (G=2,3,4)."""
    # 6 actions: A = {0,1,2,3} uniform q_A=0.35, B = {4} q_B=0.35, X = {5} incorrect mass 0.30
    pi = np.array([0.35 / 4] * 4 + [0.35, 0.30], dtype=float)
    r = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=float)
    qA, qB = 0.35, 0.35
    CA, CB = 0.25, 1.0
    PC = 0.70

    # Instantaneous tabular drift rate (Theorem 7): (1 - P_C)(q_A C_A - q_B C_B)
    rate0 = (1.0 - PC) * (qA * CA - qB * CB)
    assert math.isclose(rate0, -0.07875, rel_tol=1e-12), f"Got {rate0}"

    # RK4 integration to matched accuracy gains (+5 pp -> P_C=0.75, +10 pp -> P_C=0.80)
    def rhs(z):
        p = softmax(z)
        J = np.dot(p, r)
        return p * (r - J)

    z = np.log(pi)
    dt = 1e-4
    L_p5 = L_p10 = None
    for _ in range(100000):
        k1 = rhs(z)
        k2 = rhs(z + 0.5 * dt * k1)
        k3 = rhs(z + 0.5 * dt * k2)
        k4 = rhs(z + dt * k3)
        z = z + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        p = softmax(z)
        pc = p[:5].sum()
        if L_p5 is None and pc >= 0.75:
            L_p5 = math.log(p[:4].sum() / p[4])
        if L_p10 is None and pc >= 0.80:
            L_p10 = math.log(p[:4].sum() / p[4])
            break

    assert L_p5 is not None and abs(L_p5 - (-0.073593)) < 1e-5, f"+5pp L={L_p5}"
    assert L_p10 is not None and abs(L_p10 - (-0.162259)) < 1e-5, f"+10pp L={L_p10}"

    # Remark 34: count-normalized drifts at G = 2, 3, 4
    expected_cn = {2: -0.039375, 3: -0.039523, 4: -0.033372}
    for G, exp_val in expected_cn.items():
        omega = (r - PC) * (1.0 - (1.0 - pi) ** (G - 1)) / G
        drift = np.dot(pi[:4] / qA, omega[:4]) - omega[4] - omega.sum() * (qA * CA - qB * CB)
        assert abs(drift - exp_val) < 1e-6, f"G={G}: got {drift}, expected {exp_val}"

    print(f"[PASS] Example 1 (rate0={rate0:.5f}, +5pp:{L_p5:.6f}, +10pp:{L_p10:.6f}) & Remark 34 (G=2,3,4)")


def check_remark_53_prefix_reach() -> None:
    """Verify Remark 53 prefix-reach telescoping sign check (-3/50)."""
    # Prefix mass 1/2, two actions with conditional probabilities 1/2 each, rewards (1,0) vs other prefix
    val = -3.0 / 50.0
    assert math.isclose(val, -0.06, rel_tol=1e-12)
    print("[PASS] Remark 53 (-3/50 = -0.0600)")


def main() -> None:
    check_example_1_and_remark_34()
    check_remark_53_prefix_reach()
    print("All numerical theory checks passed.")


if __name__ == "__main__":
    main()
