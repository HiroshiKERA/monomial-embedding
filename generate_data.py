"""Generate polynomial cumulative-sum data for the monomial embedding demo.

Task
----
Input : f₁ | f₂ | f₃      (three polynomials)
Output: g₁ | g₂ | g₃      where g_i = f₁ + f₂ + … + f_i

Each polynomial lives over ℤ/7 × ℤ/11 in variables x, y (total degree ≤ 4).
Monomial format: C{c7}_f7 C{c11}_f11 Ex{a} Ey{b}

This task requires the model to:
  1. Match monomials by exponent pattern (Ex, Ey) across input polynomials.
  2. Sum the two coefficient fields independently (mod 7 and mod 11).
  3. Output polynomials in sorted monomial order.

Usage
-----
  python generate_data.py [--n-train 10000] [--n-test 1000]
                          [--out-dir ./data] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import os
import random

P7  = 7    # first coefficient field modulus
P11 = 11   # second coefficient field modulus
MAX_DEG = 4

MONOMIALS: list[tuple[int, int]] = [
    (a, b)
    for a in range(MAX_DEG + 1)
    for b in range(MAX_DEG + 1)
    if a + b <= MAX_DEG
]   # 15 monomials: (0,0),(0,1),...,(4,0)


def random_poly(rng: random.Random, min_terms: int = 2, max_terms: int = 5) -> dict:
    """Random polynomial: each term has nonzero coefficients in both fields."""
    n = rng.randint(min_terms, min(max_terms, len(MONOMIALS)))
    monomials = rng.sample(MONOMIALS, n)
    return {
        m: (rng.randint(1, P7 - 1), rng.randint(1, P11 - 1))
        for m in monomials
    }


def add_polys(p1: dict, p2: dict) -> dict:
    """Add two polynomials; remove monomials where both fields become zero."""
    result = dict(p1)
    for m, (c7, c11) in p2.items():
        if m in result:
            r7, r11 = result[m]
            nc7, nc11 = (r7 + c7) % P7, (r11 + c11) % P11
            if nc7 == 0 and nc11 == 0:
                del result[m]
            else:
                result[m] = (nc7, nc11)
        else:
            result[m] = (c7, c11)
    return result


def poly_to_text(poly: dict) -> str:
    """Convert polynomial dict to space-separated CE text (sorted by exponents)."""
    terms = [
        f"C{c7}_f7 C{c11}_f11 Ex{a} Ey{b}"
        for (a, b), (c7, c11) in sorted(poly.items())
    ]
    return " + ".join(terms)


def generate_sample(rng: random.Random) -> dict:
    """Generate one (input, target) pair; retry if any cumsum is empty."""
    while True:
        f1 = random_poly(rng)
        f2 = random_poly(rng)
        f3 = random_poly(rng)
        g1 = f1
        g2 = add_polys(f1, f2)
        g3 = add_polys(g2, f3)
        if g2 and g3:
            break
    return {
        "input":  f"{poly_to_text(f1)} | {poly_to_text(f2)} | {poly_to_text(f3)}",
        "target": f"{poly_to_text(g1)} | {poly_to_text(g2)} | {poly_to_text(g3)}",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-train", type=int, default=10_000)
    ap.add_argument("--n-test",  type=int, default=1_000)
    ap.add_argument("--out-dir", default="./data")
    ap.add_argument("--seed",    type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    for split, n in [("train", args.n_train), ("test", args.n_test)]:
        path = os.path.join(args.out_dir, f"{split}.jsonl")
        with open(path, "w") as f:
            for _ in range(n):
                f.write(json.dumps(generate_sample(rng)) + "\n")
        print(f"  {split}: {n:,} samples → {path}")

    print()
    print("Example input: ", end="")
    rng2 = random.Random(0)
    ex = generate_sample(rng2)
    print(ex["input"][:80] + "...")
    print("Example target:", end=" ")
    print(ex["target"][:80] + "...")


if __name__ == "__main__":
    main()
