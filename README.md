# Inner Product Axiom Verifier

A numerical verifier for the three inner product axioms on finite-dimensional real vector spaces **Rⁿ**.

Given any user-defined bilinear function, the program tests whether it behaves as a valid inner product by checking positivity, symmetry, and linearity — combining deterministic structural tests with randomized probabilistic sampling.

---

## Mathematical Background

A function **f : Rⁿ × Rⁿ → R** is a valid inner product if and only if it satisfies:

**1. Positivity**
```
f(v, v) > 0   for all v ≠ 0
f(0, 0) = 0
```

**2. Symmetry**
```
f(u, v) = f(v, u)   for all u, v
```

**3. Linearity in the first argument**
```
f(au + bv, w) = a·f(u, w) + b·f(v, w)   for all vectors and scalars
```

Every bilinear form on Rⁿ can be represented as:
```
f(u, v) = uᵀAv
```
for some matrix A. The properties of A directly determine which axioms hold:

| Matrix Property | Consequence |
|---|---|
| A = Aᵀ | Symmetry holds |
| A positive definite | Positivity holds |
| Any matrix A | Linearity always holds |

---

## How It Works

### Deterministic Structural Testing

The verifier tests against a curated set of mathematically meaningful vectors:

- Zero vector
- Unit basis vectors **eᵢ**
- All-ones vector
- Alternating-sign vectors
- Mixed-zero vectors of the form `[0, ..., 1, ..., −1, ..., 0]`

Mixed-zero vectors are particularly effective at exposing problematic cross-terms in the matrix representation. The verifier exhaustively tests all **C(n, 2)** such pairs, which significantly improves positivity detection compared to testing only a few fixed pairs.

### Randomized Probabilistic Testing

In addition to structural tests, the verifier generates random vectors to catch violations that deterministic tests might miss. Since Rⁿ contains infinitely many vectors, exhaustive verification is computationally impossible — randomized sampling provides probabilistic coverage of the remaining space.

> **Important:** This is a probabilistic numerical verifier, not a formal proof system. Passing all tests strongly suggests correctness but cannot mathematically guarantee it for every possible vector.

### Accuracy

| Version | Mixed-zero pairs tested | Measured false-negative rate |
|---|---|---|
| Original | 3 fixed pairs | ~2.00% |
| Current | All C(n, 2) pairs | ~1.25% |

All 9 adversarial gap-targeted matrices used during development are now correctly detected.

---

## Compilation

```bash
g++ -std=c++17 -O2 -o verifier inner_product_verifier.cpp
```

---

## Usage

```bash
./verifier -d <dimension> -f <type> [options]
```

### Parameters

| Flag | Description |
|---|---|
| `-d`, `--dimension` | Dimension n of the vector space Rⁿ |
| `-f`, `--function` | Function type: `dot`, `weighted`, `custom`, `user` |
| `-w`, `--weights` | Space-separated weights (for weighted inner products) |
| `-t`, `--tolerance` | Floating-point comparison tolerance (default: 1e-9) |

---

## Examples

### Standard Dot Product
```bash
./verifier -d 3 -f dot
```
Tests the standard Euclidean inner product `⟨u, v⟩ = Σ uᵢvᵢ`.  
**Expected:** all three axioms PASS.

### Weighted Inner Product
```bash
./verifier -d 3 -f weighted -w 2 1 4
```
Tests `f(u,v) = 2u₁v₁ + u₂v₂ + 4u₃v₃`.  
Since all weights are positive, this is a valid inner product.  
**Expected:** all three axioms PASS.

### Built-In Invalid Functions
```bash
./verifier -d 3 -f custom
```
Displays a menu of intentionally invalid functions:

| Option | Form | Guaranteed Failure |
|---|---|---|
| 1 | Cyclic asymmetric: `f(u,v) = Σ uᵢv₍ᵢ₊₁₎ ₘₒ_ₙ ₙ` | Symmetry FAIL |
| 2 | Negative first weight: `f(u,v) = −u₁v₁ + u₂v₂ + ...` | Positivity FAIL — since `f(e₁,e₁) = −1 < 0` |
| 3 | Squared dot product: `f(u,v) = ⟨u,v⟩²` | Linearity FAIL — since `f(2u,v) = 4f(u,v) ≠ 2f(u,v)` |

### User-Defined Bilinear Form
```bash
./verifier -d 3 -f user
```
Define your own `f(u,v) = uᵀAv` through one of three input methods:
1. Full matrix entry
2. Diagonal-only weighted form
3. Sparse term-by-term construction

The program automatically runs symmetry pre-checks, positivity diagnostics, and full axiom verification.

---

## Output Structure

Each run produces a structured report:

**Header** — function description, dimension, weights, tolerance

**Positivity Section** — each tested vector, computed `f(v,v)`, PASS/FAIL per test

**Symmetry Section** — vector pairs, `f(u,v)` vs `f(v,u)`, numerical difference, PASS/FAIL

**Linearity Section** — vectors u, v, w with scalars a, b; LHS vs RHS; PASS/FAIL  
(tests positive, negative, zero, and fractional scalars)

**Final Summary:**
```
CONCLUSION:
The function IS a valid inner product on R^3.
```
or
```
CONCLUSION:
The function is NOT a valid inner product on R^3.
[explanation of which axioms failed and why]
```

---

## Limitations

1. Infinitely many vectors exist in Rⁿ — exhaustive verification is impossible
2. Randomized testing can theoretically miss specially constructed counterexamples
3. Positive definiteness is tested empirically, not symbolically
4. Higher dimensions may need more randomized samples for reliable coverage

---

## Possible Future Extensions

- Eigenvalue-based positive definiteness checking (would give exact results for symmetry + positivity)
- Statistical confidence estimation per test run
- Adaptive randomized sampling scaled to dimension
- Support for complex inner products (Hermitian forms)
- Symbolic proof verification

---

## Context

Built as a course project for a Linear Algebra course — exploring the gap between formal mathematical proof and computational verification. The verifier demonstrates that probabilistic numerical testing can serve as a meaningful indicator of correctness even when formal proof is out of scope, while being transparent about where that boundary lies.
