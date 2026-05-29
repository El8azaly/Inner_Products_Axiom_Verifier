/**
 * ================================================================
 *  inner_product_verifier.cpp
 *  Numerically verifies the three inner product axioms on R^n.
 *
 *  A function f: R^n x R^n -> R is an inner product iff:
 *    1. Positivity : f(v,v) > 0   for all non-zero v, and f(0,0) = 0
 *    2. Symmetry   : f(u,v) = f(v,u)  for all u, v
 *    3. Linearity  : f(a*u+b*v, w) = a*f(u,w) + b*f(v,w)
 *
 *  Key idea for user-defined functions:
 *    Every bilinear form on R^n can be written as
 *      f(u,v) = sum_{i,j} A[i][j] * u[i] * v[j]  (i.e. f(u,v) = u^T A v)
 *    The program lets the user supply A directly or via a guided questionnaire.
 *
 *  Build:
 *    g++ -std=c++17 -O2 -o verifier inner_product_verifier.cpp
 *
 *  Usage:
 *    ./verifier -d <dim> -f <dot|weighted|custom|user> [-w w1...wn] [-t tol]
 * ================================================================
 */

#include <iostream>
#include <vector>
#include <functional>
#include <cmath>
#include <random>
#include <string>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <algorithm>

using Vec  = std::vector<double>;
using Mat  = std::vector<Vec>;
using IPFn = std::function<double(const Vec&, const Vec&)>;

constexpr double DEFAULT_TOL = 1e-9;
const int LW = 72;

struct AxiomStats { bool passed; int numPassed; int total; };

// ================================================================
//  Vector Utilities
// ================================================================
Vec vadd(const Vec& u, const Vec& v) {
    Vec r(u.size());
    for (size_t i = 0; i < u.size(); ++i) r[i] = u[i] + v[i];
    return r;
}
Vec vscale(double a, const Vec& v) {
    Vec r(v.size());
    for (size_t i = 0; i < v.size(); ++i) r[i] = a * v[i];
    return r;
}
Vec vzero(int n)        { return Vec(n,  0.0); }
Vec vones(int n)        { return Vec(n,  1.0); }
Vec vneg (int n)        { return Vec(n, -1.0); }
Vec vunit(int n, int k) { Vec e(n, 0.0); e[k] = 1.0; return e; }
Vec valt (int n) {
    Vec v(n);
    for (int i = 0; i < n; i++) v[i] = (i % 2 == 0) ? 1.0 : -1.0;
    return v;
}

// Mixed-zero vector: +1 at pos1, -1 at pos2, 0 elsewhere.
// f(vmixzero, vmixzero) = A[p1][p1] - A[p1][p2] - A[p2][p1] + A[p2][p2]
// For symmetric A this equals the 2x2 minor eigenvalue-gap diagnostic.
Vec vmixzero(int n, int pos1, int pos2) {
    Vec v(n, 0.0);
    v[pos1] =  1.0;
    v[pos2] = -1.0;
    return v;
}

std::string vstr(const Vec& v) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(3) << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s << ", ";
        s << std::setw(7) << v[i];
    }
    return s.str() + "]";
}

Vec randVec(int n, std::mt19937& rng) {
    std::uniform_real_distribution<double> d(-4.0, 4.0);
    Vec v(n);
    for (int i = 0; i < n; ++i)
        v[i] = std::round(d(rng) * 10.0) / 10.0;
    return v;
}

// ================================================================
//  Predefined Inner Product Functions
// ================================================================
IPFn makeDot() {
    return [](const Vec& u, const Vec& v) -> double {
        double s = 0.0;
        for (size_t i = 0; i < u.size(); ++i) s += u[i] * v[i];
        return s;
    };
}
IPFn makeWeighted(const Vec& w) {
    return [w](const Vec& u, const Vec& v) -> double {
        double s = 0.0;
        for (size_t i = 0; i < u.size(); ++i) s += w[i] * u[i] * v[i];
        return s;
    };
}
// INVALID #1: f(u,v) = sum u[i]*v[(i+1) mod n]  -- Fails positivity + symmetry
IPFn makeAsymmetric() {
    return [](const Vec& u, const Vec& v) -> double {
        int n = static_cast<int>(u.size());
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += u[i] * v[(i + 1) % n];
        return s;
    };
}
// INVALID #2: f(u,v) = -u[0]v[0] + rest  -- Fails positivity (f(e_1,e_1)=-1)
IPFn makeNegWeight(int dim) {
    return [dim](const Vec& u, const Vec& v) -> double {
        double s = -u[0] * v[0];
        for (int i = 1; i < dim; ++i) s += u[i] * v[i];
        return s;
    };
}
// INVALID #3: f(u,v) = (dot(u,v))^2  -- Fails linearity only
IPFn makeSquared() {
    return [](const Vec& u, const Vec& v) -> double {
        double s = 0.0;
        for (size_t i = 0; i < u.size(); ++i) s += u[i] * v[i];
        return s * s;
    };
}
// USER-DEFINED: f(u,v) = u^T A v
IPFn makeMatrixForm(const Mat& A) {
    return [A](const Vec& u, const Vec& v) -> double {
        double s = 0.0;
        for (size_t i = 0; i < u.size(); ++i)
            for (size_t j = 0; j < v.size(); ++j)
                s += A[i][j] * u[i] * v[j];
        return s;
    };
}

// ================================================================
//  Output Helpers
// ================================================================
void hline(char c = '-') { std::cout << std::string(LW, c) << "\n"; }
void dline()              { std::cout << std::string(LW, '=') << "\n"; }
std::string pf(bool p)    { return p ? "  [PASS]  " : "  [FAIL]  "; }

void printHeader(const std::string& funcName, int dim,
                 const Vec& weights, double tol) {
    dline();
    std::cout << "       INNER PRODUCT AXIOM VERIFIER  --  R^" << dim << "\n";
    dline();
    std::cout << "  Function  : " << funcName << "\n";
    std::cout << "  Space     : R^" << dim << "\n";
    if (!weights.empty()) std::cout << "  Weights   : " << vstr(weights) << "\n";
    std::cout << "  Tolerance : " << std::scientific << std::setprecision(2) << tol << "\n";
    std::cout << std::fixed;
    dline();
}

void printMatrix(const Mat& A, int dim) {
    for (int i = 0; i < dim; ++i) {
        std::cout << "    [ ";
        for (int j = 0; j < dim; ++j) {
            std::cout << std::setw(9) << std::fixed << std::setprecision(3) << A[i][j];
            if (j < dim - 1) std::cout << "  ";
        }
        std::cout << " ]\n";
    }
}

// ================================================================
//  AXIOM 1 -- Positivity
//
//  Test groups (dimension-adaptive):
//
//  [Structural]  1 test
//    zero vector  --  f(0,0) must equal 0
//
//  [Basis]  n tests  (ALL n unit vectors)
//    e_1, e_2, ..., e_n  --  f(e_k,e_k) = A[k][k] directly
//
//  [Dense canonical]  3 tests
//    all-ones, all-neg, alternating [1,-1,1,...]
//
//  [Mixed-zero]  C(n,2) tests  <-- FIX 4: was only 3 hard-coded pairs
//    For every pair (i,j) with i<j: vector with +1 at i, -1 at j.
//    f(v,v) = A[i][i] - A[i][j] - A[j][i] + A[j][j]
//    For symmetric A this probes every 2x2 principal submatrix.
//    This closes the blind spot where A[i][j] is large for a pair
//    not covered by the old hard-coded (0,1), (1,2), (0,n-1) tests.
//
//  [Random]  8 tests
//    r_1 through r_8 (independently drawn)
// ================================================================
AxiomStats checkPositivity(IPFn ip, int n, double tol, std::mt19937& rng) {
    std::cout << "\n";
    hline();
    std::cout << "  AXIOM 1 -- POSITIVITY\n";
    std::cout << "  Condition : f(v,v) > 0   for all non-zero v in R^" << n << "\n"; // In finite-dimensional real vector spaces, positivity plus
    std::cout << "              f(v,v) = 0   if and only if  v = 0\n";               // bilinearity and symmetry corresponds to positive definiteness
    std::cout << "  Check     : strict (val > tol) for non-zero vectors\n";          // of the associated matrix A.
    std::cout << "  Coverage  : all C(" << n << ",2) = " << n*(n-1)/2
              << " mixed-zero pairs tested deterministically\n";
    hline();

    struct PTest { Vec v; std::string label; bool isZero; };
    std::vector<PTest> tests;

    // [Structural]
    tests.push_back({vzero(n), "structural   zero vector 0", true});

    // [Basis: ALL n unit vectors]
    for (int k = 0; k < n; ++k)
        tests.push_back({vunit(n, k),
                         "basis        e_" + std::to_string(k + 1), false});

    // [Dense canonical]
    tests.push_back({vones(n), "dense        all-ones  [ 1, 1,..., 1]", false});
    tests.push_back({vneg(n),  "dense        all-neg   [-1,-1,...,-1]", false});
    if (n >= 2)
        tests.push_back({valt(n), "dense        alt       [ 1,-1, 1,-1,...]", false});

    // [Mixed-zero: ALL C(n,2) pairs -- FIX 4]
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            tests.push_back({vmixzero(n, i, j),
                             "mixed-zero   [+1 at " + std::to_string(i+1)
                             + ", -1 at " + std::to_string(j+1) + "]", false});

    // [Random: 8 vectors]
    for (int i = 1; i <= 8; ++i)
        tests.push_back({randVec(n, rng),
                         "random       r_" + std::to_string(i), false});

    AxiomStats stats{true, 0, 0};
    for (auto& t : tests) {
        ++stats.total;
        double val = ip(t.v, t.v);
        bool ok = t.isZero ? (std::abs(val) <= tol) : (val > tol);
        if (!ok) stats.passed = false;
        if (ok)  ++stats.numPassed;

        std::cout << "\n  Test " << stats.total << " -- " << t.label << "\n";
        std::cout << "    v      = " << vstr(t.v) << "\n";
        std::cout << "    f(v,v) = " << std::fixed << std::setprecision(8) << val;
        std::cout << (t.isZero ? "   (must equal 0)\n" : "   (must be strictly > 0)\n");
        std::cout << "    " << pf(ok) << "\n";
    }
    std::cout << "\n";
    hline('.');
    std::cout << "  Positivity : " << pf(stats.passed)
              << "  (" << stats.numPassed << "/" << stats.total << " tests passed)\n";
    hline('.');
    return stats;
}

// ================================================================
//  AXIOM 2 -- Symmetry
//
//  Fixed pairs (4, dimension-adaptive):
//    (e_1,e_2), (ones,e_1), (neg,e_1), (alt,ones)
//  Random pairs: 8 independent
// ================================================================
AxiomStats checkSymmetry(IPFn ip, int n, double tol, std::mt19937& rng) {
    std::cout << "\n";
    hline();
    std::cout << "  AXIOM 2 -- SYMMETRY\n";
    std::cout << "  Condition : f(u,v) = f(v,u)  for all u, v in R^" << n << "\n";
    std::cout << "  Tolerance : " << std::scientific << std::setprecision(2)
              << tol << "  (|f(u,v) - f(v,u)| must be below this)\n";
    std::cout << std::fixed;
    hline();

    struct STest { Vec u, v; std::string label; };
    std::vector<STest> tests;

    if (n >= 2) tests.push_back({vunit(n,0), vunit(n,1), "fixed   e_1 and e_2"});
    tests.push_back({vones(n), vunit(n, 0), "fixed   all-ones and e_1"});
    tests.push_back({vneg(n),  vunit(n, 0), "fixed   all-neg  and e_1"});
    if (n >= 2) tests.push_back({valt(n), vones(n), "fixed   alternating and all-ones"});

    for (int i = 1; i <= 8; ++i)
        tests.push_back({randVec(n,rng), randVec(n,rng),
                         "random  r_" + std::to_string(2*i-1) +
                         ", r_" + std::to_string(2*i)});

    AxiomStats stats{true, 0, 0};
    for (auto& t : tests) {
        ++stats.total;
        double fuv  = ip(t.u, t.v);
        double fvu  = ip(t.v, t.u);
        double diff = std::abs(fuv - fvu);
        bool   ok   = diff <= tol;
        if (!ok) stats.passed = false;
        if (ok)  ++stats.numPassed;

        std::cout << "\n  Test " << stats.total << " -- " << t.label << "\n";
        std::cout << "    u        = " << vstr(t.u) << "\n";
        std::cout << "    v        = " << vstr(t.v) << "\n";
        std::cout << "    f(u,v)   = " << std::fixed << std::setprecision(8) << fuv << "\n";
        std::cout << "    f(v,u)   = " << std::fixed << std::setprecision(8) << fvu << "\n";
        std::cout << "    |diff|   = " << std::scientific << std::setprecision(2)
                  << diff << "   (tol = " << tol << ")\n" << std::fixed;
        std::cout << "    " << pf(ok) << "\n";
    }
    std::cout << "\n";
    hline('.');
    std::cout << "  Symmetry   : " << pf(stats.passed)
              << "  (" << stats.numPassed << "/" << stats.total << " tests passed)\n";
    hline('.');
    return stats;
}

// ================================================================
//  AXIOM 3 -- Linearity (in first argument)
//
//  10 scalar pairs, each with its own fresh independent (u,v,w) triple.
//  Covers: positive integers, negative, zero, fractions, both-zero.
// ================================================================
AxiomStats checkLinearity(IPFn ip, int n, double tol, std::mt19937& rng) {
    std::cout << "\n";
    hline();
    std::cout << "  AXIOM 3 -- LINEARITY  (in first argument)\n";
    std::cout << "  Condition : f(a*u + b*v, w) = a*f(u,w) + b*f(v,w)\n";
    std::cout << "              for all u,v,w in R^" << n
              << "  and all scalars a, b in R\n";
    std::cout << "  Tolerance : " << std::scientific << std::setprecision(2) << tol << "\n";
    std::cout << std::fixed;
    hline();

    struct LTest { double a, b; std::string label; };
    std::vector<LTest> scalarpairs = {
        { 2.0,  3.0,  "positive integers       a= 2,    b= 3   "},
        {-1.0,  0.5,  "negative + fraction     a=-1,    b= 0.5 "},
        { 0.0,  1.0,  "zero a                  a= 0,    b= 1   "},
        {-2.0, -3.0,  "both negative int       a=-2,    b=-3   "},
        { 1.5, -0.5,  "mixed decimals          a= 1.5,  b=-0.5 "},
        { 0.0,  0.0,  "both zero               a= 0,    b= 0   "},
        { 3.0, -2.0,  "positive + negative     a= 3,    b=-2   "},
        { 0.5,  0.25, "both fractions          a= 0.5,  b= 0.25"},
        {-1.5,  2.0,  "negative + positive     a=-1.5,  b= 2   "},
        { 1.0, -1.0,  "additive inverses       a= 1,    b=-1   "},
    };

    AxiomStats stats{true, 0, 0};
    for (auto& sp : scalarpairs) {
        ++stats.total;
        Vec u = randVec(n, rng), v = randVec(n, rng), w = randVec(n, rng);
        Vec combo = vadd(vscale(sp.a, u), vscale(sp.b, v));
        double lhs  = ip(combo, w);
        double rhs  = sp.a * ip(u, w) + sp.b * ip(v, w);
        double diff = std::abs(lhs - rhs);
        bool   ok   = diff <= tol;
        if (!ok) stats.passed = false;
        if (ok)  ++stats.numPassed;

        std::cout << "\n  Test " << stats.total << " -- " << sp.label << "\n";
        std::cout << "    u = " << vstr(u) << "\n";
        std::cout << "    v = " << vstr(v) << "\n";
        std::cout << "    w = " << vstr(w) << "\n";
        std::cout << "    a = " << std::setw(6) << sp.a
                  << "   b = " << std::setw(6) << sp.b << "\n";
        std::cout << "    LHS  f(a*u+b*v, w)      = "
                  << std::fixed << std::setprecision(8) << lhs << "\n";
        std::cout << "    RHS  a*f(u,w)+b*f(v,w)  = "
                  << std::fixed << std::setprecision(8) << rhs << "\n";
        std::cout << "    |diff|                  = "
                  << std::scientific << std::setprecision(2) << diff
                  << "   (tol = " << tol << ")\n" << std::fixed;
        std::cout << "    " << pf(ok) << "\n";
    }
    std::cout << "\n";
    hline('.');
    std::cout << "  Linearity  : " << pf(stats.passed)
              << "  (" << stats.numPassed << "/" << stats.total << " tests passed)\n";
    hline('.');
    return stats;
}

// ================================================================
//  Final Summary
// ================================================================
void printSummary(AxiomStats pos, AxiomStats sym, AxiomStats lin,
                  const std::string& funcName, int n) {
    bool isIP = pos.passed && sym.passed && lin.passed;
    int tp = pos.numPassed + sym.numPassed + lin.numPassed;
    int tt = pos.total     + sym.total     + lin.total;

    std::cout << "\n"; dline();
    std::cout << "  SUMMARY\n"; dline();
    std::cout << "  Function : " << funcName << "\n";
    std::cout << "  Space    : R^" << n << "\n"; hline('-');
    std::cout << "  Axiom 1  Positivity : " << pf(pos.passed)
              << "  " << pos.numPassed << "/" << pos.total << " tests passed\n";
    std::cout << "  Axiom 2  Symmetry   : " << pf(sym.passed)
              << "  " << sym.numPassed << "/" << sym.total << " tests passed\n";
    std::cout << "  Axiom 3  Linearity  : " << pf(lin.passed)
              << "  " << lin.numPassed << "/" << lin.total << " tests passed\n";
    hline('-');
    std::cout << "  Total                          " << tp << "/" << tt << " tests passed";
    std::cout << (tp == tt ? "  (all tests passed)\n"
                           : "  (" + std::to_string(tt-tp) + " test(s) failed)\n");
    hline('-');
    if (isIP) {
        std::cout << "\n  CONCLUSION:  The function IS a valid inner product on R^" << n << ".\n";
        std::cout << "               All three axioms were satisfied on all " << tt << " test cases.\n";
    } else {
        std::cout << "\n  CONCLUSION:  The function is NOT a valid inner product on R^" << n << ".\n";
        std::cout << "  Reason(s):\n";
        if (!pos.passed) std::cout
            << "    * Positivity FAILED -- f(v,v) <= 0 for some non-zero v, or f(0,0) != 0\n";
        if (!sym.passed) std::cout
            << "    * Symmetry   FAILED -- f(u,v) != f(v,u) for some pair (u,v)\n";
        if (!lin.passed) std::cout
            << "    * Linearity  FAILED -- f(a*u+b*v,w) != a*f(u,w)+b*f(v,w) for some test\n";
    }
    std::cout << "\n"; dline();
}

// ================================================================
//  Matrix Helpers
// ================================================================
bool matIsSymmetric(const Mat& A, int dim, double tol = 1e-9) {
    for (int i = 0; i < dim; ++i)
        for (int j = 0; j < dim; ++j)
            if (std::abs(A[i][j] - A[j][i]) > tol) return false;
    return true;
}
bool matAllPosDiag(const Mat& A, int dim) {
    for (int i = 0; i < dim; ++i) if (A[i][i] <= 0.0) return false;
    return true;
}

// ================================================================
//  User-Defined Function  (-f user)
// ================================================================
std::pair<IPFn, std::string> buildUserFunction(int dim) {
    hline('=');
    std::cout << "  USER-DEFINED BILINEAR FORM  --  R^" << dim << "\n"; hline('=');
    std::cout << "\n"
              << "  Every bilinear f: R^" << dim << " x R^" << dim << " -> R equals:\n\n"
              << "      f(u,v) = sum_{i,j} A[i][j]*u[i]*v[j]  =  u^T A v\n\n"
              << "  for some " << dim << "x" << dim << " matrix A.\n\n"
              << "  Connections:\n"
              << "    * A symmetric   <=>  symmetry axiom holds\n"          // Every matrix form u^T A v is bilinear by construction.
              << "    * A pos. def.    =>  all axioms hold\n"               // Therefore linearity is mathematically guaranteed to hold,
              << "    * Any A          =>  linearity always holds\n\n";     // regardless of whether symmetry or positivity fail.
    hline('.');

    std::cout << "\n  Choose input method:\n\n"
              << "    [1] Full " << dim << "x" << dim << " matrix row by row\n"
              << "    [2] Diagonal  --  f(u,v) = sum c[i]*u[i]*v[i]\n"
              << "    [3] Term by term  --  enter each nonzero A[i][j]\n"
              << "\n  Choice (1-3): ";

    int method;
    if (!(std::cin >> method) || method < 1 || method > 3)
        throw std::invalid_argument("Invalid choice.");
    std::cout << "\n";

    Mat A(dim, Vec(dim, 0.0));

    if (method == 1) {
        hline('.'); std::cout << "  FULL MATRIX ENTRY\n"; hline('.');
        std::cout << "\n  Enter the " << dim << "x" << dim
                  << " matrix A row by row (" << dim << " values per row).\n\n";
        for (int i = 0; i < dim; ++i) {
            std::cout << "  Row " << (i+1) << ": ";
            for (int j = 0; j < dim; ++j)
                if (!(std::cin >> A[i][j])) throw std::invalid_argument("Non-numeric input.");
        }
    } else if (method == 2) {
        hline('.'); std::cout << "  DIAGONAL FORM\n"; hline('.');
        std::cout << "\n  Enter diagonal weights c[1]...c[" << dim << "]:\n\n";
        for (int i = 0; i < dim; ++i) {
            std::cout << "    c[" << (i+1) << "] = ";
            if (!(std::cin >> A[i][i])) throw std::invalid_argument("Non-numeric input.");
        }
    } else {
        hline('.'); std::cout << "  TERM BY TERM\n"; hline('.');
        std::cout << "\n  Indices 1-based. Unspecified entries = 0.\n\n";
        int tc = 0;
        std::cout << "  Number of nonzero terms: ";
        if (!(std::cin >> tc) || tc < 0) throw std::invalid_argument("Invalid term count.");
        std::cout << "\n";
        for (int t = 0; t < tc; ++t) {
            double coeff; int ii, jj;
            std::cout << "  Term " << (t+1) << ":\n";
            std::cout << "    Coeff:  "; if (!(std::cin >> coeff)) throw std::invalid_argument("Non-numeric.");
            std::cout << "    Row i:  "; if (!(std::cin >> ii))    throw std::invalid_argument("Non-numeric.");
            std::cout << "    Col j:  "; if (!(std::cin >> jj))    throw std::invalid_argument("Non-numeric.");
            --ii; --jj;
            if (ii<0||ii>=dim||jj<0||jj>=dim) { std::cout << "    Out of range -- skipped.\n\n"; continue; }
            A[ii][jj] += coeff;
            std::cout << "    Set A[" << (ii+1) << "][" << (jj+1) << "] = " << A[ii][jj] << "\n\n";
        }
    }

    std::cout << "\n"; hline('.'); std::cout << "  MATRIX A:\n"; hline('.');
    std::cout << "\n"; printMatrix(A, dim); std::cout << "\n";

    hline('.'); std::cout << "  PRE-CHECK ANALYSIS:\n"; hline('.');
    bool sym = matIsSymmetric(A, dim), pd = matAllPosDiag(A, dim);
    std::cout << "\n  Symmetric (A=A^T)?         " << (sym ? "YES -> Symmetry  should PASS\n" : "NO  -> Symmetry  will   FAIL\n");
    std::cout <<   "  All diag entries > 0?      " << (pd  ? "YES -> Diagonal check OK\n"      : "NO  -> Positivity likely FAIL\n");
    std::cout <<   "  Linearity?                 Always PASS for any u^T A v\n\n";
    hline('.'); std::cout << "  Proceeding to full axiom checks.\n"; hline('.'); std::cout << "\n";

    return {makeMatrixForm(A),
            "User-Defined Bilinear Form  f(u,v) = sum_ij A[i][j]*u[i]*v[j]"};
}

// ================================================================
//  Built-in Invalid Examples Menu  (-f custom)
// ================================================================
std::pair<IPFn, std::string> selectCustomFunction(int dim) {
    struct Opt { std::string name, formula, reason; };
    std::vector<Opt> opts = {
        {"Cyclic Asymmetric",    "f(u,v) = sum u[i]*v[(i+1) mod n]",               "FAILS positivity & symmetry"},
        {"Negative First Weight","f(u,v) = -u[1]v[1] + u[2]v[2] + ... + u[n]v[n]", "FAILS positivity  [f(e_1,e_1)=-1]"},
        {"Squared Dot Product",  "f(u,v) = (sum u[i]*v[i])^2",                     "FAILS linearity only"},
    };
    std::cout << "\n"; hline(); std::cout << "  SELECT BUILT-IN INVALID FUNCTION\n"; hline();
    for (size_t i = 0; i < opts.size(); ++i) {
        std::cout << "\n  [" << (i+1) << "] " << opts[i].name << "\n";
        std::cout << "      Formula : " << opts[i].formula << "\n";
        std::cout << "      Expect  -> " << opts[i].reason << "\n";
    }
    std::cout << "\n  Enter choice (1-3): ";
    int choice; std::cin >> choice; std::cout << "\n";
    if (choice == 1) return {makeAsymmetric(),  opts[0].name};
    if (choice == 2) return {makeNegWeight(dim), opts[1].name};
    if (choice == 3) return {makeSquared(),       opts[2].name};
    throw std::invalid_argument("Invalid choice. Must be 1, 2, or 3.");
}

// ================================================================
//  Argument Parsing & Validation
// ================================================================
struct Args { int dim = 0; std::string func; Vec weights; double tol = DEFAULT_TOL; };

void printUsage(const char* prog) {
    std::cout << "Usage:\n  " << prog
              << " -d <dim> -f <dot|weighted|custom|user> [-w w1 w2 ...] [-t tol]\n\n"
              << "  -d  Dimension of R^n (e.g. 3)\n"
              << "  -f  dot | weighted | custom | user\n"
              << "  -w  Weights for 'weighted'\n"
              << "  -t  Tolerance (default 1e-9)\n\n"
              << "Examples:\n"
              << "  " << prog << " -d 3 -f dot\n"
              << "  " << prog << " -d 3 -f weighted -w 2.0 1.5 3.0\n"
              << "  " << prog << " -d 4 -f custom\n"
              << "  " << prog << " -d 3 -f user\n";
}

Args parseArgs(int argc, char* argv[]) {
    Args a;
    for (int i = 1; i < argc; ) {
        std::string arg = argv[i];
        if ((arg=="-d"||arg=="--dimension") && i+1<argc) { a.dim=std::stoi(argv[++i]); }
        else if ((arg=="-f"||arg=="--function") && i+1<argc) { a.func=argv[++i]; }
        else if ((arg=="-w"||arg=="--weights") && i+1<argc) {
            ++i;
            while (i<argc) {
                std::string tok=argv[i];
                if (!tok.empty()&&(std::isdigit((unsigned char)tok[0])||tok[0]=='.'))
                { a.weights.push_back(std::stod(tok)); ++i; } else break;
            }
            continue;
        } else if ((arg=="-t"||arg=="--tolerance") && i+1<argc) { a.tol=std::stod(argv[++i]); }
        else { throw std::invalid_argument("Unknown argument: "+arg); }
        ++i;
    }
    return a;
}

void validate(const Args& a) {
    if (a.dim <= 0) throw std::invalid_argument("Dimension must be a positive integer.");
    if (a.func.empty()) throw std::invalid_argument("--function is required.");
    if (a.func == "weighted") {
        if (a.weights.empty()) throw std::invalid_argument("'weighted' requires --weights.");
        if ((int)a.weights.size() != a.dim)
            throw std::invalid_argument("Weight count must match dimension.");
        for (double w : a.weights)
            if (w <= 0.0) std::cout << "  Warning: weight " << w << " <= 0\n";
    }
    if (a.tol <= 0.0) throw std::invalid_argument("Tolerance must be positive.");
}

// ================================================================
//  Main
// ================================================================
int main(int argc, char* argv[]) {
    if (argc < 2) { printUsage(argv[0]); return 1; }

    Args args;
    try { args = parseArgs(argc, argv); validate(args); }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n\n";
        printUsage(argv[0]); return 1;
    }

    IPFn ip; std::string funcName; Vec displayWeights;

    if (args.func == "dot") {
        ip = makeDot(); funcName = "Standard Dot Product      f(u,v) = sum u[i]*v[i]";
    } else if (args.func == "weighted") {
        ip = makeWeighted(args.weights); displayWeights = args.weights;
        funcName = "Weighted Inner Product     f(u,v) = sum w[i]*u[i]*v[i]";
    } else if (args.func == "custom") {
        try { auto r=selectCustomFunction(args.dim); ip=r.first; funcName=r.second; }
        catch (const std::exception& e) { std::cerr<<"Error: "<<e.what()<<"\n"; return 1; }
    } else if (args.func == "user") {
        try { auto r=buildUserFunction(args.dim); ip=r.first; funcName=r.second; }
        catch (const std::exception& e) { std::cerr<<"Error: "<<e.what()<<"\n"; return 1; }
    } else {
        std::cerr << "Error: unknown function '" << args.func << "'\n"; return 1;
    }

    std::mt19937 rng(42);
    printHeader(funcName, args.dim, displayWeights, args.tol);
    AxiomStats pos = checkPositivity(ip, args.dim, args.tol, rng);
    AxiomStats sym = checkSymmetry  (ip, args.dim, args.tol, rng);
    AxiomStats lin = checkLinearity (ip, args.dim, args.tol, rng);
    std::cout << "\n  IMPORTANT NOTE:\n";
    std::cout << "  This program performs numerical verification using\n";
    std::cout << "  deterministic and randomized test vectors.\n";
    std::cout << "  Passing all tests strongly suggests the function\n";
    std::cout << "  is an inner product, but does not constitute a\n";
    std::cout << "  formal mathematical proof.\n\n";
    printSummary(pos, sym, lin, funcName, args.dim);

    return (pos.passed && sym.passed && lin.passed) ? 0 : 1;
}   