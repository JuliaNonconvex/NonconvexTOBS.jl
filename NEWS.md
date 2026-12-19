# NEWS

## 0.4.0

- Breaking: the original TOBS method of Sivapuram & Picelli (2018) is now `TOBSAlg` with
  `TOBSOptions(eps1, eps2, betaAdd, betaRemove, timeLimit, optimizer, maxiter)`. It solves
  Eqs. (2), (4) and (10) of the paper; the bound `ḡ` of each constraint is its right-hand
  side (`add_ineq_constraint!(m, g, ḡ)`). A zero bound (explicit or default) and a
  constraint value `g ≤ 0` are errors.
- Breaking: the previous generalized method is renamed to `GTOBSAlg` with `GTOBSOptions`.
  It supports negative constraint values (the magnitude `|g|` is used for the relaxation).
- Docs: construction, options, theory and example pages describe both algorithms.

## 0.3.7

- Fixed the convergence measure: the relative-change window now counts accepted
  steps, so skipped subproblems no longer pull zero-initialized history into `er`.
- A time-limited MILP incumbent is applied once the design is feasible only if its
  linearized objective change is non-positive. Infeasible iterations are unchanged.

## 0.3.6

- Docs: the logo now appears only in the sidebar, not in the page body.
## 0.3.5

- Docs: package-name section titles and left-aligned logos (no code changes).
## 0.3.4

- Fractional binary starts are rejected with a clear error instead of
  being silently frozen (the integer design steps admit only 0).

## 0.3.3

- Solver settings now use the MOI-generic `JuMP.set_silent`/`JuMP.set_time_limit_sec`, so the pluggable `optimizer` option is honored.\n- Non-finite constraint values fail fast with a clear `ArgumentError` instead of a NaN MILP rhs.
## 0.3.2

- Fixed the feasibility-restoration phase: the slack constraint now prices
  the remaining positive violation (`violSlack >= c + J·dx` instead of the
  reversed sign) and the phase drops the relaxation schedule (which is what
  made the normal subproblem infeasible), so it actually finds the
  violation-reducing flips. Added a regression test and this NEWS file.

## 0.3.1

- Hardened step application and convergence tracking: a failed or unknown
  MILP solve is treated as a skipped step, and genuine exceptions propagate
  instead of being swallowed by a blanket try/catch.

## 0.3.0

- NonconvexCore 2 is now required with a strict capability declaration
  (equality constraints rejected, `infinite_bounds` declared); NonconvexUtils
  is no longer a dependency.
- DocumenterFragments docs with a binary-gradient-descent theory page; tests
  migrated to TestItems with JET, Aqua and formatting quality gates.

## 0.2.2

- Fixed equality-constraint handling (explicit rejection), the iteration
  count and diagnostics, with regression tests; coordinated the test
  dependencies with TopOpt 0.15 and NonconvexUtils 1.
