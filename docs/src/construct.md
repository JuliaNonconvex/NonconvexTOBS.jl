# Construct an instance

NonconvexTOBS provides two algorithms.

- [`TOBSAlg`](@ref) is the original TOBS method of Sivapuram & Picelli (2018). It solves the linearized binary subproblem of Eqs. (2), (4) and (10) of that paper, with the bound of each constraint read from its right-hand side:
```julia
alg = TOBSAlg()
```
  Every inequality constraint must be added with a nonzero bound `ḡ` and must be positive at the iterates, `g(x) > 0`, as the target relaxation of Eq. (4) requires. A zero bound is rejected with an `ArgumentError`, whether it is given explicitly or left at the default. Constraints whose bound is written inside the function (rather than given as the right-hand side) are not visible to `TOBSAlg`.

- [`GTOBSAlg`](@ref) is the generalized method. It allows any smooth objective and constraints, including constraints with negative values (the magnitude `|g|` is used for the relaxation), and it adds a move limit, a time-stabilized objective and a feasibility-restoration phase.
```julia
alg = GTOBSAlg()
```

When optimizing a model with either algorithm, all the variables are assumed to be binary if their lower and upper bounds are 0 and 1 respectively, even if the `isinteger` flag was not used. If there are variables with other bounds' values, the optimization will give an error. Equality constraints are rejected with an `ArgumentError`.
