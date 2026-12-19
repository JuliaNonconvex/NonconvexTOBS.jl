module NonconvexTOBS

export TOBSAlg, TOBSOptions

using Reexport, Parameters, SparseArrays, HiGHS
@reexport using NonconvexCore
using NonconvexCore: VecModel, AbstractResult
using NonconvexCore: AbstractOptimizer, CountingFunction
import NonconvexCore: optimize!, Workspace
using JuMP: JuMP

"""
    TOBSAlg()

Topology optimization of binary structures (TOBS), a sequential-linearization
heuristic for **binary** nonlinear programs. Each iteration linearizes the
objective and the inequality constraints around the current design and solves
the resulting binary linear program (a MILP, via [`TOBSOptions`](@ref)'
`optimizer`) under a move limit; infeasible subproblems trigger a
feasibility-restoration phase. All variables must have bounds `0` and `1`.
Equality constraints are not supported.
"""
struct TOBSAlg <: AbstractOptimizer end

# TOBS linearizes the problem around the current iterate and handles
# inequality constraints with a feasibility-restoration phase; it works on
# binary design variables with [0, 1] bounds.
function NonconvexCore.solver_capabilities(::TOBSAlg)
    return ConstraintCapabilities(;
        linear_eq=false,
        nonlinear_eq=false,
        linear_ineq=true,
        nonlinear_ineq=true,
        linear_sd=false,
        nonlinear_sd=false,
        box=true,
        # The design steps `deltaX` are `JuMP.Int`: a continuous variable at
        # x = 0.5 only permits integer moves in [-0.5, 0.5], i.e. {0}, so
        # continuous variables would be silently frozen. Declare no
        # continuous support so the capability check rejects them upfront.
        continuous=false,
        binary=true,
        integer=false,
        infinite_bounds=false,
    )
end

"""
    TOBSOptions(; kwargs...)

Options of the [`TOBSAlg`](@ref) heuristic:

- `movelimit`: maximum move limit per iteration as a fraction of the number
  of variables (at most `movelimit * n` variables may flip). Default `0.1`.
- `pastN`: number of past iterations used for the moving average of the
  objective history. Default `20`.
- `convParam`: convergence tolerance on the moving average of the relative
  objective change over the last `pastN` iterations. Default `0.001`.
- `constrRelax`: constraint relaxation applied to the linearized constraints
  (a violated constraint must remove a fraction `1 - constrRelax` of its
  violation each iteration). Default `0.9`.
- `timeLimit`: time limit (seconds) of each MILP solve. Default `1.0`.
- `optimizer`: the JuMP optimizer type used for the MILP subproblems.
  Default `HiGHS.Optimizer`.
- `maxiter`: maximum number of outer iterations. Default `200`.
- `timeStable`: average the objective gradient with the previous iteration's
  gradient (time-stability filter) when `true`. Default `true`.
- `relaxDecay`: geometric factor shrinking an inflated `movelimit`/
  `constrRelax` back toward their defaults after successful steps.
  Default `0.9`.
- `maxInfeasible`: consecutive infeasible subproblems before switching to
  the feasibility-restoration phase. Default `5`.
- `targetRelax`: `(ε1, ε2)` selects the target relaxation of Sivapuram &
  Picelli (2018), Eq. (4), instead of `constrRelax`. Requires `constrBounds`.
  Default `nothing` (off).
- `constrBounds`: the bounds `ḡ_i` of the inequality constraints `g_i ≤ ḡ_i`,
  in the order they were added. Required with `targetRelax`. Default `nothing`.
- `betaAdd`, `betaRemove`: caps on the additions (void elements) and removals
  (solid elements) per iteration as fractions of `n`, Eq. (10) of the same
  paper. When either is set, the combined `movelimit` is not used. Default
  `nothing` (off).

The subproblems of the original TOBS of Sivapuram & Picelli (2018), Eqs. (2),
(4) and (10), are obtained with `targetRelax=(ε1, ε2)`, `constrBounds`,
`betaAdd` and `betaRemove`, together with `timeStable=false` and a
`maxInfeasible` above `maxiter` (no restoration). The outer iteration (stopping
rule, choice of returned design) is the package's own and is not covered by
this correspondence.
"""
struct TOBSOptions
    nt::NamedTuple # one of the fields of the nt is milp_options
end

function TOBSOptions(;
    movelimit::Real=0.1, # move limit parameter
    pastN::Int=20, # number of past iterations for moving average calculation
    convParam::Real=0.001, # convergence parameter (upper bound of error)
    constrRelax::Real=0.9, # constraint relaxation parameter
    timeLimit::Real=1.0,
    optimizer=HiGHS.Optimizer,
    maxiter::Int=200,
    timeStable::Bool=true,
    relaxDecay::Real=0.9, # factor to shrink inflated movelimit/constrRelax toward defaults on success
    maxInfeasible::Int=5, # consecutive infeasible subproblems before feasibility restoration
    targetRelax::Union{Nothing,Tuple{Real,Real}}=nothing, # (ε1, ε2) of the target relaxation, Eq. (4)
    constrBounds::Union{Nothing,AbstractVector{<:Real}}=nothing, # bounds ḡ_i of the inequality constraints g_i ≤ ḡ_i
    betaAdd::Union{Nothing,Real}=nothing, # cap on additions per iteration, fraction of n, Eq. (10)
    betaRemove::Union{Nothing,Real}=nothing, # cap on removals per iteration, fraction of n, Eq. (10)
)
    if targetRelax !== nothing
        ε1, ε2 = targetRelax
        (0 < ε1 < 1 && 0 < ε2) ||
            throw(ArgumentError("targetRelax requires 0 < ε1 < 1 and ε2 > 0."))
        constrBounds === nothing && throw(
            ArgumentError(
                "targetRelax requires constrBounds (the bounds ḡ_i of the constraints)."
            ),
        )
    end
    for (name, β) in (("betaAdd", betaAdd), ("betaRemove", betaRemove))
        β === nothing || 0 < β <= 1 || throw(ArgumentError("$name must lie in (0, 1]."))
    end
    return TOBSOptions((;
        movelimit,
        pastN,
        convParam,
        constrRelax,
        timeLimit,
        optimizer,
        maxiter,
        timeStable,
        relaxDecay,
        maxInfeasible,
        targetRelax,
        constrBounds,
        betaAdd,
        betaRemove,
    ))
end

mutable struct TOBSWorkspace{TM<:VecModel,TX<:AbstractVector,TO<:TOBSOptions} <: Workspace
    model::TM
    x0::TX
    options::TO
end
function TOBSWorkspace(
    model::VecModel,
    x0::AbstractVector=NonconvexCore.getinit(model);
    options=TOBSOptions(),
    kwargs...,
)
    return TOBSWorkspace(model, copy(x0), options)
end
struct TOBSResult{TM1,TM2,TE} <: AbstractResult
    minimizer::TM1
    minimum::TM2
    error::TE
end

"""
    _constraint_rhs(currentConstr, constrRelax, nt)

Right-hand side `Δ` of the linearized constraints `J·Δx ≤ Δ`.

By default a satisfied constraint may rise by up to `-c` and a violated one must
drop by the fraction `1 - constrRelax` of `c`. With `targetRelax = (ε1, ε2)` the
target relaxation of Sivapuram & Picelli (2018), Eq. (4), is used instead, with
`g = c + ḡ` the constraint value and `ḡ` its bound:
`Δ = -ε1·g` if `ḡ < (1-ε1)·g`; `Δ = ḡ - g` if `ḡ ∈ [(1-ε1)·g, (1+ε2)·g]`;
`Δ = ε2·g` if `ḡ > (1+ε2)·g`. This form assumes `g > 0`.
"""
function _constraint_rhs(currentConstr, constrRelax, nt)
    nt.targetRelax === nothing &&
        return map(c -> c < 0 ? -c : (constrRelax - 1) * c, currentConstr)
    ε1, ε2 = nt.targetRelax
    length(nt.constrBounds) == length(currentConstr) ||
        throw(ArgumentError("constrBounds must have one bound per inequality constraint."))
    return map(eachindex(currentConstr)) do i
        ḡ = nt.constrBounds[i]
        g = currentConstr[i] + ḡ
        g > 0 || throw(
            ArgumentError(
                "targetRelax requires positive constraint values; constraint $i has g = $g.",
            ),
        )
        if ḡ < (1 - ε1) * g
            return -ε1 * g
        elseif ḡ <= (1 + ε2) * g
            return ḡ - g
        else
            return ε2 * g
        end
    end
end

"""
    _build_subproblem!(m, x, currentConstr, jacConstr; movelimit, constrRelax, restore, nt)

Add the variables and linearized constraints of one TOBS subproblem to `m` and
return the step variables `deltaX`. The objective is set by the caller. The
move restriction is either the combined `Σ|Δx| ≤ movelimit·n` or, when
`betaAdd`/`betaRemove` are set, the separate caps of Eq. (10) on additions and
removals. The linearized constraints are omitted in the restoration phase.
"""
function _build_subproblem!(
    m, x, currentConstr, jacConstr; movelimit, constrRelax, restore, nt
)
    numVars = length(x)
    # Define optimization subproblem variables (change in each variable of original problem for this iteration)
    JuMP.@variable(m, deltaX[1:numVars], Int)
    JuMP.set_lower_bound.(deltaX, -x)
    JuMP.set_upper_bound.(deltaX, 1 .- x)
    JuMP.@variable(m, absdeltaX[1:numVars])
    JuMP.set_lower_bound.(absdeltaX, 0)
    JuMP.set_upper_bound.(absdeltaX, 1)
    JuMP.@constraint(m, deltaX .<= absdeltaX)
    JuMP.@constraint(m, .-deltaX .<= absdeltaX)
    if nt.betaAdd === nothing && nt.betaRemove === nothing
        # Constrain amount of change per iteration
        JuMP.@constraint(m, sum(absdeltaX) <= movelimit * numVars)
    else
        # Eq. (10): additions are the void elements (x = 0), removals the solid ones (x = 1)
        V = findall(==(0), x)
        S = findall(==(1), x)
        if nt.betaAdd !== nothing && !isempty(V)
            JuMP.@constraint(m, sum(deltaX[V]) <= nt.betaAdd * numVars)
        end
        if nt.betaRemove !== nothing && !isempty(S)
            JuMP.@constraint(m, sum(deltaX[S]) >= -nt.betaRemove * numVars)
        end
    end
    if !restore
        Δ = _constraint_rhs(currentConstr, constrRelax, nt)
        JuMP.@constraint(m, jacConstr * deltaX .<= Δ)
    end
    return deltaX
end

"""
    _mean_relative_change(h)

Mean of the per-step relative change `|h[i+1]-h[i]| / |h[i]|` over the vector
`h` of recent objective values. A step starting from an objective of 0 counts
as a 100% change unless the objective stayed at 0.
"""
function _mean_relative_change(h::AbstractVector)
    rel = map(1:(length(h) - 1)) do i
        dh = abs(h[i + 1] - h[i])
        return iszero(h[i]) ? (iszero(dh) ? 0.0 : 1.0) : dh / abs(h[i])
    end
    return sum(rel) / length(rel)
end

"""
    _accept_subproblem_solution(status, hasvalues, restore, feasible, predicted)

Decide whether the MILP solution of one TOBS iteration is applied. An optimal
solve is always applied. In the restoration phase the objective is the
violation, so any incumbent is applied. Otherwise a time-limited incumbent
(not a minimizer of the linearized subproblem) is applied while the design is
infeasible, since reducing violation is the priority there. Once the design is
feasible, it is applied only if its linearized objective change `predicted` is
non-positive, so a non-minimizing incumbent cannot increase the objective.
"""
function _accept_subproblem_solution(
    status, hasvalues::Bool, restore::Bool, feasible::Bool, predicted::Real
)
    status == JuMP.OPTIMAL && return true
    hasvalues || return false
    restore && return true
    return !feasible || predicted <= 1e-12
end

function optimize!(workspace::TOBSWorkspace)
    @unpack model, x0, options = workspace
    @unpack movelimit,
    pastN,
    convParam,
    constrRelax,
    timeLimit,
    optimizer,
    maxiter,
    timeStable,
    relaxDecay,
    maxInfeasible = options.nt
    milp_solver = JuMP.optimizer_with_attributes(optimizer)
    numVars = length(NonconvexCore.getinit(model))
    count = 0 # iteration counter
    nAccepted = 0 # number of accepted (applied) steps; skipped steps do not count
    # Guard against degenerate history windows: pastN <= 0 would give a
    # BoundsError on the first accepted step, and pastN >= maxiter would keep
    # `er` stuck at 1.0 so convergence is never detected.
    pastN = max(1, min(pastN, maxiter))
    objHist = zeros(pastN) # recent history of compliance values
    if any(NonconvexCore.getmin(model) .!= 0) || any(NonconvexCore.getmax(model) .!= 1)
        throw(ArgumentError("Lower bound must be 0 and upper bound must be 1."))
    end
    if any(Bool.(model.integer) .& (x0 .!= 0) .& (x0 .!= 1))
        throw(
            ArgumentError(
                "TOBS requires binary variables to start at 0 or 1: the design " *
                "steps are integer, so a fractional start (e.g. 0.5) admits " *
                "only 0 and the variable would be silently frozen.",
            ),
        )
    end
    if length(model.eq_constraints.fs) != 0
        throw(
            ArgumentError(
                "TOBS does not support equality constraints, only inequality constraints."
            ),
        )
    end
    er = 1.0
    x = copy(x0)
    currentConstr, jacConstr = NonconvexCore.value_jacobian(model.ineq_constraints, x)
    obj = getobjective(model)
    obj === nothing && throw(ArgumentError("The model has no objective."))
    objval, objgrad = NonconvexCore.value_gradient(obj, x)
    pastGrad = copy(objgrad)
    best_sol = (x, objval, currentConstr, norm(currentConstr))
    best_feasible = norm(currentConstr) < 1e-8

    m = JuMP.Model(milp_solver)
    skip_step = false
    infeasible_count = 0
    while (convParam < er || any(currentConstr .> 0)) && count < maxiter
        count > 0 && (m = JuMP.Model(milp_solver))
        # MOI-generic setters so that any JuMP-supported optimizer can be
        # plugged in via `TOBSOptions.optimizer` (HiGHS-specific raw
        # attribute names would error for other optimizers).
        JuMP.set_silent(m)
        JuMP.set_time_limit_sec(m, timeLimit)
        if !skip_step || count == 0
            if count > 0
                currentConstr, jacConstr = NonconvexCore.value_jacobian(
                    model.ineq_constraints, x
                )
            end
            violation = norm(currentConstr)
            if (violation <= best_sol[4] - 1e-8 || violation < 1e-8 && objval < best_sol[2])
                best_sol = (x, objval, currentConstr, violation)
                if violation < 1e-8
                    best_feasible = true
                end
            end
        end
        skip_step = false
        # A non-finite constraint value poisons the linearized right-hand
        # side `Δ` below with NaN and fails inside the MILP solver with an
        # opaque error; fail fast with a clear message instead.
        all(isfinite, currentConstr) || throw(
            ArgumentError(
                "The constraint functions returned non-finite values (NaN or Inf) " *
                "at the current iterate; TOBS cannot linearize the constraints.",
            ),
        )
        # Subproblem variables and linearized constraints (see _build_subproblem!).
        # Objective: normally minimize the linearized objective. After too many
        # infeasible subproblems, switch to a feasibility-restoration phase that
        # minimizes the L1 norm of the *positive* (violated) part of the
        # linearized constraint residual. This finds the flips that push the
        # violated constraints down the most, ignoring the original objective.
        restore = infeasible_count >= maxInfeasible
        deltaX = _build_subproblem!(
            m, x, currentConstr, jacConstr; movelimit, constrRelax, restore, nt=options.nt
        )
        if restore
            # The relaxation schedule is what made the normal subproblem
            # infeasible, so the restoration phase drops it: the artificial
            # slack pays only for the remaining *positive* violation of the
            # linearized constraints, subject to the move limit alone.
            JuMP.@variable(m, violSlack[1:length(currentConstr)] >= 0)
            # slack >= c + jac*dx: the slack captures any remaining (positive)
            # violation after the step.
            JuMP.@constraint(m, violSlack .>= currentConstr + jacConstr * deltaX)
            JuMP.@objective(m, Min, sum(violSlack))
        else
            JuMP.@objective(m, Min, objgrad' * deltaX)
        end
        # Optimize linearized problem
        JuMP.optimize!(m)
        # Check if infeasible
        if JuMP.termination_status(m) == JuMP.INFEASIBLE
            # Subproblem infeasible, but a primal solution may still exist
            # (e.g. from a time-limited solve). Evaluate the *real* constraint
            # at the candidate point and accept the step only if it improves
            # the actual (nonlinear) feasibility, not just the linearization.
            primal = JuMP.primal_status(m)
            if primal == JuMP.FEASIBLE_POINT || primal == JuMP.NEARLY_FEASIBLE_POINT
                x_trial = x + JuMP.value.(deltaX)
                trialConstr = model.ineq_constraints(x_trial)
                trial_vio = norm(trialConstr)
                if trial_vio < norm(currentConstr) - 1e-10
                    @info "Subproblem infeasible but step improves real feasibility (vio $(round(norm(currentConstr), digits=3)) → $(round(trial_vio, digits=3))). Accepting."
                else
                    skip_step = true
                end
            else
                skip_step = true
            end
        end
        # Apply the step if not skipped. Re-fetch deltaX.value to handle both
        # the normal-feasible case and the infeasible-but-accepted case. Only
        # apply the step when the MILP solve succeeded or still produced a
        # usable primal solution (e.g. a time-limited solve with an
        # incumbent); a failed or unknown solve is treated as a skipped step.
        # Genuine exceptions (e.g. from a bug in the model) are allowed to
        # propagate instead of being silently swallowed.
        if !skip_step
            status = JuMP.termination_status(m)
            # A time-limited incumbent is not a minimizer of the linearized
            # subproblem, so it is applied only if its predicted change in the
            # objective is non-positive (the linearized descent step). The
            # restoration phase minimizes violation, not the objective, so it
            # accepts any incumbent.
            hasvalues = JuMP.has_values(m)
            # Linearized objective change of the incumbent step (the MILP objective
            # in normal mode).
            predicted = hasvalues ? objgrad' * JuMP.value.(deltaX) : Inf
            feasible = !any(currentConstr .> 0)
            if _accept_subproblem_solution(status, hasvalues, restore, feasible, predicted)
                x += JuMP.value.(deltaX)
            else
                skip_step = true
            end
        end
        if skip_step
            infeasible_count += 1
            if infeasible_count == maxInfeasible
                @warn "Subproblem infeasible $infeasible_count times. Switching to feasibility restoration."
            elseif infeasible_count > maxInfeasible
                # Even restoration failed: keep bumping move limit to give the
                # restoration phase more freedom on the next attempt.
                @warn "Restoration subproblem still infeasible."
                movelimit *= 1.1
                constrRelax = min(constrRelax * 1.1, 0.999)
            else
                @warn "Subproblem is infeasible. Temporarily relaxing the subproblem."
                movelimit *= 1.1
                constrRelax = min(constrRelax * 1.1, 0.999)
            end
        else
            if restore
                @info "Restoration step succeeded; resuming normal iterations."
            end
            infeasible_count = 0
            # Decay inflated parameters back toward their defaults on success.
            movelimit =
                options.nt.movelimit + relaxDecay * (movelimit - options.nt.movelimit)
            constrRelax =
                options.nt.constrRelax + relaxDecay * (constrRelax - options.nt.constrRelax)
            # Store recent history of objectives
            objHist[1:(end - 1)] .= objHist[2:end]
            obj = getobjective(model)
            obj === nothing && throw(ArgumentError("The model has no objective."))
            objval, objgrad = NonconvexCore.value_gradient(obj, x)
            # Apply "time stabilization": average the current gradient with the
            # previous iteration's gradient to reduce oscillation.
            if timeStable
                newGrad = (objgrad + pastGrad) / 2
                pastGrad = copy(objgrad)  # save the ORIGINAL gradient, not the averaged one
                objgrad = newGrad
            end
            objHist[end] = objval
            # Rolling mean of the per-step relative objective change over the
            # last `pastN` accepted steps (fewer early on, growing as data
            # arrives). Absolute differences are used so oscillations don't
            # cancel out, and each change is normalized by the magnitude of
            # the objective it started from, so the criterion is a proper
            # relative error instead of a running sum of objectives. A step
            # starting from an objective of 0 counts as a 100% change unless
            # the objective stayed at 0.
            # The window counts accepted steps, not iterations: a skipped
            # subproblem leaves `objHist` unchanged, so using `count` would pull
            # zero-initialized entries into the average.
            nAccepted += 1
            window = min(nAccepted, pastN)
            if window >= 2
                h = objHist[(end - window + 1):end]
                er = _mean_relative_change(h)
            end
            @info "iter = $count, obj = $(round.(objHist[end]; digits=3)), constr_vio_norm = $(round(norm(currentConstr), digits=3)), er = $(round(er, digits=3))"
        end
        count += 1
    end
    if !best_feasible
        @warn "No feasible solution was found during the optimization. Returning the best design found."
    end
    return TOBSResult(best_sol[1], best_sol[2], er)
end

function Workspace(model::VecModel, optimizer::TOBSAlg, x0::AbstractVector; kwargs...)
    return TOBSWorkspace(model, x0; kwargs...)
end

function Workspace(model::VecModel, optimizer::TOBSAlg; kwargs...)
    return TOBSWorkspace(model; kwargs...)
end

end
