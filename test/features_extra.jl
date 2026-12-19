@testitem "GTOBSOptions: all keyword options on a small binary NLP" begin
    using NonconvexTOBS, HiGHS, Test
    # maximize sum(x) s.t. sum(x) ≤ 1, x ∈ {0,1}³ → one entry flipped, value 1.
    m = Model(x -> -sum(x))
    addvar!(m, zeros(3), ones(3))
    setinteger!(m, 1:3, [true, true, true])
    add_ineq_constraint!(m, x -> sum(x) - 1)
    options = GTOBSOptions(;
        movelimit=0.5,
        pastN=5,
        convParam=0.05,
        constrRelax=0.5,
        timeLimit=5.0,
        optimizer=HiGHS.Optimizer,
        maxiter=50,
        timeStable=false,
        relaxDecay=0.5,
        maxInfeasible=3,
    )
    @test options.nt.movelimit == 0.5
    @test options.nt.pastN == 5
    @test options.nt.convParam == 0.05
    @test options.nt.constrRelax == 0.5
    @test options.nt.timeLimit == 5.0
    @test options.nt.optimizer === HiGHS.Optimizer
    @test options.nt.maxiter == 50
    @test options.nt.timeStable === false
    @test options.nt.relaxDecay == 0.5
    @test options.nt.maxInfeasible == 3
    r = optimize(m, GTOBSAlg(), [0.0, 0.0, 0.0], options=options)
    @test r.minimum ≈ -1.0 atol = 1e-8
    @test sum(r.minimizer) ≈ 1.0 atol = 1e-8
    @test all(x -> x ≈ 0.0 || x ≈ 1.0, r.minimizer)
    @test r.error >= 0
end

@testitem "GTOBSAlg: bounds must be 0/1" begin
    using NonconvexTOBS, Test
    m = Model(x -> sum(x .^ 2))
    addvar!(m, zeros(2), [1.0, 2.0])
    @test_throws ArgumentError optimize(m, GTOBSAlg(), [0.0, 0.5])
end

@testitem "GTOBSAlg: workspace and capabilities" begin
    using NonconvexTOBS, NonconvexCore, Test
    caps = solver_capabilities(GTOBSAlg())
    @test caps.linear_ineq === true
    @test caps.nonlinear_ineq === true
    @test caps.linear_eq === false
    @test caps.nonlinear_eq === false
    @test caps.box === true
    @test caps.binary === true
    @test caps.continuous === false
    @test caps.integer === false
    m = Model(x -> -sum(x))
    addvar!(m, zeros(2), ones(2))
    add_ineq_constraint!(m, x -> sum(x) - 1)
    vm, x0v, _ = NonconvexCore.tovecmodel(m, [0.0, 0.0])
    w = Workspace(vm, GTOBSAlg(), x0v; options=GTOBSOptions(movelimit=0.5, timeLimit=5.0))
    @test w isa NonconvexTOBS.GTOBSWorkspace
    @test w.options isa GTOBSOptions
    @test w.options.nt.movelimit == 0.5
    r = NonconvexCore.optimize!(w)
    @test r.minimum ≈ -1.0 atol = 1e-8
end

@testitem "GTOBSAlg: multiple linear inequality constraints" begin
    using NonconvexTOBS, Test
    # maximize x₁ + 2x₂ s.t. x₁ + x₂ ≤ 1, x₂ ≤ 1 → optimum x = (0, 1), value 2
    # (movelimit must allow at least one flip per iteration: 0.5 * 2 vars = 1)
    m = Model(x -> -(x[1] + 2x[2]))
    addvar!(m, zeros(2), ones(2))
    setinteger!(m, 1:2, [true, true])
    add_ineq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> x[2] - 1)
    options = GTOBSOptions(movelimit=0.5, timeLimit=5.0)
    r = optimize(m, GTOBSAlg(), [0.0, 0.0], options=options)
    @test r.minimum ≈ -2.0 atol = 1e-8
    @test r.minimizer ≈ [0.0, 1.0] atol = 1e-8
end

@testitem "GTOBSAlg: optimize without x0 uses the model init" begin
    using NonconvexTOBS, Test
    # Regression test: optimize(m, GTOBSAlg()) used to throw a MethodError
    # because no Workspace method without x0 existed.
    m = Model(x -> -sum(x))
    addvar!(m, zeros(2), ones(2))
    setinteger!(m, 1:2, [true, true])
    add_ineq_constraint!(m, x -> sum(x) - 1)
    r = optimize(m, GTOBSAlg(), options=GTOBSOptions(movelimit=0.5, timeLimit=5.0))
    @test r.minimum ≈ -1.0 atol = 1e-8
    @test sum(r.minimizer) ≈ 1.0 atol = 1e-8
    @test all(x -> x ≈ 0.0 || x ≈ 1.0, r.minimizer)
end

@testitem "GTOBSAlg: degenerate pastN values do not crash" begin
    using NonconvexTOBS, Test
    # Regression test: pastN <= 0 used to give a BoundsError on the first
    # accepted step, and pastN >= maxiter used to leave the returned `error`
    # stuck at 1.0 because it was only computed when count > pastN.
    m = Model(x -> -sum(x))
    addvar!(m, zeros(2), ones(2))
    setinteger!(m, 1:2, [true, true])
    add_ineq_constraint!(m, x -> sum(x) - 1)
    for pastN in (0, -3)
        r = optimize(
            m,
            GTOBSAlg(),
            [0.0, 0.0],
            options=GTOBSOptions(pastN=pastN, movelimit=0.5, timeLimit=5.0, maxiter=5),
        )
        @test r.minimum ≈ -1.0 atol = 1e-8
        @test sum(r.minimizer) ≈ 1.0 atol = 1e-8
    end
    r = optimize(
        m,
        GTOBSAlg(),
        [0.0, 0.0],
        options=GTOBSOptions(pastN=50, movelimit=0.5, timeLimit=5.0, maxiter=10),
    )
    @test r.minimum ≈ -1.0 atol = 1e-8
    @test r.error < 1.0
    @test r.error >= 0
end

@testitem "GTOBSAlg: convergence error is a rolling mean of relative changes" begin
    using NonconvexTOBS, Test
    # Regression test: the convergence error used to be computed only after
    # count > pastN iterations with a running sum of raw objective values as
    # the denominator (which could even be negative for negative objectives).
    # It must now be a rolling mean of per-step relative objective changes,
    # detected as soon as two accepted steps exist.
    tobj = TraceFunction(x -> -sum(x))
    m = Model(tobj)
    addvar!(m, zeros(3), ones(3))
    setinteger!(m, 1:3, [true, true, true])
    add_ineq_constraint!(m, x -> sum(x) - 1)
    r = optimize(
        m,
        GTOBSAlg(),
        zeros(3),
        options=GTOBSOptions(pastN=20, movelimit=0.5, timeLimit=5.0, maxiter=50),
    )
    @test r.minimum ≈ -1.0 atol = 1e-8
    @test sum(r.minimizer) ≈ 1.0 atol = 1e-8
    @test r.error == 0.0
    @test !signbit(r.error) # never a negative "error"
    @test length(tobj.trace) < 15 # convergence detected well before maxiter
end

@testitem "GTOBSAlg: infeasible subproblems are skipped without swallowing errors" begin
    using NonconvexTOBS, Test
    # Regression test: a failed MILP solve used to be papered over with a
    # blanket try/catch around the step application. A genuinely infeasible
    # subproblem (no primal solution) must be treated as a skipped step: the
    # relaxation logic kicks in and optimization returns normally.
    m = Model(x -> -sum(x))
    addvar!(m, zeros(2), ones(2))
    setinteger!(m, 1:2, [true, true])
    add_ineq_constraint!(m, x -> sum(x) - 1)
    # From x = (1, 1) the constraint sum(x) ≤ 1 is violated by 1, and with
    # constrRelax = 0.8 each subproblem demands sum(deltaX) ≤ -0.2 while the
    # move limit allows at most |deltaX| = 0.02 in total: every subproblem is
    # infeasible until the feasibility-restoration phase kicks in (which can
    # only take deltaX = 0 here, since any flip costs |deltaX| = 1 > 0.02).
    options = GTOBSOptions(
        movelimit=0.01, constrRelax=0.8, maxInfeasible=5, maxiter=6, timeLimit=5.0
    )
    r = optimize(m, GTOBSAlg(), [1.0, 1.0], options=options)
    @test r isa NonconvexTOBS.GTOBSResult
    @test r.minimizer ≈ [1.0, 1.0] atol = 1e-8 # nothing bogus was applied
    @test r.minimum ≈ -2.0 atol = 1e-8
end

@testitem "GTOBSAlg: feasibility-restoration actually removes violations" begin
    using NonconvexTOBS, Test
    # Regression test: the restoration slack constraint used to be
    # `violSlack .>= -(c + J*dx)`, which any non-negative slack (in
    # particular 0, with dx = 0) satisfies — so the phase could never move.
    # The fixed form `violSlack .>= c + J*dx` prices the remaining positive
    # violation, and the phase drops the relaxation schedule (which is what
    # made the normal subproblem infeasible), so the flips that reduce the
    # violation most are actually taken.
    #
    # The two constraints demand contradictory x[1] moves in every
    # linearization (c1 wants x[1] up, c2 wants x[1] down), so the normal
    # subproblem stays infeasible no matter how the move limit escalates.
    # Only the restoration phase (which ignores the relaxation schedule and
    # minimizes the positive part of the residual) can make progress, by
    # flipping x[2]: the violation drops from (1.5, 0.5) to (0.5, 0.5).
    m = Model(x -> -sum(x))
    addvar!(m, zeros(2), ones(2))
    setinteger!(m, 1:2, [true, true])
    add_ineq_constraint!(m, x -> 1.5 - x[1] - x[2])
    add_ineq_constraint!(m, x -> 0.5 + x[1])
    options = GTOBSOptions(
        movelimit=0.4, constrRelax=0.8, maxInfeasible=2, maxiter=15, timeLimit=5.0
    )
    r = optimize(m, GTOBSAlg(), [0.0, 0.0], options=options)
    @test sum(r.minimizer) ≈ 1.0 atol = 1e-8 # the restoration phase flipped a variable
    @test r.minimum ≈ -1.0 atol = 1e-8 # ... and improved the objective (bug: stayed 0)
end

@testitem "GTOBSAlg: non-finite constraint values fail fast with a clear error" begin
    using NonconvexTOBS, NonconvexCore, Test
    # Regression test: a NaN constraint value used to poison the linearized
    # right-hand side Δ and fail inside the MILP solver with an opaque
    # error. The guard before the subproblem build must throw a clear
    # ArgumentError instead. At the start point NonconvexCore's own
    # `check_finite_start!` precheck fires first when going through
    # `optimize`, so the TOBS guard is exercised through the workspace
    # entry point (it also protects against NaN appearing at later
    # iterates).
    m = Model(x -> -sum(x))
    addvar!(m, zeros(2), ones(2))
    setinteger!(m, 1:2, [true, true])
    # NaN at every point (including the start point); the model is otherwise
    # a valid binary NLP.
    add_ineq_constraint!(m, x -> [NaN * x[1] + x[2] - 1])
    vm, x0v, _ = NonconvexCore.tovecmodel(m, [0.0, 0.0])
    w = Workspace(vm, GTOBSAlg(), x0v; options=GTOBSOptions(timeLimit=5.0))
    err = try
        NonconvexCore.optimize!(w)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("non-finite", err.msg)
    @test occursin("current iterate", err.msg)
end

@testitem "GTOBSAlg: continuous variables are rejected, not silently frozen" begin
    using NonconvexTOBS, Test
    # The design steps `deltaX` are `JuMP.Int`: a continuous variable at
    # x = 0.5 only permits integer moves in [-0.5, 0.5], i.e. {0}, so the
    # variable would be silently frozen. With `continuous=false` in the
    # capability declaration the pre-optimization capability check must
    # reject the model upfront instead.
    m = Model(x -> -sum(x))
    addvar!(m, zeros(2), ones(2))
    add_ineq_constraint!(m, x -> sum(x) - 1)
    @test_throws ArgumentError optimize(
        m, GTOBSAlg(), [0.5, 0.5], options=GTOBSOptions(timeLimit=5.0)
    )
    # a purely binary model and starting point is accepted
    setinteger!(m, 1:2, [true, true])
    r = optimize(
        m, GTOBSAlg(), [0.0, 0.0], options=GTOBSOptions(movelimit=0.5, timeLimit=5.0)
    )
    @test r.minimum ≈ -1.0 atol = 1e-8
end

@testitem "GTOBSAlg: fractional binary starts are rejected, not silently frozen" begin
    using NonconvexTOBS, Test

    # Regression test: the design steps are JuMP.Int, so a binary variable
    # at x = 0.5 only permits the move 0 and would be silently frozen. The
    # solve must fail fast with a clear error instead.
    m = Model(x -> -sum(x))
    addvar!(m, zeros(2), ones(2))
    setinteger!(m, 1:2, [true, true])
    add_ineq_constraint!(m, x -> sum(x) - 1)
    @test_throws ArgumentError optimize(
        m, GTOBSAlg(), [0.5, 0.0], options=GTOBSOptions(maxiter=5, timeLimit=5.0)
    )
    # Binary-valued starts are accepted (which variable flips is a solver
    # tie-break; only the optimum is asserted). The move limit must allow a
    # full flip: with the default 0.4 no flip fits and the solve stops at
    # the feasible start.
    r = optimize(
        m,
        GTOBSAlg(),
        [0.0, 0.0],
        options=GTOBSOptions(movelimit=0.5, maxiter=5, timeLimit=5.0),
    )
    @test sum(r.minimizer) ≈ 1.0 atol = 1e-8
    @test r.minimum ≈ -1.0 atol = 1e-8
end
