@testitem "Equality constraints are rejected" begin
    using NonconvexTOBS, Test

    # Regression test: equality constraints used to be silently ignored.
    m = Model(x -> sum(x .^ 2))
    addvar!(m, zeros(2), ones(2))
    setinteger!(m, 1:2, [true, true])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    @test_throws ArgumentError NonconvexTOBS.optimize(m, GTOBSAlg(), ones(2))
end

@testitem "Example" begin
    using NonconvexTOBS, TopOpt, Test

    # Recreating cantilever problem from original paper

    E = 1.0 # Young’s modulus
    v = 0.3 # Poisson’s ratio
    f = 1.0 # downward force
    rmin = 6.0 # filter radius
    xmin = 0.001 # minimum density
    V = 0.5 # maximum volume fraction
    p = 3.0 # topological optimization penalty

    # Define FEA problem
    problem_size = (160, 100) # size of rectangular mesh
    x0 = fill(1.0, prod(problem_size)) # initial design
    problem = PointLoadCantilever(problem_size, (1.0, 1.0), E, v, f; celltype=:Linear)

    # define FEA solver and auxiliary functions
    solver = FEASolver(DirectSolver, problem; xmin=xmin)
    cheqfilter = DensityFilterFun(solver; rmin=rmin) # filter function
    comp = TopOpt.ComplianceFun(solver) # compliance function

    obj(x) = comp(cheqfilter(PseudoDensities(x))) # compliance objective
    constr(x) = sum(cheqfilter(PseudoDensities(x))) / length(x) # volume fraction

    # Optimization setup
    tobj = TraceFunction(obj, on_grad=true)
    m = Model(tobj) # create optimization model
    addvar!(m, zeros(length(x0)), ones(length(x0))) # setup optimization variables
    setinteger!(m, 1:length(x0), trues(length(x0))) # binary design variables
    NonconvexTOBS.add_ineq_constraint!(m, constr, V) # volume constraint: rhs V
    options = GTOBSOptions() # optimization options with default values
    TopOpt.setpenalty!(solver, p)

    # Perform TOBS optimization
    @time r = NonconvexTOBS.optimize(m, GTOBSAlg(), x0; options=options)

    # Results
    @show obj(r.minimizer)
    @show constr(r.minimizer)
    topology = r.minimizer
end

@testitem "Relative change ignores unfilled history" begin
    using NonconvexTOBS, Test

    # Regression test: the convergence window used to count skipped
    # iterations, pulling zero-initialized history into the average.
    f = NonconvexTOBS._mean_relative_change
    @test f([1.0, 2.0, 2.0]) ≈ 0.5          # changes 1.0 and 0.0
    @test f([0.0, 0.0, 3.0]) ≈ 0.5          # 0 -> 0 counts 0, 0 -> 3 counts 1
    @test f([2.0, 2.0]) == 0.0
end

@testitem "Time-limited incumbents must not increase the objective" begin
    using NonconvexTOBS, Test

    # Regression test: a non-optimal incumbent was applied regardless of its
    # predicted objective change.
    accept = NonconvexTOBS._accept_subproblem_solution
    OPTIMAL = NonconvexTOBS.JuMP.OPTIMAL
    TIME_LIMIT = NonconvexTOBS.JuMP.TIME_LIMIT
    @test accept(OPTIMAL, true, false, true, 0.5)        # optimal: always applied
    @test accept(TIME_LIMIT, true, false, true, -1.0)    # feasible, incumbent with descent
    @test !accept(TIME_LIMIT, true, false, true, 0.5)    # feasible, ascending incumbent: rejected
    @test accept(TIME_LIMIT, true, false, false, 0.5)    # infeasible: violation progress kept
    @test !accept(TIME_LIMIT, false, false, false, -1.0) # no primal solution at all
    @test accept(TIME_LIMIT, true, true, true, 0.5)      # restoration minimizes violation
end

@testitem "Original TOBS subproblem (Eqs. 2, 4, 10) is reproduced" begin
    using NonconvexTOBS: NonconvexTOBS
    import JuMP, HiGHS
    using Random, Test

    # Independent reference: the subproblem of Sivapuram & Picelli (2018), written
    # directly from Eqs. (2), (4) and (10). Each step is compared with the
    # package's subproblem builder run with the same settings.
    Random.seed!(7)
    n, ε1, ε2, βa, βr = 24, 0.05, 0.05, 0.1, 0.1
    A = 1.0 .+ rand(2, n)                      # g_i(x) = A_i·x > 0 on binary designs
    ḡ = [0.45 * sum(A[1, :]), 0.8 * sum(A[2, :])]
    cost = randn(n)                             # compliance-like objective, linear

    ntr = (targetRelax=(ε1, ε2), constrBounds=ḡ, betaAdd=βa, betaRemove=βr)

    function reference_step(x)
        gk = A * x
        Δ = map(1:2) do i                        # Eq. (4)
            if ḡ[i] < (1 - ε1) * gk[i]
                -ε1 * gk[i]
            elseif ḡ[i] <= (1 + ε2) * gk[i]
                ḡ[i] - gk[i]
            else
                ε2 * gk[i]
            end
        end
        V = findall(==(0), x)
        S = findall(==(1), x)
        m = JuMP.Model(HiGHS.Optimizer)
        JuMP.set_silent(m)
        JuMP.@variable(m, -x[i] <= d[i = 1:n] <= 1 - x[i], Int)
        JuMP.@constraint(m, A * d .<= Δ)              # Eq. (2)
        JuMP.@constraint(m, sum(d[V]) <= βa * n)      # Eq. (10), additions
        JuMP.@constraint(m, sum(d[S]) >= -βr * n)     # Eq. (10), removals
        JuMP.@objective(m, Min, cost' * d)
        JuMP.optimize!(m)
        JuMP.termination_status(m) == JuMP.OPTIMAL || return nothing
        return round.(Int, JuMP.value.(d))
    end

    function package_step(x)
        constr = A * x .- ḡ
        m = JuMP.Model(HiGHS.Optimizer)
        JuMP.set_silent(m)
        d = NonconvexTOBS._build_subproblem!(
            m, x, constr, A; movelimit=0.1, constrRelax=0.9, restore=false, nt=ntr
        )
        JuMP.@objective(m, Min, cost' * d)
        JuMP.optimize!(m)
        JuMP.termination_status(m) == JuMP.OPTIMAL || return nothing
        return round.(Int, JuMP.value.(d))
    end

    let x = ones(Int, n), steps = 0
        for k in 1:15
            dref = reference_step(x)
            dpkg = package_step(x)
            @test (dref === nothing) == (dpkg === nothing)
            dref === nothing && break
            @test dpkg == dref
            x = x .+ dref
            steps += 1
        end
        @test steps >= 3                          # the trajectory actually moved
        @test all(∈(0:1), x)
    end
end

@testitem "TOBSAlg reads the bound from the constraint right-hand side" begin
    using NonconvexTOBS, Random, Test

    Random.seed!(11)
    n = 20
    c = randn(n)
    m = Model(x -> sum(c .* x))
    addvar!(m, zeros(n), ones(n))
    setinteger!(m, 1:n, trues(n))
    # g(x) = sum(x) with bound 10: the bound is the rhs, not part of the function
    NonconvexTOBS.add_ineq_constraint!(m, x -> sum(x), 10.0)
    r = NonconvexTOBS.optimize(m, TOBSAlg(), ones(n); options=TOBSOptions())
    @test sum(r.minimizer) <= 10 + 1e-9
    @test r.minimum <= sum(c) + 1e-9               # the objective improved on x0 = 1
end

@testitem "TOBSAlg rejects non-positive constraint values" begin
    using NonconvexTOBS, Test

    # g(x) = 1 - mean(x) with bound 0.5: g = 0 at the all-ones start, which the
    # original relaxation (Eq. 4, relative to g) does not allow
    m = Model(x -> sum(x))
    addvar!(m, zeros(4), ones(4))
    setinteger!(m, 1:4, trues(4))
    NonconvexTOBS.add_ineq_constraint!(m, x -> 1 - sum(x) / 4, 0.5)
    @test_throws ArgumentError NonconvexTOBS.optimize(
        m, TOBSAlg(), ones(4); options=TOBSOptions()
    )
end

@testitem "TOBSOptions validates its parameters" begin
    using NonconvexTOBS, Test

    @test TOBSOptions() isa NonconvexTOBS.TOBSOptions
    @test_throws ArgumentError TOBSOptions(eps1=1.5)
    @test_throws ArgumentError TOBSOptions(betaAdd=0.0)
end

@testitem "TOBSAlg rejects a zero right-hand side, explicit or default" begin
    using NonconvexTOBS, Test

    for add! in (
        (m, f) -> NonconvexTOBS.add_ineq_constraint!(m, f, 0.0),
        (m, f) -> NonconvexTOBS.add_ineq_constraint!(m, f),
    )
        m = Model(x -> sum(x))
        addvar!(m, zeros(4), ones(4))
        setinteger!(m, 1:4, trues(4))
        add!(m, x -> 2 - sum(x) / 4)
        @test_throws ArgumentError NonconvexTOBS.optimize(
            m, TOBSAlg(), ones(4); options=TOBSOptions()
        )
    end
end

@testitem "TOBS option and constraint-rhs validation" begin
    using NonconvexTOBS
    @test_throws ArgumentError GTOBSOptions(targetRelax=(1.5, 0.1))
    @test_throws ArgumentError GTOBSOptions(targetRelax=(0.1, 0.0))
    nt = (targetRelax=(0.01, 0.01), constrBounds=[0.5], betaAdd=nothing, betaRemove=nothing)
    @test_throws ArgumentError NonconvexTOBS._constraint_rhs([-1.0], 0.0, nt; strict=true)
    @test NonconvexTOBS._constraint_rhs([1.0], 0.0, nt; strict=true) isa Vector
end

@testitem "GTOBS real-feasibility check of an infeasible subproblem step" begin
    using NonconvexTOBS
    # The helper only needs the constraint function of the model.
    model = (ineq_constraints=x -> [sum(x) - 2.0],)
    x = [1.0, 1.0, 1.0, 1.0]
    currentConstr = model.ineq_constraints(x)  # violation 2
    # Removing two elements reduces the violation: accepted.
    improves, vio = NonconvexTOBS._step_improves_real_feasibility(
        model, x, [-1.0, -1.0, 0.0, 0.0], currentConstr
    )
    @test improves
    @test vio ≈ 0.0
    # Adding an element increases the violation: rejected.
    improves2, vio2 = NonconvexTOBS._step_improves_real_feasibility(
        model, x, [1.0, 0.0, 0.0, 0.0], currentConstr
    )
    @test !improves2
    @test vio2 ≈ 3.0
end
