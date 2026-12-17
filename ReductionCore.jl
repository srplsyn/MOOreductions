#=
ReductionCore.jl  --  reference-set conventions and readers, the MIP range
solver, and the reduced problems.

Include after the solver and Primitives.jl:

    include("TambyVanderpootenRestrict.jl")
    include("Problems.jl")
    include("Primitives.jl")
    include("ReductionCore.jl")

Everything downstream needs four things from a problem class: its objective
matrix C in the original domain, its sense sigma, the length of a decision
vector (all three in Problems.jl), and a range solver over X (here).  They are
provided by dispatch, so the Gamma builders and the certificates never mention
a particular problem class.

REFERENCE SETS.  A `*_YN.txt` file holds one nondominated point per line.
MOKP and MOAP files store original-domain values (profits, costs); ILP files
store the solver's minimization values f = -c'x.  `file_to_original(base)` is
the multiplier taking a file value to the original domain, and the reader
`read_YN_original_matrix` applies it itself, so no caller has to choose one.

NAMING.  Throughout this file `base` means the ORIGINAL, unreduced instance, in
contrast to the `ReducedMOProblem` wrappers further down.  That contrast is what
the file is about, so the name is kept even where `problem` or `instance` would
read more conventionally.
=#

using LinearAlgebra
using JuMP
using Gurobi
using Printf
using Dates

# ---------------------------------------------------------------------------
# Reference-file conventions and instance reading
# ---------------------------------------------------------------------------

"""
Multiplier taking a `*_YN.txt` value to the original domain.  NOT a sense: it
records what each file format happens to store, which has nothing to do with
minimization or maximization.
"""
file_to_original(::MOKnapsackProblem) = 1.0
file_to_original(::MOAssignmentProblem) = 1.0
file_to_original(::MOIntegerLinearProblem) = -1.0

"""
    read_problem(kind, path)

`kind` is `:mokp`, `:moap` or `:moilp`.
"""
read_problem(::Val{:mokp}, path::AbstractString) = MOKnapsackProblem(path)
read_problem(::Val{:moap}, path::AbstractString) = MOAssignmentProblem(path)
read_problem(::Val{:moilp}, path::AbstractString) = MOIntegerLinearProblem(path)
read_problem(kind::Symbol, path::AbstractString) = read_problem(Val(kind), path)

# ---------------------------------------------------------------------------
# Reference-set readers
# ---------------------------------------------------------------------------

"""
    _read_points(path, multiplier) -> Vector{Vector{Float64}}

Read a `*_YN.txt` file, multiplying every value by `multiplier`.

`multiplier` is a SIGN, not a scale -- the assertion below rejects anything but
+1 or -1.  The public reader derives it from `base`, so it cannot be got wrong.
"""
function _read_points(path::AbstractString, multiplier::Real)
    abs(multiplier) == 1 ||
        error("multiplier must be +1 or -1; got $multiplier")
    pts = Vector{Vector{Float64}}()
    for line in eachline(path)
        s = strip(line)
        isempty(s) && continue
        push!(pts, multiplier .* parse.(Float64, split(s)))
    end
    return pts
end

"""
    read_YN_original_matrix(path, base) -> p x |Y_N| matrix

The reference nondominated set of `base`, as a MATRIX in the ORIGINAL domain --
the domain `C` itself is stated in, which is what the certificates and the
coverage measures take as Y_N.  The three classes disagree about what a file
stores, so the conversion is a property of the instance: the multiplier is
`file_to_original(base)`.

This is all that is needed to score a reduction: every downstream quantity
depends on x only through its image y = Cx.
"""
function read_YN_original_matrix(path::AbstractString, base::AbstractMOProblem)
    pts = _read_points(path, file_to_original(base))
    isempty(pts) && error("$path contains no points")
    return reduce(hcat, pts)
end

# ---------------------------------------------------------------------------
# Range solver over X (MIP)
# ---------------------------------------------------------------------------

"""
    RangeSolver(model, x)

A MIP over X, built once by `build_range_solver`, and its decision vector `x`.
`max_over` and `min_over` replace the objective by `v'x` and re-solve, so the
certificate code never refers to a particular problem class.
"""
struct RangeSolver
    model::Model
    x::Vector{VariableRef}
end

"""
    max_over(rs, v), min_over(rs, v)

`max_X v'x` and `min_X v'x` for an arbitrary real vector `v`.  Return `+Inf` /
`-Inf` when X is unbounded in the direction of `v`.
"""
max_over(rs::RangeSolver, v) = solve_over(rs, v, true)
min_over(rs::RangeSolver, v) = solve_over(rs, v, false)

"`range_X(v) = max_X v'x - min_X v'x`, the support function of conv(X - X); a seminorm."
range_over(rs::RangeSolver, v) = max_over(rs, v) - min_over(rs, v)

function solve_over(rs::RangeSolver, v, maximize::Bool)
    model, x = rs.model, rs.x
    length(v) == length(x) ||
        error("range solver got a length-$(length(v)) vector, expected $(length(x))")
    expr = sum(Float64(v[j]) * x[j] for j in eachindex(x))
    if maximize
        @objective(model, Max, expr)
    else
        @objective(model, Min, expr)
    end
    optimize!(model)
    st = termination_status(model)
    st == OPTIMAL && return objective_value(model)
    if st == DUAL_INFEASIBLE || st == INFEASIBLE_OR_UNBOUNDED
        return maximize ? Inf : -Inf
    end
    error("range solver did not solve to optimality: $st")
end

"""
    build_range_solver(base; optimizer_factory = Gurobi.Optimizer) -> RangeSolver

Build the object the certificates query for the WIDTH OF X IN A DIRECTION.  

`max_X v'x` and `min_X v'x` for arbitrary real `v`, solved exactly by one MIP
that is built once here and re-solved with a replaced objective on every query.
The vectors passed in are essential components, which are fractional and mixed-sign, so
both gaps are set to zero rather than to the integral-objective setting used by
the solver.  A direction in which X is unbounded yields `+Inf` (max) or `-Inf`
(min).
"""
function build_range_solver(base::AbstractMOProblem; optimizer_factory = Gurobi.Optimizer)
    model = Model(optimizer_factory)
    set_string_names_on_creation(model, false)
    set_silent(model)
    set_optimizer_attribute(model, "Threads", 1)
    set_optimizer_attribute(model, "MIPGap", 0.0)
    set_optimizer_attribute(model, "MIPGapAbs", 0.0)
    # X may be unbounded for a general ILP, and telling UNBOUNDED from
    # INFEASIBLE needs dual reductions off.  An ATTRIBUTE, so it lives with the
    # caller that needs it rather than inside add_feasible_set!.  Only this
    # caller does: the base and reduced models set Presolve = 0, under which
    # dual reductions never run.
    base isa MOIntegerLinearProblem &&
        set_optimizer_attribute(model, "DualReductions", 0)
    return RangeSolver(model, add_feasible_set!(model, base))
end

# ---------------------------------------------------------------------------
# Reduced problems  (P_Γ): min { sigma * Γ C x : x in X }
#
# One struct for every class.  It supplies G = ΓC as its objective matrix and
# takes sigma and X from the instance it wraps, so the generic `build_model` of
# Problems.jl builds it and `restrict_tamby` solves it unchanged; its `p` is the
# reduced count K.
# ---------------------------------------------------------------------------

"G = ΓC, asserted integral (exact MIP tolerances rely on it).  Γ itself is
checked by `validated_gamma` in GammaBuilders.jl."
function validated_aggregate(Γ::Matrix{Float64}, C::AbstractMatrix{<:Real})
    all(C .== round.(C)) ||
        error("C has a fractional entry, so G = ΓC is not integral")
    G = Γ * C
    all(G .== round.(G)) || error("G = ΓC is not integral")
    return G
end

"""
    ReducedMOProblem(base, Γ)

(P_Γ) for any base class: the SAME instance with `C` replaced by `G = ΓC` and
`p` replaced by `K`, the number of rows of Γ.  Nothing else about the problem
changes -- in particular neither the feasible set nor the sense -- which is why
the struct carries the base instance rather than copies of its data.
"""
struct ReducedMOProblem{B<:AbstractMOProblem} <: AbstractMOProblem
    p::Int                        # = K
    base::B
    G::Matrix{Float64}            # K x num_decision_vars(base)
end

function ReducedMOProblem(base::AbstractMOProblem, Γ::AbstractMatrix{<:Real})
    Γf = validated_gamma(Γ, base.p)
    return ReducedMOProblem(size(Γf, 1), base,
                            validated_aggregate(Γf, objective_matrix(base)))
end

objective_matrix(r::ReducedMOProblem) = r.G
to_min_sense(r::ReducedMOProblem) = to_min_sense(r.base)
num_decision_vars(r::ReducedMOProblem) = num_decision_vars(r.base)
add_feasible_set!(model::Model, r::ReducedMOProblem) = add_feasible_set!(model, r.base)

"The reduced problem (P_Γ) for `base`, in the form `restrict_tamby` expects."
reduced_problem(base::AbstractMOProblem, Γ::AbstractMatrix{<:Real}) =
    ReducedMOProblem(base, Γ)
