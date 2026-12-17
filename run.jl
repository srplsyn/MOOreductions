#!/usr/bin/env julia
#=
run.jl  --  the runner: one reduction, or the experiment sweep of the paper.
Run it as a fresh process:

    julia run.jl one   <kind> <instance.txt> <K> [method] [reference_YN.txt]
    julia run.jl sweep <kind> <data-dir> [outdir]

<kind>    mokp, moap or ilp
<method>  dcos, cluster, cluster_corr or proj_diag (default dcos); the paper's
          names are E, Cg, Cs and Csvd

`one` reduces one instance to K objectives with one method, solves the reduced
problem exactly and prints the bounds; with the instance's reference file it
also prints the realized errors.  Nothing is written to disk.

`sweep` runs every method for every K in 2 .. p-1 on instances 1..10 of the
paper's families found in <data-dir>, with Y_N from each instance's `*_YN.txt`
reference file (instances without one are skipped), and appends the results to
baseline.csv, runs.csv, certs.csv and reducedYNs/ in <outdir> (default
results_<kind>).  An interrupted sweep loses nothing.  To run other families, a
subset of instances, of K or of the methods, call `run_experiments` with the
keywords `families`, `instances`, `Ks` and `methods`.

For each (instance, K, method) the sweep builds Γ, solves the reduced problem
exactly with `restrict_tamby`, computes the certificates, the realized errors
and the coverage against the exact Y_N, checks eps_bar <= eps, and appends one
row to runs.csv and p rows to certs.csv.  The reduced solver's output is used as
the representative set as is.

A fresh process matters: the files define structs, and Julia versions before
1.12 refuse to redefine a struct, so re-including them in a live session leaves
a mix of old and new definitions.
=#

const HERE = @__DIR__

# The exact solver is distributed separately; it must sit in this folder.
const SOLVER_FILE = joinpath(HERE, "TambyVanderpootenRestrict.jl")
isfile(SOLVER_FILE) || error("""
    TambyVanderpootenRestrict.jl not found in $HERE.
    Download it from https://github.com/MOOsolvers/TV2021integer_exact and put it
    in this folder.""")
include(SOLVER_FILE)
include(joinpath(HERE, "Problems.jl"))
include(joinpath(HERE, "Primitives.jl"))
include(joinpath(HERE, "ReductionCore.jl"))
include(joinpath(HERE, "GammaBuilders.jl"))
include(joinpath(HERE, "Certificates.jl"))

using Printf
using Dates
using CPUTime

# ===========================================================================
# One reduction
# ===========================================================================

"""
    run_example(kind, path, K; method = :dcos, ypath = nothing)

Reduce one instance to K objectives with one method, solve (P_Γ) exactly, and
print Γ, the bounds ε and ε̄ per objective and, when the reference file `ypath`
is given, the realized errors.  Nothing is written to disk.  To use your own
aggregation matrix, replace the `build_gamma` line by, e.g.,
`Γ = [1.0 1 0 0 0; 0 0 1 1 1]` (nonnegative, integer values, K x p, no all-zero row).
"""
function run_example(kind::Symbol, path::AbstractString, K::Int;
                     method::Symbol = :dcos, ypath = nothing)
    # 1. the instance: min { σ C x : x ∈ X }
    base = read_problem(kind, path)
    C = objective_matrix(base)
    println("instance  $(basename(path)):  p = $(base.p), n = $(num_decision_vars(base))")

    # 2. the aggregation matrix Γ (K x p) and the reduced problem (P_Γ): min { σ Γ C x : x ∈ X }
    Γ, info = build_gamma(method, C, K; R = 10)
    println("method    $method, K = $K")
    println("Γ         ", matrix_to_string(Γ))

    # 3. exact solve of (P_Γ); Xr holds one representative per nondominated point
    t0 = time()
    Yr, Xr, _, n_iter, _, _ = restrict_tamby(reduced_problem(base, Γ))
    t = time() - t0
    @printf("reduced   %d nondominated points of (P_Γ) in %.2f s (%d iterations)\n",
            length(Yr), t, n_iter)

    # 4. a priori and a posteriori bounds, per original objective i
    certs = certificates(base, Γ, Xr)
    println("\n  i   range_X(c^i)          eps        eps_bar   eps/range   eps_bar/range")
    for c in certs
        @printf("%3d  %13.1f  %11.1f  %13.1f  %10.4f  %14.4f\n",
                c.i, c.range_c, c.eps, c.eps_bar, c.eps / c.range_c, c.eps_bar / c.range_c)
    end

    # 5. realized errors against the exact nondominated set, if it is given
    if ypath !== nothing
        YN  = read_YN_original_matrix(ypath, base)          # p x |Y_N|, original domain
        rel = realized_errors(base, Xr, YN)
        cov = coverage_metrics(base, Xr, YN)
        img, _ = reduced_image(base, Xr)
        @printf("\n|Y_N| = %d, reduced image = %d points (cardinality ratio %.3f)\n",
                size(YN, 2), length(img), length(img) / size(YN, 2))
        println("  i       eps_real   eps_real/range_X(c^i)   range ratio")
        for c in certs
            @printf("%3d  %13.1f  %22.4f  %12.4f\n", c.i, rel.eps_real[c.i],
                    rel.eps_real[c.i] / c.range_c, rel.range_ratio[c.i])
        end
        @printf("additive epsilon indicator  I+ = %.1f,  normalized I+_norm = %.4f\n",
                rel.I_plus, rel.I_plus_norm)
        @printf("coverage error (normalized Hausdorff) = %.4f\n", cov.hausdorff_norm)
    end
    return nothing
end

# ===========================================================================
# The experiment sweep
# ===========================================================================

const RUNS_HEADER = String[
    "instance", "p", "n", "K", "method", "R",
    "gamma", "zero_cols", "dup_rows",
    "n_nd_reduced", "n_image", "n_nd_full", "card_ratio",
    "t_gamma", "t_solve", "cpu_solve", "t_cert", "iters_reduced",
    "max_eps", "max_eps_bar", "max_eps_real",
    "I_plus", "I_plus_norm", "mean_range_ratio",
    "hausdorff", "hausdorff_norm", "n_weakly_nd",
    "notes",
]

const CERTS_HEADER = String[
    "instance", "p", "K", "method", "R", "i",
    "norm_ctilde", "d_cos", "delta", "range_c",
    "eps", "eps_bar", "eps_real", "cov_norm", "range_ratio",
]

const BASE_HEADER = String["instance", "p", "n", "n_nd"]

"Quantization resolution for `proj_diag`."
const PROJ_DIAG_R = 10

# ---------------------------------------------------------------------------
# Instance families
# ---------------------------------------------------------------------------

# The instance sets reported in the paper.
const MOKP_FAMILIES = ["p-5_n-50", "p-6_n-30"]
const MOAP_FAMILIES = ["p-4_n-20"]
const ILP_FAMILIES = ["p-4_n-30_m-15", "p-4_n-40_m-20", "p-4_n-50_m-25", "p-4_n-60_m-30",
                      "p-5_n-20_m-10", "p-5_n-30_m-15"]

"""
Instances that have no reference set, with the reason.  Any other instance
without a `*_YN.txt` file is reported as a missing file.
"""
const NO_REFERENCE_EXPECTED = Dict(
    "ILP_p-5_n-10_m-5_ins_1" => "unbounded: a recession direction improves all p objectives",
)

"`(file prefix, families, name infix)` per problem class."
default_families(::Val{:mokp}) = ("MOKP", MOKP_FAMILIES, "")
default_families(::Val{:moap}) = ("MOAP", MOAP_FAMILIES, "")
default_families(::Val{:moilp}) = ("ILP", ILP_FAMILIES, "ins_")
default_families(kind::Symbol) = default_families(Val(kind))

"""
    instance_files(dir; prefix, infix, families, instances)

`(instance_path, reference_path_or_nothing)` pairs for files named
`<prefix>_<family>_<infix><i>.txt`, with reference `..._YN.txt`.
"""
function instance_files(dir::AbstractString; prefix::AbstractString,
                        infix::AbstractString, families, instances = 1:10)
    out = Tuple{String,Union{Nothing,String}}[]
    for fam in families, i in instances
        f = joinpath(dir, "$(prefix)_$(fam)_$(infix)$(i).txt")
        isfile(f) || continue
        ref = joinpath(dir, "$(prefix)_$(fam)_$(infix)$(i)_YN.txt")
        push!(out, (f, isfile(ref) ? ref : nothing))
    end
    return out
end

# ---------------------------------------------------------------------------
# Y_N from the reference file
# ---------------------------------------------------------------------------

"""
    load_reference(path, refpath; kind, outdir) -> (base, YN)

Read the instance and its exact nondominated set Y_N (p x |Y_N|, original
domain) from the reference file, and record |Y_N| in baseline.csv.
"""
function load_reference(path::AbstractString, refpath::AbstractString;
                        kind::Symbol, outdir::AbstractString)
    base = read_problem(kind, path)
    name = splitext(basename(path))[1]
    YN = read_YN_original_matrix(refpath, base)
    size(YN, 1) == base.p ||
        error("$name: reference has $(size(YN, 1)) objectives, instance has $(base.p)")
    append_row(joinpath(outdir, "baseline.csv"), BASE_HEADER,
               Any[name, base.p, num_decision_vars(base), size(YN, 2)])
    @info @sprintf("%s: reference Y_N loaded, |Y_N| = %d", name, size(YN, 2))
    return base, YN
end

# ---------------------------------------------------------------------------
# One reduced run
# ---------------------------------------------------------------------------

"""
    solve_one(base, method, K, R; time_limit_ms, gamma) -> NamedTuple

Build Γ with `build_gamma(method, C, K; R)` and solve (P_Γ) exactly.  Passing
`gamma` supplies Γ directly instead (any nonnegative integer K x p matrix with no
all-zero row); `method` is then only a label.  `run_one` is `solve_one` followed
by `score_one`.
"""
function solve_one(base::AbstractMOProblem, method::Symbol, K::Int, R::Int;
                   time_limit_ms = Inf, gamma = nothing)
    notes = String[]

    tg = time()
    Γ = gamma === nothing ?
        first(build_gamma(method, objective_matrix(base), K; R = R)) :
        Matrix{Float64}(gamma)
    t_gamma = time() - tg

    zc = zero_columns(Γ)
    dr = duplicate_rows(Γ)
    isempty(zc) || push!(notes, "zero_cols=$(zc)")
    dr == 0 || push!(notes, "dup_rows=$dr")

    # Collect garbage left by earlier work (e.g. reading a large reference set)
    # before the timers start; otherwise the multithreaded collector can run
    # inside the solve and add CPU time that belongs to neither solver nor method.
    GC.gc()
    cs, ts = CPUtime_us(), time()
    Yr, Xr, _, n_iter_r, _, _ = restrict_tamby(reduced_problem(base, Γ);
                                                     time_limit_ms = time_limit_ms)
    t_solve = time() - ts
    cpu_solve = (CPUtime_us() - cs) / 1e6
    complete = isinf(time_limit_ms) || t_solve * 1000 < time_limit_ms
    complete || push!(notes, "reduced_solve_truncated")

    return (Γ = Γ, Xr = Xr, n_nd = length(Yr), n_sol = length(Xr), zc = zc, dr = dr,
            t_gamma = t_gamma, t_solve = t_solve, cpu_solve = cpu_solve, complete = complete,
            iters = n_iter_r, notes = notes)
end

"""
    write_reduced_YN(outdir, name, K, method, base, Xrep)

Write the images `C x` of the representative set `Xrep`, one point per line with
space-separated integers, to `<outdir>/reducedYNs/<name>_K<K>_<method>.txt`.

There is one line per nondominated point of the reduced problem, and no
dominance filter is applied, so every measure in `runs.csv` and `certs.csv` that
uses Y_N can be recomputed from these files.  Values are in the ORIGINAL domain
(profits for MOKP and ILP, costs for MOAP).  Note that the ILP `*_YN.txt`
reference files store the minimization values `-c'x` instead.
"""
function write_reduced_YN(outdir::AbstractString, name::AbstractString, K::Int,
                          method::Symbol, base::AbstractMOProblem,
                          Xrep::Vector{Vector{Float64}})
    dir = joinpath(outdir, "reducedYNs")
    mkpath(dir)
    C = objective_matrix(base)
    open(joinpath(dir, "$(name)_K$(K)_$(method).txt"), "w") do io
        for x in Xrep
            println(io, join(point_key(C * x; label = "the reduced image"), " "))
        end
    end
    return nothing
end

"""
    score_one(base, name, method, K, R, YN, sol; outdir, verbose, extra_notes)

Score a solve from `solve_one` against `YN`, append the `runs.csv` and
`certs.csv` rows, and write the reduced image with `write_reduced_YN`.  `YN`
is the p x |Y_N| reference in the original domain.
"""
function score_one(base::AbstractMOProblem, name::AbstractString, method::Symbol,
                   K::Int, R::Int, YN::AbstractMatrix{<:Real}, sol;
                   outdir::AbstractString, verbose::Bool = false,
                   extra_notes::Vector{String} = String[])
    notes = vcat(sol.notes, extra_notes)
    n_nd_full = size(YN, 2)
    Γ, Xr, zc, dr = sol.Γ, sol.Xr, sol.zc, sol.dr

    tc = time()
    certs = certificates(base, Γ, Xr; reduced_complete = sol.complete)
    rel = realized_errors(base, Xr, YN)
    cov = coverage_metrics(base, Xr, YN)
    img, n_img_raw = reduced_image(base, Xr)
    t_cert = time() - tc
    write_reduced_YN(outdir, name, K, method, base, Xr)

    n_img_raw == length(img) ||
        push!(notes, "reps_dominate_each_other=$(n_img_raw - length(img))")
    cov.n_weakly_nd > 0 && push!(notes, "weakly_nd=$(cov.n_weakly_nd)")
    (cov.n_weakly_nd > 0 && isempty(zc)) && push!(notes, "WEAKLY_ND_WITHOUT_ZERO_COLUMN")
    cov.hausdorff_norm > 1 + 1e-9 && push!(notes, "coverage_above_1")
    if !isempty(rel.ideal_missing)
        push!(notes, "YN_MISSING_IDEAL=$(rel.ideal_missing)")
        @error "a representative beats every point of Y_N in some objective: incomplete reference set or wrong sign" name method K R objectives = rel.ideal_missing
    end
    zr = zero_range_objectives(YN)
    if !isempty(zr)
        push!(notes, "ZERO_RANGE_YN=$(zr)")
        @error "objectives with zero range over Y_N; normalized measures are NaN" name method K R objectives = zr
    end
    if rel.n_dominated_YN > 0
        push!(notes, "REP_DOMINATES_YN=$(rel.n_dominated_YN)")
        @error "a representative strictly dominates a point of Y_N: wrong sign or faulty reference set" name method K R n = rel.n_dominated_YN
    end
    lok, lbad = ladder_ok(certs)
    if !lok
        push!(notes, "LADDER_VIOLATION")
        @error "certificate ladder violated" name method K R violations = lbad
    end

    max_eps = maximum(c.eps for c in certs)
    max_epsbar = maximum(c.eps_bar for c in certs)
    max_epsreal = maximum(rel.eps_real)

    append_row(joinpath(outdir, "runs.csv"), RUNS_HEADER,
               Any[name, base.p, num_decision_vars(base), K, String(method), R,
                   matrix_to_string(Γ), length(zc), dr,
                   sol.n_nd, length(img), n_nd_full,
                   n_nd_full > 0 ? length(img) / n_nd_full : NaN,
                   sol.t_gamma, sol.t_solve, sol.cpu_solve, t_cert, sol.iters,
                   max_eps, max_epsbar, max_epsreal,
                   rel.I_plus, rel.I_plus_norm, sum(rel.range_ratio) / base.p,
                   cov.hausdorff, cov.hausdorff_norm, cov.n_weakly_nd,
                   join(notes, "|")])

    for c in certs
        append_row(joinpath(outdir, "certs.csv"), CERTS_HEADER,
                   Any[name, base.p, K, String(method), R, c.i,
                       c.norm_ctilde, c.d_cos, c.delta, c.range_c,
                       c.eps, c.eps_bar, rel.eps_real[c.i],
                       cov.cov_per_obj[c.i], rel.range_ratio[c.i]])
    end

    verbose && @info @sprintf("  %-12s K=%d R=%2d |Y_N^G|=%5d  card=%.3f  eps=%.0f  epsbar=%.0f  epsreal=%.0f  %.1fs",
                              String(method), K, R, sol.n_nd,
                              n_nd_full > 0 ? length(img) / n_nd_full : NaN,
                              max_eps, max_epsbar, max_epsreal, sol.t_solve)
    return nothing
end

"""
    run_one(base, name, method, K, R, YN; outdir, time_limit_ms, verbose)

Build Γ, solve (P_Γ), compute certificates, realized errors and coverage, and
append one row to runs.csv and p rows to certs.csv.  `R = 0` marks a method
that does not use R.  Equals `solve_one` followed by `score_one`.
"""
function run_one(base::AbstractMOProblem, name::AbstractString, method::Symbol,
                 K::Int, R::Int, YN::AbstractMatrix{<:Real};
                 outdir::AbstractString, time_limit_ms = Inf, verbose::Bool = false)
    sol = solve_one(base, method, K, R; time_limit_ms = time_limit_ms)
    return score_one(base, name, method, K, R, YN, sol;
                     outdir = outdir, verbose = verbose)
end

# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

"""
    run_experiments(dir; kind, outdir, methods, families, instances, Ks,
                    time_limit_ms, verbose)

Run the sweep over the instances of class `kind` (`:mokp`, `:moap`, `:moilp`)
found in `dir`, with Y_N from each instance's `*_YN.txt` reference file
(instances without one are skipped).  `Ks = nothing` means every K in 2 .. p-1.  Rows are appended
to the CSV files in `outdir`; deduplicate downstream on (instance, K, method, R).
"""
function run_experiments(dir::AbstractString;
                         kind::Symbol,
                         outdir::AbstractString,
                         methods = collect(GAMMA_METHODS),
                         families = nothing,
                         instances = 1:10,
                         Ks = nothing,
                         time_limit_ms = Inf,
                         verbose::Bool = true)
    kind in (:mokp, :moap, :moilp) ||
        error("kind must be :mokp, :moap or :moilp; got $kind")
    all(m -> m in GAMMA_METHODS, methods) ||
        error("methods must be drawn from $(GAMMA_METHODS); got $methods")
    mkpath(outdir)
    prefix, deffam, infix = default_families(kind)
    fams = families === nothing ? deffam : families
    files = instance_files(dir; prefix = prefix, infix = infix,
                           families = fams, instances = instances)
    isempty(files) && error("no $(prefix)_* instances found under $dir")

    # Instances without a reference set are skipped; an unexpected absence is
    # reported loudly.
    n_all = length(files)
    skipped = [splitext(basename(p))[1] for (p, r) in files if r === nothing]
    files = [(p, r) for (p, r) in files if r !== nothing]
    for s in skipped
        if haskey(NO_REFERENCE_EXPECTED, s)
            @info "skipping $s (no reference): $(NO_REFERENCE_EXPECTED[s])"
        else
            @warn "skipping $s: reference file $(s)_YN.txt not found"
        end
    end
    isempty(files) && error("none of the $n_all instances under $dir has a reference set")

    @info "$(length(files)) $kind instances -> $outdir  ($(Dates.now()))"
    @info "  methods = $(methods), proj_diag R = $PROJ_DIAG_R"

    for (path, refpath) in files
        name = splitext(basename(path))[1]
        base, YN = load_reference(path, refpath; kind = kind, outdir = outdir)

        Klist = Ks === nothing ? collect(2:(base.p - 1)) :
                                 [k for k in Ks if 2 <= k <= base.p - 1]
        for K in Klist, m in methods
            R = m in R_INERT_METHODS ? 0 : PROJ_DIAG_R
            try
                run_one(base, name, m, K, R, YN; outdir = outdir,
                        time_limit_ms = time_limit_ms, verbose = verbose)
            catch err
                @error "run failed" name m K R exception = (err, catch_backtrace())
            end
        end
    end
    @info "done ($(Dates.now()))"
    return outdir
end

# ===========================================================================
# Command line
# ===========================================================================

const KINDS = Dict("mokp" => :mokp, "moap" => :moap, "ilp" => :moilp)
const USAGE = """
usage:  julia run.jl one   <mokp|moap|ilp> <instance.txt> <K> [method] [reference_YN.txt]
        julia run.jl sweep <mokp|moap|ilp> <data-dir> [outdir]"""

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) >= 3 && haskey(KINDS, ARGS[2]) || error(USAGE)
    kind = KINDS[ARGS[2]]
    if ARGS[1] == "one"
        length(ARGS) >= 4 || error(USAGE)
        run_example(kind, ARGS[3], parse(Int, ARGS[4]);
                    method = length(ARGS) >= 5 ? Symbol(ARGS[5]) : :dcos,
                    ypath  = length(ARGS) >= 6 ? ARGS[6] : nothing)
    elseif ARGS[1] == "sweep"
        outdir = length(ARGS) >= 4 ? ARGS[4] : "results_$(ARGS[2])"
        # Refuse up front to append into files written with a different schema.
        for (f, want) in (("runs.csv", RUNS_HEADER), ("certs.csv", CERTS_HEADER),
                          ("baseline.csv", BASE_HEADER))
            path = joinpath(outdir, f)
            isfile(path) || continue
            have = open(io -> eof(io) ? "" : strip(readline(io)), path)
            have == join(want, ",") ||
                error("$path was written with a different schema; use a fresh outdir")
        end
        @info "run.jl sweep" kind data = ARGS[3] outdir julia = VERSION
        run_experiments(ARGS[3]; kind = kind, outdir = outdir)
    else
        error(USAGE)
    end
end
