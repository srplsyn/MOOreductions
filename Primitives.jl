#=
Primitives.jl  --  solver-free building blocks shared by the other files.

Depends only on LinearAlgebra / Printf, so this file together with
GammaBuilders.jl can be loaded without JuMP or Gurobi.

--------------------------------------------------------------------------
CONVENTIONS
--------------------------------------------------------------------------
C (p x n) is the objective matrix in the ORIGINAL domain: profits for MOKP and
ILP, costs for MOAP.  One sign, `sigma = to_min_sense(base)` (Problems.jl),
fixes the sense:

        the problem is      min { sigma * C x  :  x in X }

with sigma = -1 when C is maximized and sigma = +1 when it is minimized.

  * GEOMETRY (cone projection, d_cos, SVD, objective similarities) runs on C,
    never on sigma*C.  Nonnegativity of C is NOT assumed anywhere: it holds on
    MOKP and MOAP and fails on ILP.
  * OPTIMIZATION is always a minimization of sigma*C.  x' is weakly better
    than x iff sigma*Cx' <= sigma*Cx, and the loss of x' relative to x in
    objective i is sigma*(c_i x' - c_i x).
  * RANGE is sign-free: range_X is a seminorm, so range_X(sigma*ctilde) = range_X(ctilde).
=#

using LinearAlgebra
using Printf

# ---------------------------------------------------------------------------
# Cone geometry
# ---------------------------------------------------------------------------

"""
    cone_project(c, A; tol = 1e-9) -> (λ, cbar, ctilde)

Euclidean projection of `c` onto `cone{rows of A}` by complete enumeration of
the faces of the cone.  The projection lies in the relative interior of some
face, and unconstrained least squares on that face returns it; the smallest
residual over the faces whose least-squares solution is nonnegative is
therefore the projection.  Exact, with cost 2^m least-squares solves for m
generators (m <= 16 is enforced).

Returns the multipliers `λ >= 0`, the redundant component `cbar = A'λ` (the
projection) and the essential component `ctilde = c - cbar` (the residual of the
projection).  They satisfy <a^k, ctilde> <= 0 for every generator and
<cbar, ctilde> = 0.
"""
function cone_project(c::AbstractVector{<:Real}, A::AbstractMatrix{<:Real}; tol::Float64 = 1e-9)
    m = size(A, 1)
    m <= 16 || error("cone_project enumerates 2^m faces; m = $m is too large")
    M = Matrix{Float64}(A')                      # n x m, columns are generators
    cv = Vector{Float64}(c)
    best_r2 = Inf
    best_λ = zeros(m)
    for mask in 0:(2^m - 1)
        idx = [j for j in 1:m if (mask >> (j - 1)) & 1 == 1]
        λ = zeros(m)
        if !isempty(idx)
            sol = M[:, idx] \ cv
            any(sol .< -tol) && continue
            λ[idx] = max.(sol, 0.0)
        end
        r = cv - M * λ
        r2 = dot(r, r)
        if r2 < best_r2 - 1e-12
            best_r2 = r2
            best_λ = λ
        end
    end
    cbar = M * best_λ
    return best_λ, cbar, cv - cbar
end

"""
    d_cos(c, cbar) = 1 - ||cbar|| / ||c||

Distance to redundancy of `c` with respect to a cone, given its projection
`cbar` onto that cone.  Invariant to positive rescaling of `c` and of every cone
generator.
"""
d_cos(c::AbstractVector, cbar::AbstractVector) = 1.0 - norm(cbar) / norm(c)

# ---------------------------------------------------------------------------
# Coverage of Y_N by the reduced image
# ---------------------------------------------------------------------------

"""
    point_key(y; label = "point") -> NTuple{p,Int}

Hashable key identifying an objective vector, for exact set membership in
`coverage_core` below and for writing the reduced images.

Every objective value here is an integer: `C`, `x` and `Gamma` are integral
(see `assert_integral_objective`), and the reference files store integers.  A
non-integer coordinate therefore signals a fault upstream, and is reported as a
hard error rather than rounded.  `label` names the offending set in the error message.

The key is built from `Int`s rather than `Float64`s because a `Set` compares
keys with `isequal`, which distinguishes `-0.0` from `0.0`; a reference file
read with a -1 multiplier stores 0 as `-0.0`.
"""
function point_key(y::AbstractVector{<:Real}; label::AbstractString = "point")
    r = round.(y)
    if !all(y .== r)
        bad = [j for j in eachindex(y) if y[j] != r[j]]
        error("""
            non-integer values in $label: coordinate(s) $(bad) hold
            $([y[j] for j in bad]), in the point $(collect(y)).
            All objective values here are integral by construction, so this is a
            fault upstream, not a rounding question -- see `point_key` in
            Primitives.jl.""")
    end
    return Tuple(Int.(r))
end

"""
    zero_range_objectives(YN) -> Vector{Int}

Objectives whose range over Y_N (p x |Y_N|) is zero.  This should not occur on
a meaningful instance; every range-normalized measure is reported as NaN when
it does, and the run is flagged.
"""
zero_range_objectives(YN::AbstractMatrix{<:Real}) =
    [i for i in 1:size(YN, 1) if maximum(YN[i, :]) == minimum(YN[i, :])]

"""
    coverage_core(CR, CE)

Directed Hausdorff (Chebyshev) distance from the exact nondominated set to the
image of the reduced representative set.  `CR` (p x |R|) is the image
`{C x : x in R}` and `CE` (p x |Y_N|) is Y_N, both in the original domain.

Returned fields:

  `hausdorff`       max over y in Y_N of max_i |y_i - y'_i|, raw units, where
                    y' is the representative nearest to y in the
                    range-normalized Chebyshev distance.
  `hausdorff_norm`  the same with coordinate i divided by its range over Y_N.
                    Bounded by 1 whenever every representative lies in Y_N.
  `cov_per_obj`     for each i, the largest |y_i - y'_i| / range_i under that
                    same nearest-representative assignment.
  `n_weakly_nd`     representatives whose image is not a point of Y_N (weakly
                    nondominated but dominated).  Possible only when Gamma has a
                    zero column.

If some objective has zero range over Y_N, the normalization is undefined, and
`hausdorff`, `hausdorff_norm` and `cov_per_obj` are all NaN (`hausdorff` is
evaluated at the normalized-nearest representative, so it is undefined too).
"""
function coverage_core(CR::AbstractMatrix{<:Real}, CE::AbstractMatrix{<:Real})
    p = size(CE, 1)
    (size(CR, 2) == 0 || size(CE, 2) == 0) &&
        return (hausdorff = NaN, hausdorff_norm = NaN, cov_per_obj = fill(NaN, p),
                n_weakly_nd = -1)

    size(CR, 1) == p || error("CR has $(size(CR, 1)) rows, CE has $p")
    nE, nR = size(CE, 2), size(CR, 2)

    YN = Set(point_key(CE[:, e]; label = "Y_N") for e in 1:nE)
    n_weak = count(s -> !(point_key(CR[:, s]; label = "the reduced image") in YN), 1:nR)

    rng = [maximum(CE[i, :]) - minimum(CE[i, :]) for i in 1:p]
    any(rng .<= 0) &&
        return (hausdorff = NaN, hausdorff_norm = NaN, cov_per_obj = fill(NaN, p),
                n_weakly_nd = n_weak)

    haus_raw = 0.0
    haus_norm = 0.0
    cov = zeros(p)

    @inbounds for e in 1:nE
        best_norm = Inf
        best_raw_at = 0.0
        arg = 0
        for s in 1:nR
            dn = 0.0
            dr = 0.0
            for i in 1:p
                d = abs(CE[i, e] - CR[i, s])
                dr = max(dr, d)
                dn = max(dn, d / rng[i])
            end
            if dn < best_norm
                best_norm = dn
                best_raw_at = dr
                arg = s
            end
        end
        haus_norm = max(haus_norm, best_norm)
        haus_raw = max(haus_raw, best_raw_at)
        for i in 1:p
            cov[i] = max(cov[i], abs(CE[i, e] - CR[i, arg]) / rng[i])
        end
    end

    return (hausdorff = haus_raw, hausdorff_norm = haus_norm, cov_per_obj = cov,
            n_weakly_nd = n_weak)
end

# ---------------------------------------------------------------------------
# CSV helpers (no external dependency)
# ---------------------------------------------------------------------------

csv_field(x::AbstractFloat) = isfinite(x) ? @sprintf("%.10g", x) : (isnan(x) ? "NaN" : string(x))
csv_field(x::Integer) = string(x)
csv_field(x::Bool) = x ? "true" : "false"
csv_field(::Nothing) = ""
csv_field(::Missing) = ""
csv_field(x) = replace(string(x), "," => ";")

"""
    append_row(path, header, row)

Append one row to a CSV file, writing the header first if the file does not
exist.  If it does exist, its header must equal `header`; otherwise appending
would shift every column, and the call fails.
"""
function append_row(path::AbstractString, header::Vector{String}, row::Vector)
    length(header) == length(row) ||
        error("header has $(length(header)) fields but the row has $(length(row))")
    isnew = !isfile(path)
    if !isnew
        existing = open(path) do io
            eof(io) ? "" : strip(readline(io))
        end
        want = join(header, ",")
        existing == want || existing == "" ||
            error("""
            $(basename(path)) was written with a different schema
            ($(length(split(existing, ","))) columns on disk, $(length(header)) expected).
            Write to a fresh output directory.""")
    end
    open(path, "a") do io
        isnew && println(io, join(header, ","))
        println(io, join(map(csv_field, row), ","))
    end
    return path
end

"Serialize an integer matrix as \"a b c;d e f\" (no commas, so CSV-safe)."
matrix_to_string(M::AbstractMatrix) =
    join([join([string(Int(round(M[k, j]))) for j in 1:size(M, 2)], " ")
          for k in 1:size(M, 1)], ";")

"Inverse of `matrix_to_string`."
function string_to_matrix(s::AbstractString)
    rows = split(strip(s), ";")
    return reduce(vcat, [reshape(parse.(Float64, split(strip(r))), 1, :) for r in rows])
end
