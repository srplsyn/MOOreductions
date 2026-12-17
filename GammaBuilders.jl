#=
GammaBuilders.jl  --  the four ways of building Gamma (K x p, nonnegative,
integer) used in the experiments.

    :dcos          iterative distance-to-redundancy elimination (Elimination)
    :cluster       clustering on cosine similarity (CCg)
    :cluster_corr  clustering on correlation (CCs)
    :proj_diag     leverage-selected rows of the rank-K projector U_K U_K',
                   multiplicatively quantized at resolution R (Csvd)

Every builder returns `(Γ, info)`, where `info` is a NamedTuple of
method-specific diagnostics.  The first three methods emit 0/1 rows and are
therefore independent of R; only `:proj_diag` is quantized.

Gamma is nonnegative and INTEGER, so G = Gamma*C is integral whenever C is,
which keeps exact MIP tolerances sound for the reduced problem.  G itself is
never rounded.  

Requires Primitives.jl (cone_project, d_cos).  `validated_gamma`, defined here,
is called by `ReducedMOProblem` in ReductionCore.jl.
=#

using LinearAlgebra
using Statistics

const GAMMA_METHODS = (:dcos, :cluster, :cluster_corr, :proj_diag)

"Methods whose Γ is 0/1 by construction and hence independent of R."
const R_INERT_METHODS = (:dcos, :cluster, :cluster_corr)

# ---------------------------------------------------------------------------
# dcos -- iterative distance to redundancy, pure selection
# ---------------------------------------------------------------------------

"""
    gamma_dcos(C, K) -> (Γ, info)

Backward elimination on d_cos.  At each stage every still-active objective q is
projected onto the cone of the other still-active objectives, and the one with
the smallest d_cos (the most nearly redundant) is dropped; ties go to the lowest
index.  Repeat until K objectives remain.

Γ is a selection matrix (rows in ascending index order), so G is a submatrix of
C and every dropped objective is a zero column of Γ.  The stagewise d_cos values
are returned for the trace only; certificates are computed once, against the
final G.
"""
function gamma_dcos(C::AbstractMatrix{<:Real}, K::Int)
    p = size(C, 1)
    1 <= K < p || error("need 1 <= K < p; got K = $K, p = $p")
    S = collect(1:p)
    dropped = Int[]
    trace = Float64[]
    while length(S) > K
        best_q = 0
        best_d = Inf
        for q in S
            others = [j for j in S if j != q]
            _, cbar, _ = cone_project(C[q, :], C[others, :])
            d = d_cos(C[q, :], cbar)
            if d < best_d - 1e-15
                best_d = d
                best_q = q
            end
        end
        push!(dropped, best_q)
        push!(trace, best_d)
        deleteat!(S, findfirst(==(best_q), S))
    end
    sort!(S)
    Γ = zeros(K, p)
    for (k, j) in enumerate(S)
        Γ[k, j] = 1.0
    end
    return Γ, (method = :dcos, retained = S, dropped = dropped, dcos_trace = trace)
end

# ---------------------------------------------------------------------------
# Similarities between objectives
# ---------------------------------------------------------------------------

"Rows of C normalized to unit 2-norm.  Returns `(Cn, norms)`."
function unit_rows(C::AbstractMatrix{<:Real})
    nrm = [norm(C[i, :]) for i in 1:size(C, 1)]
    all(nrm .> 0) || error("C has a zero row")
    return C ./ nrm, nrm
end

"""
    pairwise_similarity(C; center = false) -> (S, Cn, nrm)

Similarities between the objective rows after normalization to unit 2-norm:
`S[i,j] = <c^i/||c^i||, c^j/||c^j||>`, the cosine similarity (`center = false`)
or the Pearson correlation (`center = true`: each row is centred to zero mean
before normalizing).  `S` is symmetric with a unit diagonal and entries in
[-1, 1].

Returns S, the normalized rows and the row norms taken before normalization.  A
zero row (or a constant row, when centring) is an error.
"""
function pairwise_similarity(C::AbstractMatrix{<:Real}; center::Bool = false)
    B = center ? C .- mean(C, dims = 2) : C
    p = size(B, 1)
    for i in 1:p
        norm(B[i, :]) > 0 || error(center ?
            "objective $i is constant, so centring makes it the zero row" :
            "objective $i is the zero row")
    end
    Cn, nrm = unit_rows(B)
    S = zeros(p, p)
    for i in 1:p
        S[i, i] = 1.0
        for j in (i + 1):p
            v = dot(Cn[i, :], Cn[j, :])
            S[i, j] = v
            S[j, i] = v
        end
    end
    return S, Cn, nrm
end

# ---------------------------------------------------------------------------
# cluster / cluster_corr -- farthest-first seeding, one-pass assignment
# ---------------------------------------------------------------------------

"""
    gamma_cluster(C, K; similarity = :cosine) -> (Γ, info)

Partition the objectives into K clusters and aggregate each cluster by summing
its (raw) rows, so Γ is a 0/1 partition matrix with no zero column.

`similarity` selects the pairwise similarity (see `pairwise_similarity`):
`:cosine` on the raw rows, or `:correlation` on the row-centred rows.

  Seeding     the two LEAST SIMILAR objectives (ties: lowest index pair), then
              repeatedly the objective whose most similar seed is least similar
              (farthest-first; ties: lowest index).
  Assignment  one pass: each non-seed objective joins its most similar seed.
              Centres stay at the seeds, so the result is deterministic and
              order-independent.
"""
function gamma_cluster(C::AbstractMatrix{<:Real}, K::Int; similarity::Symbol = :cosine)
    p = size(C, 1)
    2 <= K < p || error("need 2 <= K < p; got K = $K, p = $p")
    similarity in (:cosine, :correlation) ||
        error("similarity must be :cosine or :correlation; got $similarity")
    S, _, _ = pairwise_similarity(C; center = similarity === :correlation)

    bests = Inf
    seeds = Int[]
    for i in 1:p, j in (i + 1):p
        if S[i, j] < bests - 1e-15
            bests = S[i, j]
            seeds = [i, j]
        end
    end

    while length(seeds) < K
        cand = 0
        score = Inf
        for i in 1:p
            i in seeds && continue
            # farthest-first: the candidate whose MOST similar seed is least
            # similar.  The max is over the seeds alone; a minimum over the pair
            # (i, t) would be a different rule.
            s = maximum(S[i, t] for t in seeds)
            if s < score - 1e-15
                score = s
                cand = i
            end
        end
        cand == 0 && error("seeding failed to find a further candidate")
        push!(seeds, cand)
    end

    assign = fill(0, p)
    for (k, s) in enumerate(seeds)
        assign[s] = k
    end
    for i in 1:p
        assign[i] == 0 || continue
        assign[i] = argmax([S[i, s] for s in seeds])     # most similar SEED
    end

    Γ = zeros(K, p)
    for k in 1:K
        Γ[k, findall(assign .== k)] .= 1.0
    end
    method = similarity === :correlation ? :cluster_corr : :cluster
    return Γ, (method = method, seeds = seeds, assign = assign)
end

# ---------------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------------

"""
    quantize(v, R) -> Vector{Float64}

Multiplicative quantization to integer weights in {0, ..., R}:

    q_i = round(R * v⁺_i / max_j v⁺_j),      v⁺ = max(v, 0)

Negative entries are clipped to zero; rounding is half-to-even.  The quantized
row IS the Gamma row used downstream.
An identically non-positive `v` is an error, since an all-zero Gamma row is
inadmissible.
"""
function quantize(v::AbstractVector{<:Real}, R::Int)
    R >= 1 || error("R must be at least 1")
    vp = max.(Vector{Float64}(v), 0.0)
    m = maximum(vp)
    m > 0 || error("cannot quantize a weight vector with no positive entry")
    return Float64.(round.(Int, R .* (vp ./ m)))
end

# ---------------------------------------------------------------------------
# proj_diag -- rows of the rank-K projector, selected by leverage score
# ---------------------------------------------------------------------------

"""
    gamma_proj(C, K; R = 10) -> (Γ, info)

Let `C = U Σ V'` and `H = U_K U_K'`, the orthogonal projector onto the span of
the leading K left singular vectors.  H is symmetric, so row i of H used as a Γ
row builds row i of `H C`, the best rank-K approximation of objective i.

Selection: the K objectives with the largest leverage scores
`H[i,i] = sum_{k<=K} U[i,k]^2` (ties: lowest index), emitted in ascending index
order.  Each selected row of H is quantized with `quantize(row, R)`, which clips
its negative entries to zero; the number clipped is reported as `clipped`.
H is invariant to sign flips of the singular vectors, so no orientation is
needed.
"""
function gamma_proj(C::AbstractMatrix{<:Real}, K::Int; R::Int = 10)
    p = size(C, 1)
    1 <= K < p || error("need 1 <= K < p; got K = $K, p = $p")
    F = svd(Matrix{Float64}(C))
    UK = Matrix{Float64}(F.U)[:, 1:K]
    H = UK * UK'
    lev = [H[i, i] for i in 1:p]
    sel = sort(sort(1:p, by = i -> (-lev[i], i))[1:K])

    Γ = zeros(K, p)
    clipped = 0
    for (k, i) in enumerate(sel)
        row = Vector{Float64}(H[i, :])
        clipped += count(<(0.0), row)
        Γ[k, :] = quantize(row, R)
    end
    return Γ, (method = :proj_diag, R = R, selected = sel, leverage = lev,
               singular_values = Vector{Float64}(F.S), clipped = clipped)
end

# ---------------------------------------------------------------------------
# Admissibility and diagnostics of Γ
# ---------------------------------------------------------------------------

"""
    validated_gamma(Γ, p) -> Matrix{Float64}

Validate Γ as an aggregation matrix for a p-objective problem: p columns, at
least one row, nonnegative, integer-valued, no all-zero row.
"""
function validated_gamma(Γ::AbstractMatrix{<:Real}, p::Int)
    size(Γ, 2) == p ||
        error("Γ has $(size(Γ, 2)) columns but the instance has $p objectives")
    size(Γ, 1) >= 1 || error("Γ must have at least one row")
    Γf = Matrix{Float64}(Γ)
    all(Γf .>= 0) || error("Γ must be nonnegative")
    all(Γf .== round.(Γf)) || error("Γ must be integer-valued")
    any(iszero, sum(Γf, dims = 2)) && error("Γ has an all-zero row")
    return Γf
end

"Objectives given zero weight in every aggregate row, i.e. dropped objectives."
zero_columns(Γ::AbstractMatrix) = findall(vec(sum(Γ, dims = 1)) .== 0)

"Number of rows of Γ that duplicate an earlier row."
function duplicate_rows(Γ::AbstractMatrix)
    seen = Set{Vector{Float64}}()
    dup = 0
    for k in 1:size(Γ, 1)
        row = Vector{Float64}(Γ[k, :])
        if row in seen
            dup += 1
        else
            push!(seen, row)
        end
    end
    return dup
end

# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

"""
    build_gamma(method, C, K; R = 10) -> (Γ, info)

`method` is one of `GAMMA_METHODS`.  `R` reaches only `:proj_diag`.
"""
function build_gamma(method::Symbol, C::AbstractMatrix{<:Real}, K::Int; R::Int = 10)
    method === :dcos && return gamma_dcos(C, K)
    method === :cluster && return gamma_cluster(C, K; similarity = :cosine)
    method === :cluster_corr && return gamma_cluster(C, K; similarity = :correlation)
    method === :proj_diag && return gamma_proj(C, K; R = R)
    error("unknown method $method; expected one of $(GAMMA_METHODS)")
end
