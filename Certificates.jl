#=
Certificates.jl  --  error certificates, realized error and coverage for a
given Gamma.

For each original objective i, c_i = cbar_i + ctilde_i, where the redundant
component cbar^i is the projection of c_i onto cone{rows of G} (G = Gamma C) and
the essential component ctilde_i = c_i - cbar_i is the residual of that
projection.  sigma * ctilde_i is its min-convention form.
With R the representative set returned by the exact reduced solve:

  eps_i        = range_X(ctilde_i)                                          a priori
  epsbar_i     = max_{x' in R} sigma ctilde_i'x' - min_{x in X} sigma ctilde_i'x  a posteriori

and   eps_bar <= eps   holds per objective by construction (R is a subset of
X).  The realized error, computed from the exact Y_N, is in `realized_errors`.

eps_bar uses the complete representative set; when the reduced solve is
truncated, it is reported as NaN.

Requires Primitives.jl and ReductionCore.jl.
=#

using LinearAlgebra

# ---------------------------------------------------------------------------
# The certificate ladder
# ---------------------------------------------------------------------------

"""
    certificates(base, Γ, Xrep; reduced_complete = true) -> Vector{NamedTuple}

`Xrep` is the representative set of the reduced problem (decision vectors, one
per reduced nondominated point).

Returns one NamedTuple per original objective i with fields
`i, lambda, norm_ctilde, d_cos, delta, range_c, eps, eps_bar`, where
`norm_ctilde = ||ctilde_i||`, `d_cos = 1 - ||cbar_i||/||c_i||` and
`delta = 1 - range_X(cbar)/range_X(c_i)`.
"""
function certificates(base::AbstractMOProblem, Γ::Matrix{Float64},
                      Xrep::Vector{Vector{Float64}};
                      reduced_complete::Bool = true)
    C, p = objective_matrix(base), base.p
    σ = to_min_sense(base)
    rsolver = build_range_solver(base)
    G = Γ * C

    isempty(Xrep) && error("the representative set is empty")
    XR = reduce(hcat, Xrep)                                  # n x |R|

    out = Vector{Any}()
    for i in 1:p
        ci = Vector{Float64}(C[i, :])
        λ, cbar, ctilde = cone_project(ci, G)

        rng_c = range_over(rsolver, ci)
        δ = 1.0 - range_over(rsolver, cbar) / rng_c
        ε = range_over(rsolver, ctilde)

        σctilde = σ .* ctilde                                # min-convention essential component
        maxR = maximum(vec(σctilde' * XR))
        εbar = reduced_complete ? maxR - min_over(rsolver, σctilde) : NaN

        push!(out, (i = i, lambda = λ, norm_ctilde = norm(ctilde), d_cos = d_cos(ci, cbar),
                    delta = δ, range_c = rng_c, eps = ε, eps_bar = εbar))
    end
    return out
end

# ---------------------------------------------------------------------------
# Realized error
# ---------------------------------------------------------------------------

"""
    realized_errors(base, Xrep, YN)

Realized error of the representative set `Xrep` with respect to the exact
nondominated set `YN` (p x |Y_N|, original domain).  With y' = Cx' ranging over
the images of all representatives and the loss in objective i
`l_i(y', y) = sigma*(y'_i - y_i)` (positive = worse):

  `eps_real[i]`  max over y in Y_N of  min over y' of  l_i(y', y),
                 the minimum taken separately for each objective.  Not clipped
                 at 0: the point of Y_N attaining the individual optimum of
                 objective i gives a nonnegative inner minimum, since every
                 representative is feasible, so eps_real[i] >= 0 for a correct
                 Y_N.  A negative value means Y_N misses that optimum (incomplete
                 reference set, or a wrong sign); `ideal_missing` lists such i.
  `I_plus`       max over y in Y_N of  min over y' of  max_i l_i(y', y),
                 the additive epsilon indicator of the reduced image with
                 respect to Y_N (one representative serves all objectives).
  `I_plus_norm`  the same with l_i divided by range_i, the range of objective i
                 over Y_N, as in `hausdorff_norm` (NaN if any range_i is 0).
  `range_ratio[i]`  range of objective i over the representatives' images
                 divided by its range over Y_N (NaN if the latter is 0).
  `ideal_missing`  objectives i with eps_real[i] < 0.
  `n_dominated_YN`  points y of Y_N for which min over y' of max_i l_i(y', y)
                 is negative, i.e. some representative strictly dominates y.

For a correct Y_N the inner minimum is 0 when y is the image of a
representative and positive otherwise, so I_plus >= 0 without clipping.  A
negative value means Y_N contains a dominated point or a sign (sigma, or the
reference-file multiplier) is wrong; `n_dominated_YN > 0` reports it.
"""
function realized_errors(base::AbstractMOProblem, Xrep::Vector{Vector{Float64}},
                         YN::AbstractMatrix{<:Real})
    C, p = objective_matrix(base), base.p
    σ = to_min_sense(base)
    (isempty(Xrep) || size(YN, 2) == 0) &&
        return (eps_real = fill(NaN, p), I_plus = NaN, I_plus_norm = NaN,
                range_ratio = fill(NaN, p), ideal_missing = Int[], n_dominated_YN = -1)

    CR = C * reduce(hcat, Xrep)                        # p x |R|
    CE = Matrix{Float64}(YN)                           # p x |Y_N|
    nR, nE = size(CR, 2), size(CE, 2)
    rngN = [maximum(CE[i, :]) - minimum(CE[i, :]) for i in 1:p]
    rngR = [maximum(CR[i, :]) - minimum(CR[i, :]) for i in 1:p]
    range_ratio = [rngN[i] > 0 ? rngR[i] / rngN[i] : NaN for i in 1:p]
    # A zero range leaves the normalized indicator undefined.  The loop then
    # divides by 0 (a Float64 gives ±Inf or NaN, no error) and I_plus_norm is set
    # to NaN after it.  Flagged by the caller; see zero_range_objectives.
    degenerate = any(rngN .<= 0)

    # Every loss d below is an integer -- C by `assert_integral_objective`, x as
    # rounded by `restrict_tamby`, Y_N by `point_key` in `coverage_core` -- so the
    # sign tests `< 0` need no tolerance.
    eps_real = fill(-Inf, p)
    I_plus = -Inf
    I_plus_norm = -Inf
    n_dominated_YN = 0
    @inbounds for e in 1:nE
        best_per_obj = fill(Inf, p)
        best_ind = Inf
        best_ind_norm = Inf
        for s in 1:nR
            worst = -Inf
            worst_norm = -Inf
            for i in 1:p
                d = σ * (CR[i, s] - CE[i, e])
                d > worst && (worst = d)
                d / rngN[i] > worst_norm && (worst_norm = d / rngN[i])
                d < best_per_obj[i] && (best_per_obj[i] = d)
            end
            worst < best_ind && (best_ind = worst)
            worst_norm < best_ind_norm && (best_ind_norm = worst_norm)
        end
        I_plus = max(I_plus, best_ind)
        I_plus_norm = max(I_plus_norm, best_ind_norm)
        best_ind < 0 && (n_dominated_YN += 1)
        for i in 1:p
            eps_real[i] = max(eps_real[i], best_per_obj[i])
        end
    end
    degenerate && (I_plus_norm = NaN)
    ideal_missing = [i for i in 1:p if eps_real[i] < 0]
    return (eps_real = eps_real, I_plus = I_plus, I_plus_norm = I_plus_norm,
            range_ratio = range_ratio, ideal_missing = ideal_missing,
            n_dominated_YN = n_dominated_YN)
end

# ---------------------------------------------------------------------------
# Image of the representative set, coverage, and the ladder check
# ---------------------------------------------------------------------------

"""
    reduced_image(base, Xrep) -> (Y_image, n_before_filter)

The images `{C x : x in Xrep}` in the original domain, filtered to their own
nondominated subset.  Representatives are weakly efficient only, so the filter
can remove points; this happens only when Γ has a zero column.
"""
function reduced_image(base::AbstractMOProblem, Xrep::Vector{Vector{Float64}})
    C = objective_matrix(base)
    σ = to_min_sense(base)
    Y = [C * x for x in Xrep]
    keep = trues(length(Y))
    for a in eachindex(Y)
        keep[a] || continue
        for b in eachindex(Y)
            a == b && continue
            if all(σ .* Y[b] .<= σ .* Y[a]) && any(σ .* Y[b] .< σ .* Y[a])
                keep[a] = false
                break
            end
        end
    end
    return Y[keep], length(Y)
end

"Coverage of Y_N by the image of `Xrep`; see `coverage_core`."
coverage_metrics(base::AbstractMOProblem, Xrep::Vector{Vector{Float64}},
                 YN::AbstractMatrix{<:Real}) =
    coverage_core(objective_matrix(base) * reduce(hcat, Xrep), YN)

"""
    ladder_ok(certs; tol = 1e-6) -> (ok, violations)

Check `eps_bar <= eps` per objective, with `tol` relative to eps.  The
inequality holds by construction, so a violation indicates a numerical or
coding error.  NaN entries are skipped.
"""
function ladder_ok(certs; tol::Float64 = 1e-6)
    bad = String[]
    for c in certs
        scale = max(1.0, abs(c.eps))
        isnan(c.eps_bar) ||
            c.eps_bar <= c.eps + tol * scale ||
            push!(bad, "i=$(c.i): eps_bar $(c.eps_bar) > eps $(c.eps)")
    end
    return (isempty(bad), bad)
end
