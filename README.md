# MOOreductions
Algorithms to reduce the number of objective functions in a MOO problem 

Julia code for reducing a multi-objective integer program with p objectives to
one with K < p aggregated objectives, solving the reduced problem exactly, and
measuring what the reduction costs:

    (P)    min { σ C x : x ∈ X }          C ∈ Z^{p×n}
    (P_Γ)  min { σ Γ C x : x ∈ X }        Γ ∈ Z_{≥0}^{K×p}

Given an instance and an aggregation matrix Γ (built by one of four methods, or
supplied by you), the code

1. solves (P_Γ) exactly with the Tamby–Vanderpooten *restrict* algorithm
   (distributed separately, see *Requirements*), which
   returns one feasible solution per nondominated point of (P_Γ) — the
   *representative set* 𝓡;
2. computes, for every original objective i, an a priori bound ε_i and an
   a posteriori bound ε̄_i on the loss in that objective;
3. measures the realized errors against the exact nondominated set Y_N of (P):
   the per-objective error ε^real_i, the additive ε-indicator, the coverage
   error, and the cardinality and range ratios.

**The realized errors need the exact nondominated set Y_N of each instance**,
supplied as a reference file (`<instance>_YN.txt`, see *Input formats*). The code
does not compute Y_N; it can be obtained with any exact method, for instance
the solver `restrict_tamby` used here (see *Requirements*) applied to the
original instance. The bounds ε and ε̄ need no Y_N.

## Requirements

* Julia 1.10 or later.
* [JuMP](https://jump.dev) (the experiments used JuMP 1.29.3), [Gurobi.jl](https://github.com/jump-dev/Gurobi.jl)
  with a licensed Gurobi installation (the experiments used Gurobi 13.0.0), and
  CPUTime. LinearAlgebra, Statistics, Printf and Dates come with Julia.

```
julia -e 'using Pkg; Pkg.add(["JuMP", "Gurobi", "CPUTime"])'
```

* **The exact solver**, `TambyVanderpootenRestrict.jl`, a Julia implementation of
  the *restrict* algorithm of Tamby and Vanderpooten (2021), is distributed
  separately at <https://github.com/MOOsolvers/TV2021integer_exact>. Download
  `TambyVanderpootenRestrict.jl` from there and put it in the same folder as
  the files below; `run.jl` stops with a message if it is missing. (That
  repository also contains `Problems.jl`; it is the same file as the one here.)

Gurobi.jl needs a Gurobi licence; see its documentation for setting one up.
Every model is solved single-threaded with exact tolerances (see
`set_exact_tolerances!` in the solver).

## Files

| file | contents |
|---|---|
| `run.jl` | **the runner**: one reduction (`one`), or the experiment sweep of the paper (`sweep`) |
| `Problems.jl` | the three problem classes (knapsack, assignment, integer linear program) and the model builder |
| `ReductionCore.jl` | reading instances and reference sets, the reduced problem `ReducedMOProblem`, the range solver over X |
| `GammaBuilders.jl` | the four constructions of Γ (`build_gamma`) and the admissibility check of Γ |
| `Primitives.jl` | cone projection, distance to redundancy, coverage, CSV helpers (no solver needed) |
| `Certificates.jl` | the bounds ε and ε̄, the realized errors, the reduced image |
| `LICENSE` | MIT licence |

All files, together with the solver `TambyVanderpootenRestrict.jl` (see
*Requirements*), sit in one folder; `run.jl` loads the others from there. Run it as a
fresh Julia process each time.

## Quick start: one reduction

```
julia run.jl one <kind> <instance.txt> <K> [method] [reference_YN.txt]
```

for example

```
julia run.jl one mokp MOKP/MOKP_p-5_n-50_1.txt 3 proj_diag MOKP/MOKP_p-5_n-50_1_YN.txt
```

`<kind>` is `mokp`, `moap` or `ilp`; `method` is one of the four below
(default `dcos`). The script prints Γ, the size of the reduced nondominated
set and its solve time, then, per objective i, `range_X(c_i)`, ε_i and ε̄_i
(raw and divided by `range_X(c_i)`). With the reference file it also prints
ε^real_i, the range ratios, the cardinality ratio, the additive ε-indicator
(raw and normalized) and the normalized coverage error. Nothing is written to
disk.

## Constructions of Γ

| `method` | name in the paper | Γ |
|---|---|---|
| `dcos` | E | Iterative elimination: repeatedly drop the objective with the smallest distance to redundancy `d_cos = 1 − ‖c̄‖/‖c‖`, where `c̄` is its projection onto the cone of the remaining objectives, until K remain. Γ selects the K survivors (0/1). |
| `proj_diag` | Csvd | With `C = UΣVᵀ` and `H = U_K U_Kᵀ`, the K rows of `H` with the largest leverage scores `H_ii`, each quantized to integers in {0,…,R}: `round(R·v⁺/max v⁺)`, R = 10. |
| `cluster` | Cg | Clustering on the cosine similarity of the objective rows: farthest-first seeding, then each objective joins its most similar seed. Γ is the 0/1 partition matrix; each aggregate is the sum of its cluster's objectives. |
| `cluster_corr` | Cs | As `cluster`, with the correlation (rows centred before normalization). |

Ties are broken towards the lowest index, so every construction is
deterministic. The 0/1 methods do not use R and are recorded with `R = 0`.

**Your own Γ.** Any nonnegative integer K × p matrix with no all-zero row can be
used. In `run_example` in `run.jl`, replace the `build_gamma` line by, e.g.,

```julia
Γ = [1.0 1 0 0 0; 0 0 1 1 1]          # Float64 entries, integer values
```

## Bounds and realized errors

For each objective i, `c_i = c̄_i + c̃_i`, where `c̄_i = Gᵀλ^i` (λ^i ≥ 0) is the
projection of `c_i` onto the cone generated by the rows of `G = ΓC` and
`c̃_i` is the residual. With `range_X(v) = max_X vᵀx − min_X vᵀx` (solved
exactly by MIP) and 𝓡 the representative set:

| quantity | definition | needs |
|---|---|---|
| ε_i | `range_X(c̃_i)` | Γ and X only (a priori) |
| ε̄_i | `max_{x∈𝓡} σc̃_i·x − min_{x∈X} σc̃_i·x` ≤ ε_i | the reduced solve (a posteriori) |
| ε^real_i | `max_{y∈Y_N} min_{x∈𝓡} σ(c_i x − y_i)` | Y_N |
| I⁺ | `max_{y∈Y_N} min_{x∈𝓡} max_i σ(c_i x − y_i)`, the additive ε-indicator | Y_N |
| I⁺_norm | I⁺ with objective i divided by its range over Y_N | Y_N |
| coverage error | directed Chebyshev (Hausdorff) distance from Y_N to the reduced image, objective i divided by its range over Y_N | Y_N |
| range ratio_i | range of objective i over the reduced image / its range over Y_N | Y_N |
| cardinality ratio | number of nondominated images of 𝓡 / \|Y_N\| | Y_N |

A loss is positive when the representative is worse. In the paper, ε_i, ε̄_i
and ε^real_i are reported relative to `r_i = range_X(c_i)`.

## Reproducing the experiments

```
julia run.jl sweep <kind> <data-dir> [outdir]
```

`outdir` defaults to `results_<kind>`. A sweep runs every method for every
K = 2, …, p−1 on instances 1–10 of each family below that is found in
`<data-dir>`. Y_N is read from each instance's reference file; an instance
without one is skipped with a warning.

| `<kind>` | instance files | families in the paper |
|---|---|---|
| `mokp` | `MOKP_<family>_<i>.txt` | `p-5_n-50`, `p-6_n-30` |
| `moap` | `MOAP_<family>_<i>.txt` | `p-4_n-20` |
| `ilp` | `ILP_<family>_ins_<i>.txt` | `p-4_n-{30,40,50,60}_m-{15,20,25,30}`, `p-5_n-{20,30}_m-{10,15}` |

The reference set of an instance is the file of the same name with `_YN`
appended (e.g. `MOKP_p-5_n-50_1_YN.txt`). To run other families or a subset,
load the code in a fresh Julia session and call `run_experiments` with the
keywords `families`, `instances`, `Ks` and `methods` (see its docstring in
`run.jl`):

```julia
include("run.jl")          # loads everything; runs nothing
run_experiments("data/ILP"; kind = :moilp, outdir = "results_ilp_p5",
                families = ["p-5_n-30_m-15"], instances = 1:3, Ks = [3],
                methods = [:dcos, :proj_diag])
```

## Input formats

All values are integers (written as integers or as `1234.0`).

| class | X | file layout |
|---|---|---|
| knapsack (`mokp`), maximize | {x ∈ {0,1}ⁿ : wᵀx ≤ W} | p; n; W; p rows of n profits; one row of n weights |
| assignment (`moap`), minimize | n × n assignments | p; n; then p blocks of n rows of n costs (block k, row i: costs of agent i) |
| integer linear program (`ilp`), maximize | {x ∈ Z₊ⁿ : Ax ≤ b} | p; n; m; p rows of n objective coefficients; m rows of A; one row b |

Reference files `*_YN.txt` hold one nondominated point per line, values
separated by spaces. Knapsack and assignment files store the objective values
themselves (profits, costs); ILP files store their negatives `−c^i x`. The
readers in `ReductionCore.jl` apply the right sign.

**Adding a problem class.** Define a subtype of `AbstractMOProblem` with a field
`p` and the four methods `objective_matrix`, `to_min_sense` (−1 to maximize,
+1 to minimize), `num_decision_vars` and `add_feasible_set!(model, problem)`,
following the classes in `Problems.jl`. The solver, the Γ builders and the
certificates then work unchanged. `C` must be integral.

## Output of a sweep

Rows are appended, so an interrupted sweep loses nothing; use a fresh `outdir`
for a new experiment.

`baseline.csv`, one row per instance: `instance, p, n, n_nd` (\|Y_N\|).

`runs.csv`, one row per instance, K and method:

| column | meaning |
|---|---|
| `R`, `gamma` | quantization resolution (0 if unused); Γ, rows separated by `;` |
| `zero_cols`, `dup_rows` | objectives with zero weight in Γ; duplicated rows of Γ |
| `n_nd_reduced` | nondominated points of (P_Γ) |
| `n_image`, `n_nd_full`, `card_ratio` | nondominated images of 𝓡; \|Y_N\|; their ratio |
| `t_gamma`, `t_solve`, `t_cert` | wall-clock seconds to build Γ, solve (P_Γ), compute the bounds and errors |
| `cpu_solve`, `iters_reduced` | CPU seconds and iterations of the solve of (P_Γ) |
| `max_eps`, `max_eps_bar`, `max_eps_real` | maxima of ε_i, ε̄_i, ε^real_i over i |
| `I_plus`, `I_plus_norm` | additive ε-indicator, raw and normalized |
| `mean_range_ratio` | mean range ratio over the p objectives |
| `hausdorff`, `hausdorff_norm` | coverage error, raw and normalized |
| `n_weakly_nd` | representatives whose image is not in Y_N |
| `notes` | flags (see below) |

`certs.csv`, one row per objective i of a run: `norm_ctilde` (‖c̃^i‖),
`d_cos`, `delta` (`1 − range_X(c̄^i)/range_X(c^i)`), `range_c`
(`range_X(c^i)`), `eps`, `eps_bar`, `eps_real`, `cov_norm` (normalized coverage
error in objective i), `range_ratio`.

`reducedYNs/<instance>_K<K>_<method>.txt`, one file per run: the images `C x` of
the representatives, one point per line, as objective values (profits for
knapsack and ILP, costs for assignment; note that the ILP reference files store
the negatives). Every Y_N-based measure can be recomputed from these files.

**Flags in `notes`.** `reduced_solve_truncated` (a time limit stopped the
reduced solve; ε̄ is then NaN), `zero_cols=[…]`, `dup_rows=…`,
`weakly_nd=…`. The following indicate a faulty reference set or a sign error
and should not occur: `REP_DOMINATES_YN` (a representative dominates a point of
Y_N), `YN_MISSING_IDEAL=[i,…]` (Y_N misses the optimum of objective i),
`ZERO_RANGE_YN=[i,…]` (normalized measures are NaN), `LADDER_VIOLATION`
(ε̄_i > ε_i).

## Citation

If you use this code, please cite the paper:

> *(reference to be added)*

```bibtex
% (BibTeX entry to be added)
```
## Use of AI tools

This code was written with the assistance of Claude (Anthropic), working from the  authors' original implementations and specifications:  the implementation of the reduction methods, the error
bounds and the experiment pipeline, its refactoring, and this README. The methods
and the experimental design are the authors'. All code was reviewed by the authors
and checked against independent reference computations and against the exact
nondominated sets of the test instances.

## Licence

MIT; see `LICENSE`. The solver `TambyVanderpootenRestrict.jl`, which is not part
of this repository, has its own licence in its repository.
