# Autotune: repeated finalist selection

Autotune selects one immutable plan for a stated objective. `training` means a
complete forward+backward, including native recomputation. It does not minimize
prefill separately. A benchmark that reuses this plan for prefill/decode must
keep that distinction in its report. The benchmark also supports an explicit
`--autotune-objective` to isolate the objective.

## Two-stage measurement

1. Discover at most `max_candidates` distinct plans using accuracy/capacity
   validation and timed samples. Defaults are now warmup=3 and repeats=7.
2. Revisit up to four finalists, retaining the first qualified control when
   possible. The discovery winner does not automatically win confirmation.
   Every visit creates isolated inputs/session and repeats accuracy/capacity
   checks before timing the same objective.
3. Measure finalists in cyclic Latin order. The requested four rounds are
   rounded up to complete cycles: four finalists need four rounds; three need
   six. Every candidate occupies each measurement position equally often.
   Each visit defaults to three warmups and seven timed samples.
4. Select using only the fresh confirmation rounds. Record per-round host/event
   medians, MAD, quartiles, extrema, raw samples and visit order. A candidate
   replaces the incumbent only when its paired median latency ratio improves
   by more than 2% and at least 75% of paired rounds meet the 2% effect.
   Near ties retain the incumbent. These are engineering stability rules, not
   statistical confidence intervals or proof of the globally fastest plan.

A failed fresh numerical/capacity check permanently removes that finalist.
If no finalist survives, autotune fails; it never returns a formerly fast plan
using stale accuracy results. Device-side faults stop the search immediately.
Unrelated background GPU work, clock changes and nonrepresentative inputs can
still affect the result; repeated fixed-plan measurements remain necessary.

The shortlist is bounded and the exploration search remains greedy. A candidate
excluded during discovery cannot be recovered by finalist confirmation. More
samples improve robustness but cannot guarantee a global optimum.

## Controls and bounds

```text
--autotune-warmup 3
--autotune-repeats 7
--autotune-finalists 4
--autotune-finalist-rounds 4
--autotune-finalist-repeats 7
--autotune-min-improvement 0.02
```

API names are `warmup`, `repeats`, `finalist_count`, `finalist_rounds`,
`finalist_repeats`, and `min_improvement`. Explicit values are recorded rather
than silently raised. Finalist count is bounded to 2–8, rounds to 2–32, samples
per visit to 1–100. The report includes conservative limits on evaluations,
timed objective calls and warmups. Reference preparation is separately reported
and excluded from these measurement-call bounds. No packages are installed.

Cache schema 6 includes all stability settings, measurement settings and the
selected objective. A cache hit still revalidates current-input accuracy and
capacity, but reuses the prior selected plan without retiming it. The report
sets `selected_host_ms_median=null`, explicitly labels cache reuse, and retains
prior selection evidence; it does not claim a fresh speed measurement. To repeat
the search, run a fresh process without a persistent cache or select a new
cache file. Cached decisions are not proof that hardware conditions are stable.

Strict and original `fla_comparable` pointwise policies remain available.
The separate `fla_distribution` policy is explicitly named in plans/reports
and requires official FLA references; changing policy invalidates cached plans.
All rejected strict and selected-policy diagnostics remain visible. Autotune
never changes its accuracy policy or its tolerances to obtain a winner.

## Local validation

`PYTHONDONTWRITEBYTECODE=1 python3 tests/check_autotune.py` exercises noisy
exploration, balanced order, near ties, paired wins, fresh accuracy/capacity
failures, invalid timing, device errors, bounds and cache identity using a
standard-library runner. It does not measure GPU performance or CUDA numerical
behavior. Real-GPU confirmation must use the recorded objective and fixed plans.
