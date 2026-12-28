# Reordering Feature Queries Under Individual Cost Caps and Cumulative Release Budgets

R9 replication archive. Yuda Irawan, Refni Wahyuni, Deshinta Arrova Dewi and Junadhi. The historical record contains 17 development sources, seven first-stage external sources and three additional holdouts. The compression studies measure actual time on fixed payloads. The manuscript distinguishes the count of lower charges from the amount saved.

## Offline reproduction

Use a clean Linux directory with Python 3.12, Bash, gcc, GNU coreutils and unzip. Keep assertions enabled. Use an isolated environment, then run from the extracted archive.

    python -m pip install -r transfer/requirements.txt
    bash verify.sh --full

Omitting --full skips the longer legacy log replay. The wrapper verifies digests, works on copies, recomputes the new tables, verifies the value recursion in two other ways, audits all 2,400 new live decisions and checks compiled decisions against the Python kernel. Wall times in a new run depend on the host. The recorded 3.77 ratio uses compiled/out/kernel.csv, not a new clock reading. No download is needed for replay after installing dependencies.

## New holdouts and refitting

transfer/PROTOCOL.md, design.utc and lock.utc document a local design and code lock. These files are not an external registration. The three new datasets are provided as decision records, derived vertices and retrieval code. Source terms apply. The original extracts are fetched from sources.json. Verify all seven hashes in raw.sha256. If providers update a file, obtain a matching snapshot before refitting. Use a fresh working copy of transfer, separate from the evidence.

    python get.py
    bash stage.sh
    bash test.sh
    python report.py
    python verify_value.py

The locked selection digest protects against silent changes to validation settings. Fitting on different architectures may yield floating point differences. Inspect any discrepancy before interpreting the output. In results/*_all.csv.gz, an unprefixed policy column holds realized regret. fee_, rel_, v_, a_ and mask_ represent charge, debit, observed violation, action and query mask. MatchedFixed is the matched order rule. G labels are separate validation settings. Mix is a diagnostic outside the budget and is excluded from the 11-policy test. Each row is one eligible decision in chronological order. Day 0 in the vertices is Monday. A missing or ineligible day never advances a ledger. The model uses a uniform seven-day distribution for future contexts. The primary test contrast is Horizon against First. The CMI and ACO rules adapt feature-selection ideas to the same finite model without training the original networks.

- [72] Numenta Anomaly Benchmark. New York City taxi counts, realKnownCause/nyc_taxi.csv. https://github.com/numenta/NAB/blob/master/data/realKnownCause/nyc_taxi.csv
- [73] H. Wickham, nycflights13 hourly weather via Rdatasets. https://nycflights13.tidyverse.org/reference/weather.html
- [74] National Energy System Operator, Historic Demand Data 2021–2025. https://www.neso.energy/data-portal/historic-demand-data

## Computational timing

compiled/PROTOCOL.md and system.txt document execution. The shared-path benchmark is separate from the fresh paired run. Each JSON Lines file in compiled/native_run contains a plan followed by a decision and outcome per arm. Only requested probes were run. The compatibility checks compare the charge to B on all possible completions, not to a different clock realization. For a new run in a copy of compiled use

    source threads.sh
    bash build.sh
    mkdir fresh_results
    python compare.py fresh_results
    python fast.py trial fresh_log
    python fast_audit.py trial fresh_log fresh_results
    python interval.py fresh_results

## Manuscript map

Tables 1 and 2 summarize prior work and the analytic construction. Tables 3 and 4 use the earlier archive, especially results/frontier and results/external. Table 5 uses transfer/pooled.csv and summary.csv. The block intervals and debit decomposition are in intervals8.csv and accounting.csv. Table 6 uses the earlier shared profiles. Table 7 combines earlier measured results with compiled/out/fast_summary.csv. The C label corresponds to the compiled search. The name fast in compiled/out is retained for compatibility with the timing scripts. Figure data and vector originals are in figures. Run python figures/figures.py on a copy. Figure 3 shows only the first two paired experiments.

The unchanged earlier archive in previous is necessary for reproducing the historical tables. Its internal table numbers follow the previous edition. Its source_data/sources.csv uses the earlier numbering 45 to 68, now 48 to 71. The R9 source crosswalk is at the root of this archive. That earlier archive includes 44 processed series from 13 sources with attribution and original terms, the historical logs and full instructions. On 28 December 2026 the hourly OPSD download returned HTTP 200 and its SHA-256 matched the original file. This supersedes the older access note in the nested archive. The downloaded file is not redistributed here. Do not assign blanket redistribution rights to provider-managed data.

 
## R9 checks

The main journal article uses Tables 1–5. Tables 6–7 and Figure 3 in the full manuscript correspond to Tables S1–S2 and Figure S1. Section S7 and the full Table 8 use audit9/effects.csv. The original protocols, trained choices, input records and outcomes are unchanged. The script review9.py adds post hoc analyses only. Run python review9.py /tmp/cassia-audit to write a fresh copy of the three CSV files. Source links and data digests are in Sources_R9.csv.

For each source, the saving count minus the truncation limit equals certified savings minus debits without savings plus all debits minus the limit. The first seven sources use the aggregate audit in the historical archive. The additional three use all 11 dated paths. Effects are Pareto minus Timer. For each eligible day the regret difference is divided by total reference regret in that source, the fee difference by its reference bill floored at one and the violation difference by 0.05 times the number of days. Contributions to loss have weights 0.50, 0.35 and 0.15. The script resamples both policies together in independent circular blocks within each archive, retaining the observed denominators and path decisions throughout. It sums the contributions and averages over the three sources with equal weights. The 2.5th and 97.5th percentiles use 10,000 replicates for each length k in {7,14,28} and seed 90200 + k. The intervals describe the recorded trajectories. They do not include retraining, new sources or renewed credit allocation.

For an optional check of the hourly OPSD file, run python check_opsd.py PATH_TO_FILE after obtaining the file from row 62 of Sources_R9.csv. Older archives keep their original numbering and verification dates.
