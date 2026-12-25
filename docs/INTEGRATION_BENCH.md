# Cross-Repo Integration Benchmark

A reproducible five-stage pipeline that chains versioned contracts from five independent
projects, plus the CLI and tests around it. It runs with no sibling project installed, and it
runs on documents supplied by siblings when they are present.

Everything here is simulation and arithmetic on documents. Nothing talks to hardware, a
network, or another repository, and no sibling project is imported.

## Stages

| Stage | Contract family | Owning project(s) | What the stage computes |
| --- | --- | --- | --- |
| `atlas` | `atlas_capability` | `boylenet-atlas` | Device classes, nodes, branch-circuit continuous limits, model profiles |
| `grid` | `grid_envelope` | `boylenet-grid` | Simulation-only power and thermal admission for every (node, device) |
| `turing` | `turing_kernels` | `boylenet-turing` | Roofline per (kernel, device); SIMT / WMMA / HYBRID regime on SM75 devices |
| `placement` | `placement_profile` | `triad`, `fabric`, `boylenet-multipath` | Placement plus multipath transport, scored on latency and joules |
| `bench` | `bench_plan` | `boylenet-bench` | Seeded workload plan, result summary, optional SHA-256 result pin |

Each stage is a pure function of validated documents and upstream stage reports.

### Atlas

A branch circuit's continuous limit is `rated_amps * nominal_voltage_v * continuous_load_factor`.
With the reference factor of 0.80, a 120 V circuit gives 1440 W at 15 A and 1920 W at 20 A.
The factor can be lowered by a document but never raised above 0.80.

### Grid

Power admission is delegated to the package's existing dry-run adapter
(`simulate_dry_run_admission`) and cross-checked against an independent calculation:

```text
projected_w = baseline_w + unmeasured_allowance_w + transient_margin_w + device_delta_w
admit when projected_w <= circuit_limit_w * ambient_derate_factor
die_c = inlet_c + theta_c_per_w * active_power_w
admit when die_c <= limit_c - guard_band_c
```

No credit of any kind is subtracted. Every reader, at every contract version, requires
`simulation_only` to be exactly `true` and `speculative_credit_w` to be exactly `0`. A document
that fails either check is rejected, the Grid stage fails closed, and its dependents are
blocked. Every result carries the fixed safety block
`{"simulation_only": true, "speculative_credit_w": 0.0, "live_side_effects": false}`.

### Turing

Time per call is `max(flops / peak_flops, bytes / memory_bandwidth)`. On an SM75 device the
selector also evaluates a path that runs the tensor-core-eligible fraction `f` of the work on
tensor cores:

```text
mixed_compute_s = f * flops / tensor_core_flops + (1 - f) * flops / peak_flops
regime = SIMT                     when the precision or kernel cannot use tensor cores,
                                  or the speedup is below min_hybrid_speedup
regime = WMMA                     when f == 1 and the speedup clears the threshold
regime = HYBRID                   when 0 < f < 1 and the speedup clears the threshold
```

Devices that are not SM75 report `NATIVE`. For a mixture-of-experts model profile the stage
reports the weight footprint, whether it fits device memory, and a memory-roofline upper bound
on decode rate (`memory_bandwidth / active_bytes_per_token`).

### Placement

For each workload, every admitted (node, device) that supports the kernel's precision is scored:

```text
latency_s = compute_s + transport_s
joules    = active_power_w * compute_s + transport_j
score     = (w_latency * latency_s / best_latency_s + w_joule * joules / best_joules)
            / (w_latency + w_joule)
```

The lowest score wins; ties break by node id, then device id. Transport modes:

| Mode | Latency | Energy |
| --- | --- | --- |
| `single_best` | Fastest single path | That path |
| `weighted_split` | Bytes split in proportion to bandwidth; all paths finish together | Sum over the split |
| `redundant` | Fastest path | Every path carries the full payload |

After selection, the chosen placements are re-checked together per circuit to catch a set that
would not fit concurrently.

### Bench

The bench stage summarises the run, computes `result_sha256` over the summary and the upstream
stage outputs, and compares it with the plan's optional `pinned_result_sha256`. A mismatch
makes the run `PIN_MISMATCH`.

## Standalone, partial, and integrated runs

| Peer document | Reported as | Effect |
| --- | --- | --- |
| Absent | `COULD_NOT_LOOK` | The stage runs on the built-in synthetic reference document |
| Present and valid | `DISCOVERED` | The stage runs on the peer's document |
| Present but corrupt, unsafe, or unreadable | `REJECTED` | The stage is `FAIL_CLOSED`; dependents are `BLOCKED` |

A rejected document is never replaced by the built-in reference. The effective mode in the
result is `standalone` (no peer documents), `partial`, or `integrated` (all five).

Requested modes: `auto` uses whichever peer documents are present, `standalone` ignores peers,
and `integrated` fails closed unless every family is supplied by a peer.

Peer documents are looked up in this order: the `documents` argument, `<family>.json` files in
a payload directory, then the `boylenet.ecosystem.integration.v1` entry-point group. An entry
point whose import is unavailable counts as absent; one that raises anything else, or that is
registered twice, is rejected.

The result's `capability_report` lists, per stage, the peer status, document source, contract
version, compatibility mode, defaulted fields, and ignored fields, plus a plain-language
`degradations` list.

## Contract versions

Documents share one envelope:

```json
{
  "schema_version": "boylenet.integration.<family>.v<N>",
  "producer": "<owning project>",
  "synthetic": true,
  "critical_extensions": [],
  "body": {}
}
```

Rules enforced by `read_contract`:

- Evolution is additive. A field defined by version N is required by, and means the same in,
  every later version.
- A v1 document read by a v2 reader is upgraded: v2 fields take neutral defaults that reproduce
  v1 behaviour (`compat = "upgraded"`).
- A newer document read by an older reader is accepted (`compat = "downgraded"`). Unknown fields
  are ignored and reported by name, never by value.
- A document can name fields in `critical_extensions`. A reader that does not understand a
  named field fails closed.
- A v2 field that tightens a safety limit (`continuous_load_factor`, `transient_margin_w`,
  `ambient_derate_factor`, `pinned_result_sha256`) must be listed in `critical_extensions`
  whenever its value is not neutral, so an older reader cannot silently drop a tighter limit.
  These fields can only tighten.
- A document at exactly the reader's version is strict: unknown fields are rejected.

v2 additions: device `tensor_core_gflops` and `memory_gb`; circuit `continuous_load_factor`;
`model_profiles`; Grid `transient_margin_w` and `ambient_derate_factor`; kernel
`tensor_core_fraction` and `min_hybrid_speedup`; path `nj_per_bit` and `multipath_mode`; bench
`pinned_result_sha256`.

A v1 reader computes with v1 semantics. It reports every SM75 kernel as `SIMT`, because the
tensor-core fields are v2.

## Bench manifest

Every run emits a manifest (`boylenet.integration.bench_manifest.v1`) validated against the
bundled Draft 2020-12 schema `bench_manifest.v1.schema.json`. It records:

- the seed, reader version, requested and effective mode, and pipeline status;
- `contract_pins`: SHA-256 of each input document and of its normalised body;
- `schema_pins`: SHA-256 of each bundled JSON Schema;
- `stage_chain`: per stage, the input digest, output digest, and a running chain digest;
- `result` and `result_sha256`, the pin status, and `manifest_sha256` over everything else.

All digests are SHA-256 over canonical JSON (sorted keys, compact separators, whole-valued
floats written as integers).

`verify_bench_manifest` checks integrity (schema, digests, chain, safety block, internal
consistency) and then reproduces the run from the manifest's seed, mode, and reader version,
comparing manifest digests. A manifest built from peer documents can only be reproduced when
those documents are supplied again; otherwise reproduction is `COULD_NOT_LOOK` and the
verification is not `ok`.

Manifests are not signed. Integrity shows a manifest is self-consistent, not who wrote it. A
forger can recompute every digest; only reproduction ties the figures to the documents.

## Determinism

The reference documents are generated from a seed with `DeterministicStream`, a SHA-256
counter-mode generator with rejection sampling. It does not use `random`, the clock, or the
environment. The same seed gives byte-identical documents, reports, and manifest on any
platform. The default seed is `20261225`.

## CLI

```bash
boylenet-ecosystem integration-bench [--seed N] [--mode auto|standalone|integrated]
                                     [--payload-dir DIR] [--manifest-dir DIR]
                                     [--reader-version 1|2] [--repeat N] [--out FILE]
                                     [--json] [--full]
boylenet-ecosystem integration-fixtures --out-dir DIR [--seed N] [--contract-version 1|2]
boylenet-ecosystem integration-verify MANIFEST [--payload-dir DIR] [--no-reproduce] [--json]
```

Exit status is `0` for a `PASS` run or an `ok` verification, `1` for any other outcome, and `2`
for a usage or input error.

Standalone run, from a fresh checkout:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m boylenet_ecosystem integration-bench --repeat 3
```

```text
pipeline_status=PASS mode=standalone requested=auto seed=20261225 reader=v2 placed=6/6 sm75_regimes=SIMT:2,WMMA:2,HYBRID:1 pin=UNPINNED manifest_sha256=f042c52f82d53e3de8b26999b2c0d224ff390f48208deb2355afa96c019ad1e7
  atlas: OK peer=COULD_NOT_LOOK source=builtin_reference compat=exact - ok
  grid: OK peer=COULD_NOT_LOOK source=builtin_reference compat=exact - ok
  turing: OK peer=COULD_NOT_LOOK source=builtin_reference compat=exact - ok
  placement: OK peer=COULD_NOT_LOOK source=builtin_reference compat=exact - ok
  bench: OK peer=COULD_NOT_LOOK source=builtin_reference compat=exact - ok
```

Integrated run on v1 documents, then verification:

```bash
boylenet-ecosystem integration-fixtures --out-dir peers --contract-version 1
boylenet-ecosystem integration-bench --mode integrated --payload-dir peers --out manifest.json
boylenet-ecosystem integration-verify manifest.json --payload-dir peers
```

## Reference cluster

The built-in reference is synthetic. Node names are `hv-01` to `hv-04` and `node-01` to
`node-08`; circuits are `circuit-15a` and `circuit-20a`. Device figures are round
reference-class numbers chosen to exercise each code path. They are not vendor specifications
and not measurements of any machine.

| Device class | Kind | Notes |
| --- | --- | --- |
| `sm75-turing-16g` | `gpu_sm75` | Tensor-core paths for `fp16` and `int8`; 16 GB |
| `arrow-lake-hybrid-cpu` | `cpu_hybrid` | `fp32` and `int8`; 32 GB |
| `arrow-lake-npu` | `npu` | `fp16` and `int8`; low power |

The model profile `moe-30b-a3b-q4` (30 B parameters, 3 B active per token, 4.5 bits per weight)
needs 16.875 GB, so it does not fit the 16 GB SM75 class and fits the other two.

## OPSEC

Integration documents carry identifiers and numbers only. Every document, and every result
before it is returned, must pass the package OPSEC scanner plus an integration-only gate that
also refuses any dotted-quad IPv4 address, any email address, and chat-token prefixes.

Text supplied by a peer is not repeated in reports. Rejection reasons are stable codes; unknown
field names are echoed only when they are plain identifiers; discovery records name only known
sibling projects. Filesystem paths given to the pipeline do not appear in results.

The scanners are pattern-based. They cannot tell a private hostname from any other valid
identifier, so a peer remains responsible for using generic identifiers in the documents it
publishes.

## Not proven here

- **Interoperability with sibling releases.** The contracts are defined in this repository. No
  test reads a document produced by another project's code, so a sibling can drift from these
  contracts without this suite noticing.
- **Hardware behaviour.** Roofline, power, thermal, and transport figures are model outputs on
  synthetic inputs, not measurements.
- **Authenticity.** Manifests are unsigned; see above.
- **Sandboxing.** Loading a peer document through an entry point runs that installed peer's
  code.
