# The ANE compiler gap

Apple's compiler and plan builder stop at Qwen3-14B shapes. My own HWX scheduler runs them.

This page has the receipts and clean repros:

- Existing receipts for the two Apple compiler failures, `-11` and `-14`.
- Clean repros for the `0x12` and `13` cases.
- Fresh runs where the HWX scheduler runs a full Qwen3-14B layer (D=5120, FF=17408) that Apple's e5 compiler rejects.

All fresh numbers are from 2026-12-20 on this M4, 16 GiB. Full logs are in [receipts/2026-12-20.md](receipts/2026-12-20.md).

## The four gaps

| Error | Where it fails | What the receipt says |
|---|---|---|
| `-11` | Apple `e5_compiler_compile` | A 14B graph is rejected with `e5_compiler_compile -> 11`. The graph scheduler compiles and runs the same shapes. |
| `-14` | CoreML plan builder / `Model::load` | Monolithic programs fail between 3,164 and 3,284 ops. An int8 variant at 29 MB fails the same way. Sharding fixes it. |
| `0x12` | Apple `aned` load on the old wide LUT HWX path | The old emitter lowers wide sigmoid (n=5120) to a LUT/skeleton past extent 1024. `aned` rejects the load with `0x12`. The current graph compiler routes wide sigmoid to the host and runs. |
| `13` | Apple `e5rt` `op_create` under concurrent ANE clients | Two ANE clients compiling at once can fail with `e5_compiler_compile` / `op_create` rc 11 or 13, or `-14` on the MLModel side. Retry sequentially. |

These are four different failures. Do not merge them into one.

### 1. `-11`: Apple's e5 compiler rejects the 14B graph

Fresh run on 2026-12-20. I generated one Qwen3-14B layer from `qwen14b_q8.safetensors` with `gen_qwen14` and `coyote-apple shardize`, then ran that MIL through Apple's e5 path:

```text
milc ane run: e5_compiler_compile → 11
```

The run took 29.95 s including weight folding. `milc ane validate` on the same MIL returned `status=0x1 rc=1` and `error: InvalidMILProgram`.

Existing receipts:

- [HANDOFF-14B.md lines 13-16](https://github.com/savageAZfck/coyote-apple/blob/main/docs/HANDOFF-14B.md#L13-L16): Apple's compiler rejects 14B graphs with `e5_compiler_compile -> 11`.
- [SPEC14B.md lines 190-204](https://github.com/savageAZfck/coyote-apple/blob/main/docs/SPEC14B.md#L190-L204): one full 14B layer compiles to 1309 nodes / 222 externals in 8.4 s with zero Apple compilation and executes on ANE.
- [SPEC14B.md lines 237-238](https://github.com/savageAZfck/coyote-apple/blob/main/docs/SPEC14B.md#L237-L238): the graph-scheduler load fixes `e5_compiler_compile -> 11` at 14B.

### 2. `-14`: CoreML's plan builder fails on monolithic models

Existing receipt in [mil_spec README lines 121-150](https://github.com/savageAZfck/mil_spec/blob/main/README.md#L121-L150):

- A monolithic program fails `Model::load` with CoreML error `-14` between 3,164 and 3,284 ops.
- The limit is op count, not weight bytes. An int8 variant at 29 MB fails the same way.
- Sharding is the fix. SmolLM2-135M at `--shard 8 --head-shards 4` loads on every unit set and places 84% of ops on the ANE (535 of 634).

Fresh run on 2026-12-20. I loaded Qwen3-14B 8-bit single-layer shards through CoreML one at a time:

- 9 shards loaded (`layer_s20-21` through `layer_s29-30`).
- The 10th shard, `layer_s30-31`, failed in `MLModel(contentsOf:)` with CoreML error `-14`.

```text
Failed to build the model execution plan using a model architecture file
'.../layer_s30-31.mlmodelc/model.mil' with error code: -14.
```

### 3. `0x12`: `aned` rejects the old wide LUT program

This is an `aned` load rejection on the old own-emitter LUT path. It is not an Apple e5 compiler rejection.

Fresh runs on 2026-12-20:

- Plain `sigmoid [1, 5120]` through Apple's e5 path works: `milc ane validate` returns rc 0, `milc ane compile` returns rc 0, and `milc ane run` executes in 290 µs with 5120/5120 nonzero outputs.
- Wide LUT HWX from the old own emitter fails at load: `hwx_emit emit tanh 5120` then `hwx_exec` returns `Program load failed ... (underlying=0x12)`. Widths 64, 128 and 256 load and run; 512 and 5120 fail with `0x12`.
- The current graph compiler routes `sigmoid` with `elems > 1024` to `HostOp::Sigmoid`. The 5120 graph then runs through `milc ane run --emit-hwx` in 32.5 ms with 3 nodes, 2 loads and output head `0.5341797`.

Existing receipt: [MEGAPLAN_14B.md lines 210-242](https://github.com/savageAZfck/coyote-apple/blob/main/docs/MEGAPLAN_14B.md#L210-L242). It records node 983 (`sigmoid`, n=5120), the old LUT/skeleton path, the `0x12` load rejection, the host-sigmoid route and the retry of `0x12` under load pressure.

Repros:

- [repro/0x12_wide_lut.sh](repro/0x12_wide_lut.sh): uses the public `mil_spec` examples `hwx_emit` and `hwx_exec`. It needs `HWX_SIG_ANEC=1` for the signature block; without it even small widths fail with `0x12`.
- [repro/0x12_host_route.sh](repro/0x12_host_route.sh) with [repro/0x12_sigmoid5120_graph.mil](repro/0x12_sigmoid5120_graph.mil): runs the graph-compiler workaround. It needs the local `mil_spec` tree with the host-sigmoid route. That route is not yet on public `mil_spec` main.

### 4. `13`: `op_create` contention between ANE clients

Existing receipts:

- [bad_apple AGENTS.md lines 903-905](https://github.com/savageAZfck/bad_apple/blob/main/AGENTS.md#L903-L905): two ANE clients compiling shards concurrently can fail with `e5_compiler_compile` / `op_create` rc 11/13, or `-14` on the MLModel side. Retry sequentially.
- [bad_apple tools/mesh14_up.sh lines 174-175](https://github.com/savageAZfck/bad_apple/blob/main/tools/mesh14_up.sh#L174-L175): the 14B mesh waits for the ANE tail to finish compiling before starting the GPU prefix because two ANE clients compiling at once can fail with `op_create rc 13`.

Repro: [repro/13_concurrent_compile.sh](repro/13_concurrent_compile.sh). It generates valid heavy MILs and launches several `milc ane run` clients at the same time. It reports `op_create` or `e5_compiler_compile` rc 13 if it appears.

Status from 2026-12-20: the 4-way run with 3000, 2999, 2998 and 2997 matmuls completed clean. All four clients exited 0 in about 48 s. I did not reproduce rc 13 in this session. The `13` receipt comes from the mesh boot logs above, not from my controlled run. Treat `13` as contention and retry sequentially.

## The HWX path at 14B

The same Qwen3-14B layer MIL that Apple's e5 compiler rejects with `11` runs through my HWX graph scheduler.

Fresh run on 2026-12-20:

```text
graph run: 1533 nodes, 1481 loads, ensure 5.932986248s, eval 1.482225067s, total 7.446674833s (live_surf=354)
layer step ok in 7.44681s
```

The output has 5120/5120 nonzero values. The first values are `[-0.3330078, -0.17773438, 0.08758545, 0.038146973, -0.04776001, 0.17919922]`.

Fresh parity against the CPU f32 reference (`graph_parity14`):

```text
graph run: 1533 nodes, 1481 loads, ensure 5.961640904s, eval 1.627461956s, total 7.622969458s (live_surf=354)
corr: 0.997870 (ref rms 0.2057, ane rms 0.2125)
parity14: max|d|=0.35281 bad=2/5120
```

The committed receipt from 2026-12-15 in [HANDOFF-14B.md lines 98-104](https://github.com/savageAZfck/coyote-apple/blob/main/docs/HANDOFF-14B.md#L98-L104) records a tighter earlier run:

- One layer: `corr 0.999956`, `max|Δ| 0.0144`, `0/5120` outside tolerance.
- Full 40-layer single-token chain on ANE: top-1 token `9640` matching the CPU reference (`4.141` vs `4.133`), identical top-5 order, final hidden `corr 0.999999`, `rms 130.4` ANE vs `131.6` CPU.

I did not rerun the full 40-layer chain today; that number is the existing document. The fresh single-layer rerun on today's tree is `corr 0.997870` with `2/5120` outside tolerance. Both runs execute on ANE.

Apple's e5 compiler rejects the 14B layer with `e5_compiler_compile → 11`. The HWX scheduler loads 1481 programs and runs the layer in 7.45 s. That is the gap.

## Repro files

- [repro/0x12_wide_lut.sh](repro/0x12_wide_lut.sh): reproduces `0x12` on `tanh` widths 64 through 5120 using the public `mil_spec` `hwx_emit` and `hwx_exec` examples.
- [repro/0x12_host_route.sh](repro/0x12_host_route.sh): runs [repro/0x12_sigmoid5120_graph.mil](repro/0x12_sigmoid5120_graph.mil) through the graph compiler host-sigmoid route. Needs the local `mil_spec` tree.
- [repro/13_concurrent_compile.sh](repro/13_concurrent_compile.sh): concurrent ANE compile harness for the `13` contention case.
- [receipts/2026-12-20.md](receipts/2026-12-20.md): all fresh commands and outputs, including the 14B layer build recipe.

Apple's compiler is the old way. The HWX scheduler is the path that runs these shapes.
