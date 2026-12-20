# The ANE compiler gap

Apple's compiler is the old way. The own HWX path is the right way. This page gives one fresh set of Qwen3-14B receipts from one Mac.

Test machine: Apple M4 MacBook Air, 16 GB memory, macOS 27.2.1 (26B131), arm64. Fresh runs recorded on 2026-12-20. Full commands and raw outputs are in [receipts/2026-12-20.md](receipts/2026-12-20.md).

## 1. Apple e5 rejects the 14B layer. Own HWX runs 40 layers.

The fresh layer 0 MIL is from the same 40-layer build (`gen_qwen14 --qwen --q4 --layers 40`, then `coyote-apple shardize --only l0`). Its SHA-256 is `c0ecfc0f9298017885227fb55e10ace61452c64433d97475abc2cdf950c0619e`.

Apple e5 through `milc ane run` on that MIL: rc 1, `e5_compiler_compile → 11`, 17.83 s. `milc ane validate` on the same MIL: rc 1, `status=0x1 rc=1`, `error: InvalidMILProgram`.

Own `greedy14` on the full 40-layer chain:

- 40 of 40 layers run, rc 0.
- Every layer: `graph run: 1613 nodes, 1481 loads`.
- Per-layer graph run total (ensure + eval): mean 7.710 s, min 7.077 s, max 10.642 s, sum 308.415 s.
- Full command wall time: 3018.98 s. Peak RSS: 6,206,406,656 bytes.
- Output: `STEP 0: tokens=[151643] -> next=2 logit=9.8326`; `ANE TOKENS: 151643,2`.

Full-chain hidden parity (final hidden, 5120 of 5120 nonzero):

| Reference | Correlation | RMS ANE / ref | Relative L2 | Max abs diff | Top-1 token |
| --- | --- | --- | --- | --- | --- |
| CPU q4 | 0.999994 | 47.081 / 46.762 | 0.007698 | 16.0 | 2 = 2 (ANE logit 9.8326, CPU logit 9.8058) |
| CPU q8 | 0.997380 | 47.081 / 46.703 | 0.073135 | 22.0 | 2 = 2 (ANE logit 9.8326, CPU logit 10.1556) |

The ANE layers use q4-quantized weights from `qwen14b_q8.safetensors`. The q4 CPU reference matches that recipe. The q8 CPU reference does not quantize. Both CPU references agree on top-1 token 2. Their top-5 order differs at ranks 2 and 3: q4 has 474 then 3838; q8 has 3838 then 474. The ANE path reports top-1 only. This page does not claim top-5 parity.

## 2. Wide LUT `0x12`: the old own path failed, the host route fixed it

This is a bug in the old own LUT emitter, not an Apple rejection of the graph.

- Old own `hwx_emit` + `hwx_exec` wide LUT:
  - `sigmoid` and `tanh` widths 64, 128, 256: rc 0.
  - `sigmoid` and `tanh` widths 512, 768, 1024, 5120: rc 101, `underlying=0x12`.
- Apple e5 on plain `sigmoid` `[1, 5120]`: validate rc 0, compile rc 0 (`ModelMaxDramUsage = 37268`, artifact 65536 bytes), run rc 0 in 194.542 us, 5120 of 5120 nonzero.
- Own fixed host route on the 3-node graph with wide sigmoid: rc 0, `graph run: 3 nodes, 2 loads`, eval 780 to 901 us, total 10.4 to 11.9 ms, output head `0.5341797`.
- Apple e5 on that graph MIL: validate rc 0, compile rc 0 (`ModelMaxDramUsage = 37636`), run rc 0 in 199.208 us, 5120 of 5120 nonzero.

The fix is the host route in the graph compiler. The old wide LUT path stays as the failing repro.

## 3. CoreML plan builder `-14`: some shard sets fail, one set loads

Fresh CoreML `MLModel(contentsOf:)` load with `computeUnits = .all`:

- `qwen14b_tail` (20 fp16 shards): rc 2, 0 of 20 loaded. First shard `layer_s20-21` fails with CoreML error `-14`.
- `qwen14b_tail_q8` (legacy q8, 20 shards): rc 2, 0 of 20 loaded. First shard `layer_s20-21` fails with CoreML error `-14`.
- `qwen14b_tail_q8_coreml` (the 20-shard set in the `mesh14_up.sh` directory): rc 0, all 20 loaded in 53.11 s.

Fresh runs therefore do not show a blanket `-14` failure for every 14B shard set. They show `-14` on two 14B sets at the first shard, and a full load on the `q8_coreml` set. The existing `mil_spec` README has a separate, older monolithic plan-builder `-14` receipt. It is linked below and is not merged into these counts.

## 4. Code `13`: contention is real, clean `13` repro is still pending

- Fresh 8-client `milc ane run` compile race (N=3000 down to 2993, 1 round): all 8 rc 0. No rc 11 or 13.
- Fresh 2-rank `badapple-ane-rank` race on `qwen14b_tail_q8_coreml` (`milinfer`, layers 20-40): rank 1 failed rc 1 with `e5_compiler_compile → 11`; rank 2 was still loading at 111 s and was stopped.
- Fresh 4-rank race on the same set: all 4 alive at 35 s, no error observed, all stopped.
- Field report: `bad_apple/AGENTS.md` says two concurrent ANE clients can fail with `e5_compiler_compile` or `op_create` rc 11 or 13. `mesh14_up.sh` waits for the ANE tail before starting the GPU prefix.

The fresh 2-rank run reproduces concurrent compile failure, with code 11. It does not reproduce code 13. Treat 13 as a field report, not a clean repro.

## Existing receipts

These older repository receipts are linked for context and are not mixed into the fresh numbers above.

- [HANDOFF-14B.md lines 13-16](https://github.com/savageAZfck/coyote-apple/blob/main/docs/HANDOFF-14B.md#L13-L16)
- [HANDOFF-14B.md lines 98-104](https://github.com/savageAZfck/coyote-apple/blob/main/docs/HANDOFF-14B.md#L98-L104)
- [SPEC14B.md lines 190-204](https://github.com/savageAZfck/coyote-apple/blob/main/docs/SPEC14B.md#L190-L204)
- [SPEC14B.md lines 237-238](https://github.com/savageAZfck/coyote-apple/blob/main/docs/SPEC14B.md#L237-L238)
- [MEGAPLAN_14B.md lines 210-242](https://github.com/savageAZfck/coyote-apple/blob/main/docs/MEGAPLAN_14B.md#L210-L242)
- [mil_spec README lines 121-150](https://github.com/savageAZfck/mil_spec/blob/main/README.md#L121-L150)
- [bad_apple AGENTS.md lines 903-905](https://github.com/savageAZfck/bad_apple/blob/main/AGENTS.md#L903-L905)
- [bad_apple mesh14_up.sh lines 174-175](https://github.com/savageAZfck/bad_apple/blob/main/tools/mesh14_up.sh#L174-L175)

## Repros

- [repro/0x12_wide_lut.sh](repro/0x12_wide_lut.sh)
- [repro/0x12_host_route.sh](repro/0x12_host_route.sh)
- [repro/13_concurrent_compile.sh](repro/13_concurrent_compile.sh)
- [repro/14_coreml_shard_load.swift](repro/14_coreml_shard_load.swift)
