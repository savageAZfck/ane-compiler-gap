# The ANE compiler gap

Status: verification rewrite in progress. The earlier mixed numbers were removed on 2026-12-20 because they came from different graph builds and binaries. Do not use this page for measurements until the verified rewrite lands.

The page will cover four Apple ANE failures at Qwen3-14B scale and the own HWX path that runs them:

- `-11`: Apple e5 compiler rejection.
- `-14`: CoreML plan builder rejection.
- `0x12`: load rejection in `aned` on the old own wide LUT path.
- `13`: concurrent ANE client contention. This is a field report; a clean reproduction is still pending.

Existing receipts:

- [`HANDOFF-14B.md`](https://github.com/savageAZfck/coyote-apple/blob/main/docs/HANDOFF-14B.md)
- [`SPEC14B.md`](https://github.com/savageAZfck/coyote-apple/blob/main/docs/SPEC14B.md)
- [`MEGAPLAN_14B.md`](https://github.com/savageAZfck/coyote-apple/blob/main/docs/MEGAPLAN_14B.md)
- [`mil_spec` README](https://github.com/savageAZfck/mil_spec/blob/main/README.md)
- [`bad_apple` AGENTS.md](https://github.com/savageAZfck/bad_apple/blob/main/AGENTS.md)
- [`bad_apple` mesh14_up.sh](https://github.com/savageAZfck/bad_apple/blob/main/tools/mesh14_up.sh)

Repros:

- [repro/0x12_wide_lut.sh](repro/0x12_wide_lut.sh)
- [repro/0x12_host_route.sh](repro/0x12_host_route.sh)
- [repro/13_concurrent_compile.sh](repro/13_concurrent_compile.sh)
