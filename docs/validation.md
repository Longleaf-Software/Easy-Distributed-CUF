# Validation: reference hosts and the first run on a new host

## Validated configurations

easy-distributed-cuf 1.1.0-rc4 is validated on both reference hosts (HPC SDK
26.5, the floor since 1.1.0-rc3; both runs on 2026-11-19): the NVLink
reference, and the PCIe host-bridge reference through its revalidation run
(first done at 1.1.0-rc3 on 2026-11-03 and repeated for every candidate). Both hosts are described by class rather than by name. Everything
else is *supported but unvalidated* until the protocol below has been run
there and the results promoted into the documentation.

| Host | Hardware | Tier | HPC SDK / NCCL / MPI | Validation |
|---|---|---|---|---|
| **PCIe host-bridge reference** | 2× Blackwell-generation workstation GPUs (RTX PRO 6000 class, cc12.0), each on its own CPU root port at Gen5 x16, NODE topology, on a Threadripper-class HEDT platform; IOMMU active, ACS enabled on both GPU root ports, no `iommu=pt` (the at-risk configuration for the NCCL P2P hang). Through 1.0 the same GPU pair sat on a consumer single-root-complex desktop CPU with the x16 slot bifurcated to Gen5 x8/x8 (PHB) | `TIER_PCIE_HOSTBRIDGE` | 26.5 / 2.29.3 / HPC-X 2.50 (Open MPI 5) at 1.1; 26.3 / 2.29.3 / HPC-X 2.25.1 (Open MPI 4) at 1.0 | 1.1.0-rc4 (2026-11-19): the same five trees green with the two-GPU roster, `DOCTOR PASS` as user and as root (`P2P_OK` over real PCIe P2P), create-rate 0/450, 2 h soak PASS (10 loops, Xid delta 0), every bench row within ±2 % of the rc3 rows after the repeats of one halo row; 1.1.0-rc3 (2026-11-03): five build trees (`build`, `build-debug`, `build-mpioff`, `build-cudecomp`, `build-cudecomp-nvshmem`) green with the two-GPU roster, `DOCTOR PASS` as user and as root (`P2P_OK` over real PCIe P2P), create-rate 0/450, 2 h soak PASS (11 loops, Xid delta 0), `bench_pack_probe` at 512³ on Blackwell, NVSHMEM 3.6.5; the v0.5.1-dev rows read 3.7–4.1× slower because the host was rebuilt, not because the library changed; v0.5.1-dev: full suite on the previous host build |
| **NVLink reference** | 2× Ampere-generation data-centre GPUs (A100 class, cc8.0) with an NVLink bridge (NV12) on a Threadripper-class HEDT platform, IOMMU active, ACS enabled on the root ports | `TIER_NVLINK` | 26.5 / 2.29.3 / HPC-X 2.50 (Open MPI 5 and 4) | 1.1.0-rc4 (2026-11-19): six build trees + a `CMAKE_BUILD_TYPE=Release` tree green with the two-GPU roster, `DOCTOR PASS` as user and as root, 2 h soak PASS (8 loops, Xid delta 0), perf check within ±5 % of the default-clock baselines on every row; 1.1.0-rc3: six build trees + a `CMAKE_BUILD_TYPE=Release` tree, 2 h soak PASS, perf check within ±5 % of the default-clock baselines except one ~100 µs halo row (+5.8 %, at its baseline with the clocks locked), NVSHMEM 3.6.5; 1.0.0-rc1: the release tree 70/70 on a side-by-side SDK 26.3 install (the floor build while 26.3 was the floor) |

**Tested (ctest green):** single-node 2-GPU cliques on both tiers, `create_all`
and `create_from_mpi` (one rank per GPU, all node GPUs visible), NCCL 2.29.3,
the NVSHMEM backends on both references (on the PCIe tier with the
`NVSHMEM_SM` exclusion); and, over the test-only
host-MPI transport, 4- and 8-rank halo decompositions with two cross-rank
axes, explicit-cut halos on a 2×2 grid and `exchange_buffers` with every
neighbour named (`t83`, `t59_np4_hostmpi`, `t59_np8_hostmpi`,
`t81_np4_hostmpi`, `t82_np4_hostmpi`), and a digest refusal in the first pass
of a 2×2 grid under the host and the device verdict (`t84_np4_hostmpi`) —
correctness only, no NCCL transport.

**Compiled and reviewed, never executed over NCCL** (shipped as test arms that
exit 77 = SKIP below 4 GPUs and run on the first host with 4 or more): cliques of more
than 2 ranks; decompositions with 2 or more cross-rank axes; 3 or more ranks per
axis; `TIER_MULTINODE` and multi-node runs; `HALO_TUNE_CACHED` over more than 2
candidates; pencil decompositions beyond 2 ranks; H100/NVSwitch hardware.

**Out of scope (1.x):** thread-per-GPU, CUDA MPS, Xid monitoring, bf16/fp8
reductions, elastic communicators, cross-node bandwidth probing, CUDA Graph
capture, managed/unified-memory application builds, shared
libraries (static only), site MPI validation.

## First run on a new host, a ≥4-GPU node, a multi-node job, or a new HPC SDK

### 0. Record the environment

Record (describe
the host by class — GPU generation, CPU class, PCIe layout — not by name):

- HPC SDK version (`nvfortran --version`) — must be ≥ 26.5; above 26.5 is
  "outside the validated matrix" (configure prints a warning); the NCCL
  version from the configure log (`edc: NCCL x.y.z`); driver/CUDA
  (`nvidia-smi`).
- `nvidia-smi topo -m` (the tier oracle reads the GPU0→GPU1 cell),
  `nvidia-smi -L`, `nvidia-smi -q -d CLOCK` (SM clock state: NCCL-only load
  does not boost A100s — docs/platform-notes.md P1; every bandwidth number you record
  must name the clock state), and on PCIe hosts the IOMMU/ACS state
  (`dmesg | grep -i iommu`, `lspci -vv | grep ACSCtl`).
- The MPI provider line from the configure log
  (`edc: MPI bootstrap enabled (FindMPI: provider …)`). Change the provider
  only in a fresh build directory.

### 1. Configure, build, doctor

```sh
cmake -B build -DCMAKE_Fortran_COMPILER=nvfortran   # add -DEDC_GPU_ARCHS=cc<yours> for a lean first build
cmake --build build
build/tools/doctor                                  # or <prefix>/bin/edc_doctor after install
```

Run it twice: once as a normal user and once as root (`sudo build/tools/doctor`),
because the ACS control bits on the GPUs' upstream bridges are readable only
by root. The verdict line is the result:

- `DOCTOR PASS` (exit 0): P2P sound. The platform section still deserves a
  look — an active IOMMU without `iommu=pt` and enabled ACS bits are the
  at-risk configuration even when the probe passed.
- `DOCTOR DEGRADED` (exit 5): the hazard probe hung or found corruption over
  P2P and the SHM re-test passed. The remedy is printed (BIOS IOMMU/ACS,
  kernel parameters). edc runs on SHM until the platform is fixed and
  `edc_doctor --reset` is run; launcher scripts can `eval "$(edc_doctor --export)"`.
- `DOCTOR FAIL` (exit 4): no working transport was proven, or the probe
  could not run; read the child's output above the verdict.

On NVLink hosts heed the ADVISORY if the 64 MiB pair aggregate is below about
40 GB/s ("appears to be using SHM/host staging"): check `NCCL_DEBUG=INFO` for
`P2P/direct pointer`, `nvidia-smi nvlink -s`, and that `NCCL_P2P_DISABLE` is
unset. Keep the output (default clocks and, if you can, clocks locked with
`sudo nvidia-smi -lgc <max>,<max>`; restore with `-rgc`); `--json` gives the
findings as one object.

### 2. Multi-node (the first job that spans nodes)

Launch one rank per GPU with all of the node's GPUs visible
(`mpirun -np <nodes*gpus> --map-by ppr:<gpus>:node …`). Per-task
`CUDA_VISIBLE_DEVICES=<one GPU>` is tolerated but degraded: the rank sees one
device → tier `UNKNOWN`, no init probe, no channel policy (edc prints a note).
Two ranks on one physical GPU are refused (`EDC_MPI_EDUPDEV`). Run
`quickstart_mpi` and `quickstart_halo` from `share/edc/quickstart/` under your
launcher across nodes (`comm%tier()` returns `MULTINODE`; the node-local tier
still decides the NCCL channel policy). Record which launcher and flags worked.

### 3. Halo tune cache

Finish with one measured tune (`decomp_create(..., tune_mode=HALO_TUNE_CACHED)`)
so the cache file (`~/.cache/edc/tune_<sig>.nml`) exists for your grid.
Compare any bandwidth you measure with the reference rows in the README tier
table, at the same clock state.

### 4. New HPC SDK

Configure warns above 26.5. Run steps 1–2 and note any difference in the
configure log or the doctor output.

### 5. Promotion


Send the records with the host name, SDK/driver/NCCL versions, topology and
clock states. Green results promote the corresponding "compiled, never
executed" item above to *tested* in a docs-only 1.x.y release; failures
become recorded known issues.

What not to do: compare bandwidth across clock states; run edc inside an
application that already initialised NCCL with different environment settings;
load a different HPC-X module at run time than the one edc
was linked against (binaries carry the provider's RUNPATH and
`LD_LIBRARY_PATH` overrides it).
