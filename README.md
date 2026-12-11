# easy-distributed-cuf

**A multi-GPU scaling framework for CUDA Fortran, built on NVIDIA NCCL.**

easy-distributed-cuf (identifier prefix `edc`) re-exports the NVIDIA HPC SDK's
`nccl` Fortran module and adds the layers the SDK does not provide:

- an idiomatic wrapper API: generic collectives over kinds and ranks, optional
  `stat`/`errmsg` on every call, a communicator object;
- zero-configuration single-process multi-GPU initialisation and an MPI
  bootstrap for one-rank-per-GPU and multi-node jobs;
- interconnect-tier detection (NVLink, PCIe switch, PCIe host bridge,
  multi-node) with tier-aware NCCL defaults;
- a pre-initialisation hazard probe, run in a child process, that detects
  NCCL peer-to-peer hangs and silent PCIe P2P data corruption before the
  application's first NCCL call and steers NCCL to a safe transport;
- a native 3D block-decomposition halo-exchange layer with measured
  process-grid tuning and a per-machine tuning cache;
- an optional [NVIDIA cuDecomp](https://github.com/NVIDIA/cuDecomp)
  pencil/transpose backend.

PCIe-attached GPUs are first-class: correctness-equal, performance-reduced,
never refused.

| Document | Content |
|---|---|
| [`docs/platform-notes.md`](docs/platform-notes.md) | Hardware, driver and launcher behaviour that affects measurements (not library defects) |
| [`docs/validation.md`](docs/validation.md) | Validated configurations and the first-run protocol for a new host |

## Requirements and validated platforms

- NVIDIA HPC SDK 26.5 or newer (nvfortran with its bundled NCCL and HPC-X).
  Configure fails below 26.5 and warns above it, the highest validated
  release (26.3 was the floor through 1.1.0-rc2).
- CMake 3.20+, Linux x86_64, one or more NVIDIA GPUs of compute capability
  8.0 through 13.0.
- MPI (optional, on by default): the HPC SDK's HPC-X Open MPI, resolved through
  CMake's FindMPI. Validated provider: HPC-X 2.50 (Open MPI 5 and 4) with SDK
  26.5. A site MPI is build-supported but unvalidated.

| HPC SDK | NCCL | Status | Reference host |
|---|---|---|---|
| < 26.5 | — | not supported (configure error); 26.3 was the floor through 1.1.0-rc2 and was last validated at 1.0 (v0.5.1-dev on the PCIe host-bridge reference; the 1.0.0-rc1 release tree on a side-by-side install of the NVLink reference) | — |
| 26.5 | 2.29.3 | **validated at 1.1.0-rc4** on both reference hosts (2026-11-19). NVLink: seven-tree matrix, perf-regression check (every row within ±5 % at default clocks), 2 h soak. PCIe host bridge: five-tree matrix, `DOCTOR PASS` as root on the IOMMU/ACS at-risk configuration, create-rate 0/450, perf-regression check against the rc3 rows (one halo row at +13.7 % on one pass, at its baseline on both repeats), 2 h soak | NVLink reference: Ampere-generation data-centre GPU pair with an NVLink bridge (NV12), HEDT CPU. PCIe host-bridge reference: Blackwell-generation workstation GPU pair, Gen5 x16 per GPU, HEDT CPU (`docs/validation.md`) |
| > 26.5 | — | expected to work, outside the validated matrix (configure warning) | — |

Validation covers single-node 2-GPU cliques on both tiers. Cliques of more
than 2 ranks, multi-axis decompositions, multi-node runs and H100/NVSwitch
hardware have not been executed over NCCL: their test arms skip below 4 GPUs
and run on the first host that has 4 or more. The halo engine's multi-rank,
multi-axis logic (4- and 8-rank two-axis decompositions, explicit cuts and
`exchange_buffers` on a 2×2 grid) does run for correctness on a 2-GPU host
over the test-only host-MPI transport (`t83` and the `*_hostmpi` arms). See
`docs/validation.md` for the scope statement and the protocol that promotes a
configuration to validated.

## Build, test, doctor

```sh
export PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/<version>/compilers/bin:$PATH
cmake -B build -DCMAKE_Fortran_COMPILER=nvfortran   # add -DEDC_GPU_ARCHS=cc80 for a quick local build
cmake --build build
ctest --test-dir build                               # serial; the configure log names the expected skips
build/tools/doctor                                   # run first on every new host
```

`build/tools/doctor` (installed as `edc_doctor`) is the platform validation
tool. It prints the library version, the topology and tier, the platform
facts that decide P2P safety (CPU class and root-complex layout, IOMMU state,
kernel command-line flags, the ACS control bits on each GPU's upstream
bridge when run as root, PCIe link width, Xid count), then runs the hazard
probe in a child process and reports bandwidth against the tier's reference
band and the SM clock state. Its verdict is **PASS** (exit 0), **DEGRADED**
(exit 5: P2P hangs or corrupts, the SHM re-test passed, the remedy is
printed and edc runs on SHM until `edc_doctor --reset` after the fix) or
**FAIL** (exit 4). `--export` prints the `export NCCL_...` lines for launcher
scripts, `--json` a findings object for CI. `docs/validation.md` is the full
first-run protocol.

Configure options:

| Option | Default | Effect |
|---|---|---|
| `EDC_WITH_MPI` | ON | Build the MPI bootstrap (`edc_mpi`). The provider is FindMPI seeded with the SDK's HPC-X; `EDC_OMPI_DIR` or `MPI_HOME` names another nvfortran-built Open MPI with `lib/mpi_f08.mod`. ON with no usable provider is a configure error. Change the provider only in a fresh build directory. |
| `EDC_WITH_CUDECOMP`, `EDC_CUDECOMP_ROOT` | OFF | Build the pencil backend against a cuDecomp install (`tools/build_cudecomp.sh`) |
| `EDC_CUDECOMP_NVSHMEM`, `EDC_NVSHMEM_ROOT` | OFF | Register the NVSHMEM-backend tests; the NVSHMEM link keys off the cuDecomp install itself |
| `EDC_GPU_ARCHS` | `auto` | `-gpu=` list; `auto` probes every cc80..cc130 the compiler accepts (PTX only for the top arch). `-DEDC_GPU_ARCHS=cc90` for a lean H100 build. |
| `EDC_GPU_OPTS` | | Extra `-gpu=` sub-options (for example `flushz,nofma`) appended to the arch list and propagated to consumers through the usage requirements, `edc.mk` and `edcConfig.cmake` |
| `EDC_DEBUG` | OFF | Guards that error-stop on API misuse |
| `EDC_HALO_COPY_NTHREADS` | 128 | Threads per block of the halo pack/unpack kernels |
| `EDC_BUILD_TESTING`, `EDC_BUILD_BENCH`, `EDC_BUILD_TOOLS` | ON at top level | Tests, benches, doctor (OFF when edc is a subproject; tests and benches also OFF when their sources are not in the tree); the `edc_probe` child is always built |
| `EDC_VERSION_PRERELEASE_OVERRIDE` | | Replace the `VERSION` file's prerelease tag for this build (empty = keep the file's) |

The libraries are static only. The empty build type is the validated default;
`CMAKE_BUILD_TYPE=Release` is tested once per release. The build records the
version, prerelease tag, build type, arch list and toolchain in the generated
`edc_version_info` module (`edc_version()`, `EDC_VERSION_*`, `EDC_BUILD_*`).
Binaries carry the MPI provider's `RUNPATH`, which `LD_LIBRARY_PATH` overrides:
do not load a different HPC-X module at run time.

## Quickstart: single process, two GPUs

<!-- quickstart: docs/quickstart/quickstart_single.f90 -->
```fortran
program quickstart_single
  !! Single process, two GPUs: one host thread drives every rank inside a
  !! group. Needs 2 GPUs (exit 77 = skip otherwise). This file IS the
  !! README listing (a maintenance check keeps them identical).
  use cudafor
  use edc, only: communicator, allreduce, begin_group, end_group, sync, edc_version
  implicit none
  type(communicator) :: comm
  real(8), device, allocatable :: s0(:), r0(:), s1(:), r1(:)
  real(8) :: h0(1024), h1(1024)
  integer :: istat, stat
  character(256) :: errmsg

  print *, 'edc ', edc_version()
  call comm%create_all(devices=[0, 1], stat=stat, errmsg=errmsg)  ! discovery + probe + policy
  if (stat /= 0) then
    print *, 'create_all: ', trim(errmsg)
    stop 77                                ! no usable GPU pair here
  end if
  istat = cudaSetDevice(comm%device(0))
  allocate(s0(1024), r0(1024)); s0 = 10.0_8; r0 = 0.0_8
  istat = cudaSetDevice(comm%device(1))
  allocate(s1(1024), r1(1024)); s1 = 32.0_8; r1 = 0.0_8

  call begin_group()                       ! one thread drives every rank
  call allreduce(comm, 0, s0, r0)
  call allreduce(comm, 1, s1, r1)
  call end_group()
  call sync(comm)                          ! r0 == r1 == 42.0 everywhere

  istat = cudaSetDevice(comm%device(0)); h0 = r0
  istat = cudaSetDevice(comm%device(1)); h1 = r1
  call comm%destroy()
  if (any(h0 /= 42.0_8) .or. any(h1 /= 42.0_8)) error stop 1
  print *, 'quickstart_single: PASS (42.0 on both GPUs)'
end program quickstart_single
```

**Namespaces.** `use edc` exports the wrapper surface (short verbs: `send`,
`recv`, `sync`, `reduce`, `broadcast`, `config`, `discover`, …) and re-exports
the SDK's raw `nccl` module wholesale (every `nccl*` name plus, transitively,
`iso_c_binding` names). In production code prefer
`use edc, only: communicator, allreduce, begin_group, end_group, sync` and
rename on use for prefixed names (`use edc, only: edc_send => send`). Only
`edc`, `edc_mpi` and `edc_pencil` are supported `use` targets; the other
`edc_*` modules are internal and may change in minor releases.

**Buffers.** Collective buffers are contiguous device arrays of rank 1–3 (the
count is `size()`). A buffer of more than 2³¹−1 elements, including the
derived allgather receive and reduce_scatter send counts, is refused before
any NCCL call with `stat = EDC_ECOUNT` (split the transfer). Non-contiguous
device sections are rejected at the call site by nvfortran.

## Initialisation models and the launch idiom

- **Single process** (workstation path): one process, one thread, loops over
  GPUs inside `begin_group`/`end_group` (`ncclCommInitAll`, NCCL's P2P_DIRECT
  mode; no IPC, no launcher). CUDA MPS is intentionally outside the default
  path.
- **MPI bootstrap** (production and multi-node path): `create_from_mpi`
  (`ncclGetUniqueId` + `MPI_Bcast` + `ncclCommInitRank[Config]`), one GPU per
  rank. **Launch one rank per GPU with all of the node's GPUs visible**
  (device = node-local rank mod node GPU count). Per-task
  `CUDA_VISIBLE_DEVICES=<one GPU>` is tolerated but degraded: that rank sees
  one device, so it gets tier `UNKNOWN`, no init probe and no channel policy
  (edc prints a note). Two ranks on one physical GPU are refused on every
  rank (`EDC_MPI_EDUPDEV`). Prefer MPI mode for halo overlap: the all-axes
  `update_halos_begin/end` overlap path exists there (and single-rank), not
  in single-process multi-rank mode.

<!-- quickstart: docs/quickstart/quickstart_mpi.f90 -->
```fortran
program quickstart_mpi
  !! MPI bootstrap: mpirun -np <ranks> with one GPU per rank (all node GPUs
  !! visible). This file IS the README listing.
  use mpi_f08
  use cudafor
  use edc, only: communicator, allreduce, sync
  use edc_mpi, only: create_from_mpi
  implicit none
  type(communicator) :: comm
  real(8), device, allocatable :: s(:), r(:)
  real(8) :: h(1024)
  integer :: wrank, wsize, stat
  character(256) :: errmsg

  call MPI_Init()
  call MPI_Comm_rank(MPI_COMM_WORLD, wrank)
  call MPI_Comm_size(MPI_COMM_WORLD, wsize)
  call create_from_mpi(comm, MPI_COMM_WORLD, stat=stat, errmsg=errmsg)  ! device set per rank
  if (stat /= 0) then
    print *, 'rank ', wrank, ': create_from_mpi: ', trim(errmsg)
    call MPI_Finalize()
    stop 77
  end if
  allocate(s(1024), r(1024))
  s = real(wrank + 1, 8); r = 0.0_8

  call allreduce(comm, wrank, s, r)        ! each process issues its own rank
  call sync(comm)
  h = r
  call comm%destroy()
  if (any(h /= real(wsize * (wsize + 1) / 2, 8))) error stop 1
  if (wrank == 0) print *, 'quickstart_mpi: PASS (', wsize, ' ranks)'
  call MPI_Finalize()
end program quickstart_mpi
```

**The host policy and the probes.** Communicator creation always runs, in
this order: (1) topology detection and tier classification; (2) the host
policy, before this process's first NCCL call — the PCIe channel default
(`NCCL_MIN_NCHANNELS=8` when unset on a PCIe tier with more than one GPU,
measured +69 % AllReduce bus bandwidth) and the **hazard verdict**: a cached
per-host verdict (`~/.cache/edc/host_<sig>.nml`, valid 30 days, keyed on
GPU model, compute capability, driver, NCCL version, PCI bus ids, IOMMU
vendor and the kernel command line) or, on a miss, the `edc_probe` child, which validates every
element of a `cudaMemcpyPeer` ramp and of two NCCL fp64 round-trips under a
watchdog; a child that hangs is killed, a child that reports corruption
exits 3, and either verdict makes the parent set `NCCL_P2P_DISABLE=1` so the
application runs on NCCL's SHM transport with one `edc note:` line;
(3) the in-process probe on a throwaway clique: a
bandwidth microbenchmark and an fp64 every-element round-trip. A failure in
(3) is final: `stat = EDC_ECORRUPT` (or the agreed `EDC_MPI_ECORRUPT`), no
communicator, cached verdict dropped. NCCL 2.29 reads its environment once
at first initialisation, which is why every environment decision precedes
that call. `EDC_SKIP_PROBE=1` skips the child and in-process probes (a cached
verdict still applies); `EDC_PROBE_MODE=inproc|off`, `EDC_PROBE_BIN`,
`EDC_PROBE_TIMEOUT` and `EDC_HOST_CACHE` are listed below. In MPI mode the
node-local rank 0 runs the child and every rank on the node adopts the
broadcast verdict; the `pencil_create` path applies the same policy for
pencil-first applications.

**Re-create and keep-alive.** Re-creating over a live object is legal and
leak-free. For `create_all` and `decomp_create`, a *refused* re-create
(invalid arguments, agreed cross-rank refusal, out-of-range device ids)
leaves the existing live object untouched and usable; only a failure while
*building* the replacement leaves it dead and clean. For `create_from_mpi`
the promise is per rank: any nonzero `stat` leaves this rank's old
communicator live; codes 22001–22099 are agreed on every rank (no rank
adopted, the old communicator is intact everywhere), while codes from 22101
and raw codes are rank-local post-agreement outcomes (peers may already have
adopted; do not keep using the old communicator without cross-rank agreement;
the failed new handle is aborted).

**Streams and threading.** Halo work runs on the decomposition's rank stream,
`comm%stream(rank)`, a blocking CUDA stream, so work on the legacy default
stream is implicitly ordered with it (non-blocking and per-thread streams are
not); pencil operations run on stream 0 unless `stream=` is given. The
per-axis `update_halos_begin`/`_end` pair must be given the same `stream=`
(unchecked; the unpack would race the receive); the all-axes
`update_halos_end(stream=s)` orders `s` behind the exchange. `destroy()` of a
non-blocking communicator waits up to 120 s for finalize, then aborts with one
warning. The API is single-threaded: one host thread per process issues every
edc call; in single-process mode that thread drives all ranks. Group depth,
halo tuning state and probe results are plain module state without locks;
multiple host threads and thread-per-GPU are unsupported. NCCL streams are
per rank, so device-side concurrency is unaffected.

## Halo exchange (3D block decomposition)

`edc_halo` (reached through `use edc`) is a native CUDA Fortran halo layer for
3D block-decomposed structured grids, complementing cuDecomp's pencil and
transpose model. Per axis it sends
contiguous axis-3 faces directly from the field, stages strided axis-1 and
axis-2 faces through one batched strided-copy kernel and an aligned four-slot
device workspace, and turns single-rank periodic axes into a local batched
wrap.

<!-- quickstart: docs/quickstart/quickstart_halo.f90 -->
```fortran
program quickstart_halo
  !! 3D block halo exchange in MPI mode: heuristic process grid, one
  !! overlapped begin/end update, ghost cells verified. mpirun -np 1 or 2.
  !! This file IS the README listing.
  use mpi_f08
  use cudafor
  use edc, only: communicator, cartesian_decomp, decomp_create, decomp_destroy, &
                 update_halos_begin, update_halos_end, sync
  use edc_mpi, only: create_from_mpi
  implicit none
  type(communicator)     :: comm
  type(cartesian_decomp) :: d
  real(8), device, allocatable :: u(:,:,:)
  real(8), allocatable :: h(:,:,:)
  integer :: wrank, stat, istat
  character(256) :: errmsg

  call MPI_Init()
  call MPI_Comm_rank(MPI_COMM_WORLD, wrank)
  call create_from_mpi(comm, MPI_COMM_WORLD, stat=stat, errmsg=errmsg)
  if (stat /= 0) then
    print *, 'create_from_mpi: ', trim(errmsg); call MPI_Finalize(); stop 77
  end if
  call decomp_create(comm, d, gdims=[64, 64, 64], halo=[1, 1, 1], &
                     periodic=[.true., .true., .true.], stat=stat, errmsg=errmsg)  ! pdims: heuristic
  if (stat /= 0) then
    print *, 'decomp_create: ', trim(errmsg); error stop 1
  end if
  istat = cudaSetDevice(comm%device(wrank))
  allocate(u(d%shape(1), d%shape(2), d%shape(3)))          ! owned + 2*halo
  u = -1.0_8
  u(2:d%shape(1)-1, 2:d%shape(2)-1, 2:d%shape(3)-1) = real(wrank + 1, 8)  ! owned cells

  call update_halos_begin(d, u)   ! exchange on the decomp's comm stream
  ! ... interior kernels on your stream, overlapped ...
  call update_halos_end(d, u)     ! your stream now sees fresh halos
  call sync(comm)

  allocate(h(d%shape(1), d%shape(2), d%shape(3))); h = u
  if (any(h < 0.0_8)) error stop 2          ! every ghost cell was filled
  call decomp_destroy(d)
  call comm%destroy()
  if (wrank == 0) print *, 'quickstart_halo: PASS (pdims', d%pdims, ')'
  call MPI_Finalize()
end program quickstart_halo
```

**Choosing the process grid.** With `pdims` absent, the deterministic
heuristic minimises the exchanged volume per rank over all factor triples of
`nranks` and breaks ties toward splitting axis 3, then axis 2: the axes whose
faces are contiguous in Fortran layout and are sent directly without packing.
Splits of axis 1 (and, less so, axis 2) go through the staged path, whose
pack/unpack kernel is DRAM-sector bound at shallow halos: on the A100 NV12
pair the staged axis-1 face is 2.5× and the staged axis-2 face 1.4× slower
than direct at 512³ with h=1, and the kernel is at the roofline of its access
pattern, so no kernel rewrite will close that gap. For 2
ranks the heuristic already picks axis 3; for 8-rank or anisotropic grids
where it engages staged axes, pass `pdims=` (for example `[1,1,8]` or
`[1,2,4]`), use `tune_mode=HALO_TUNE_PROBE/CACHED` to let a measurement decide,
or use a deeper halo (h=4 halves the per-byte pack cost). PCIe tiers show
little of the penalty: staged within 1–4 % of direct at 256³–512³ on the
host-bridge reference at x8/x8
and within 5–10 % at Gen5 x16 per GPU, where the ~10 µs
pack + unpack cost is a larger share of a faster exchange.

`update_halos(d, u)` is the one-call blocking form. In single-process
multi-GPU mode (one decomposition per rank) use the grouped per-axis pattern
described in the `edc_halo` module header; the library refuses forms that
would hang or reorder, with `EDC_HALO_EGROUP` pointing at the fix.
`decomp_create(..., tune_mode=HALO_TUNE_CACHED)` autotunes `pdims` by
measurement (MPI path, collective) and persists verdicts in a per-machine
namelist cache (`~/.cache/edc/tune_<sig>.nml`, or `EDC_TUNE_CACHE` /
`cache_file=`); the probe measures the whole-face blocking `real64` path as
its proxy. Datatypes: `real(8)`, `real(4)`, `complex(8)`, `complex(4)` (a
complex field is carried as 2·n reals, exact for data movement; complex
reductions are intentionally not offered). Limits: the per-axis form allows at
most one direct/staged axis in flight per decomposition (`begin`/`end` paired
for the same axis and datatype; violations are refused, not corrupted); the
all-axes form (`axis` absent) tolerates two fields in flight
(`begin(u1); begin(u2); end(u1); end(u2)`, stream-ordered); per-face element
counts are limited to 2³¹−1 of one kind.

**Halo granularity (sub-chunk count).** Each decomposition resolves
`decomp%chunks`; the default is **1 (whole-face messages) on every tier**. The
pipeline sweep found K = 1 fastest in every measured row on both validated
tiers: on the NVLink reference up to 68 MB faces and on the PCIe host-bridge
reference. Sub-chunk pipelining (a two-stream
pack/comm/unpack pipeline on the all-axes overlap path) is opt-in:
`decomp_create(..., chunks=K)` or the `EDC_HALO_CHUNKS` environment variable
(precedence argument > env > tier default; clamped to `[1, HALO_MAX_CHUNKS]`;
a malformed env value is ignored with an `edc note:` line). MPI ranks adopt
the communicator-wide minimum so every neighbour pair posts an identical
message count; any K is correctness-equivalent and is validated for forced K
under `mpirun` for r8/r4/c8/c4. Single-process multi-rank mode always runs
whole-face and reports `chunks == 1`.

## Explicit-cut decompositions (1.1)

`decomp_create` also builds a decomposition from **caller-supplied cut lists**
instead of `block_range`, for applications whose grids are not one uniform
block partition: several staggered index families that must be cut at the
same physical column, weighted (load-balanced) cuts, allocations clipped to
the global extent with global index bounds, a global ghost ring no rank owns,
per-call exchange widths, and a reverse scatter-add.

```fortran
! block c of axis A owns [cutsA(c-1)+1, cutsA(c)]; cells outside [cutsA(0)+1, cutsA(p)] are
! an UNOWNED ring (allocated if inside the clip range, never exchanged)
call decomp_create(comm, d, gdims=[nx, ny, nz], halo=[h, h, 0], pdims=[px, py, 1], &
                   cuts1=icut, cuts2=jcut, clip=.true., stat=stat, errmsg=errmsg)
! allocation = owned +/- halo, CLIPPED to [1, gdims]: d%alo / d%ahi are the global indices of
! local 1 and of local shape, so a kernel may index globally after a shift of alo-1
allocate(u(d%shape(1), d%shape(2), nk))          ! nk <= gdims(3): an unsplit axis is a capacity
call update_halos(d, u, width=1)                 ! 1 <= width <= halo on every split axis
call update_halos_reduce(d, u, width=1)          ! ghost contributions ADDED into their owners, ghosts zeroed
call decomp_prealloc(d, HALO_KIND_R4)            ! workspace at init, never lazily mid-run
r = decomp_neighbor(d, di, dj, dk)               ! any process-grid offset, -1 off the grid
call decomp_set_integrity(d, HALO_INTEGRITY_EVERY)   ! in-band digest on every message (default OFF)
call update_halos(d, u, width=1, integrity=3)    ! per-call override: verify one call in 3
call update_halos(d, u, verdict=HALO_VERDICT_DEVICE) ! verified without a host wait: the verdict stays on the device
call decomp_integrity_check(d, refused, stat=stat)   ! ... and is collected where the application synchronises
call update_halos(d, v, origin=[i0, j0, k0])     ! v allocated over ITS OWN box: v(1,1,1) is global (i0,j0,k0)
! caller-packed columns between neighbours (diagonals included), verified, never unpacked by edc
call exchange_buffers(d, npair, peer_send, nw_send, peer_recv, nw_recv, sbuf, rbuf, ldb, stat=stat)
call decomp_stats(d, msgs, bytes, digests, calls)
```

Rules (all agreed across ranks by a 31-bit hash that rides the create-time
allreduce, so a divergence escapes with probability about 2⁻³¹): explicit cuts need `pdims=`; every axis is non-periodic; a cut
list is non-decreasing with `0 <= cuts(0)` and `cuts(p) <= gdims`; an empty
block or a block narrower than the halo is legal only as the first or last
block of its axis (the condition under which the two ends of every pair
compute identical rectangles — see `cut_face` in `edc_halo_grid`; the
host-only test `t80_cuts_grid` proves rectangle symmetry and corner
completeness for rank counts up to 100). An absent `cutsA=` means the
`block_range` partition on that axis. Corners and edges are completed by
the sequential axis passes with no diagonal message: the pass over axis
`a` spans the full allocated extent of the axes before it (relaying what
they delivered) and the owned extent of the axes after it. Datatypes:
`real(8)`, `real(4)`, `complex(8)`, `complex(4)`, **`integer(4)`,
`integer(8)`** (the integer kinds are also available on `block_range`
decompositions and on the overlap forms). In this release the cut mode
offers the blocking forms `update_halos` / `update_halos_reduce` only, and
cut mode and `exchange_buffers` need one rank per process (`create_from_mpi`)
or a single-rank clique — a multi-GPU `create_all` clique is refused with
`EDC_HALO_EGROUP`; every split axis stages through the workspace, and all work is enqueued on the
decomposition's stream, so a following kernel on that stream (or on the
legacy default stream) sees fresh halos. The reverse add is the one place
edc performs floating-point arithmetic on application data: a consumer that
gates results byte-for-byte builds edc with its own `-gpu=` sub-options
(`-DEDC_GPU_OPTS=flushz,nofma`), which `edc.mk` and the package config carry.

**In-band integrity.** NCCL carries no payload checksum, and a transport that
passed the init-time probe can still corrupt at run time.
On an explicit-cut decomposition every message can therefore carry a two-word
digest trailer: a 64-bit weighted sum of the message's 32-bit words (each
word multiplied by a position-dependent odd weight, so a single-word error and
a swap of two different words are both caught), seeded with a tag of the
(sender, receiver) pair so a payload from another pair fails too, appended inside the same message (no extra
message, no extra collective) and recomputed by the receiver **before**
anything is unpacked. `decomp_set_integrity(d, mode)` sets the decomposition's
default cadence and the `integrity=` keyword of `update_halos`,
`update_halos_reduce` and `exchange_buffers` overrides it per call:
`HALO_INTEGRITY_OFF` (0, the 1.0 wire format: no trailer, no length change),
`HALO_INTEGRITY_EVERY` (1), or any `n >= 2` = verify one *call* in `n` (a
per-decomposition phase counter advances once per call in SPMD program order,
so every rank makes the same choice on the same call — an application whose
ranks call unevenly must pass the cadence explicitly). A face that fails is
never unpacked, and **a refusal never ends a call early**: on a process grid
split along two or three axes the refusing rank still posts every remaining
pass, so no neighbour is left waiting for a message. The faces it relays after
the refusal may carry stale edges, so their trailers carry a mark and the
ranks that receive them refuse them too. `decomp_stats` reports messages,
bytes, digests and calls; `halo_inject_corruption(d, slot, word, bit)` is the
one-shot **test hook** that flips a bit after the trailer is written, so a
consumer's gate can prove the refusal end to end over the real transport (as
`t82` and `t84` do).

*Where the verdict is taken.* `HALO_VERDICT_HOST` (the default): the receiver
reads its verdicts back after each pass's group, which synchronises the
calling thread with the stream, with no bound on the wait, on every verified
call; the refusal is the call's own `stat` — `EDC_HALO_EDIGEST`, returned
after the last pass, on the rank that received the corrupted face and on the
ranks it relayed to. A rank that returns 0 holds verified, exact halos.
`HALO_VERDICT_DEVICE` (`decomp_set_integrity(d, mode, verdict=)` as the
decomposition's default, or the `verdict=` keyword of a call): the verdict
never leaves the device. The check kernel records it, the unpack kernel reads
it there and skips a refused face, and the call returns without waiting for
the stream — a verified exchange then costs kernels only, no host round trip,
which is what an application needs when it issues hundreds of small exchanges
between its own synchronisation points. The refusal is kept in a per-
decomposition latch; `decomp_integrity_check(d, refused [, stat] [, errmsg]
[, stream])` reads it back (this is the wait the exchange calls no longer
make: call it where the application synchronises anyway, or after its own
bounded wait), returns the number of messages refused since the previous
check and `EDC_HALO_EDIGEST` with the first refusal's particulars (corrupted
or relayed, the sending rank, the exchange-call number), and clears the
latch. Either way the refusal is **receiver-local**: fold `stat` across the
ranks, then abort — or, for `update_halos` only, repeat the call collectively
(the reverse add has already zeroed the shipped ghosts).

What the digest is not: it is a non-cryptographic linear checksum against
transport faults, not tamper protection — multi-word errors that cancel
exactly are possible in principle; it carries no call counter, so a stale
receive slot holding the *previous* call's identical-length message from the
same pair is not detected; it covers only the wire, not the caller's packing
or the unpack; and calls the cadence skips are not checked. The cadence and
the per-call `integrity=` are **part of the call's signature**: every rank
must pass the same value on the same call. edc does not agree it across ranks
(that would cost a collective per call); a rank-divergent cadence changes the
message lengths and is undefined in NCCL (a hang or a truncated receive), not
`EDC_HALO_EDIGEST`.

**Fields over their own box (`origin=`).** A field need not be the
decomposition's allocation: `update_halos(d, u, origin=[i0, j0, k0])` and
`update_halos_reduce(..., origin=)` take the global index of `u(1,1,1)`, so an
application can exchange one family's rectangles on an array allocated for
another (a superset box, or a box shifted by a staggering offset). The
rectangles are the decomposition's; on an unsplit axis the transverse range is
the array's global range clipped to the owned-by-someone range; and every
rectangle of the call must lie inside the field, else `EDC_HALO_ESHAPE`. Every
rectangle of every pass is checked before the first pass posts anything, so a
refused call has changed no cell (refuse loudly rather than address outside
the array); the check is each rank's own, against its own field.

**Neighbour buffer exchange.** `exchange_buffers(d, npair, peer_send, nw_send,
peer_recv, nw_recv, sbuf, rbuf, ldb [, integrity] [, stream] [, stat] [, errmsg] [, verdict])`
moves **caller-packed** columns — `integer(4)` or `real(4)` (moved as exact
bits), `sbuf(ldb, npair)` / `rbuf(ldb, npair)` on the device — between
process-grid neighbours, diagonals included: slot `i` sends the first
`nw_send(i)` words of `sbuf(:, i)` to `peer_send(i)` and receives `nw_recv(i)`
words from `peer_recv(i)` into `rbuf(:, i)`. The rules are the halo engine's:
`peer = -1` skips a side on **both** ends (a live slot with a zero count is
refused: that is how a one-sided skip mis-pairs silently), every peer is a
`decomp_neighbor` of this rank, at most one live send and one live receive
per peer, ONE group, peers in ascending rank order with send then receive per
peer. Columns must hold `nw + HALO_TRAILER_WORDS` words at every cadence;
received columns come back verified but are not unpacked. Under
`HALO_VERDICT_DEVICE` the call returns without waiting, a refused column is
left as received and recorded in the latch, and the caller must collect
(`decomp_integrity_check`) before anything derived from the columns leaves the
process — choose it for columns whose contents cannot harm the consumer (plain
field values), keep the host verdict for columns of indices. Violations are
`EDC_HALO_EBUF` / `EDC_HALO_EPEER` before anything is posted, identically on
every rank that makes the same call. At most `HALO_MAX_PAIRS` (64) slots per
call. Each end checks only its own arguments: `nw_send(i)` on one rank must
equal the matching `nw_recv` on its peer (with integrity on, a mismatch most
likely fails the digest; with it off, it is undefined in NCCL). `sbuf` and
`rbuf` are explicit-shape dummies: pass contiguous arrays whose leading
dimension is exactly `ldb` — an actual with a different leading dimension is
re-indexed by sequence association without a diagnostic.

## Host-MPI transport (test-only, 1.1)

`create_from_mpi(comm, world, transport=EDC_TRANSPORT_HOSTMPI)` — or
`EDC_TRANSPORT=hostmpi` in the environment, which overrides the argument —
builds a communicator with **no NCCL handle**: device = `mod(node-local rank,
GPU count)` *without* the one-rank-per-GPU refusal, no discovery, host policy
or probe, and every send/receive and collective staged through host memory
over a private duplicate of `world` (one tag, so an ordered pair's messages
match in posting order; a group's sends and receives are issued at the
outermost `end_group` as one `Isend`/`Irecv` + `Waitall`, deadlock-free for
any posting order). The pairing and group semantics are NCCL's, so the halo
engine, `exchange_buffers` and every wrapper collective run unchanged on it —
which is what lets a 4-rank two-axis decomposition run **for correctness** on
a 2-GPU host: `t83_hostmpi_transport` (np 2 and np 4), and the `*_np4_hostmpi`
arms of `t59`, `t81` and `t82`, all run wherever `mpirun` runs. Every call
synchronises (`config=`, including `blocking=`, is ignored); `comm%raw()`
carries no handle; the communicator runs no probe and reports `TIER_UNKNOWN`
(`TIER_MULTINODE` across nodes); `correctness_ok()` is true by
construction (host memory carries no P2P corruption class);
`comm%transport()` reports `EDC_TRANSPORT_NCCL` / `EDC_TRANSPORT_HOSTMPI`;
`hostmpi_requested()` (edc_mpi) reads the environment. Refusals:
`EDC_MPI_ETRANSPORT` (22010, agreed) for an unknown or rank-divergent id;
`EDC_EHOSTMPI` (23003, rank-local) when MPI reports an error. Not a
performance path, and not offered on the single-process `create_all`; the
cuDecomp pencil backend bootstraps from its own MPI communicator and is
unaffected.

## cuDecomp pencil backend (optional)

An alternative decomposition engine behind a configure flag, complementary to
the native halo layer: cuDecomp provides 2D (pencil) decompositions with
global X/Y/Z transposes (the FFT/spectral pattern) and pencil halo exchanges.
The default build (flag off) is untouched by the feature.

```sh
# one-time: build cuDecomp with the SAME HPC SDK and the SAME MPI provider
# (sm_120 needs the explicit cc list: cuDecomp's CUDA-13 default tops out at cc100)
EDC_OMPI_DIR=<provider prefix> tools/build_cudecomp.sh /path/to/cudecomp-install
cmake -B build -DCMAKE_Fortran_COMPILER=nvfortran \
  -DEDC_WITH_CUDECOMP=ON -DEDC_CUDECOMP_ROOT=/path/to/cudecomp-install
```

```fortran
use mpi_f08
use edc_pencil
type(pencil_decomp) :: pd
real(8), device, allocatable :: ux(:), uy(:)

! collective over the communicator; MPI mode only (cuDecomp bootstraps via MPI)
call pencil_create(MPI_COMM_WORLD, pd, gdims=[nx, ny, nz], &
                   pdims=[pr, pc], stat=stat, errmsg=errmsg)
allocate(ux(maxval(pd%pcount)), uy(maxval(pd%pcount)))
! ... fill the X pencil (pd%pshape/plo/phi/porder describe the layout) ...
call transpose_x_to_y(pd, ux, uy, stat=stat)          ! r4/r8/c4/c8
call update_pencil_halos(pd, ux, pencil=1, dim=3, stat=stat) ! halo-created decomps
call pencil_destroy(pd, stat=stat)
```

- **Rank-3 convenience forms.** Every transpose and `update_pencil_halos`
  generic also accepts rank-3 device arrays shaped exactly as the owning
  pencil (`pd%pshape(:, axis)`, memory order, halo-inflated); shape mismatches
  are refused with `EDC_PEN_EINVAL` before any cuDecomp call. Both buffers of
  one call must be the same rank and contiguous.
- **Collective create/destroy.** Every rank of the communicator calls them;
  failures, and divergent-but-valid arguments across ranks, are agreed
  world-wide before any rank returns; the destroy-first teardown of a
  re-create sits inside its own agreement window; a refused create leaves an
  existing live decomposition untouched. Stat codes 21001+ (`EDC_PEN_E*`).
- **`pdims=[0,0]` with `autotune=.true.`** autotunes the process grid and the
  transpose (and, for halo-created decompositions, halo) communication
  backends; the selection is read back into `pd%pdims`,
  `pd%transpose_backend`, `pd%halo_backend`. **`nccl_backends=.true.`** forces
  cuDecomp's NCCL transpose and halo backends (default: MPI backends); with
  `autotune` the winner is tuned within the NCCL family.
- **NVSHMEM backends.** `nvshmem_backends=.true.` selects cuDecomp's NVSHMEM
  family, an opt-in expert path with a symmetric-heap-aware create and
  teardown discipline. Data buffers for NVSHMEM operations must come from
  `pencil_alloc`/`pencil_dealloc` (collective under the family). Needs an
  NVSHMEM-enabled cuDecomp: `tools/build_cudecomp.sh <prefix> [source]
  [cc-list] nvshmem` (or `EDC_CUDECOMP_NVSHMEM=1`; separate `-nvshmem`
  prefix), then `-DEDC_CUDECOMP_ROOT=<that prefix>
  -DEDC_NVSHMEM_ROOT=<sdk>/comm_libs/<cuda>/nvshmem`; `-DEDC_CUDECOMP_NVSHMEM=ON`
  additionally registers the NVSHMEM tests. Validated on the A100 NV12 pair
  (SDK 26.5, NVSHMEM 3.6.5) and, with the exclusion below, on the PCIe
  host-bridge reference (SDK 26.5, NVSHMEM 3.6.5, 1.1.0-rc3): there, at SDK
  26.3 / NVSHMEM 3.5.19, the `NVSHMEM_SM` transpose candidate hung inside the
  autotune loop, so `pencil_create` excludes it on PCIe tiers itself
  (`CUDECOMP_AUTOTUNE_TRANSPOSE_BACKENDS=^NVSHMEM_SM` when the variable is
  unset).
- **Halo-created decompositions** (`halo=`, `periodic=`) carry their extents
  through every transpose; buffers are allocated at the halo-inflated
  `pd%pcount` sizes. One shared workspace (real64-typed, sized for the largest
  dtype) rides every transpose and halo call; `pd%ws_bytes` reports it.
- **Never call the pencil surface inside `begin_group`/`end_group`:** NCCL
  group state is process-wide, so cuDecomp's internal groups would fold into
  the wrapper's. Every entry point refuses with `EDC_PEN_EGROUP` (error-stop
  in debug builds), including `pencil_create` and `pencil_destroy`.
- **Pencil-first applications** get the pre-init host policy (the PCIe
  `NCCL_MIN_NCHANNELS=8` default and the hazard verdict) from `pencil_create`
  itself when it is the process's first edc entry;
  exporting the variables at launch (`eval "$(edc_doctor --export)"`) is
  equivalent. The prebuilt `cudecomp.mod` is nvfortran-version bound: build
  cuDecomp and edc with the same HPC SDK and the same MPI provider (configure
  checks `libcudecomp.so` against the provider).

## Interconnect tiers and measured baselines

The framework models four interconnect tiers. Measured columns are host-timed
edc bench numbers at 256 MB (unidirectional / bidirectional-aggregate
sendrecv, AllReduce bus bandwidth), not calibrated against nccl-tests. Every
row names its SM clock state: NCCL-only load leaves the A100s at 765–1005 MHz,
and `sudo nvidia-smi -lgc 1410,1410` is the locked state (docs/platform-notes.md P1).
The doctor and the tier tests read their reference bands from
`src/edc_bands.cuf` (per GPU per direction at 64 MiB: NVLink ring 95–165 GB/s
and bus bandwidth 105–170 GB/s; host bridge ring 10–25 and bus bandwidth
9–20 GB/s, derived from the Gen4 x16 spec: a Gen5 x16 pair measures above
that band, which the doctor does not flag).

| Tier | Detected when | Link spec (per direction) | Reference host | uni / bidi-aggregate / AR busbw (GB/s) | SM clock state |
|---|---|---|---|---|---|
| `TIER_NVLINK` | any active NVLink between the clique members | NVLink-3 (A100 class) NV12: 300 (H100 NVLink-4: 450, unmeasured) | NVLink reference: Ampere-generation data-centre pair, NV12 bridge | 176.4 / 232.3 / 122.6 | default (765–1005 MHz) |
| `TIER_NVLINK` | | | same, clocks locked | 194.8–237.6 / 363.7–372.3 / 182.0 | locked 1410 MHz |
| `TIER_PCIE_SWITCH` | P2P over a PCIe switch (PIX/MULTIPLE) | gen4 x16 ~25 / gen5 x16 ~50 usable (spec-derived) | — | unmeasured | — |
| `TIER_PCIE_HOSTBRIDGE` | P2P or SHM through the CPU root complex (PHB/NODE/SYS) | gen4 x16 ~25 / gen5 x16 ~50 usable (spec-derived); x8 links about half | PCIe host-bridge reference: Blackwell-generation workstation pair, Gen5 x16 per GPU on an HEDT platform, NODE | 46.7 / 85.7 / 40.2 (`NCCL_MIN_NCHANNELS=8`, SDK 26.5, 1.1.0-rc3) | default (the Blackwell pair boosts by itself; locked 3090 MHz within 1 %) |
| `TIER_PCIE_HOSTBRIDGE` | | | the same GPU pair on a consumer desktop CPU, x8/x8 PHB (the reference's 1.0 build; `docs/platform-notes.md` P2) | 11.6 / 21.1 / 10.9 (`NCCL_MIN_NCHANNELS=8`, SDK 26.3) | unlocked |
| `TIER_MULTINODE` | MPI ranks span more than one node | fabric-dependent | — | unmeasured | — |

Probe ring (64 MiB sendrecv, pair aggregate): NVLink reference 198.6 GB/s
default / 320.2 locked; PCIe host-bridge reference 89.3 at Gen5 x16 per GPU
(22.3 at x8/x8). 1 KB sendrecv latency: NVLink reference 25.3 µs default /
18.0 locked; PCIe host-bridge reference 16.9 on the HEDT platform (12.7 on
the single-root-complex desktop). `bench_halo` at 512³ with h=1 on the
NVLink reference: direct 77–84, staged1 31, staged2 57 GB/s; on the PCIe
host-bridge reference at Gen5 x16 per GPU: direct 75.5, staged1 68.9,
staged2 72.2 GB/s. NCCL environment variants
(`NCCL_MIN_NCHANNELS` in {8, 16}, `NCCL_PROTO`) move NVLink sendrecv by less
than 1–5 % at locked clocks, so no NVLink environment default is applied.

## Runtime environment variables

| Variable | Effect |
|---|---|
| `EDC_SKIP_PROBE=1` | Skip the child and in-process probes (topology detection and a cached hazard verdict still apply) |
| `EDC_PROBE_MODE=child\|inproc\|off` | Hazard verdict source: the `edc_probe` child (default), the in-process probe only (corruption is then `EDC_ECORRUPT`), or no verdict |
| `EDC_PROBE_BIN=<path>` | The `edc_probe` binary (default: the build tree, the configured install prefix, then PATH) |
| `EDC_PROBE_TIMEOUT=<s>` | Child watchdog in seconds (default 60); a child past it is a `P2P_HANG` verdict |
| `EDC_HOST_CACHE=<file>` | Verdict cache file (default `~/.cache/edc/host_<sig>.nml`); `edc_doctor --reset` deletes it |
| `EDC_PROBE_INJECT=child:hang\|child:corrupt\|inproc:corrupt` | Test-only fault injection (the suite's healthy-host coverage of the hazard paths) |
| `EDC_DISABLE_NVML=1` | NVML discovery off: an NVLink pair then classifies as PCIe host bridge by topology until the init probe's measured ring bandwidth (above 60 GB/s per GPU per direction) promotes it back to `TIER_NVLINK`, with one note |
| `EDC_HALO_CHUNKS=<n>` | Halo sub-chunk count (digits only, clamped to `[1, HALO_MAX_CHUNKS]`; precedence argument > env > tier default 1) |
| `EDC_TUNE_CACHE=<path>` | Tune-cache file (default `~/.cache/edc/tune_<sig>.nml`; `cache_file=` wins) |
| `EDC_TRANSPORT=hostmpi` | `create_from_mpi` builds the test-only host-MPI communicator (overrides the `transport=` argument; world rank 0 prints one note; any other value is reported as ignored) |
| `NCCL_MIN_NCHANNELS` | Read: when unset on a PCIe tier with more than one GPU, edc sets 8 before its first NCCL call |

ctest-only: `EDC_TEST_EXPECT_TIER` (the nvidia-smi tier oracle) and
`EDC_TEST_GPU_COUNT` (expected-skip roster).

## API stability (the 1.0 register)

Semantic versioning starts at 1.0.0. "Frozen" means unchanged through 1.x;
additions are minor releases; anything marked internal, escape hatch or
outside semver may change in a minor.

**Supported `use` targets** (frozen): `edc` (the umbrella), `edc_mpi`,
`edc_pencil` (cuDecomp build only). Every other module (`edc_kinds`,
`edc_comm`, `edc_collectives`, `edc_config`, `edc_discovery`, `edc_env`,
`edc_nvml`, `edc_probe`, `edc_host`, `edc_halo`, `edc_halo_grid`,
`edc_halo_pack`, `edc_halo_tune`, `edc_halo_integrity`, `edc_bands`,
`edc_version_info`) is
internal: it is
installed because transitive module resolution needs it, but its names may
move or change in a minor. `use edc` exports exactly the umbrella's `only:`
lists plus the raw `nccl` module.

**Collective surface** (frozen, closed for 1.0; additive later): `allreduce`,
`allreduce_inplace`, `broadcast`, `reduce`, `allgather`, `reduce_scatter`,
`send`, `recv`, generic over `real(8)`, `real(4)`, `integer(4)`, `integer(8)`
× array rank 1–3, plus `complex(8)`/`complex(4)` `send`/`recv`; `begin_group`,
`end_group`, `sync`. Keyword names are API:
`(comm, rank, send_d, recv_d [, op] [, root] [, peer] [, stream] [, stat] [, errmsg])`.
`broadcast` may be called in place: the same array as `send_d` and `recv_d`,
on the root and on every other rank (NCCL's in-place broadcast; the host-MPI
transport stages it), so a rank needs one buffer, not two.
`alltoall`, `gather` and `scatter` are the names a later minor will add; a
program that does a bare `use edc` and defines its own `alltoall` will fail to
compile at that minor (a loud use-association conflict, not a silent one).

**Types** (components are read-only outputs; adding a component or a
type-bound procedure is non-breaking; positional structure constructors are
unsupported):

- `communicator`: `create_all(devices, stat, errmsg, config)`, `destroy`,
  `abort`, `nranks`, `my_rank`, `device(rank)`, `stream(rank)`, `tier`,
  `probed_bw_gbs`, `p2p_ok`, `correctness_ok`, `is_live`, `async_error(rank)`;
  `raw(rank)` is the escape hatch (below); `adopt_mpi_rank` is public because
  `edc_mpi` calls it and carries no compatibility promise.
- `config`: `%blocking`, `%comm_name`; `fill_nccl()` returns the SDK's
  `type(ncclConfig)` (escape hatch, outside semver).
- `gpu_topology` (from `discover`), `classify_tier`, `describe_topology`.
- `cartesian_decomp`: `gdims, pdims, coords, lo, hi, shape, halo, periodic,
  neighbors, chunks` (read-only) and, since 1.1, `alo, ahi, explicit_cuts, clip`;
  `decomp_create(comm, decomp, gdims, halo [, rank] [, pdims] [, periodic] [, tune_mode] [, cache_file] [, chunks] [, stat] [, errmsg] [, cuts1] [, cuts2] [, cuts3] [, clip])`,
  `decomp_destroy`, `update_halos`, `update_halos_begin`, `update_halos_end`
  `(decomp, u [, axis] [, stream] [, stat] [, errmsg] [, width])`; since 1.1
  `update_halos_reduce(decomp, u [, width] [, stream] [, stat] [, errmsg] [, integrity] [, origin] [, verdict])`,
  `update_halos(... [, origin])` (the global index of `u(1,1,1)`, cut mode),
  `decomp_prealloc(decomp, kind [, stat] [, errmsg])`, `decomp_neighbor(decomp, di, dj, dk)`,
  `update_halos(... [, integrity] [, origin] [, verdict])`,
  `decomp_set_integrity(decomp, mode [, stat] [, errmsg] [, verdict])`,
  `decomp_integrity_check(decomp, refused [, stat] [, errmsg] [, stream])` (collects the device-side verdicts),
  `exchange_buffers(decomp, npair, peer_send, nw_send, peer_recv, nw_recv, sbuf, rbuf, ldb [, integrity] [, stream] [, stat] [, errmsg] [, verdict])`
  (`integer(4)` and `real(4)` columns), `decomp_stats(decomp, msgs, bytes, digests, calls)`,
  `decomp_reset_stats(decomp)`, `decomp_workspace(decomp, kind, addr, nbytes)` (the device address
  and size of one kind's workspace, for a consumer's allocation manifest; the digest scratch, two 64-entry device arrays and the 8-word latch per decomposition, is not included), the test hook
  `halo_inject_corruption(decomp, slot, word, bit)`;
  constants `HALO_TUNE_NONE/PROBE/CACHED`, `HALO_MAX_CHUNKS`, `HALO_KIND_R8/R4/C8/C4/I4/I8`,
  `HALO_INTEGRITY_OFF/EVERY`, `HALO_VERDICT_HOST/DEVICE`, `HALO_TRAILER_WORDS`, `HALO_MAX_PAIRS`;
  the halo generics are additionally generic over `integer(4)`/`integer(8)`.
- `edc_mpi`: `create_from_mpi(comm, world [, stat] [, errmsg] [, config] [, transport])`,
  `hostmpi_requested()`; `communicator%transport()`; constants `EDC_TRANSPORT_NCCL`,
  `EDC_TRANSPORT_HOSTMPI` (1.1);
  the `EDC_MPI_E*` constants, `mpi_code_name(code)`.
- `edc_pencil`: `pencil_decomp` (`gdims, pdims, halo, periodic, nranks,
  my_rank, nccl_backends, nvshmem_backends, autotuned, pshape, plo, phi,
  porder, pcount, ws_bytes, transpose_backend, halo_backend`; the two backend
  enums carry cuDecomp's values, outside semver),
  `pencil_create(comm, pd, gdims, pdims [, halo] [, periodic] [, autotune] [, nccl_backends] [, nvshmem_backends] [, stat] [, errmsg])`,
  `pencil_destroy`, `pencil_alloc`/`pencil_dealloc`, `transpose_x_to_y`,
  `transpose_y_to_z`, `transpose_z_to_y`, `transpose_y_to_x`,
  `update_pencil_halos` (rank-1 and rank-3, four kinds), the `EDC_PEN_E*`
  constants.

**Raw NCCL.** `use edc` re-exports the HPC SDK's `nccl` module wholesale. That
surface floats with the SDK (26.3 and 26.5 differ) and is outside edc's
semver, as is anything reached through `comm%raw(rank)`, `comm%stream(rank)`
and `comm%device(rank)`. Escape-hatch recipe (26.5+):
`istat = cudaSetDevice(comm%device(r)); call begin_group(); rc = ncclAllToAll(send, recv, count, ncclFloat64, comm%raw(r), comm%stream(r)); call end_group()`.
**Never call `ncclGroupStart`/`ncclGroupEnd` directly around wrapper, halo or
pencil calls:** the wrapper's guards read only its own group counter, so a
raw group makes per-axis halo begins refuse and lets a raw group around
`update_halos_end` unpack stale data undetected.

**Error contract.** Every entry point takes optional `stat`/`errmsg`; without
`stat`, a failure prints `edc FATAL …` and error-stops. Stat map (linted at
configure time by `cmake/EdcStatLint.cmake`):

| Value | Meaning |
|---|---|
| 0 | success |
| −1 | `check()` refuses to report a failure as 0 (NCCL result 0 with an error); `comm%async_error()` "query failed" |
| 1..7 | raw `ncclResult` of the failing call (7 = `ncclInProgress` on a non-blocking communicator: poll `comm%async_error`) |
| 1..~10000 | raw `cudaError` of the failing CUDA call, **overlapping 1..7**; the `errmsg` prefix (`<op>/cudaSetDevice` vs `<op>`) tells them apart |
| 20001–20999 | halo layer `EDC_HALO_E*` (20001–20012 used; `EDC_HALO_ECUTS` 20009 = a malformed explicit cut list; `EDC_HALO_EDIGEST` 20010 = a received message failed its in-band digest or was relayed by a rank that had refused one; that message is not unpacked, every pass was still posted; returned by the exchange call under the host verdict and by `decomp_integrity_check` under the device verdict; `EDC_HALO_EBUF` 20011 / `EDC_HALO_EPEER` 20012 = the `exchange_buffers` caller contract) |
| 21001–21999 | pencil layer `EDC_PEN_E*` (21007 reserved, never returned) |
| 22001–22099 | `create_from_mpi` agreed refusals, identical on every rank, no rank adopted, live communicator intact (`EDC_MPI_EDEVCOUNT` … `EDC_MPI_EUID` in pipeline order; `EDC_MPI_ECORRUPT` = 22009; `EDC_MPI_ETRANSPORT` = 22010, a bad or rank-divergent `transport=`) |
| 22101–22199 | `create_from_mpi` rank-local post-agreement (`EDC_MPI_ETIMEOUT`; raw NCCL/CUDA codes can also surface here) |
| 23001–23999 | core `EDC_E*` (`EDC_ECOUNT` 23001: a buffer of more than 2³¹−1 elements; `EDC_ECORRUPT` 23002: fp64 corruption over a transport the process can no longer change; `EDC_EHOSTMPI` 23003: the host-MPI transport reported an MPI error) |
| ≥ 24000 | unassigned (a new family is a minor release) |

Peer-failure rule (uniform across `create_from_mpi`, `decomp_create`,
`pencil_create`): every rank returns the same agreed code; the rank that
failed locally reports its own text, healthy ranks report
`… failed on another rank (<SYMBOL> = n)`. Divergent-but-valid arguments
across ranks are an agreed refusal too (`EDC_HALO_EGRID`/`EINVAL`,
`EDC_PEN_EINVAL`), naming the argument.

**Contracts frozen at 1.0.0:** the halo in-flight rule above; the default
streams (halo work on `comm%stream(rank)`, pencil work on stream 0 unless
`stream=` is given; per-axis `begin`/`end` must share `stream=`); the
120 s finalize wait on `destroy()` of a non-blocking communicator; the
per-buffer count limit (`EDC_ECOUNT`); the sub-chunk default of 1 on every
tier (tier defaults are re-tunable in a minor; `chunks=`/`EDC_HALO_CHUNKS`
stay); the tune cache as a namelist file `~/.cache/edc/tune_<sig>.nml` (or
`EDC_TUNE_CACHE`/`cache_file=`) with `TUNE_SCHEMA = 1`, keyed by
`(nranks, gdims, halo)`, last match wins, host signature
`<gpu>-sm<cc>-<TIER>-nccl<ver>-edc<MAJOR>.<MINOR>` (every minor re-tunes; a
schema bump orphans old files, never a read failure).

**Build and package contract:** `find_package(edc CONFIG [COMPONENTS mpi pencil])`
provides `edc::edc`, `edc::mpi`, `edc::pencil` (plus `edc::mpi_provider`);
the configure options listed above; installed names `libedc.a`,
`libedc_mpi.a`, `libedc_pencil.a`, `include/edc/*.mod`, `bin/edc_doctor`,
`bin/edc_probe`, `share/edc/edc.mk`, `share/edc/VERSION`; static only; installs are not relocatable and are bound to
one nvfortran major (a minor difference warns and is checked by compiling
`use edc`).

## Using edc from your own project

Three CMake routes and one Makefile route. In every case the CUDA Fortran
flags (`-cuda -cudalib=nccl -gpu=<archs>`) are usage requirements of
`edc::edc`, so a plain `.f90` that does `use edc` needs no flags of its own,
only nvfortran (`-DCMAKE_Fortran_COMPILER=nvfortran`) and
`project(... LANGUAGES Fortran)`.

```cmake
cmake_minimum_required(VERSION 3.20)
project(app LANGUAGES Fortran)
# (A) installed prefix:  cmake -B build -DCMAKE_Fortran_COMPILER=nvfortran -DCMAKE_PREFIX_PATH=<prefix>
find_package(edc CONFIG REQUIRED)                # + COMPONENTS mpi pencil as needed
# (B) checkout as a subdirectory:
#   add_subdirectory(path/to/easy-distributed-cuf edc_build)
# (C) FetchContent (tests/bench/tools are OFF below top level; add -DEDC_GPU_ARCHS=cc80 for a lean build):
#   include(FetchContent)
#   FetchContent_Declare(edc GIT_REPOSITORY <url>/easy-distributed-cuf.git GIT_TAG v1.1.0-rc2)
#   FetchContent_MakeAvailable(edc)
add_executable(app app.f90)
target_link_libraries(app PRIVATE edc::edc)      # + edc::mpi for create_from_mpi,
                                                 #   edc::pencil for the cuDecomp backend
```

Install with `cmake --install build --prefix <prefix>`. The install carries
`lib/libedc*.a`, `include/edc/*.mod`, `lib/cmake/edc/edcConfig.cmake`
(records the HPC SDK, MPI provider, cuDecomp and NVSHMEM roots; refuses a
different nvfortran major, warns on a minor difference and re-checks the
module format by compiling `use edc`; re-seeds FindMPI from the recorded
provider and refuses another `libmpi`), `bin/edc_doctor`, `bin/edc_probe`
(the hazard-probe child the library runs at create time), `share/edc/edc.mk`
(the flag line for Makefiles: `include <prefix>/share/edc/edc.mk` and use
`$(EDC_FC) $(EDC_FCFLAGS) $(EDC_MPI_FCFLAGS) … $(EDC_LDFLAGS) $(EDC_PENCIL_LIBS) $(EDC_MPI_LIBS) $(EDC_LIBS)`),
`share/edc/VERSION` (the version string, for dependants' checks),
`share/edc/quickstart/` (the listings above plus a find_package consumer),
`share/edc/build_cudecomp.sh` and `share/edc/smoke_installed.sh` (verifies
an installed prefix from the outside). Consumer Fortran units compile with
the library's `-gpu` list appended; adding your own `-gpu=` is fine,
overriding it is unsupported. A non-Fortran main must link with the Fortran driver
(`set_target_properties(app PROPERTIES LINKER_LANGUAGE Fortran)` plus
`-c++libs`) or with nvc++ and `${edc_LINK_FLAGS} -fortranlibs`. ctest `t90`
to `t93` build exactly these four routes against the checkout and a stage
install.

## Repository layout

| Path | Content |
|---|---|
| `src/` | The library: `edc.cuf` (umbrella), `edc_comm`, `edc_collectives` (+ `.inc` templates), `edc_discovery`, `edc_nvml`, `edc_probe`, `edc_host` (hazard verdict and pre-init policy), `edc_config`, `edc_halo*`, `edc_pencil*`, `edc_mpi.f90`, `edc_bands`, `edc_kinds`, `edc_env` |
| `tools/` | `doctor.cuf` (edc_doctor), `edc_probe.cuf` (the hazard-probe child), `build_cudecomp.sh`, `smoke_installed.sh.in` (installed as `share/edc/smoke_installed.sh`) |
| `cmake/` | GPU-arch probe, tier oracle, stat-map lint, package config and `edc.mk` templates |
| `docs/` | The documents listed at the top, the quickstart programs, the FORD project file |

Building the library needs only `src/`, `cmake/`, `tools/`, `CMakeLists.txt`,
`VERSION`, `LICENSE` and `NOTICE`.
`docs/quickstart` is not needed to build: when present, its examples and
`share/edc/smoke_installed.sh` (which builds them against the install) are
installed.

## License

MIT (`LICENSE`). Third-party attributions and trademark statement: `NOTICE`.
easy-distributed-cuf is an independent work and is not affiliated with,
sponsored by, or endorsed by NVIDIA Corporation.
