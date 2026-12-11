# Platform notes

Behaviour of the hardware, drivers and launchers that affects what you measure
or how you launch, but is not a defect of easy-distributed-cuf. The
reference hosts are described in [`validation.md`](validation.md).

## P1. NCCL throughput on the A100-class pair depends on the SM clock state

Under NCCL-only load the Ampere-generation GPUs of the NVLink reference sit
at 765–1005 MHz SM clock (no throttle reason reported) and every P2P and
collective figure is correspondingly low. With clocks locked
(`sudo nvidia-smi -lgc 1410,1410`, restore with `-rgc`) or after a
GPU-warming run the same binaries measure sendrecv 232 → 372 GB/s
bidirectional, allreduce bus bandwidth 120 → 182 GB/s. Every NVLink
number in the documentation names its clock state; the doctor prints
`clocks.sm` per GPU next to its probe numbers and says when the clock stayed
below boost. A measurement hazard, not a library defect. The
Blackwell-generation workstation pair of the PCIe host-bridge reference
boosts by itself under NCCL-only load (2.6–2.9 GHz sampled during the
1.1.0-rc3 benches; locking at 3090 MHz moved the rows by under 1 %), so this note is an A100-class effect.

## P2. Consumer-platform lane bifurcation caps the PCIe tier low

On consumer desktop platforms, populating two GPU slots bifurcates the CPU's
x16 into x8 + x8. Measured on the PCIe host-bridge reference at its 1.0
build (desktop CPU, x8/x8, PHB): about 11.6 GB/s unidirectional and 21 GB/s
bidirectional aggregate sendrecv, 10.9 GB/s AllReduce bus bandwidth, the low
end of the host-bridge band. Not a fault. The doctor prints the link width
per GPU and says so when it is narrower than x16. For the full x16 tier use a
platform with two x16 CPU slots (Threadripper / EPYC class): the same GPU
pair moved to a Threadripper-class HEDT platform with a Gen5 x16 root port
per GPU (NODE topology; the reference's build since the 1.1.0-rc3
revalidation) measures 46.7 GB/s unidirectional, 85.7 GB/s bidirectional
aggregate and 40.2 GB/s AllReduce bus bandwidth at default clocks, about
4× the x8/x8
figures, with the 1 KB sendrecv latency at 16.9 µs against 12.7 µs on the
single-root-complex desktop. That is above the host-bridge band in
`src/edc_bands.cuf` (10–25 GB/s per GPU per direction, derived from the Gen4
x16 spec); the doctor has no above-band check and its band label still
names the x8/x8 build, a source follow-up for a later candidate. NVML's
current-link-generation readout downshifts at idle: trust the width,
qualify the generation.

## P3. Other platform notes

- **GeForce Blackwell has P2P disabled; the workstation Blackwell parts
  support it.** Same silicon family, different driver policy. Do not
  extrapolate P2P behaviour between them.
- **Intel Xeon mesh-architecture hosts are poor PCIe P2P platforms.**
  Skylake-SP and later place PCIe controllers on separate mesh stops and
  route P2P traffic across the mesh, giving materially lower and more
  variable P2P bandwidth (2–3×) than AMD single-root platforms.
- **NCCL 2.29 on PCIe:** LSA/device-initiated paths are no longer gated by
  `NCCL_P2P_LEVEL` (changed after 2.28.3), and NCCL's built-in symmetric
  kernels are enabled only on fully connected NVLink systems. PCIe tiers
  remain correctness-equal, performance-reduced, never refused.

## P4. Open MPI 5 / prterun applies MPMD `-x VAR=` to every app context

Under HPC-X 2.50 (Open MPI 5.0.10rc2, `prterun`),
`mpirun -np 1 -x CUDA_VISIBLE_DEVICES= a : -np 1 a` exports the variable to
both app contexts. The launcher-neutral form, used by the t32 registration,
wraps one context in `/usr/bin/env CUDA_VISIBLE_DEVICES= a`. Prefer
`/usr/bin/env` or an `export` in a wrapper script over per-context `-x`.

## P5. Xid 62/154 (GSP firmware) faults on Blackwell workstation GPUs under sustained compute

Reported by others under long compute runs on this GPU family; not observed
on either reference host (every recorded soak ends with an `NVRM: Xid` delta
of 0, including the 1.1.0-rc3 revalidation of the PCIe host-bridge reference,
whose Blackwell pair ran the five-tree matrix, 450 create-rate launches, the
benches and the 2 h soak with zero `NVRM: Xid` lines in the kernel log before
and after).
`edc_doctor` counts `NVRM: Xid` lines in the kernel log where it is
readable; event-based Xid
monitoring through NVML is outside the library's scope. After long runs on
this GPU family check `sudo dmesg | grep "NVRM: Xid"`.

## P6. Intermittent abort in the init probe's NCCL teardown under HPC-X / UCX — not reproduced on either reference host at the current kernel/driver

In MPI mode, roughly one communicator creation in a hundred aborted on the
NVLink reference (kernel 5.14.0-687.42.1, driver 610.57.04, NCCL 2.29.3,
HPC-X 2.50 / UCX 1.21) with `double free or corruption (out)` on the
node-local rank 0. The stack runs from `ncclCommDestroy` in the init probe's
`teardown()` (`src/edc_probe.cuf`, reached from `create_from_mpi` in
`src/edc_mpi.f90`) through UCX's CUDA memory hook (`ucm_cuMemUnmap`, the
default `UCX_MEM_CUDA_HOOK_MODE=bistro`) into libcuda's `cuMemUnmap`. The
process dies at create time, before any application data exists; no
corruption of user data is involved. Seen in the 1.0.0-rc2 2-hour soak (one
create/destroy cycle in ten loops) and in t30, t58 and t18b runs.

Serial t30 launches measured 2026-09-02: rc2 default 1 in 219;
`NCCL_CUMEM_ENABLE=0` 0 in 100; `UCX_MEM_CUDA_HOOK_MODE=none` 0 in 100; the
rc1 binary 0 in 100.

Re-measured 2026-11-03 after a kernel (687.64.1) and driver (615.71.10)
update, five arms interleaved, 240 launches each: **0 failures in 1200**,
including the very rc2 binary that failed in September (0 in 240) and the
1.1 tree at default settings (0 in 240).
At the September rate, zero in the 480 default-setting launches would happen
less than 1 % of the time, and the probe's teardown code is unchanged since
rc1: the evidence points to the platform (kernel/driver), not the library.
The 1.1.0-rc2 release matrix (seven trees) and its 2-hour soak (nine loops,
each with 50+ create/destroy cycles) ran clean on the same platform, as did the 1.1.0-rc3 matrix and soak and, on
kernel 5.14.0-741.22.1 with driver 620.70.06, the 1.1.0-rc4 matrix and soak.
On the
PCIe host-bridge reference (1.1.0-rc3
revalidation, 2026-11-03: kernel 5.14.0-687.65.1, driver 615.71.10, HPC-X
2.50 with its UCX) the create-rate measurement found **0 failures in 450**
launches, 150 per arm (default, `NCCL_CUMEM_ENABLE=0`,
`UCX_MEM_CUDA_HOOK_MODE=none`), and the
2 h soak there (11 loops, 50+ create/destroy cycles each) ran clean. The
1.1.0-rc4 run of 2026-11-19 (kernel 5.14.0-741.22.1, driver 620.70.06)
measured 0 failures in 450 again and its
2 h soak (10 loops) ran clean. Not reproduced on either reference host at
the current kernel/driver level.

**Workaround if it appears.** Launch with
`mpirun -x NCCL_CUMEM_ENABLE=0` (NCCL then allocates through the runtime
instead of the cuMem virtual-memory API that UCX's `cuMemUnmap` hook
intercepts) or `-x UCX_MEM_CUDA_HOOK_MODE=none`.
