---
project: easy-distributed-cuf (edc)
summary: A multi-GPU scaling framework for CUDA Fortran, built on NVIDIA's
         NCCL binding.
author: Longleaf Software
src_dir: ../src
output_dir: ./ford_output
docmark: '!'
predocmark: '>'
display: public
source: false
graph: false
fpp_extensions: cuf
preprocess: true
---

FORD documentation index for easy-distributed-cuf (edc). Every public
entity carries `!!` doc comments. Build with `ford docs/ford.md` (FORD is
optional; the build does not depend on it).

Note on `EDC_DEBUG`: no `macro:` entry is set on purpose. The debug guards
in `src/` are `#ifdef EDC_DEBUG` (presence-tested, not value-tested), so
the former `macro: EDC_DEBUG=0` line DEFINED the symbol and would have
documented the debug variant. Leaving it undefined documents the default
(non-debug) build — the same variant the CMake option `EDC_DEBUG=OFF`
produces (`-DEDC_DEBUG` is added only in debug trees).
