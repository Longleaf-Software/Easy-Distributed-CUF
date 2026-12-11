! Template: batched 3D strided-copy kernel + launchers for one datatype.
! Instantiated by edc_halo_pack.cuf with:
!   EDC_T        declared type            (e.g. real(real64))
!   EDC_ZERO     the zero of that type    (e.g. 0.0_real64)
!   EDC_K_COPY1  single-copy kernel name
!   EDC_K_COPY2  two-copy   kernel name
!   EDC_L_COPY1  single-copy launcher name
!   EDC_L_COPY2  two-copy   launcher name
!   EDC_K_ADD1   single-region ADD kernel name   (dst = dst + src; the reverse halo)
!   EDC_L_ADD1   its launcher
!   EDC_K_FILL1  single-region zero-fill kernel   (dst = 0; ghost reset after a reverse)
!   EDC_L_FILL1  its launcher
!   EDC_K_COPY1G / EDC_L_COPY1G   single-copy kernel and launcher with a device GUARD
!   EDC_K_ADD1G  / EDC_L_ADD1G    the same for the ADD
!
! The guarded forms take a device integer(int32) array and a slot: the kernel
! does nothing when guard(gslot) /= 0.  They are the unpack of an
! integrity-verified exchange whose verdict stays on the device
! (HALO_VERDICT_DEVICE): the receiver's check kernel writes the verdict, the
! unpack reads it there, and the host never waits for it.  The unguarded
! kernels are unchanged, so every other path keeps its code and its timing.
!
! A copy is a 3D region walked linearly: column (fastest, unit stride on
! BOTH sides), then row, then depth — coordinates recovered by div/mod
! (design notes §1.3). Offsets are 0-based element offsets into the flat
! dst/src arrays; strides are in elements. The two-copy kernel splits the
! grid in half, one half per face, so both faces of an axis are one launch.

  attributes(global) subroutine EDC_K_COPY1(dst, src, npen, width, height, &
      d_rs, d_ps, s_rs, s_ps, d_off, s_off)
    EDC_T, device :: dst(*)
    EDC_T, device :: src(*)
    integer(int64), value :: npen, width, height
    integer(int64), value :: d_rs, d_ps, s_rs, s_ps
    integer(int64), value :: d_off, s_off
    integer(int64) :: lin, tid, gstride, cc, rr, dd
    tid = int(blockIdx%x - 1, int64) * blockDim%x + (threadIdx%x - 1)
    gstride = int(gridDim%x, int64) * blockDim%x
    do lin = tid, npen - 1, gstride
      cc = mod(lin, width)
      rr = mod(lin / width, height)
      dd = lin / (width * height)
      dst(d_off + cc + rr*d_rs + dd*d_ps + 1) = &
      src(s_off + cc + rr*s_rs + dd*s_ps + 1)
    end do
  end subroutine EDC_K_COPY1

  attributes(global) subroutine EDC_K_COPY2(dst, src, npen, width, height, &
      d_rs, d_ps, s_rs, s_ps, d_off1, s_off1, d_off2, s_off2)
    EDC_T, device :: dst(*)
    EDC_T, device :: src(*)
    integer(int64), value :: npen, width, height
    integer(int64), value :: d_rs, d_ps, s_rs, s_ps
    integer(int64), value :: d_off1, s_off1, d_off2, s_off2
    integer(int64) :: lin, tid, gstride, cc, rr, dd, dof, sof
    integer :: bpc
    bpc = gridDim%x / 2
    if (blockIdx%x <= bpc) then
      dof = d_off1
      sof = s_off1
      tid = int(blockIdx%x - 1, int64) * blockDim%x + (threadIdx%x - 1)
    else
      dof = d_off2
      sof = s_off2
      tid = int(blockIdx%x - 1 - bpc, int64) * blockDim%x + (threadIdx%x - 1)
    end if
    gstride = int(bpc, int64) * blockDim%x
    do lin = tid, npen - 1, gstride
      cc = mod(lin, width)
      rr = mod(lin / width, height)
      dd = lin / (width * height)
      dst(dof + cc + rr*d_rs + dd*d_ps + 1) = &
      src(sof + cc + rr*s_rs + dd*s_ps + 1)
    end do
  end subroutine EDC_K_COPY2

  subroutine EDC_L_COPY1(dst, src, fx, fy, fz, d_rs, d_ps, s_rs, s_ps, &
                        d_off, s_off, num_sms, stream, stat, errmsg)
    !! Launch one strided 3D copy of extents (fx, fy, fz) on `stream`.
    EDC_T, device,   intent(inout)       :: dst(*)
    EDC_T, device,   intent(in)          :: src(*)
    integer(int64), intent(in)          :: fx, fy, fz
    integer(int64), intent(in)          :: d_rs, d_ps, s_rs, s_ps
    integer(int64), intent(in)          :: d_off, s_off
    integer,        intent(in)          :: num_sms
    integer(cuda_stream_kind), intent(in) :: stream
    integer,        intent(out), optional :: stat
    character(*),   intent(out), optional :: errmsg
    integer(int64) :: npen
    integer :: bpc, istat
    npen = fx * fy * fz
    if (npen <= 0) then
      call halo_ok(stat, errmsg)
      return
    end if
    bpc = copy_blocks(npen, 1, num_sms)
    call EDC_K_COPY1<<<bpc, HALO_COPY_NTHREADS, 0, stream>>> &
         (dst, src, npen, fx, fy, d_rs, d_ps, s_rs, s_ps, d_off, s_off)
    istat = cudaGetLastError()
    call check_cuda(istat, 'halo_copy1/launch', -1, stat, errmsg)
  end subroutine EDC_L_COPY1

  subroutine EDC_L_COPY2(dst, src, fx, fy, fz, d_rs, d_ps, s_rs, s_ps, &
                        d_off1, s_off1, d_off2, s_off2, num_sms, stream, &
                        stat, errmsg)
    !! Launch BOTH faces of an axis (same extents/strides, different
    !! offsets) as one batched kernel, half the grid per face.
    EDC_T, device,   intent(inout)       :: dst(*)
    EDC_T, device,   intent(in)          :: src(*)
    integer(int64), intent(in)          :: fx, fy, fz
    integer(int64), intent(in)          :: d_rs, d_ps, s_rs, s_ps
    integer(int64), intent(in)          :: d_off1, s_off1, d_off2, s_off2
    integer,        intent(in)          :: num_sms
    integer(cuda_stream_kind), intent(in) :: stream
    integer,        intent(out), optional :: stat
    character(*),   intent(out), optional :: errmsg
    integer(int64) :: npen
    integer :: bpc, istat
    npen = fx * fy * fz
    if (npen <= 0) then
      call halo_ok(stat, errmsg)
      return
    end if
    bpc = copy_blocks(npen, 2, num_sms)
    call EDC_K_COPY2<<<2*bpc, HALO_COPY_NTHREADS, 0, stream>>> &
         (dst, src, npen, fx, fy, d_rs, d_ps, s_rs, s_ps, &
          d_off1, s_off1, d_off2, s_off2)
    istat = cudaGetLastError()
    call check_cuda(istat, 'halo_copy2/launch', -1, stat, errmsg)
  end subroutine EDC_L_COPY2

  attributes(global) subroutine EDC_K_ADD1(dst, src, npen, width, height, &
      d_rs, d_ps, s_rs, s_ps, d_off, s_off)
    !! Same walk as EDC_K_COPY1, accumulating: one thread per destination
    !! cell, so there is no intra-kernel add order to get wrong -- the order
    !! that matters is the order of the REGIONS, which the caller fixes.
    EDC_T, device :: dst(*)
    EDC_T, device :: src(*)
    integer(int64), value :: npen, width, height
    integer(int64), value :: d_rs, d_ps, s_rs, s_ps
    integer(int64), value :: d_off, s_off
    integer(int64) :: lin, tid, gstride, cc, rr, dd
    tid = int(blockIdx%x - 1, int64) * blockDim%x + (threadIdx%x - 1)
    gstride = int(gridDim%x, int64) * blockDim%x
    do lin = tid, npen - 1, gstride
      cc = mod(lin, width)
      rr = mod(lin / width, height)
      dd = lin / (width * height)
      dst(d_off + cc + rr*d_rs + dd*d_ps + 1) = &
      dst(d_off + cc + rr*d_rs + dd*d_ps + 1) + src(s_off + cc + rr*s_rs + dd*s_ps + 1)
    end do
  end subroutine EDC_K_ADD1

  attributes(global) subroutine EDC_K_FILL1(dst, npen, width, height, d_rs, d_ps, d_off)
    EDC_T, device :: dst(*)
    integer(int64), value :: npen, width, height
    integer(int64), value :: d_rs, d_ps, d_off
    integer(int64) :: lin, tid, gstride, cc, rr, dd
    tid = int(blockIdx%x - 1, int64) * blockDim%x + (threadIdx%x - 1)
    gstride = int(gridDim%x, int64) * blockDim%x
    do lin = tid, npen - 1, gstride
      cc = mod(lin, width)
      rr = mod(lin / width, height)
      dd = lin / (width * height)
      dst(d_off + cc + rr*d_rs + dd*d_ps + 1) = EDC_ZERO
    end do
  end subroutine EDC_K_FILL1

  subroutine EDC_L_ADD1(dst, src, fx, fy, fz, d_rs, d_ps, s_rs, s_ps, &
                       d_off, s_off, num_sms, stream, stat, errmsg)
    !! Launch one strided 3D ACCUMULATE (dst += src) of extents (fx, fy, fz).
    EDC_T, device,   intent(inout)       :: dst(*)
    EDC_T, device,   intent(in)          :: src(*)
    integer(int64), intent(in)          :: fx, fy, fz
    integer(int64), intent(in)          :: d_rs, d_ps, s_rs, s_ps
    integer(int64), intent(in)          :: d_off, s_off
    integer,        intent(in)          :: num_sms
    integer(cuda_stream_kind), intent(in) :: stream
    integer,        intent(out), optional :: stat
    character(*),   intent(out), optional :: errmsg
    integer(int64) :: npen
    integer :: bpc, istat
    npen = fx * fy * fz
    if (npen <= 0) then
      call halo_ok(stat, errmsg)
      return
    end if
    bpc = copy_blocks(npen, 1, num_sms)
    call EDC_K_ADD1<<<bpc, HALO_COPY_NTHREADS, 0, stream>>> &
         (dst, src, npen, fx, fy, d_rs, d_ps, s_rs, s_ps, d_off, s_off)
    istat = cudaGetLastError()
    call check_cuda(istat, 'halo_add1/launch', -1, stat, errmsg)
  end subroutine EDC_L_ADD1

  subroutine EDC_L_FILL1(dst, fx, fy, fz, d_rs, d_ps, d_off, num_sms, stream, stat, errmsg)
    !! Launch one strided 3D zero-fill of extents (fx, fy, fz).
    EDC_T, device,   intent(inout)       :: dst(*)
    integer(int64), intent(in)          :: fx, fy, fz
    integer(int64), intent(in)          :: d_rs, d_ps, d_off
    integer,        intent(in)          :: num_sms
    integer(cuda_stream_kind), intent(in) :: stream
    integer,        intent(out), optional :: stat
    character(*),   intent(out), optional :: errmsg
    integer(int64) :: npen
    integer :: bpc, istat
    npen = fx * fy * fz
    if (npen <= 0) then
      call halo_ok(stat, errmsg)
      return
    end if
    bpc = copy_blocks(npen, 1, num_sms)
    call EDC_K_FILL1<<<bpc, HALO_COPY_NTHREADS, 0, stream>>> &
         (dst, npen, fx, fy, d_rs, d_ps, d_off)
    istat = cudaGetLastError()
    call check_cuda(istat, 'halo_fill1/launch', -1, stat, errmsg)
  end subroutine EDC_L_FILL1

  attributes(global) subroutine EDC_K_COPY1G(dst, src, npen, width, height, &
      d_rs, d_ps, s_rs, s_ps, d_off, s_off, guard, gslot)
    !! EDC_K_COPY1 behind a device guard: a refused face is not unpacked.
    EDC_T, device :: dst(*)
    EDC_T, device :: src(*)
    integer(int64), value :: npen, width, height
    integer(int64), value :: d_rs, d_ps, s_rs, s_ps
    integer(int64), value :: d_off, s_off
    integer(int32), device :: guard(*)
    integer, value :: gslot
    integer(int64) :: lin, tid, gstride, cc, rr, dd
    if (guard(gslot) /= 0) return
    tid = int(blockIdx%x - 1, int64) * blockDim%x + (threadIdx%x - 1)
    gstride = int(gridDim%x, int64) * blockDim%x
    do lin = tid, npen - 1, gstride
      cc = mod(lin, width)
      rr = mod(lin / width, height)
      dd = lin / (width * height)
      dst(d_off + cc + rr*d_rs + dd*d_ps + 1) = &
      src(s_off + cc + rr*s_rs + dd*s_ps + 1)
    end do
  end subroutine EDC_K_COPY1G

  attributes(global) subroutine EDC_K_ADD1G(dst, src, npen, width, height, &
      d_rs, d_ps, s_rs, s_ps, d_off, s_off, guard, gslot)
    !! EDC_K_ADD1 behind a device guard: a refused face is not added.
    EDC_T, device :: dst(*)
    EDC_T, device :: src(*)
    integer(int64), value :: npen, width, height
    integer(int64), value :: d_rs, d_ps, s_rs, s_ps
    integer(int64), value :: d_off, s_off
    integer(int32), device :: guard(*)
    integer, value :: gslot
    integer(int64) :: lin, tid, gstride, cc, rr, dd
    if (guard(gslot) /= 0) return
    tid = int(blockIdx%x - 1, int64) * blockDim%x + (threadIdx%x - 1)
    gstride = int(gridDim%x, int64) * blockDim%x
    do lin = tid, npen - 1, gstride
      cc = mod(lin, width)
      rr = mod(lin / width, height)
      dd = lin / (width * height)
      dst(d_off + cc + rr*d_rs + dd*d_ps + 1) = &
      dst(d_off + cc + rr*d_rs + dd*d_ps + 1) + src(s_off + cc + rr*s_rs + dd*s_ps + 1)
    end do
  end subroutine EDC_K_ADD1G

  subroutine EDC_L_COPY1G(dst, src, fx, fy, fz, d_rs, d_ps, s_rs, s_ps, &
                         d_off, s_off, guard, gslot, num_sms, stream, stat, errmsg)
    !! Launch one GUARDED strided 3D copy: skipped on the device when
    !! guard(gslot) /= 0.
    EDC_T, device,   intent(inout)       :: dst(*)
    EDC_T, device,   intent(in)          :: src(*)
    integer(int64), intent(in)          :: fx, fy, fz
    integer(int64), intent(in)          :: d_rs, d_ps, s_rs, s_ps
    integer(int64), intent(in)          :: d_off, s_off
    integer(int32), device, intent(in)  :: guard(*)
    integer,        intent(in)          :: gslot
    integer,        intent(in)          :: num_sms
    integer(cuda_stream_kind), intent(in) :: stream
    integer,        intent(out), optional :: stat
    character(*),   intent(out), optional :: errmsg
    integer(int64) :: npen
    integer :: bpc, istat
    npen = fx * fy * fz
    if (npen <= 0) then
      call halo_ok(stat, errmsg)
      return
    end if
    bpc = copy_blocks(npen, 1, num_sms)
    call EDC_K_COPY1G<<<bpc, HALO_COPY_NTHREADS, 0, stream>>> &
         (dst, src, npen, fx, fy, d_rs, d_ps, s_rs, s_ps, d_off, s_off, guard, gslot)
    istat = cudaGetLastError()
    call check_cuda(istat, 'halo_copy1g/launch', -1, stat, errmsg)
  end subroutine EDC_L_COPY1G

  subroutine EDC_L_ADD1G(dst, src, fx, fy, fz, d_rs, d_ps, s_rs, s_ps, &
                        d_off, s_off, guard, gslot, num_sms, stream, stat, errmsg)
    !! Launch one GUARDED strided 3D ACCUMULATE: skipped on the device when
    !! guard(gslot) /= 0.
    EDC_T, device,   intent(inout)       :: dst(*)
    EDC_T, device,   intent(in)          :: src(*)
    integer(int64), intent(in)          :: fx, fy, fz
    integer(int64), intent(in)          :: d_rs, d_ps, s_rs, s_ps
    integer(int64), intent(in)          :: d_off, s_off
    integer(int32), device, intent(in)  :: guard(*)
    integer,        intent(in)          :: gslot
    integer,        intent(in)          :: num_sms
    integer(cuda_stream_kind), intent(in) :: stream
    integer,        intent(out), optional :: stat
    character(*),   intent(out), optional :: errmsg
    integer(int64) :: npen
    integer :: bpc, istat
    npen = fx * fy * fz
    if (npen <= 0) then
      call halo_ok(stat, errmsg)
      return
    end if
    bpc = copy_blocks(npen, 1, num_sms)
    call EDC_K_ADD1G<<<bpc, HALO_COPY_NTHREADS, 0, stream>>> &
         (dst, src, npen, fx, fy, d_rs, d_ps, s_rs, s_ps, d_off, s_off, guard, gslot)
    istat = cudaGetLastError()
    call check_cuda(istat, 'halo_add1g/launch', -1, stat, errmsg)
  end subroutine EDC_L_ADD1G
