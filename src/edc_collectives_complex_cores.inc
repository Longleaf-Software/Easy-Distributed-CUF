! Template: complex point-to-point cores (send/recv only). Instantiated by
! edc_collectives.cuf with:
!   EDC_T   complex declared type     (e.g. complex(real64))
!   EDC_RT  matching real type        (e.g. real(real64))
!   EDC_DT  NCCL real datatype        (e.g. ncclFloat64)
!   EDC_C_SEND / EDC_C_RECV            core procedure names
!
! NCCL binds no complex datatype (the bound subset is
! r8/r4/i8/i4/r2), but a complex(k) buffer of n elements is bit-identical to
! a real(k) buffer of 2n. For point-to-point DATA MOVEMENT this is exact, so
! these cores reinterpret the complex dummy as a real device pointer of 2n
! and issue the proven typed real send/recv (verified by a minimal reproduction).
! This is NOT the quarantined c_devptr-to-NCCL convention — NCCL still gets a
! typed real device array section; c_devloc/c_f_pointer only build that view.

  subroutine EDC_C_SEND(comm, rank, buf, n, peer, stream, stat, errmsg)
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank, n, peer
    EDC_T, device, target, intent(in)          :: buf(*)
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: istat
    integer(int64) :: nr
    type(ncclResult) :: rc
    EDC_RT, device, pointer :: rbuf(:)
    strm = comm%stream(rank)
    if (present(stream)) strm = stream
    istat = cudaSetDevice(comm%device(rank))
    call check_cuda(istat, 'send/cudaSetDevice', rank, stat, errmsg)
    if (istat /= cudaSuccess) return
    if (n <= 0) then          ! empty face: nothing to move (matches r8 buf(1:0))
      call check(ncclSuccess, 'send', rank, stat, errmsg)
      return
    end if
    ! complex n elems -> 2n reals; double in int64 so a face in
    ! [2**30, 2**31-1] complex does not wrap to a negative count.
    nr = 2_int64 * int(n, int64)
    if (comm%transport() == EDC_TRANSPORT_HOSTMPI) then
      call ht_post(comm, rank, HT_SEND, peer, EDC_HTK, int(nr), EDC_ESZ, c_devloc(buf(1)), strm, 'send', stat, errmsg)
      return
    end if
    call c_f_pointer(c_devloc(buf(1)), rbuf, [nr])
    rc = ncclSend(rbuf(1:nr), nr, EDC_DT, peer, comm%raw(rank), strm)
    call check(rc, 'send', rank, stat, errmsg)
  end subroutine EDC_C_SEND

  subroutine EDC_C_RECV(comm, rank, buf, n, peer, stream, stat, errmsg)
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank, n, peer
    EDC_T, device, target, intent(inout)       :: buf(*)
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: istat
    integer(int64) :: nr
    type(ncclResult) :: rc
    EDC_RT, device, pointer :: rbuf(:)
    strm = comm%stream(rank)
    if (present(stream)) strm = stream
    istat = cudaSetDevice(comm%device(rank))
    call check_cuda(istat, 'recv/cudaSetDevice', rank, stat, errmsg)
    if (istat /= cudaSuccess) return
    if (n <= 0) then
      call check(ncclSuccess, 'recv', rank, stat, errmsg)
      return
    end if
    nr = 2_int64 * int(n, int64)
    if (comm%transport() == EDC_TRANSPORT_HOSTMPI) then
      call ht_post(comm, rank, HT_RECV, peer, EDC_HTK, int(nr), EDC_ESZ, c_devloc(buf(1)), strm, 'recv', stat, errmsg)
      return
    end if
    call c_f_pointer(c_devloc(buf(1)), rbuf, [nr])
    rc = ncclRecv(rbuf(1:nr), nr, EDC_DT, peer, comm%raw(rank), strm)
    call check(rc, 'recv', rank, stat, errmsg)
  end subroutine EDC_C_RECV
