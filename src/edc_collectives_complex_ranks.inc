! Template: public complex send/recv rank specifics over the complex cores.
! Instantiated once per (complex type x array rank) by
! edc_collectives.cuf with EDC_T, EDC_SHAPE, EDC_SEND, EDC_RECV,
! EDC_C_SEND, EDC_C_RECV. Mirrors edc_collectives_ranks.inc but only
! the two data-movement operations complex supports. The per-buffer
! count guard bounds the COMPLEX element count at 2**31-1 (the cores
! carry 2n reals in int64).

  subroutine EDC_SEND(comm, rank, buf_d, peer, stream, stat, errmsg)
    !! Point-to-point send of a complex device array to 0-based `peer`.
    !! Carried as 2*size(buf_d) reals (complex has no NCCL datatype); pair
    !! with recv() inside begin_group()/end_group() for exchanges.
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank, peer
    EDC_T, device, intent(in)                  :: buf_d EDC_SHAPE
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    if (.not. count_ok(size(buf_d, kind=int64), 'buf', 'send', rank, stat, errmsg)) return
    call EDC_C_SEND(comm, rank, buf_d, size(buf_d), peer, stream, stat, errmsg)
  end subroutine EDC_SEND

  subroutine EDC_RECV(comm, rank, buf_d, peer, stream, stat, errmsg)
    !! Point-to-point receive into a complex device array from 0-based `peer`.
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank, peer
    EDC_T, device, intent(inout)               :: buf_d EDC_SHAPE
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    if (.not. count_ok(size(buf_d, kind=int64), 'buf', 'recv', rank, stat, errmsg)) return
    call EDC_C_RECV(comm, rank, buf_d, size(buf_d), peer, stream, stat, errmsg)
  end subroutine EDC_RECV
