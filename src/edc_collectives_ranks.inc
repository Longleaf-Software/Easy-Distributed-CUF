! Template: public rank-specific procedures over the typed cores.
! Instantiated once per (datatype x array rank) by edc_collectives.cuf:
!   EDC_T      declared type            (e.g. real(real64))
!   EDC_SHAPE  assumed-shape spec       (:) | (:,:) | (:,:,:)
!   EDC_ALLREDUCE .. EDC_RECV            public specific names
!   EDC_C_ALLREDUCE .. EDC_C_RECV        core names for this type
! Buffers are contiguous device arrays; count = size(array). The dummies
! are PLAIN assumed-shape since 1.0: a contiguous actual is
! passed by base address (no temp, verified with -Minfo), and a
! non-contiguous device section is refused by nvfortran's caller-side
! fatal 'device array section argument is not sequential' (t77/t78) —
! the pre-1.0 `contiguous` attribute made the compiler emit a HOST-side
! copy-in for such actuals, a silent SEGV. Passing the
! assumed-shape actual to the core's assumed-size dummy is legal sequence
! association (no copies). Debug builds guard size relationships.
! Every specific first refuses (EDC_ECOUNT, rank-local) any buffer whose
! element count - including derived counts - exceeds huge(0).

  subroutine EDC_ALLREDUCE(comm, rank, send_d, recv_d, op, stream, stat, errmsg)
    !! Reduce send_d over all ranks with `op` (default op_sum) into recv_d.
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank
    EDC_T, device, intent(in)                  :: send_d EDC_SHAPE
    EDC_T, device, intent(inout)               :: recv_d EDC_SHAPE
    type(ncclRedOp),    intent(in),  optional :: op
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    if (.not. count_ok(size(send_d, kind=int64), 'send', 'allreduce', rank, stat, errmsg)) return
    if (.not. count_ok(size(recv_d, kind=int64), 'recv', 'allreduce', rank, stat, errmsg)) return
#ifdef EDC_DEBUG
    if (size(recv_d) /= size(send_d)) then
      print *, 'edc DEBUG: allreduce recv/send size mismatch'
      error stop
    end if
#endif
    call EDC_C_ALLREDUCE(comm, rank, send_d, recv_d, size(send_d), &
                        op, stream, stat, errmsg)
  end subroutine EDC_ALLREDUCE

  subroutine EDC_ALLREDUCE_IP(comm, rank, buf_d, op, stream, stat, errmsg)
    !! In-place allreduce: buf_d is both send and receive buffer.
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank
    EDC_T, device, intent(inout)               :: buf_d EDC_SHAPE
    type(ncclRedOp),    intent(in),  optional :: op
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    if (.not. count_ok(size(buf_d, kind=int64), 'buf', 'allreduce_inplace', rank, stat, errmsg)) return
    call EDC_C_ALLREDUCE_IP(comm, rank, buf_d, size(buf_d), &
                           op, stream, stat, errmsg)
  end subroutine EDC_ALLREDUCE_IP

  subroutine EDC_BROADCAST(comm, rank, send_d, recv_d, root, stream, stat, errmsg)
    !! Broadcast send_d on `root` (default 0) into every rank's recv_d.
    !! Only root's send_d is read; pass the same array on other ranks.
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank
    EDC_T, device, intent(in)                  :: send_d EDC_SHAPE
    EDC_T, device, intent(inout)               :: recv_d EDC_SHAPE
    integer,            intent(in),  optional :: root
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    integer :: root_
    root_ = 0
    if (present(root)) root_ = root
    if (.not. count_ok(size(send_d, kind=int64), 'send', 'broadcast', rank, stat, errmsg)) return
    if (.not. count_ok(size(recv_d, kind=int64), 'recv', 'broadcast', rank, stat, errmsg)) return
#ifdef EDC_DEBUG
    if (size(recv_d) /= size(send_d)) then
      print *, 'edc DEBUG: broadcast recv/send size mismatch'
      error stop
    end if
#endif
    call EDC_C_BROADCAST(comm, rank, send_d, recv_d, size(send_d), root_, &
                        stream, stat, errmsg)
  end subroutine EDC_BROADCAST

  subroutine EDC_REDUCE(comm, rank, send_d, recv_d, op, root, stream, stat, errmsg)
    !! Reduce send_d over all ranks into recv_d on `root` (default 0).
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank
    EDC_T, device, intent(in)                  :: send_d EDC_SHAPE
    EDC_T, device, intent(inout)               :: recv_d EDC_SHAPE
    type(ncclRedOp),    intent(in),  optional :: op
    integer,            intent(in),  optional :: root
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    integer :: root_
    root_ = 0
    if (present(root)) root_ = root
    if (.not. count_ok(size(send_d, kind=int64), 'send', 'reduce', rank, stat, errmsg)) return
    if (.not. count_ok(size(recv_d, kind=int64), 'recv', 'reduce', rank, stat, errmsg)) return
#ifdef EDC_DEBUG
    if (size(recv_d) /= size(send_d)) then
      print *, 'edc DEBUG: reduce recv/send size mismatch'
      error stop
    end if
#endif
    call EDC_C_REDUCE(comm, rank, send_d, recv_d, size(send_d), op, root_, &
                     stream, stat, errmsg)
  end subroutine EDC_REDUCE

  subroutine EDC_ALLGATHER(comm, rank, send_d, recv_d, stream, stat, errmsg)
    !! Gather every rank's send_d into recv_d (rank-major concatenation);
    !! size(recv_d) must be nranks * size(send_d).
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank
    EDC_T, device, intent(in)                  :: send_d EDC_SHAPE
    EDC_T, device, intent(inout)               :: recv_d EDC_SHAPE
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    if (.not. count_ok(size(send_d, kind=int64), 'send', 'allgather', rank, stat, errmsg)) return
    if (.not. count_ok(size(send_d, kind=int64)*int(comm%nranks(), int64), &
                       'recv (sendcount*nranks)', 'allgather', rank, stat, errmsg)) return
#ifdef EDC_DEBUG
    if (size(recv_d) /= comm%nranks()*size(send_d)) then
      print *, 'edc DEBUG: allgather size(recv) /= nranks*size(send)'
      error stop
    end if
#endif
    call EDC_C_ALLGATHER(comm, rank, send_d, recv_d, size(send_d), &
                        stream, stat, errmsg)
  end subroutine EDC_ALLGATHER

  subroutine EDC_REDUCE_SCATTER(comm, rank, send_d, recv_d, op, stream, stat, errmsg)
    !! Reduce every rank's send_d with `op`, scatter equal blocks:
    !! size(send_d) must be nranks * size(recv_d).
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank
    EDC_T, device, intent(in)                  :: send_d EDC_SHAPE
    EDC_T, device, intent(inout)               :: recv_d EDC_SHAPE
    type(ncclRedOp),    intent(in),  optional :: op
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    if (.not. count_ok(size(recv_d, kind=int64), 'recv', 'reduce_scatter', rank, stat, errmsg)) return
    if (.not. count_ok(size(recv_d, kind=int64)*int(comm%nranks(), int64), &
                       'send (recvcount*nranks)', 'reduce_scatter', rank, stat, errmsg)) return
#ifdef EDC_DEBUG
    if (size(send_d) /= comm%nranks()*size(recv_d)) then
      print *, 'edc DEBUG: reduce_scatter size(send) /= nranks*size(recv)'
      error stop
    end if
#endif
    call EDC_C_REDUCE_SCATTER(comm, rank, send_d, recv_d, size(recv_d), &
                             op, stream, stat, errmsg)
  end subroutine EDC_REDUCE_SCATTER

  subroutine EDC_SEND(comm, rank, buf_d, peer, stream, stat, errmsg)
    !! Point-to-point send of buf_d to 0-based `peer`. Pair with recv();
    !! wrap concurrent send/recv in begin_group()/end_group().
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
    !! Point-to-point receive into buf_d from 0-based `peer`.
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank, peer
    EDC_T, device, intent(inout)               :: buf_d EDC_SHAPE
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    if (.not. count_ok(size(buf_d, kind=int64), 'buf', 'recv', rank, stat, errmsg)) return
    call EDC_C_RECV(comm, rank, buf_d, size(buf_d), peer, stream, stat, errmsg)
  end subroutine EDC_RECV
