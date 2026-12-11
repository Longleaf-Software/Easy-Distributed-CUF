! Template: typed core procedures (assumed-size device buffers + explicit
! count). Instantiated once per datatype by edc_collectives.cuf with:
!   EDC_T  declared type          (e.g. real(real64))
!   EDC_DT NCCL datatype constant (e.g. ncclFloat64)
!   EDC_C_ALLREDUCE .. EDC_C_RECV  core procedure names for this type
! Cores set the rank's device, resolve op/stream defaults, issue the NCCL
! call with an explicit contiguous section, and apply the check() policy.

  subroutine EDC_C_ALLREDUCE(comm, rank, send, recv, n, op, stream, stat, errmsg)
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank, n
    EDC_T, device,       intent(in)            :: send(*)
    EDC_T, device,       intent(inout)         :: recv(*)
    type(ncclRedOp),    intent(in),  optional :: op
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    type(ncclRedOp) :: op_
    integer(cuda_stream_kind) :: strm
    integer :: istat
    type(ncclResult) :: rc
    op_ = op_sum
    if (present(op)) op_ = op
    strm = comm%stream(rank)
    if (present(stream)) strm = stream
    istat = cudaSetDevice(comm%device(rank))
    call check_cuda(istat, 'allreduce/cudaSetDevice', rank, stat, errmsg)
    if (istat /= cudaSuccess) return
    if (comm%transport() == EDC_TRANSPORT_HOSTMPI) then
      block
        EDC_T, allocatable, target :: hs(:), hr(:)
        allocate(hs(max(n, 1)), hr(max(n, 1)))
        istat = cudaStreamSynchronize(strm)
        call check_cuda(istat, 'allreduce/host-MPI stream sync', rank, stat, errmsg)
        if (istat /= cudaSuccess) return
        if (n > 0) hs(1:n) = send(1:n)
        if (.not. ht_coll_run(comm, rank, HT_ALLREDUCE, EDC_HTK, ht_op_id(op_), 0, c_loc(hs), c_loc(hr), n, &
                              'allreduce', stat, errmsg)) return
        if (n > 0) then
          if (ht_op_id(op_) == HT_OP_AVG) hr(1:n) = hr(1:n) / comm%nranks()
          recv(1:n) = hr(1:n)
        end if
      end block
      return
    end if
    rc = ncclAllReduce(send(1:n), recv(1:n), n, EDC_DT, op_, comm%raw(rank), strm)
    call check(rc, 'allreduce', rank, stat, errmsg)
  end subroutine EDC_C_ALLREDUCE

  subroutine EDC_C_ALLREDUCE_IP(comm, rank, buf, n, op, stream, stat, errmsg)
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank, n
    EDC_T, device,       intent(inout)         :: buf(*)
    type(ncclRedOp),    intent(in),  optional :: op
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    type(ncclRedOp) :: op_
    integer(cuda_stream_kind) :: strm
    integer :: istat
    type(ncclResult) :: rc
    op_ = op_sum
    if (present(op)) op_ = op
    strm = comm%stream(rank)
    if (present(stream)) strm = stream
    istat = cudaSetDevice(comm%device(rank))
    call check_cuda(istat, 'allreduce_inplace/cudaSetDevice', rank, stat, errmsg)
    if (istat /= cudaSuccess) return
    if (comm%transport() == EDC_TRANSPORT_HOSTMPI) then
      block
        EDC_T, allocatable, target :: hs(:), hr(:)
        allocate(hs(max(n, 1)), hr(max(n, 1)))
        istat = cudaStreamSynchronize(strm)
        call check_cuda(istat, 'allreduce_inplace/host-MPI stream sync', rank, stat, errmsg)
        if (istat /= cudaSuccess) return
        if (n > 0) hs(1:n) = buf(1:n)
        if (.not. ht_coll_run(comm, rank, HT_ALLREDUCE, EDC_HTK, ht_op_id(op_), 0, c_loc(hs), c_loc(hr), n, &
                              'allreduce_inplace', stat, errmsg)) return
        if (n > 0) then
          if (ht_op_id(op_) == HT_OP_AVG) hr(1:n) = hr(1:n) / comm%nranks()
          buf(1:n) = hr(1:n)
        end if
      end block
      return
    end if
    rc = ncclAllReduce(buf(1:n), buf(1:n), n, EDC_DT, op_, comm%raw(rank), strm)
    call check(rc, 'allreduce_inplace', rank, stat, errmsg)
  end subroutine EDC_C_ALLREDUCE_IP

  subroutine EDC_C_BROADCAST(comm, rank, send, recv, n, root, stream, stat, errmsg)
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank, n, root
    EDC_T, device,       intent(in)            :: send(*)
    EDC_T, device,       intent(inout)         :: recv(*)
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: istat
    type(ncclResult) :: rc
    strm = comm%stream(rank)
    if (present(stream)) strm = stream
    istat = cudaSetDevice(comm%device(rank))
    call check_cuda(istat, 'broadcast/cudaSetDevice', rank, stat, errmsg)
    if (istat /= cudaSuccess) return
    if (comm%transport() == EDC_TRANSPORT_HOSTMPI) then
      block
        EDC_T, allocatable, target :: hs(:), hr(:)
        allocate(hs(max(n, 1)), hr(max(n, 1)))
        istat = cudaStreamSynchronize(strm)
        call check_cuda(istat, 'broadcast/host-MPI stream sync', rank, stat, errmsg)
        if (istat /= cudaSuccess) return
        if (n > 0) hs(1:n) = send(1:n)
        if (.not. ht_coll_run(comm, rank, HT_BCAST, EDC_HTK, HT_OP_SUM, root, c_loc(hs), c_loc(hr), n, &
                              'broadcast', stat, errmsg)) return
        if (n > 0) recv(1:n) = hr(1:n)
      end block
      return
    end if
    rc = ncclBroadcast(send(1:n), recv(1:n), n, EDC_DT, root, comm%raw(rank), strm)
    call check(rc, 'broadcast', rank, stat, errmsg)
  end subroutine EDC_C_BROADCAST

  subroutine EDC_C_REDUCE(comm, rank, send, recv, n, op, root, stream, stat, errmsg)
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank, n, root
    EDC_T, device,       intent(in)            :: send(*)
    EDC_T, device,       intent(inout)         :: recv(*)
    type(ncclRedOp),    intent(in),  optional :: op
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    type(ncclRedOp) :: op_
    integer(cuda_stream_kind) :: strm
    integer :: istat
    type(ncclResult) :: rc
    op_ = op_sum
    if (present(op)) op_ = op
    strm = comm%stream(rank)
    if (present(stream)) strm = stream
    istat = cudaSetDevice(comm%device(rank))
    call check_cuda(istat, 'reduce/cudaSetDevice', rank, stat, errmsg)
    if (istat /= cudaSuccess) return
    if (comm%transport() == EDC_TRANSPORT_HOSTMPI) then
      block
        EDC_T, allocatable, target :: hs(:), hr(:)
        allocate(hs(max(n, 1)), hr(max(n, 1)))
        istat = cudaStreamSynchronize(strm)
        call check_cuda(istat, 'reduce/host-MPI stream sync', rank, stat, errmsg)
        if (istat /= cudaSuccess) return
        if (n > 0) hs(1:n) = send(1:n)
        if (.not. ht_coll_run(comm, rank, HT_REDUCE, EDC_HTK, ht_op_id(op_), root, c_loc(hs), c_loc(hr), n, &
                              'reduce', stat, errmsg)) return
        if (n > 0 .and. rank == root) then
          if (ht_op_id(op_) == HT_OP_AVG) hr(1:n) = hr(1:n) / comm%nranks()
          recv(1:n) = hr(1:n)
        end if
      end block
      return
    end if
    rc = ncclReduce(send(1:n), recv(1:n), n, EDC_DT, op_, root, comm%raw(rank), strm)
    call check(rc, 'reduce', rank, stat, errmsg)
  end subroutine EDC_C_REDUCE

  subroutine EDC_C_ALLGATHER(comm, rank, send, recv, sendcount, stream, stat, errmsg)
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank, sendcount
    EDC_T, device,       intent(in)            :: send(*)
    EDC_T, device,       intent(inout)         :: recv(*)
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: istat
    type(ncclResult) :: rc
    strm = comm%stream(rank)
    if (present(stream)) strm = stream
    istat = cudaSetDevice(comm%device(rank))
    call check_cuda(istat, 'allgather/cudaSetDevice', rank, stat, errmsg)
    if (istat /= cudaSuccess) return
    if (comm%transport() == EDC_TRANSPORT_HOSTMPI) then
      block
        EDC_T, allocatable, target :: hs(:), hr(:)
        integer :: nr
        nr = sendcount * comm%nranks()
        allocate(hs(max(sendcount, 1)), hr(max(nr, 1)))
        istat = cudaStreamSynchronize(strm)
        call check_cuda(istat, 'allgather/host-MPI stream sync', rank, stat, errmsg)
        if (istat /= cudaSuccess) return
        if (sendcount > 0) hs(1:sendcount) = send(1:sendcount)
        if (.not. ht_coll_run(comm, rank, HT_ALLGATHER, EDC_HTK, HT_OP_SUM, 0, c_loc(hs), c_loc(hr), sendcount, &
                              'allgather', stat, errmsg)) return
        if (nr > 0) recv(1:nr) = hr(1:nr)
      end block
      return
    end if
    rc = ncclAllGather(send(1:sendcount), recv(1:sendcount*comm%nranks()), &
                       sendcount, EDC_DT, comm%raw(rank), strm)
    call check(rc, 'allgather', rank, stat, errmsg)
  end subroutine EDC_C_ALLGATHER

  subroutine EDC_C_REDUCE_SCATTER(comm, rank, send, recv, recvcount, op, stream, stat, errmsg)
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank, recvcount
    EDC_T, device,       intent(in)            :: send(*)
    EDC_T, device,       intent(inout)         :: recv(*)
    type(ncclRedOp),    intent(in),  optional :: op
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    type(ncclRedOp) :: op_
    integer(cuda_stream_kind) :: strm
    integer :: istat
    type(ncclResult) :: rc
    op_ = op_sum
    if (present(op)) op_ = op
    strm = comm%stream(rank)
    if (present(stream)) strm = stream
    istat = cudaSetDevice(comm%device(rank))
    call check_cuda(istat, 'reduce_scatter/cudaSetDevice', rank, stat, errmsg)
    if (istat /= cudaSuccess) return
    if (comm%transport() == EDC_TRANSPORT_HOSTMPI) then
      block
        EDC_T, allocatable, target :: hs(:), hr(:)
        integer :: ns
        ns = recvcount * comm%nranks()
        allocate(hs(max(ns, 1)), hr(max(recvcount, 1)))
        istat = cudaStreamSynchronize(strm)
        call check_cuda(istat, 'reduce_scatter/host-MPI stream sync', rank, stat, errmsg)
        if (istat /= cudaSuccess) return
        if (ns > 0) hs(1:ns) = send(1:ns)
        if (.not. ht_coll_run(comm, rank, HT_REDSCAT, EDC_HTK, ht_op_id(op_), 0, c_loc(hs), c_loc(hr), recvcount, &
                              'reduce_scatter', stat, errmsg)) return
        if (recvcount > 0) then
          if (ht_op_id(op_) == HT_OP_AVG) hr(1:recvcount) = hr(1:recvcount) / comm%nranks()
          recv(1:recvcount) = hr(1:recvcount)
        end if
      end block
      return
    end if
    rc = ncclReduceScatter(send(1:recvcount*comm%nranks()), recv(1:recvcount), &
                           recvcount, EDC_DT, op_, comm%raw(rank), strm)
    call check(rc, 'reduce_scatter', rank, stat, errmsg)
  end subroutine EDC_C_REDUCE_SCATTER

  subroutine EDC_C_SEND(comm, rank, buf, n, peer, stream, stat, errmsg)
    type(communicator), intent(in)            :: comm
    integer,            intent(in)            :: rank, n, peer
    EDC_T, device, target, intent(in)          :: buf(*)
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: istat
    type(ncclResult) :: rc
    strm = comm%stream(rank)
    if (present(stream)) strm = stream
    istat = cudaSetDevice(comm%device(rank))
    call check_cuda(istat, 'send/cudaSetDevice', rank, stat, errmsg)
    if (istat /= cudaSuccess) return
    if (comm%transport() == EDC_TRANSPORT_HOSTMPI) then
      call ht_post(comm, rank, HT_SEND, peer, EDC_HTK, n, EDC_ESZ, c_devloc(buf(1)), strm, 'send', stat, errmsg)
      return
    end if
    rc = ncclSend(buf(1:n), n, EDC_DT, peer, comm%raw(rank), strm)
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
    type(ncclResult) :: rc
    strm = comm%stream(rank)
    if (present(stream)) strm = stream
    istat = cudaSetDevice(comm%device(rank))
    call check_cuda(istat, 'recv/cudaSetDevice', rank, stat, errmsg)
    if (istat /= cudaSuccess) return
    if (comm%transport() == EDC_TRANSPORT_HOSTMPI) then
      call ht_post(comm, rank, HT_RECV, peer, EDC_HTK, n, EDC_ESZ, c_devloc(buf(1)), strm, 'recv', stat, errmsg)
      return
    end if
    rc = ncclRecv(buf(1:n), n, EDC_DT, peer, comm%raw(rank), strm)
    call check(rc, 'recv', rank, stat, errmsg)
  end subroutine EDC_C_RECV
