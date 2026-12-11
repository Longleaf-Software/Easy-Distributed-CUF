module edc_mpi
  !! MPI bootstrap — the multi-node / production path
  !! (ncclGetUniqueId + MPI_Bcast + ncclCommInitRank[Config]).
  !!
  !! The single-process create_all remains the DEFAULT workstation path:
  !! it enables NCCL's P2P_DIRECT mode (no IPC handles, no FIFO sync —
  !! lowest overhead) and needs no launcher. Use this module when ranks
  !! span processes or nodes.
  !!
  !! This is the only compilation unit that needs MPI (built with the
  !! HPC-X flags; everything else is plain nvfortran).
  !!
  !! Failure discipline: every local
  !! setup step (device count, set-device, discovery, probe, uid
  !! generation) records a failure code instead of returning early, and
  !! the codes are combined across ALL ranks (MPI_Allreduce/MPI_Bcast)
  !! before any rank returns — so one rank's failure can never leave the
  !! others blocked inside a collective (deadlock).
  use, intrinsic :: iso_fortran_env, only: real32, real64, int32, int64, int8
  use, intrinsic :: iso_c_binding, only: c_ptr, c_f_pointer
  use mpi_f08
  use cudafor
  use nccl, only: ncclComm, ncclResult, ncclSuccess, ncclInProgress, ncclGetErrorString, &
                  ncclUniqueId, ncclGetUniqueId, ncclConfig, ncclCommInitRank, &
                  ncclCommInitRankConfig, ncclCommGetAsyncError, ncclCommAbort
  use edc_kinds
  use edc_env
  use edc_discovery
  use edc_probe
  use edc_host
  use edc_config, only: config_t => config
  use edc_comm
  implicit none
  private

  public :: create_from_mpi
  public :: EDC_MPI_EDEVCOUNT, EDC_MPI_ENODEV, EDC_MPI_EDUPDEV, EDC_MPI_ESETDEV, &
            EDC_MPI_EDISCOVER, EDC_MPI_EPROBE, EDC_MPI_EREPIN, EDC_MPI_EUID, &
            EDC_MPI_ECORRUPT, EDC_MPI_ETRANSPORT, EDC_MPI_ETIMEOUT
  public :: mpi_code_name
  public :: hostmpi_requested

  !> create_from_mpi stat codes (1.0). Block 22001+ of the stat
  !> map (halo 20001+, pencil 21001+, core 23001+; raw ncclResult 0..7 and
  !> raw cudaError 1..~10000 share the channel — hence the offset). The
  !> AGREED sub-range 22001..22099 is numbered in bootstrap PIPELINE ORDER
  !> so the MPI_MAX(LOC) agreement keeps "latest stage wins": every rank
  !> returns the SAME agreed code, no rank adopts, a live communicator
  !> stays intact on every rank. Sub-range 22101..22199 = rank-local
  !> POST-agreement outcomes (this rank's old communicator is still live,
  !> peers may have adopted or failed with raw NCCL codes).
  integer, parameter :: EDC_MPI_EDEVCOUNT = 22001 !! cudaGetDeviceCount failed
  integer, parameter :: EDC_MPI_ENODEV    = 22002 !! no CUDA device visible to this rank
  integer, parameter :: EDC_MPI_EDUPDEV   = 22003 !! two node-local ranks map to one physical GPU
  integer, parameter :: EDC_MPI_ESETDEV   = 22004 !! cudaSetDevice failed
  integer, parameter :: EDC_MPI_EDISCOVER = 22005 !! node-local discovery failed
  integer, parameter :: EDC_MPI_EPROBE    = 22006 !! init probe infrastructure failure
  integer, parameter :: EDC_MPI_EREPIN    = 22007 !! cudaSetDevice failed after the init probe (re-pin)
  integer, parameter :: EDC_MPI_EUID      = 22008 !! ncclGetUniqueId failed on world rank 0
  integer, parameter :: EDC_MPI_ECORRUPT  = 22009 !! the init probe found fp64 corruption over the node's NCCL transport (agreed; dominates every setup code)
  integer, parameter :: EDC_MPI_ETRANSPORT = 22010 !! transport= is not EDC_TRANSPORT_NCCL / _HOSTMPI, or differs across ranks (agreed; a program error, so it dominates even ECORRUPT)
  !> The host-MPI transport's point-to-point tag: one constant tag, so
  !> messages of an ordered pair match in posting order (NCCL's rule).
  integer, parameter :: HT_TAG = 7301
  integer, parameter :: EDC_MPI_ETIMEOUT  = 22101 !! non-blocking InitRankConfig did not complete within the bound (rank-local, post-agreement; handle aborted)

  !> Bounded wait for a non-blocking ncclCommInitRankConfig (seconds).
  real(8), parameter :: EDC_INIT_TIMEOUT_S = 120.0_8

contains

  pure function mpi_code_name(code) result(name)
    !! Symbolic name of an EDC_MPI_E* code ('' for anything else) — used in
    !! the uniform peer-failure message template
    !!   <where>: <step> failed on world rank R (<SYMBOL> = n: <text>).
    integer, intent(in) :: code
    character(:), allocatable :: name
    select case (code)
    case (EDC_MPI_EDEVCOUNT); name = 'EDC_MPI_EDEVCOUNT'
    case (EDC_MPI_ENODEV);    name = 'EDC_MPI_ENODEV'
    case (EDC_MPI_EDUPDEV);   name = 'EDC_MPI_EDUPDEV'
    case (EDC_MPI_ESETDEV);   name = 'EDC_MPI_ESETDEV'
    case (EDC_MPI_EDISCOVER); name = 'EDC_MPI_EDISCOVER'
    case (EDC_MPI_EPROBE);    name = 'EDC_MPI_EPROBE'
    case (EDC_MPI_EREPIN);    name = 'EDC_MPI_EREPIN'
    case (EDC_MPI_EUID);      name = 'EDC_MPI_EUID'
    case (EDC_MPI_ECORRUPT);  name = 'EDC_MPI_ECORRUPT'
    case (EDC_MPI_ETRANSPORT); name = 'EDC_MPI_ETRANSPORT'
    case (EDC_MPI_ETIMEOUT);  name = 'EDC_MPI_ETIMEOUT'
    case default;             name = ''
    end select
  end function mpi_code_name

  pure function mpi_code_text(code) result(text)
    !! Short cause text per agreed code (for healthy ranks, which have no
    !! local text of their own).
    integer, intent(in) :: code
    character(:), allocatable :: text
    select case (code)
    case (EDC_MPI_EDEVCOUNT); text = 'cudaGetDeviceCount failed'
    case (EDC_MPI_ENODEV);    text = 'no CUDA device visible to that rank'
    case (EDC_MPI_EDUPDEV);   text = 'two node-local ranks map to one physical GPU'
    case (EDC_MPI_ESETDEV);   text = 'cudaSetDevice failed'
    case (EDC_MPI_EDISCOVER); text = 'node-local discovery failed'
    case (EDC_MPI_EPROBE);    text = 'init probe infrastructure failure'
    case (EDC_MPI_EREPIN);    text = 'cudaSetDevice failed after the init probe'
    case (EDC_MPI_EUID);      text = 'ncclGetUniqueId failed'
    case (EDC_MPI_ECORRUPT);  text = 'fp64 data corruption over the NCCL transport on that node'
    case (EDC_MPI_ETRANSPORT); text = 'transport= is not EDC_TRANSPORT_NCCL / EDC_TRANSPORT_HOSTMPI, or differs across ranks'
    case default;             text = 'unknown'
    end select
  end function mpi_code_text

  subroutine mpi_fail(code, where, msg, wrank, stat, errmsg)
    !! stat/errmsg policy for the EDC_MPI_E* codes (mirrors halo_fail /
    !! pen_fail): with stat present, return the code and message; without,
    !! print `edc FATAL` and error stop.
    integer,      intent(in)            :: code, wrank
    character(*), intent(in)            :: where, msg
    integer,      intent(out), optional :: stat
    character(*), intent(out), optional :: errmsg
    if (present(stat)) then
      stat = code
      if (present(errmsg)) errmsg = where//': '//trim(msg)
    else
      print *, 'edc FATAL: ', where, ': ', trim(msg), ' (world rank ', wrank, ')'
      error stop
    end if
  end subroutine mpi_fail

  logical function hostmpi_requested()
    !! True when the environment selects the host-MPI transport
    !! (EDC_TRANSPORT=hostmpi): create_from_mpi honours it whatever the
    !! transport= argument says, and a test can relax its one-GPU-per-rank
    !! skip rule under it.
    hostmpi_requested = (env_value('EDC_TRANSPORT') == 'hostmpi')
  end function hostmpi_requested

  subroutine create_from_mpi(self, world, stat, errmsg, config, transport)
    !! Build this process's communicator rank over MPI communicator
    !! `world` (one GPU per rank: device = mod(node-local rank, node GPU
    !! count)). Runs local discovery, the host policy (edc_host: the
    !! node-local rank 0 consults the cached verdict or runs the edc_probe
    !! child, the verdict is broadcast and every local rank sets the same
    !! NCCL environment before its first NCCL call) and the init probe
    !! once per node; sets tier = TIER_MULTINODE when ranks span more
    !! than one node. A correctness failure in the probe is an agreed
    !! refusal (EDC_MPI_ECORRUPT) on every rank.
    !!
    !! With config%blocking = .false., ncclCommInitRankConfig may return
    !! ncclInProgress; this routine then POLLS ncclCommGetAsyncError to
    !! completion (bounded wait), so the returned communicator is always
    !! fully initialized. Note the limitation: wrapper
    !! collectives use blocking-style error checking — on a non-blocking
    !! communicator a collective that reports ncclInProgress surfaces as
    !! nonzero stat (enum value 7); poll comm%async_error in that case or
    !! use the default blocking mode.
    !!
    !! Re-create contract: `self` is first touched at
    !! the terminal adopt_mpi_rank install, which runs only after the
    !! world-wide failure agreement and the full successful build of the
    !! new rank — so on THIS rank a refused or failed re-create leaves
    !! the old communicator live. That promise is PER-RANK: after any
    !! nonzero stat, a peer that saw success may already have adopted
    !! (destroying its rank of the old clique), so the kept old
    !! communicator must not be used for collectives without cross-rank
    !! agreement. Post-agreement rank-local exits (since 1.0): the
    !! non-blocking poll timeout (EDC_MPI_ETIMEOUT), an async init error and
    !! a cudaStreamCreate failure all ncclCommAbort the new handle before
    !! returning (no leak); only a blocking ncclCommInitRank failure leaves
    !! the handle to NCCL. Fault injection for these exits is not
    !! constructible on a healthy box (t40 precedent) — the success side is
    !! pinned by t30's live re-create arm. Stat codes: EDC_MPI_E* (see the
    !! module header); a second agreement after a post-agreement failure
    !! stays a 1.x item.
    !!
    !! `transport` (1.1): EDC_TRANSPORT_NCCL (default) or EDC_TRANSPORT_HOSTMPI
    !! -- the TEST transport of edc_kinds: no NCCL handle, device = mod(node-
    !! local rank, GPU count) WITHOUT the duplicate-device refusal, no
    !! discovery / host policy / probe, every message and collective staged
    !! through host memory over a private duplicate of `world` (one tag, FIFO
    !! per ordered pair = NCCL's pairing).  EDC_TRANSPORT=hostmpi in the
    !! environment selects it regardless of the argument.  A value that is
    !! neither, or that differs across ranks, is the agreed EDC_MPI_ETRANSPORT.
    type(communicator), intent(inout)         :: self
    type(MPI_Comm),     intent(in)            :: world
    integer,            intent(out), optional :: stat
    character(*),       intent(out), optional :: errmsg
    type(config_t),     intent(in),  optional :: config
    integer,            intent(in),  optional :: transport

    type(MPI_Comm) :: shared
    type(ncclUniqueId) :: uid
    type(ncclComm) :: handle
    type(ncclConfig) :: ncfg
    type(ncclResult) :: rc, arc
    type(gpu_topology) :: topo
    type(probe_result) :: pres
    integer(cuda_stream_kind) :: strm
    integer :: wrank, wsize, lrank, lsize, ngpu, mydev, istat, i
    integer :: tier_local, tier_final
    integer :: fail_code, lstat, agreed_code, agreed_rank
    integer :: fail_loc(2)
    logical :: skip, corr_fail, probed, hetero_warn
    real :: bw
    type(host_verdict) :: hv
    integer :: hv_i(HOST_ENC_INTS)
    real    :: hv_r(HOST_ENC_REALS)
    character(256) :: local_msg
    integer(8) :: t0, t1, trate
    ! duplicate-physical-device check: (domain, bus, device,
    ! world rank) per node-local rank, gathered UNCONDITIONALLY over `shared`
    integer :: my_ident(4)
    integer, allocatable :: idents(:,:)
    type(cudaDeviceProp) :: dprop
    character(MPI_MAX_PROCESSOR_NAME) :: hostname
    integer :: hlen, j
    integer :: tr, trx(2)
    logical :: nccl_path
    type(MPI_Comm) :: dupc
    type(host_transport_t) :: ht

    call MPI_Comm_rank(world, wrank)
    call MPI_Comm_size(world, wsize)
    call MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, shared)
    call MPI_Comm_rank(shared, lrank)
    call MPI_Comm_size(shared, lsize)

    ! ---- the transport (1.1): argument, environment override, agreed ----
    tr = EDC_TRANSPORT_NCCL
    if (present(transport)) tr = transport
    if (hostmpi_requested()) tr = EDC_TRANSPORT_HOSTMPI
    if (wrank == 0) then
      if (hostmpi_requested()) then
        print '(a)', ' edc note: EDC_TRANSPORT=hostmpi selects the host-staged test transport '// &
                     '(no NCCL; every call synchronises; not a performance path)'
      else if (len_trim(env_value('EDC_TRANSPORT')) > 0 .and. env_value('EDC_TRANSPORT') /= 'nccl') then
        print '(a,a,a)', ' edc note: EDC_TRANSPORT="', env_value('EDC_TRANSPORT'), &
                         '" not recognised (hostmpi|nccl) - ignored'
      end if
    end if
    trx = [tr, -tr]
    call MPI_Allreduce(MPI_IN_PLACE, trx, 2, MPI_INTEGER, MPI_MAX, world)
    nccl_path = (tr == EDC_TRANSPORT_NCCL)

    ! ---- local setup: record failures, do NOT return before the sync ----
    fail_code = 0
    local_msg = ''
    mydev = -1
    ngpu = 0
    tier_local = TIER_UNKNOWN
    corr_fail = .false.
    probed = .false.
    hetero_warn = .false.
    bw = -1.0

    istat = cudaGetDeviceCount(ngpu)
    if (istat == cudaErrorNoDevice .or. (istat == cudaSuccess .and. ngpu < 1)) then
      ! CUDA reports an empty CUDA_VISIBLE_DEVICES as cudaErrorNoDevice
      ! (13.2), older runtimes as success with count 0 — one meaning.
      fail_code = EDC_MPI_ENODEV      ! guards the mod(lrank, 0) SIGFPE
      local_msg = 'no CUDA devices visible to this rank'
    else if (istat /= cudaSuccess) then
      fail_code = EDC_MPI_EDEVCOUNT
      local_msg = 'cudaGetDeviceCount failed'
    end if
    if (tr /= EDC_TRANSPORT_NCCL .and. tr /= EDC_TRANSPORT_HOSTMPI) then
      fail_code = EDC_MPI_ETRANSPORT
      write(local_msg, '(a,i0,a)') 'transport = ', tr, ' is neither EDC_TRANSPORT_NCCL nor EDC_TRANSPORT_HOSTMPI'
    else if (trx(1) /= -trx(2)) then
      fail_code = EDC_MPI_ETRANSPORT
      local_msg = 'transport= differs across ranks'
    end if

    ! ---- duplicate-physical-device refusal ----
    ! device = mod(node-local rank, ngpu) silently maps two ranks onto one
    ! GPU when a node has more ranks than GPUs; NCCL would only reject that
    ! INSIDE ncclCommInitRank ("Duplicate GPU detected") on the duplicated
    ! ranks, stranding the others (reproduced by t33). Decide by physical
    ! identity BEFORE the world agreement: gather (pciDomainID, pciBusID,
    ! pciDeviceID, world rank) over the node-local comm — UNCONDITIONALLY
    ! on every rank (collective discipline); sentinel (-1,-1,-1) when this
    ! rank has no device and never matches. Distinct devices per rank
    ! (the per-task CUDA_VISIBLE_DEVICES idiom) are NOT refused.
    my_ident = [-1, -1, -1, wrank]
    if (fail_code == 0) then
      mydev = mod(lrank, ngpu)
      istat = cudaGetDeviceProperties(dprop, mydev)
      if (istat == cudaSuccess) &
        my_ident(1:3) = [dprop%pciDomainID, dprop%pciBusID, dprop%pciDeviceID]
    end if
    allocate(idents(4, lsize))
    call MPI_Allgather(my_ident, 4, MPI_INTEGER, idents, 4, MPI_INTEGER, shared)
    if (fail_code == 0 .and. nccl_path) then                 ! host-MPI: sharing a GPU is the point
      do j = 1, lsize
        if (j - 1 == lrank) cycle
        if (idents(1, j) < 0 .or. my_ident(1) < 0) cycle      ! sentinel never matches
        if (all(idents(1:3, j) == my_ident(1:3))) then
          fail_code = EDC_MPI_EDUPDEV
          call MPI_Get_processor_name(hostname, hlen)
          write(local_msg, '(a,a,a,i0,a,i0,a,i0,a,i0,a,z4.4,a,z2.2,a,z2.2,a,i0,a,i0,a)') &
            'duplicate physical GPU on host ', hostname(1:hlen), &
            ': node-local ranks ', lrank, ' and ', j - 1, ' (world ranks ', &
            wrank, ' and ', idents(4, j), ') both map to PCI bus id ', &
            my_ident(1), ':', my_ident(2), ':', my_ident(3), &
            '.0 (', lsize, ' ranks, ', ngpu, ' GPUs on this node) - launch at most one rank per GPU per node'
          exit
        end if
      end do
    end if
    deallocate(idents)

    if (fail_code == 0) then
      istat = cudaSetDevice(mydev)
      if (istat /= cudaSuccess) then
        fail_code = EDC_MPI_ESETDEV
        local_msg = 'cudaSetDevice failed'
      end if
    end if

    if (fail_code == 0 .and. nccl_path) then
      ! Local-node discovery + tier (cudafor/NVML only — no NCCL yet).
      call discover(topo, [(i, i = 0, ngpu-1)], stat=lstat, errmsg=local_msg)
      if (lstat /= 0) then
        fail_code = EDC_MPI_EDISCOVER
      else
        tier_local = classify_tier(topo)
        hetero_warn = .not. topo%homogeneous
      end if
    end if

    ! ---- host policy BEFORE any NCCL call on any rank: the node-local
    !      rank 0 consults the verdict cache or runs the edc_probe child,
    !      the verdict is broadcast over the node (UNCONDITIONALLY on every
    !      rank — collective discipline) and every local rank applies the
    !      same NCCL environment (channel default; NCCL_P2P_DISABLE=1 on a
    !      CORRUPT/HANG verdict). NCCL reads that environment once, at its
    !      first init. ----
    hv_i = 0
    hv_i(1) = HOST_VERDICT_UNKNOWN
    hv_r = -1.0
    if (fail_code == 0 .and. nccl_path .and. lrank == 0) then
      call apply_host_policy([(i, i = 0, ngpu-1)], tier_local, hv)
      call host_verdict_encode(hv, hv_i, hv_r)
    end if
    call MPI_Bcast(hv_i, HOST_ENC_INTS,  MPI_INTEGER, 0, shared)
    call MPI_Bcast(hv_r, HOST_ENC_REALS, MPI_REAL,    0, shared)
    if (fail_code == 0 .and. nccl_path .and. lrank /= 0) then
      call host_verdict_decode(hv_i, hv_r, hv)
      call host_policy_adopt(hv, tier_local, ngpu)
    end if

    ! Init probe: once per NODE (local rank 0), local clique only — cheap,
    ! still catches per-node P2P corruption. Cross-node bandwidth probing
    ! is out of v1.
    skip = (env_value('EDC_SKIP_PROBE') == '1') .or. .not. nccl_path
    if (fail_code == 0 .and. .not. skip .and. ngpu > 1 .and. lrank == 0) then
      call run_probe([(i, i = 0, ngpu-1)], pres, verbose=.false., &
                     stat=lstat, errmsg=local_msg)
      if (lstat /= 0) then
        fail_code = EDC_MPI_EPROBE
      else
        probed = pres%ran
        corr_fail = pres%ran .and. .not. pres%correctness_ok
        bw = pres%bw_gbs_64mb
        if (corr_fail) then
          ! Final for this process (NCCL cannot switch transport after its
          ! first init): an AGREED refusal on every rank, and the cached host
          ! verdict is dropped so the next launch re-probes in a child.
          fail_code = EDC_MPI_ECORRUPT
          local_msg = 'the init probe found fp64 DATA CORRUPTION over the NCCL transport on this '// &
            'node; relaunch with -x NCCL_P2P_DISABLE=1 and run edc_doctor'
          call host_invalidate([(i, i = 0, ngpu-1)])
        end if
      end if
    end if

    ! Re-pin this process's device: the probe walks every local GPU and
    ! leaves the LAST one current — without this, all node-local ranks
    ! would InitRank on the same device ("Duplicate GPU detected", found
    ! empirically).
    if (fail_code == 0) then
      istat = cudaSetDevice(mydev)
      if (istat /= cudaSuccess) then
        fail_code = EDC_MPI_EREPIN
        local_msg = 'cudaSetDevice failed after the init probe (re-pin)'
      end if
    end if

    ! per-task CUDA_VISIBLE_DEVICES idiom (one GPU visible per rank): not
    ! refused, but tier/probe/channel policy cannot see the node — say so
    ! once per node per create.
    if (fail_code == 0 .and. nccl_path .and. ngpu == 1 .and. lsize > 1 .and. lrank == 0) then
      print *, 'edc note: each rank sees one GPU (per-task CUDA_VISIBLE_DEVICES) - '// &
        'node tier UNKNOWN, init probe and PCIe channel default skipped; on PCIe '// &
        'nodes export NCCL_MIN_NCHANNELS=8 at launch and run tools/doctor once per '// &
        'node type; expose all node GPUs to every rank to enable them (edc pins device = node-local rank)'
    end if

    ! ---- node-level shares: EVERY rank executes these (no desync) ----
    call MPI_Bcast(probed,    1, MPI_LOGICAL, 0, shared)
    call MPI_Bcast(bw,        1, MPI_REAL,    0, shared)
    ! tier second opinion without NVML: every local rank
    ! applies the same rule to the same broadcast measurement
    if (fail_code == 0 .and. probed) tier_local = confirm_tier_by_bandwidth(tier_local, bw, ngpu, note=(lrank == 0))

    ! uid: world rank 0 generates (only if healthy so far).
    if (wrank == 0 .and. fail_code == 0 .and. nccl_path) then
      rc = ncclGetUniqueId(uid)
      if (rc /= ncclSuccess) then
        fail_code = EDC_MPI_EUID
        local_msg = 'ncclGetUniqueId: '//ncclGetErrorString(rc)
      end if
    end if

    ! ---- world-wide failure combine: all ranks agree before proceeding.
    ! MPI_MAXLOC over (code, world rank) — one collective — so the agreed
    ! code AND the rank it came from are known everywhere; every rank
    ! returns the SAME agreed code (uniform peer rule): a rank that
    ! failed locally reports its own text (+ the agreed code if higher),
    ! healthy ranks name the failing world rank. ----
    fail_loc = [fail_code, wrank]
    call MPI_Allreduce(MPI_IN_PLACE, fail_loc, 1, MPI_2INTEGER, MPI_MAXLOC, world)
    agreed_code = fail_loc(1)
    agreed_rank = fail_loc(2)
    if (agreed_code /= 0) then
      call MPI_Comm_free(shared)
      if (fail_code == 0) then
        write(local_msg, '(a,i0,a,a,a,i0,a,a)') 'setup failed on world rank ', &
          agreed_rank, ' (', mpi_code_name(agreed_code), ' = ', agreed_code, ': ', &
          mpi_code_text(agreed_code)//')'
      else if (fail_code /= agreed_code) then
        write(local_msg, '(a,a,a,a,i0,a,i0,a)') trim(local_msg), ' [agreed ', &
          mpi_code_name(agreed_code), ' = ', agreed_code, ' from world rank ', &
          agreed_rank, ']'
      else
        local_msg = trim(local_msg)//' ('//mpi_code_name(agreed_code)//')'
      end if
      call mpi_fail(agreed_code, 'create_from_mpi', trim(local_msg), wrank, stat, errmsg)
      return
    end if

    call MPI_Bcast(uid, int(storage_size(uid)/8), MPI_BYTE, 0, world)
    call MPI_Comm_free(shared)

    if (.not. nccl_path) then
      ! ---- the host-MPI transport: a private duplicate of `world`, one
      !      stream, the backend record; no NCCL call was or will be made ----
      call MPI_Comm_dup(world, dupc)
      istat = cudaStreamCreate(strm)
      if (istat /= cudaSuccess) call MPI_Comm_free(dupc)
      call check_cuda(istat, 'create_from_mpi/cudaStreamCreate (host-MPI)', wrank, stat, errmsg)
      if (istat /= cudaSuccess) return
      ht%commval = dupc%MPI_VAL
      ht%p2p  => ht_mpi_p2p
      ht%coll => ht_mpi_coll
      ht%ctl  => ht_mpi_ctl
      if (lsize < wsize) then
        tier_final = TIER_MULTINODE
      else
        tier_final = TIER_UNKNOWN
      end if
      call self%adopt_hostmpi_rank(wrank, wsize, mydev, strm, ht, tier_final)
      if (present(stat))   stat = 0
      if (present(errmsg)) errmsg = ''
      return
    end if

    if (present(config)) then
      call config%fill_nccl(ncfg)
      rc = ncclCommInitRankConfig(handle, wsize, uid, wrank, ncfg)
      if (rc == ncclInProgress) then
        ! Non-blocking config: poll to completion (bounded) so callers
        ! always receive a fully initialized communicator. Every
        ! non-success exit ABORTS the in-progress handle (NCCL does
        ! not free a non-blocking comm on an async error; the abort is
        ! non-collective) — rank-local, post-agreement (peers may adopt).
        call system_clock(t0, trate)
        do
          rc = ncclCommGetAsyncError(handle, arc)
          if (rc /= ncclSuccess) then
            arc = rc                       ! the query itself failed
            exit
          end if
          if (arc /= ncclInProgress) exit  ! ncclSuccess or an async error
          call system_clock(t1)
          if (real(t1-t0, 8)/real(trate, 8) > EDC_INIT_TIMEOUT_S) exit
        end do
        if (arc == ncclInProgress) then
          rc = ncclCommAbort(handle)
          write(local_msg, '(a,f0.0,a)') 'ncclCommInitRankConfig did not complete within ', &
            EDC_INIT_TIMEOUT_S, ' s - handle aborted; peers may have adopted: do not use the old communicator collectively'
          call mpi_fail(EDC_MPI_ETIMEOUT, 'create_from_mpi', trim(local_msg), wrank, stat, errmsg)
          return
        else if (arc /= ncclSuccess) then
          rc = ncclCommAbort(handle)
          call check(arc, 'create_from_mpi/ncclCommInitRankConfig (async, aborted)', wrank, stat, errmsg)
          return
        end if
        rc = ncclSuccess
      end if
      call check(rc, 'create_from_mpi/ncclCommInitRankConfig', wrank, stat, errmsg)
    else
      rc = ncclCommInitRank(handle, wsize, uid, wrank)
      call check(rc, 'create_from_mpi/ncclCommInitRank', wrank, stat, errmsg)
    end if
    if (rc /= ncclSuccess) return

    istat = cudaStreamCreate(strm)
    if (istat /= cudaSuccess) then
      ! The new NCCL handle would otherwise leak on this rank-local
      ! post-agreement exit; ncclCommAbort is non-collective.
      rc = ncclCommAbort(handle)
    end if
    call check_cuda(istat, 'create_from_mpi/cudaStreamCreate (handle aborted)', wrank, stat, errmsg)
    if (istat /= cudaSuccess) return

    if (lsize < wsize) then
      tier_final = TIER_MULTINODE
    else
      tier_final = tier_local
    end if

    call self%adopt_mpi_rank(wrank, wsize, mydev, strm, handle, tier_final, &
                             bw, topo%p2p_all, probed)

    if (hetero_warn .and. lrank == 0) then
      print *, 'edc WARNING: heterogeneous GPU node — static work'
      print *, 'partitioning will be uneven (correctness is unaffected).'
    end if

    if (present(stat))   stat = 0
    if (present(errmsg)) errmsg = ''
  end subroutine create_from_mpi

  ! ================= the host-MPI transport backend (1.1) =================
  ! The procedures behind the host_transport_t pointers of a communicator
  ! created with transport = EDC_TRANSPORT_HOSTMPI.  Host buffers arrive as
  ! C pointers of `count` elements of an HT_KIND_*; the choice buffers MPI
  ! wants are typed pointer views of them.

  function ht_mpi_type(ekind) result(t)
    integer, intent(in) :: ekind
    type(MPI_Datatype) :: t
    select case (ekind)
    case (HT_KIND_R8); t = MPI_REAL8
    case (HT_KIND_R4); t = MPI_REAL4
    case (HT_KIND_I4); t = MPI_INTEGER4
    case (HT_KIND_I8); t = MPI_INTEGER8
    case default;      t = MPI_DATATYPE_NULL
    end select
  end function ht_mpi_type

  function ht_mpi_op(opid) result(o)
    integer, intent(in) :: opid
    type(MPI_Op) :: o
    select case (opid)
    case (HT_OP_PROD); o = MPI_PROD
    case (HT_OP_MAX);  o = MPI_MAX
    case (HT_OP_MIN);  o = MPI_MIN
    case default;      o = MPI_SUM            ! SUM, and AVG (the caller scales)
    end select
  end function ht_mpi_op

  subroutine ht_mpi_p2p(nops, commval, dir, peer, ekind, count, bufs, stat, errmsg)
    !! Isend / Irecv every op, then Waitall: deadlock-free for any posting
    !! order; one tag, so a pair's messages match FIFO (NCCL's rule).
    integer,      intent(in)  :: nops
    integer,      intent(in)  :: commval(nops), dir(nops), peer(nops), ekind(nops), count(nops)
    type(c_ptr),  intent(in)  :: bufs(nops)
    integer,      intent(out) :: stat
    character(*), intent(out) :: errmsg
    type(MPI_Request) :: req(nops)
    type(MPI_Comm)    :: c
    type(MPI_Datatype) :: t
    integer :: i, ierr, elen
    real(real64),   pointer :: p8(:)
    real(real32),   pointer :: p4(:)
    integer(int32), pointer :: i4(:)
    integer(int64), pointer :: i8(:)
    character(MPI_MAX_ERROR_STRING) :: es
    stat = 0
    errmsg = ''
    do i = 1, nops
      c%MPI_VAL = commval(i)
      t = ht_mpi_type(ekind(i))
      if (t == MPI_DATATYPE_NULL) then
        stat = 1
        errmsg = 'host-MPI p2p: unknown element kind'
        return
      end if
      select case (ekind(i))
      case (HT_KIND_R8)
        call c_f_pointer(bufs(i), p8, [count(i)])
        if (dir(i) == HT_SEND) then
          call MPI_Isend(p8, count(i), t, peer(i), HT_TAG, c, req(i), ierr)
        else
          call MPI_Irecv(p8, count(i), t, peer(i), HT_TAG, c, req(i), ierr)
        end if
      case (HT_KIND_R4)
        call c_f_pointer(bufs(i), p4, [count(i)])
        if (dir(i) == HT_SEND) then
          call MPI_Isend(p4, count(i), t, peer(i), HT_TAG, c, req(i), ierr)
        else
          call MPI_Irecv(p4, count(i), t, peer(i), HT_TAG, c, req(i), ierr)
        end if
      case (HT_KIND_I4)
        call c_f_pointer(bufs(i), i4, [count(i)])
        if (dir(i) == HT_SEND) then
          call MPI_Isend(i4, count(i), t, peer(i), HT_TAG, c, req(i), ierr)
        else
          call MPI_Irecv(i4, count(i), t, peer(i), HT_TAG, c, req(i), ierr)
        end if
      case (HT_KIND_I8)
        call c_f_pointer(bufs(i), i8, [count(i)])
        if (dir(i) == HT_SEND) then
          call MPI_Isend(i8, count(i), t, peer(i), HT_TAG, c, req(i), ierr)
        else
          call MPI_Irecv(i8, count(i), t, peer(i), HT_TAG, c, req(i), ierr)
        end if
      end select
      if (ierr /= MPI_SUCCESS) then
        call MPI_Error_string(ierr, es, elen)
        stat = ierr
        errmsg = 'host-MPI p2p post: '//es(1:elen)
        return
      end if
    end do
    call MPI_Waitall(nops, req, MPI_STATUSES_IGNORE, ierr)
    if (ierr /= MPI_SUCCESS) then
      call MPI_Error_string(ierr, es, elen)
      stat = ierr
      errmsg = 'host-MPI p2p waitall: '//es(1:elen)
    end if
  end subroutine ht_mpi_p2p

  subroutine ht_mpi_coll(commval, what, ekind, opid, root, sendbuf, recvbuf, count, stat, errmsg)
    !! One collective over typed views of the host buffers.
    integer,      intent(in)  :: commval, what, ekind, opid, root, count
    type(c_ptr),  intent(in)  :: sendbuf, recvbuf
    integer,      intent(out) :: stat
    character(*), intent(out) :: errmsg
    type(MPI_Comm)     :: c
    type(MPI_Datatype) :: t
    type(MPI_Op)       :: o
    integer :: ierr, elen, n, myrank
    character(MPI_MAX_ERROR_STRING) :: es
    stat = 0
    errmsg = ''
    c%MPI_VAL = commval
    t = ht_mpi_type(ekind)
    o = ht_mpi_op(opid)
    if (t == MPI_DATATYPE_NULL) then
      stat = 1
      errmsg = 'host-MPI collective: unknown element kind'
      return
    end if
    call MPI_Comm_size(c, n)
    call MPI_Comm_rank(c, myrank)
    ierr = MPI_SUCCESS
    select case (ekind)
    case (HT_KIND_R8); call run_r8()
    case (HT_KIND_R4); call run_r4()
    case (HT_KIND_I4); call run_i4()
    case (HT_KIND_I8); call run_i8()
    end select
    if (ierr /= MPI_SUCCESS) then
      call MPI_Error_string(ierr, es, elen)
      stat = ierr
      errmsg = 'host-MPI collective: '//es(1:elen)
    end if
  contains
    subroutine run_r8()
      real(real64), pointer :: ps(:), pr(:)
      call views_r8(ps, pr)
      call issue(ps, pr)
    end subroutine run_r8
    subroutine run_r4()
      real(real32), pointer :: ps(:), pr(:)
      call views_r4(ps, pr)
      call issue(ps, pr)
    end subroutine run_r4
    subroutine run_i4()
      integer(int32), pointer :: ps(:), pr(:)
      call views_i4(ps, pr)
      call issue(ps, pr)
    end subroutine run_i4
    subroutine run_i8()
      integer(int64), pointer :: ps(:), pr(:)
      call views_i8(ps, pr)
      call issue(ps, pr)
    end subroutine run_i8
    subroutine views_r8(ps, pr)
      real(real64), pointer :: ps(:), pr(:)
      call c_f_pointer(sendbuf, ps, [send_len()])
      call c_f_pointer(recvbuf, pr, [recv_len()])
    end subroutine views_r8
    subroutine views_r4(ps, pr)
      real(real32), pointer :: ps(:), pr(:)
      call c_f_pointer(sendbuf, ps, [send_len()])
      call c_f_pointer(recvbuf, pr, [recv_len()])
    end subroutine views_r4
    subroutine views_i4(ps, pr)
      integer(int32), pointer :: ps(:), pr(:)
      call c_f_pointer(sendbuf, ps, [send_len()])
      call c_f_pointer(recvbuf, pr, [recv_len()])
    end subroutine views_i4
    subroutine views_i8(ps, pr)
      integer(int64), pointer :: ps(:), pr(:)
      call c_f_pointer(sendbuf, ps, [send_len()])
      call c_f_pointer(recvbuf, pr, [recv_len()])
    end subroutine views_i8
    integer function send_len()
      select case (what)
      case (HT_REDSCAT); send_len = max(count * n, 1)
      case default;      send_len = max(count, 1)
      end select
    end function send_len
    integer function recv_len()
      select case (what)
      case (HT_ALLGATHER); recv_len = max(count * n, 1)
      case default;        recv_len = max(count, 1)
      end select
    end function recv_len
    subroutine issue(ps, pr)
      type(*), dimension(..), intent(inout) :: ps, pr
      select case (what)
      case (HT_ALLREDUCE)
        call MPI_Allreduce(ps, pr, count, t, o, c, ierr)
      case (HT_BCAST)
        ! NCCL's broadcast reads send on the root and writes recv everywhere
        if (myrank == root) call copy_send_to_recv()
        call MPI_Bcast(pr, count, t, root, c, ierr)
      case (HT_REDUCE)
        call MPI_Reduce(ps, pr, count, t, o, root, c, ierr)
      case (HT_ALLGATHER)
        call MPI_Allgather(ps, count, t, pr, count, t, c, ierr)
      case (HT_REDSCAT)
        call MPI_Reduce_scatter_block(ps, pr, count, t, o, c, ierr)
      case default
        ierr = MPI_ERR_ARG
      end select
    end subroutine issue
    subroutine copy_send_to_recv()
      ! typed byte copy send -> recv (the same length) on the root
      integer(int8), pointer :: bs(:), br(:)
      integer(int64) :: nb
      nb = int(count, int64) * ht_esz(ekind)
      if (nb <= 0) return
      call c_f_pointer(sendbuf, bs, [nb])
      call c_f_pointer(recvbuf, br, [nb])
      br = bs
    end subroutine copy_send_to_recv
  end subroutine ht_mpi_coll

  pure function ht_esz(ekind) result(b)
    integer, intent(in) :: ekind
    integer(int64) :: b
    select case (ekind)
    case (HT_KIND_R8, HT_KIND_I8); b = 8_int64
    case default;                  b = 4_int64
    end select
  end function ht_esz

  subroutine ht_mpi_ctl(commval, code)
    !! code >= 0: MPI_Abort (never returns); code < 0: free the duplicate.
    integer, intent(in) :: commval, code
    type(MPI_Comm) :: c
    integer :: ierr
    c%MPI_VAL = commval
    if (code >= 0) then
      call MPI_Abort(c, code, ierr)
    else
      call MPI_Comm_free(c, ierr)
    end if
  end subroutine ht_mpi_ctl

end module edc_mpi
