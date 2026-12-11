! Template: the per-axis halo update engine + public specifics for one
! datatype. Instantiated by edc_halo.cuf with:
!   EDC_T     declared type                  (e.g. real(real64))
!   EDC_ALIGN slot alignment in elements     (256 bytes / element size)
!   EDC_WORK  decomp workspace component     (work_r8 / work_r4)
!   EDC_ENSW  ensure-workspace name
!   EDC_AXB   axis-begin core name
!   EDC_AXE   axis-end   core name
!   EDC_UH    public blocking specific       (update_halos_XX)
!   EDC_UHB   public begin    specific       (update_halos_begin_XX)
!   EDC_UHE   public end      specific       (update_halos_end_XX)
!   EDC_CUT_RUN the explicit-cut driver (edc_halo_cuts.inc) EDC_UH dispatches to
!
! Engine: per axis, in the fixed order 1 -> 2 -> 3 with
! full-extent faces so edge/corner halos propagate across the sequence.
! Per-axis cases: SELF = periodic single-rank batched field->field copy;
! DIRECT = axis-3 contiguous slabs sent straight from/into the field;
! STAGED = axes 1-2 packed through the 4-slot workspace. All operations
! are enqueued on ONE stream (stream-ordered; nothing synchronizes).
! P2P posts use one globally consistent phase order — send-high, recv-low,
! send-low, recv-high — so the two messages of a 2-rank periodic axis
! match by posting order (NCCL has no tags).

  subroutine EDC_ENSW(d, stat, errmsg)
    !! Lazy per-kind 4-slot workspace. Device already set.
    type(cartesian_decomp), intent(inout)  :: d
    integer,      intent(out), optional    :: stat
    character(*), intent(out), optional    :: errmsg
    integer :: istat
    if (allocated(d%EDC_WORK)) then
      call halo_ok(stat, errmsg)
      return
    end if
    allocate(d%EDC_WORK(4 * align_up(d%slot_elems_, EDC_ALIGN)), stat=istat)
    if (istat /= 0) then
      call halo_fail(EDC_HALO_EALLOC, 'update_halos', &
                     'device workspace allocation failed', stat, errmsg)
      return
    end if
    call halo_ok(stat, errmsg)
  end subroutine EDC_ENSW

  subroutine EDC_AXB(d, u, a, strm, stat, errmsg)
    !! Begin one axis: SELF does the whole exchange locally; DIRECT/STAGED
    !! [pack and] post both faces' send/recv inside a (nestable) group.
    type(cartesian_decomp), intent(inout) :: d
    EDC_T, device                          :: u(*)
    integer,                intent(in)    :: a
    integer(cuda_stream_kind), intent(in) :: strm
    integer,      intent(out), optional   :: stat
    character(*), intent(out), optional   :: errmsg
    integer :: rlo(3), rhi(3), nlo, nhi
    integer(int64) :: w, hgt, dpt, rs, ps, npen, q
    integer(int64) :: sl_off, sh_off, rl_off, rh_off

    call halo_ok(stat, errmsg)
    nlo = d%neighbors(1, a)
    nhi = d%neighbors(2, a)

    select case (axis_mode(d, a))
    case (AXIS_NONE)
      return

    case (AXIS_SELF)
      call face_region(d, a, FACE_SL, rlo, rhi)
      call face_desc(d%shape, rlo, rhi, w, hgt, dpt, sl_off, rs, ps)
      call face_region(d, a, FACE_SH, rlo, rhi)
      call face_desc(d%shape, rlo, rhi, w, hgt, dpt, sh_off, rs, ps)
      call face_region(d, a, FACE_RL, rlo, rhi)
      call face_desc(d%shape, rlo, rhi, w, hgt, dpt, rl_off, rs, ps)
      call face_region(d, a, FACE_RH, rlo, rhi)
      call face_desc(d%shape, rlo, rhi, w, hgt, dpt, rh_off, rs, ps)
      ! wrap: low owned -> high halo, high owned -> low halo, one launch
      call halo_copy2(u, u, w, hgt, dpt, rs, ps, rs, ps, &
                      rh_off, sl_off, rl_off, sh_off, d%num_sms_, strm, &
                      stat, errmsg)

    case (AXIS_DIRECT)
      call pending_guard(d, a, stat, errmsg)
      if (failed(stat)) return
      call face_region(d, a, FACE_SL, rlo, rhi)
      call face_desc(d%shape, rlo, rhi, w, hgt, dpt, sl_off, rs, ps)
      call face_region(d, a, FACE_SH, rlo, rhi)
      call face_desc(d%shape, rlo, rhi, w, hgt, dpt, sh_off, rs, ps)
      call face_region(d, a, FACE_RL, rlo, rhi)
      call face_desc(d%shape, rlo, rhi, w, hgt, dpt, rl_off, rs, ps)
      call face_region(d, a, FACE_RH, rlo, rhi)
      call face_desc(d%shape, rlo, rhi, w, hgt, dpt, rh_off, rs, ps)
      npen = w * hgt * dpt
      call begin_group(stat, errmsg)
      if (failed(stat)) return
      if (nhi >= 0) then
        call send(d%comm_, d%rank_, u(sh_off+1 : sh_off+npen), peer=nhi, &
                  stream=strm, stat=stat, errmsg=errmsg)
        if (failed(stat)) then
          call end_group()
          return
        end if
      end if
      if (nlo >= 0) then
        call recv(d%comm_, d%rank_, u(rl_off+1 : rl_off+npen), peer=nlo, &
                  stream=strm, stat=stat, errmsg=errmsg)
        if (failed(stat)) then
          call end_group()
          return
        end if
        call send(d%comm_, d%rank_, u(sl_off+1 : sl_off+npen), peer=nlo, &
                  stream=strm, stat=stat, errmsg=errmsg)
        if (failed(stat)) then
          call end_group()
          return
        end if
      end if
      if (nhi >= 0) then
        call recv(d%comm_, d%rank_, u(rh_off+1 : rh_off+npen), peer=nhi, &
                  stream=strm, stat=stat, errmsg=errmsg)
        if (failed(stat)) then
          call end_group()
          return
        end if
      end if
      call end_group(stat, errmsg)
      if (.not. failed(stat)) then
        d%pending_axis_ = a
        d%pending_kind_ = EDC_KIND
      end if

    case (AXIS_STAGED)
      call pending_guard(d, a, stat, errmsg)
      if (failed(stat)) return
      call EDC_ENSW(d, stat, errmsg)
      if (failed(stat)) return
      q = align_up(d%slot_elems_, EDC_ALIGN)
      call face_region(d, a, FACE_SL, rlo, rhi)
      call face_desc(d%shape, rlo, rhi, w, hgt, dpt, sl_off, rs, ps)
      call face_region(d, a, FACE_SH, rlo, rhi)
      call face_desc(d%shape, rlo, rhi, w, hgt, dpt, sh_off, rs, ps)
      npen = w * hgt * dpt
      ! pack the faces that will be sent (slots: 0=SL 1=SH 2=RL 3=RH)
      if (nlo >= 0 .and. nhi >= 0) then
        call halo_copy2(d%EDC_WORK, u, w, hgt, dpt, w, w*hgt, rs, ps, &
                        0_int64, sl_off, q, sh_off, d%num_sms_, strm, &
                        stat, errmsg)
      else if (nlo >= 0) then
        call halo_copy1(d%EDC_WORK, u, w, hgt, dpt, w, w*hgt, rs, ps, &
                        0_int64, sl_off, d%num_sms_, strm, stat, errmsg)
      else if (nhi >= 0) then
        call halo_copy1(d%EDC_WORK, u, w, hgt, dpt, w, w*hgt, rs, ps, &
                        q, sh_off, d%num_sms_, strm, stat, errmsg)
      end if
      if (failed(stat)) return
      call begin_group(stat, errmsg)
      if (failed(stat)) return
      if (nhi >= 0) then
        call send(d%comm_, d%rank_, d%EDC_WORK(q+1 : q+npen), peer=nhi, &
                  stream=strm, stat=stat, errmsg=errmsg)
        if (failed(stat)) then
          call end_group()
          return
        end if
      end if
      if (nlo >= 0) then
        call recv(d%comm_, d%rank_, d%EDC_WORK(2*q+1 : 2*q+npen), peer=nlo, &
                  stream=strm, stat=stat, errmsg=errmsg)
        if (failed(stat)) then
          call end_group()
          return
        end if
        call send(d%comm_, d%rank_, d%EDC_WORK(1 : npen), peer=nlo, &
                  stream=strm, stat=stat, errmsg=errmsg)
        if (failed(stat)) then
          call end_group()
          return
        end if
      end if
      if (nhi >= 0) then
        call recv(d%comm_, d%rank_, d%EDC_WORK(3*q+1 : 3*q+npen), peer=nhi, &
                  stream=strm, stat=stat, errmsg=errmsg)
        if (failed(stat)) then
          call end_group()
          return
        end if
      end if
      call end_group(stat, errmsg)
      if (.not. failed(stat)) then
        d%pending_axis_ = a
        d%pending_kind_ = EDC_KIND
      end if
    end select
  end subroutine EDC_AXB

  subroutine EDC_AXE(d, u, a, strm, stat, errmsg)
    !! End one axis: unpack received STAGED slots into the halo shell;
    !! for DIRECT axes only the begin/end pairing is retired (data landed
    !! in the field already). SELF/NONE need nothing. An end without a
    !! matching begin is refused (it would otherwise launch an unpack
    !! from an unallocated workspace — a device memory fault).
    type(cartesian_decomp), intent(inout) :: d
    EDC_T, device                          :: u(*)
    integer,                intent(in)    :: a
    integer(cuda_stream_kind), intent(in) :: strm
    integer,      intent(out), optional   :: stat
    character(*), intent(out), optional   :: errmsg
    integer :: rlo(3), rhi(3), nlo, nhi, mode
    integer(int64) :: w, hgt, dpt, rs, ps, q
    integer(int64) :: rl_off, rh_off

    call halo_ok(stat, errmsg)
    mode = axis_mode(d, a)
    if (mode /= AXIS_STAGED .and. mode /= AXIS_DIRECT) return
    if (d%pending_axis_ /= a .or. d%pending_kind_ /= EDC_KIND) then
      call halo_fail(EDC_HALO_EGROUP, 'update_halos_end', &
           'no matching update_halos_begin for this axis+datatype on this '// &
           'decomp (pair every begin with an end for the same axis and kind)', &
           stat, errmsg)
      return
    end if
    if (mode == AXIS_DIRECT) then
      d%pending_axis_ = 0
      d%pending_kind_ = 0
      return
    end if
    nlo = d%neighbors(1, a)
    nhi = d%neighbors(2, a)
    if (nlo < 0 .and. nhi < 0) then
      d%pending_axis_ = 0
      d%pending_kind_ = 0
      return
    end if
    if (.not. allocated(d%EDC_WORK)) then
      call halo_fail(EDC_HALO_EGROUP, 'update_halos_end', &
           'staged workspace absent — no exchange was begun', stat, errmsg)
      return
    end if
    q = align_up(d%slot_elems_, EDC_ALIGN)
    call face_region(d, a, FACE_RL, rlo, rhi)
    call face_desc(d%shape, rlo, rhi, w, hgt, dpt, rl_off, rs, ps)
    call face_region(d, a, FACE_RH, rlo, rhi)
    call face_desc(d%shape, rlo, rhi, w, hgt, dpt, rh_off, rs, ps)
    if (nlo >= 0 .and. nhi >= 0) then
      call halo_copy2(u, d%EDC_WORK, w, hgt, dpt, rs, ps, w, w*hgt, &
                      rl_off, 2*q, rh_off, 3*q, d%num_sms_, strm, &
                      stat, errmsg)
    else if (nlo >= 0) then
      call halo_copy1(u, d%EDC_WORK, w, hgt, dpt, rs, ps, w, w*hgt, &
                      rl_off, 2*q, d%num_sms_, strm, stat, errmsg)
    else
      call halo_copy1(u, d%EDC_WORK, w, hgt, dpt, rs, ps, w, w*hgt, &
                      rh_off, 3*q, d%num_sms_, strm, stat, errmsg)
    end if
    d%pending_axis_ = 0
    d%pending_kind_ = 0
  end subroutine EDC_AXE

  subroutine EDC_AXP(d, u, a, stat, errmsg)
    !! Pipelined single-axis exchange. Splits the
    !! face's slowest descriptor extent into d%chunks contiguous pieces and
    !! runs a two-stream software pipeline: packs on pack_stream_ hand off to
    !! NCCL send/recv on comm_stream_ (per-chunk events), whose completion
    !! hands back to unpacks on pack_stream_. DIRECT axes send field
    !! sub-ranges straight on comm_stream_ (no pack). Both-halves overlap
    !! path only; EDC_UHB fences the two streams around the whole exchange and
    !! joins them between axes for corner propagation. The K=1 case never
    !! reaches here (EDC_UHB keeps the whole-face EDC_AXB/EDC_AXE path).
    type(cartesian_decomp), intent(inout) :: d
    EDC_T, device                          :: u(*)
    integer,                intent(in)    :: a
    integer,      intent(out), optional   :: stat
    character(*), intent(out), optional   :: errmsg
    integer :: mode, nlo, nhi, c, kk, istat, sd, rlo(3), rhi(3)
    integer(cuda_stream_kind) :: cs, ps
    integer(int64) :: w, hgt, dpt, rs, psf, q, area, sext
    integer(int64) :: sl_off, sh_off, rl_off, rh_off
    integer(int64) :: o0, cnt, sstr, npc, fxc, fyc, fzc

    call halo_ok(stat, errmsg)
    mode = axis_mode(d, a)
    if (mode == AXIS_NONE) return
    cs  = d%comm_stream_
    ps  = d%pack_stream_
    kk  = d%chunks
    nlo = d%neighbors(1, a)
    nhi = d%neighbors(2, a)

    call face_region(d, a, FACE_SL, rlo, rhi)
    call face_desc(d%shape, rlo, rhi, w, hgt, dpt, sl_off, rs, psf)
    call face_region(d, a, FACE_SH, rlo, rhi)
    call face_desc(d%shape, rlo, rhi, w, hgt, dpt, sh_off, rs, psf)
    call face_region(d, a, FACE_RL, rlo, rhi)
    call face_desc(d%shape, rlo, rhi, w, hgt, dpt, rl_off, rs, psf)
    call face_region(d, a, FACE_RH, rlo, rhi)
    call face_desc(d%shape, rlo, rhi, w, hgt, dpt, rh_off, rs, psf)

    if (mode == AXIS_SELF) then
      ! local periodic wrap (field->field) on pack_stream_ — a field write,
      ! ordered before the next axis by EDC_UHB's cross-axis join.
      call halo_copy2(u, u, w, hgt, dpt, rs, psf, rs, psf, &
                      rh_off, sl_off, rl_off, sh_off, d%num_sms_, ps, &
                      stat, errmsg)
      return
    end if

    ! slowest non-unit descriptor extent + strides. area = elements
    ! per unit of that extent = npen/sext (workspace is contiguous), so a
    ! chunk occupies a contiguous [o0*area, o0*area+npc) run of each slot.
    if (dpt > 1) then
      sd = 3; sext = dpt; sstr = psf;        area = w*hgt
    else if (hgt > 1) then
      sd = 2; sext = hgt; sstr = rs;         area = w
    else
      sd = 1; sext = w;   sstr = 1_int64;    area = 1_int64
    end if

    if (mode == AXIS_DIRECT) then
      ! contiguous face: K back-to-back grouped sub-range send/recv on cs,
      ! straight from/into the field (no workspace, no pack_stream_).
      do c = 0, kk - 1
        call chunk_range(kk, c, sext, o0, cnt)
        if (cnt <= 0) cycle
        call begin_group(stat, errmsg)
        if (failed(stat)) return
        if (nhi >= 0) then
          call send(d%comm_, d%rank_, u(sh_off+o0+1 : sh_off+o0+cnt), &
                    peer=nhi, stream=cs, stat=stat, errmsg=errmsg)
          if (failed(stat)) then; call end_group(); return; end if
        end if
        if (nlo >= 0) then
          call recv(d%comm_, d%rank_, u(rl_off+o0+1 : rl_off+o0+cnt), &
                    peer=nlo, stream=cs, stat=stat, errmsg=errmsg)
          if (failed(stat)) then; call end_group(); return; end if
          call send(d%comm_, d%rank_, u(sl_off+o0+1 : sl_off+o0+cnt), &
                    peer=nlo, stream=cs, stat=stat, errmsg=errmsg)
          if (failed(stat)) then; call end_group(); return; end if
        end if
        if (nhi >= 0) then
          call recv(d%comm_, d%rank_, u(rh_off+o0+1 : rh_off+o0+cnt), &
                    peer=nhi, stream=cs, stat=stat, errmsg=errmsg)
          if (failed(stat)) then; call end_group(); return; end if
        end if
        call end_group(stat, errmsg)
        if (failed(stat)) return
      end do
      return
    end if

    ! AXIS_STAGED: three-phase pipeline through the 4-slot workspace.
    call EDC_ENSW(d, stat, errmsg)
    if (failed(stat)) return
    q = align_up(d%slot_elems_, EDC_ALIGN)

    ! phase a: pack the send faces (SL slot 0, SH slot q) for each chunk.
    do c = 0, kk - 1
      call chunk_range(kk, c, sext, o0, cnt)
      if (cnt <= 0) cycle
      call sub_desc(w, hgt, dpt, sd, cnt, fxc, fyc, fzc)
      if (nlo >= 0 .and. nhi >= 0) then
        call halo_copy2(d%EDC_WORK, u, fxc, fyc, fzc, w, w*hgt, rs, psf, &
                        o0*area, sl_off + o0*sstr, q + o0*area, sh_off + o0*sstr, &
                        d%num_sms_, ps, stat, errmsg)
      else if (nlo >= 0) then
        call halo_copy1(d%EDC_WORK, u, fxc, fyc, fzc, w, w*hgt, rs, psf, &
                        o0*area, sl_off + o0*sstr, d%num_sms_, ps, stat, errmsg)
      else if (nhi >= 0) then
        call halo_copy1(d%EDC_WORK, u, fxc, fyc, fzc, w, w*hgt, rs, psf, &
                        q + o0*area, sh_off + o0*sstr, d%num_sms_, ps, stat, errmsg)
      end if
      if (failed(stat)) return
      istat = cudaEventRecord(d%pack_ev_(c+1), ps)
    end do

    ! phase b: NCCL each chunk on cs after its pack (SH slot q, RL slot 2q,
    ! SL slot 0, RH slot 3q — the whole-face posting order, per chunk group).
    do c = 0, kk - 1
      call chunk_range(kk, c, sext, o0, cnt)
      if (cnt <= 0) cycle
      npc = area * cnt
      istat = cudaStreamWaitEvent(cs, d%pack_ev_(c+1), 0)
      call begin_group(stat, errmsg)
      if (failed(stat)) return
      if (nhi >= 0) then
        call send(d%comm_, d%rank_, &
                  d%EDC_WORK(q+o0*area+1 : q+o0*area+npc), &
                  peer=nhi, stream=cs, stat=stat, errmsg=errmsg)
        if (failed(stat)) then; call end_group(); return; end if
      end if
      if (nlo >= 0) then
        call recv(d%comm_, d%rank_, &
                  d%EDC_WORK(2*q+o0*area+1 : 2*q+o0*area+npc), &
                  peer=nlo, stream=cs, stat=stat, errmsg=errmsg)
        if (failed(stat)) then; call end_group(); return; end if
        call send(d%comm_, d%rank_, &
                  d%EDC_WORK(o0*area+1 : o0*area+npc), &
                  peer=nlo, stream=cs, stat=stat, errmsg=errmsg)
        if (failed(stat)) then; call end_group(); return; end if
      end if
      if (nhi >= 0) then
        call recv(d%comm_, d%rank_, &
                  d%EDC_WORK(3*q+o0*area+1 : 3*q+o0*area+npc), &
                  peer=nhi, stream=cs, stat=stat, errmsg=errmsg)
        if (failed(stat)) then; call end_group(); return; end if
      end if
      call end_group(stat, errmsg)
      if (failed(stat)) return
      istat = cudaEventRecord(d%comm_ev_(c+1), cs)
    end do

    ! phase c: unpack the received faces (RL slot 2q -> low halo, RH slot 3q
    ! -> high halo) on ps after each chunk's comm.
    do c = 0, kk - 1
      call chunk_range(kk, c, sext, o0, cnt)
      if (cnt <= 0) cycle
      call sub_desc(w, hgt, dpt, sd, cnt, fxc, fyc, fzc)
      istat = cudaStreamWaitEvent(ps, d%comm_ev_(c+1), 0)
      if (nlo >= 0 .and. nhi >= 0) then
        call halo_copy2(u, d%EDC_WORK, fxc, fyc, fzc, rs, psf, w, w*hgt, &
                        rl_off + o0*sstr, 2*q + o0*area, &
                        rh_off + o0*sstr, 3*q + o0*area, d%num_sms_, ps, &
                        stat, errmsg)
      else if (nlo >= 0) then
        call halo_copy1(u, d%EDC_WORK, fxc, fyc, fzc, rs, psf, w, w*hgt, &
                        rl_off + o0*sstr, 2*q + o0*area, d%num_sms_, ps, &
                        stat, errmsg)
      else if (nhi >= 0) then
        call halo_copy1(u, d%EDC_WORK, fxc, fyc, fzc, rs, psf, w, w*hgt, &
                        rh_off + o0*sstr, 3*q + o0*area, d%num_sms_, ps, &
                        stat, errmsg)
      end if
      if (failed(stat)) return
    end do
  end subroutine EDC_AXP

  subroutine EDC_UH(decomp, u, axis, stream, stat, errmsg, width, integrity, origin, verdict)
    !! Blocking-style halo update (stream-ordered, NOT synchronized): all
    !! three axes in order, or one axis. Complete per call only where this
    !! process posts both halves of every pair (MPI mode / single rank /
    !! self-copy axes) — otherwise EDC_HALO_EGROUP points to the grouped
    !! begin/end pattern.  `width` (1.1, explicit-cut decompositions):
    !! exchange that many cells per split axis instead of the whole halo.
    !! `integrity` (1.1, cut mode): this call's digest cadence, overriding
    !! the decomp's default (decomp_set_integrity).  `verdict` (cut mode):
    !! where a verified call takes its verdict -- HALO_VERDICT_HOST (the
    !! call synchronises with the stream and returns EDC_HALO_EDIGEST itself)
    !! or HALO_VERDICT_DEVICE (no wait; a refused face is skipped on the
    !! device and decomp_integrity_check reports it).  `origin` (1.1, cut
    !! mode): the global index of u(1,1,1) when the field is allocated over
    !! its own box rather than the decomposition's allocation; every
    !! rectangle of the call must lie inside the field (EDC_HALO_ESHAPE,
    !! taken before anything is posted).
    type(cartesian_decomp), intent(inout)     :: decomp
    EDC_T, device, intent(inout)               :: u(:,:,:)
    integer,      intent(in),  optional       :: axis
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,      intent(out), optional       :: stat
    character(*), intent(out), optional       :: errmsg
    integer,      intent(in),  optional       :: width
    integer,      intent(in),  optional       :: integrity
    integer,      intent(in),  optional       :: origin(3)
    integer,      intent(in),  optional       :: verdict
    integer :: a, a0, a1, istat, wd, uorg(3)
    logical :: due, vdev
    integer(cuda_stream_kind) :: strm

    call entry_checks(decomp, shape(u), axis, a0, a1, stat, errmsg, origin)
    if (failed(stat)) return
    uorg = decomp%alo
    if (present(origin)) uorg = origin
    call blocking_guard(decomp, a0, a1, 'update_halos', stat, errmsg)
    if (failed(stat)) return
    due = .false.
    vdev = .false.
    if (decomp%explicit_cuts) then
      call width_check(decomp, width, 'update_halos', wd, stat, errmsg)
      if (failed(stat)) return
      call integrity_due(decomp, integrity, 'update_halos', due, stat, errmsg)
      if (failed(stat)) return
      call verdict_mode(decomp, verdict, 'update_halos', vdev, stat, errmsg)
      if (failed(stat)) return
      decomp%n_calls_ = decomp%n_calls_ + 1_int64
    else if (present(width)) then
      call halo_fail(EDC_HALO_EINVAL, 'update_halos', &
           'width= is accepted on explicit-cut decompositions only in this release', &
           stat, errmsg)
      return
    else if (present(integrity)) then
      call halo_fail(EDC_HALO_EINVAL, 'update_halos', &
           'integrity= is accepted on explicit-cut decompositions only in this release', &
           stat, errmsg)
      return
    else if (present(verdict)) then
      call halo_fail(EDC_HALO_EINVAL, 'update_halos', &
           'verdict= is accepted on explicit-cut decompositions only in this release', &
           stat, errmsg)
      return
    end if
    istat = cudaSetDevice(decomp%comm_%device(decomp%rank_))
    call check_cuda(istat, 'update_halos/cudaSetDevice', decomp%rank_, stat, errmsg)
    if (istat /= cudaSuccess) return
    strm = decomp%comm_%stream(decomp%rank_)
    if (present(stream)) strm = stream
    if (decomp%explicit_cuts) then
      call EDC_CUT_RUN(decomp, u, shape(u), uorg, a0, a1, wd, .false., due, vdev, strm, stat, errmsg)
      call disarm_injector(decomp)
      return
    end if
    do a = a0, a1
      call EDC_AXB(decomp, u, a, strm, stat, errmsg)
      if (failed(stat)) return
      call EDC_AXE(decomp, u, a, strm, stat, errmsg)
      if (failed(stat)) return
    end do
  end subroutine EDC_UH

  subroutine EDC_UHB(decomp, u, axis, stream, stat, errmsg)
    !! Overlap form, first half. With `axis`: pack + post that axis's
    !! exchange (nestable group — in single-process multi-rank mode this
    !! call MUST sit inside a user begin_group/end_group spanning all
    !! local ranks). Without `axis` (MPI mode / single rank):
    !! enqueue the ENTIRE exchange; update_halos_end then only orders the
    !! caller's stream behind it.
    type(cartesian_decomp), intent(inout)     :: decomp
    EDC_T, device, intent(inout)               :: u(:,:,:)
    integer,      intent(in),  optional       :: axis
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,      intent(out), optional       :: stat
    character(*), intent(out), optional       :: errmsg
    integer :: a, a0, a1, istat
    integer(cuda_stream_kind) :: strm

    call entry_checks(decomp, shape(u), axis, a0, a1, stat, errmsg)
    if (failed(stat)) return
    if (decomp%explicit_cuts) then
      call halo_fail(EDC_HALO_EINVAL, 'update_halos_begin', &
           'explicit-cut decompositions support the blocking forms update_halos '// &
           'and update_halos_reduce only in this release', stat, errmsg)
      return
    end if
    if (present(axis)) then
      call begin_axis_guard(decomp, axis, stat, errmsg)
      if (failed(stat)) return
    else
      call blocking_guard(decomp, 1, 3, 'update_halos_begin', stat, errmsg)
      if (failed(stat)) return
    end if
    istat = cudaSetDevice(decomp%comm_%device(decomp%rank_))
    call check_cuda(istat, 'update_halos_begin/cudaSetDevice', decomp%rank_, &
                    stat, errmsg)
    if (istat /= cudaSuccess) return
    strm = decomp%comm_%stream(decomp%rank_)
    if (present(stream)) strm = stream
    if (present(axis)) then
      call EDC_AXB(decomp, u, axis, strm, stat, errmsg)
    else
      ! design notes §4.2: hand the whole exchange to the
      ! decomp's comm stream so interior kernels on `strm` overlap it.
      istat = cudaEventRecord(decomp%ready_ev_, strm)
      call check_cuda(istat, 'update_halos_begin/cudaEventRecord', &
                      decomp%rank_, stat, errmsg)
      if (istat /= cudaSuccess) return
      if (decomp%chunks > 1 .and. decomp%pipe_ready_) then
        ! sub-chunk pipeline. BOTH streams wait the caller's
        ! producer (pack_stream_ is fresh), then each axis is pipelined
        ! across pack_stream_ (pack/unpack) and comm_stream_ (NCCL); a
        ! two-way join at each axis boundary keeps axes sequential (corner
        ! propagation); done_ev_ is recorded on pack_stream_ so it dominates
        ! both streams for the caller-stream fence in update_halos_end.
        istat = cudaStreamWaitEvent(decomp%comm_stream_, decomp%ready_ev_, 0)
        istat = cudaStreamWaitEvent(decomp%pack_stream_, decomp%ready_ev_, 0)
        do a = 1, 3
          call EDC_AXP(decomp, u, a, stat, errmsg)
          if (failed(stat)) return
          istat = cudaEventRecord(decomp%join_a_, decomp%pack_stream_)
          istat = cudaStreamWaitEvent(decomp%comm_stream_, decomp%join_a_, 0)
          istat = cudaEventRecord(decomp%join_b_, decomp%comm_stream_)
          istat = cudaStreamWaitEvent(decomp%pack_stream_, decomp%join_b_, 0)
        end do
        istat = cudaEventRecord(decomp%done_ev_, decomp%pack_stream_)
        call check_cuda(istat, 'update_halos_begin/cudaEventRecord(done)', &
                        decomp%rank_, stat, errmsg)
      else
        istat = cudaStreamWaitEvent(decomp%comm_stream_, decomp%ready_ev_, 0)
        call check_cuda(istat, 'update_halos_begin/cudaStreamWaitEvent', &
                        decomp%rank_, stat, errmsg)
        if (istat /= cudaSuccess) return
        do a = 1, 3
          call EDC_AXB(decomp, u, a, decomp%comm_stream_, stat, errmsg)
          if (failed(stat)) return
          call EDC_AXE(decomp, u, a, decomp%comm_stream_, stat, errmsg)
          if (failed(stat)) return
        end do
        istat = cudaEventRecord(decomp%done_ev_, decomp%comm_stream_)
        call check_cuda(istat, 'update_halos_begin/cudaEventRecord(done)', &
                        decomp%rank_, stat, errmsg)
      end if
    end if
  end subroutine EDC_UHB

  subroutine EDC_UHE(decomp, u, axis, stream, stat, errmsg)
    !! Overlap form, second half. With `axis`: unpack that axis's staged
    !! slots — must be called AFTER the enclosing user group has closed
    !! (guarded). Without `axis`: ordering only.
    type(cartesian_decomp), intent(inout)     :: decomp
    EDC_T, device, intent(inout)               :: u(:,:,:)
    integer,      intent(in),  optional       :: axis
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,      intent(out), optional       :: stat
    character(*), intent(out), optional       :: errmsg
    integer :: a0, a1, istat
    integer(cuda_stream_kind) :: strm

    call entry_checks(decomp, shape(u), axis, a0, a1, stat, errmsg)
    if (failed(stat)) return
    if (decomp%explicit_cuts) then
      call halo_fail(EDC_HALO_EINVAL, 'update_halos_end', &
           'explicit-cut decompositions support the blocking forms update_halos '// &
           'and update_halos_reduce only in this release', stat, errmsg)
      return
    end if
    istat = cudaSetDevice(decomp%comm_%device(decomp%rank_))
    call check_cuda(istat, 'update_halos_end/cudaSetDevice', decomp%rank_, &
                    stat, errmsg)
    if (istat /= cudaSuccess) return
    strm = decomp%comm_%stream(decomp%rank_)
    if (present(stream)) strm = stream
    if (present(axis)) then
      call end_axis_guard(decomp, axis, stat, errmsg)
      if (failed(stat)) return
      call EDC_AXE(decomp, u, axis, strm, stat, errmsg)
    else
      ! order the caller's stream behind the comm-stream
      ! exchange recorded by the all-axes begin. Waiting on a
      ! never-recorded event is a defined no-op.
      istat = cudaStreamWaitEvent(strm, decomp%done_ev_, 0)
      call check_cuda(istat, 'update_halos_end/cudaStreamWaitEvent', &
                      decomp%rank_, stat, errmsg)
    end if
  end subroutine EDC_UHE
