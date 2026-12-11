! Template: the explicit-cut halo engine for one datatype (1.1).
! Instantiated by edc_halo.cuf with:
!   EDC_T         declared type                 (e.g. real(real32))
!   EDC_ALIGN     slot alignment in elements    (256 bytes / element size)
!   EDC_WORK      decomp workspace component    (work_r4 ...)
!   EDC_KIND      HALO_KIND_* id of this type
!   EDC_WPE       int32 words per element       (1 for 4-byte kinds, 2, 4)
!   EDC_WVIEW     integer(4)-view helper name
!   EDC_CUT_PASS  one-axis pass core name
!   EDC_CUT_RUN   multi-axis driver name (forward or reverse)
!   EDC_UHR       public update_halos_reduce specific name
!
! One pass = pack the two send faces into workspace slots 0/1, ONE grouped
! send/recv exchange (peers in ascending rank order, send then recv per
! peer, symmetric zero-skip), then unpack slots 2/3 into the field --
! overwrite (forward halo) or ADD (reverse scatter-add) -- in the same
! fixed order, and for the reverse form zero the shipped ghost cells so a
! second call cannot double-count.  Every rectangle comes from cut_face
! (edc_halo_grid) in GLOBAL coordinates and is mapped to the array through
! decomp%alo.  All work is enqueued on ONE stream, so a following kernel on
! that stream (or on the legacy default stream, when the comm stream is a
! blocking stream) sees the fresh halos with no explicit synchronisation.
!
! With integrity due (edc_halo_integrity): after the pack, each live send
! slot is hashed and its two-word trailer written right after the payload
! (dig_seal; the slots carry HALO_TRAILER_ELEMS of headroom); the messages
! are payload + trailer; after the group closes each live receive slot is
! re-hashed and compared (dig_verify) BEFORE the unpack, and a face that
! fails is not unpacked.
!
! A REFUSAL NEVER ENDS THE CALL EARLY.  Every pass of the call is still
! posted, because a rank that stopped posting would leave its neighbours on
! the later axes waiting for messages that never come.  After a refusal the
! rank's later trailers carry the taint mark, so the faces it relays (whose
! edges may now be stale) are refused by their receivers too.
!
! WHERE THE VERDICT IS TAKEN (HALO_VERDICT_*).  Host: the verdicts are read
! back after each pass's group (the calling thread synchronises with the
! stream), a refused face is skipped by the host, and EDC_HALO_EDIGEST is
! returned after the last pass.  Device: nothing is read back; the unpack
! kernels are the guarded forms that skip a refused face on the device, the
! refusal goes to the decomposition's latch, and the call returns without
! waiting -- decomp_integrity_check collects it.
!
! Every rectangle of every pass is checked against the field BEFORE the
! first pass, so an EDC_HALO_ESHAPE refusal is taken with nothing posted.

  subroutine EDC_WVIEW(w, nwords, wi)
    !! An integer(4) view of the typed workspace for the integrity kernels
    !! (the same reinterpretation the complex send/recv cores use).
    EDC_T, device, target                      :: w(*)
    integer(int64),                intent(in)  :: nwords
    integer(int32), device, pointer, intent(out) :: wi(:)
    call c_f_pointer(c_devloc(w(1)), wi, [nwords])
  end subroutine EDC_WVIEW

  subroutine EDC_CUT_PASS(d, u, ush, uorg, a, width, reverse, due, vdev, first, taint, refused, &
                          strm, stat, errmsg)
    !! One axis pass.  `due`: the messages of this call carry trailers.
    !! `vdev`: the verdict stays on the device.  `first` (inout): no digest
    !! kernel of this call has run yet; the first one also clears the latch's
    !! taint flag, and the pass then sets first = .false.  `taint` (host
    !! verdict): this rank refused a face earlier in the call, so the trailers
    !! it sends now carry the taint mark.  `refused` (host verdict): 0 every
    !! live receive verified, 1 a face failed its digest, 2 a face carried a
    !! neighbour's taint mark.  A refused face is not unpacked; the sends,
    !! and in the reverse form the zeroing of the shipped ghosts, do not
    !! depend on the verdict.
    type(cartesian_decomp), intent(inout) :: d
    EDC_T, device                          :: u(*)
    integer,                intent(in)    :: ush(3), uorg(3), a, width
    logical,                intent(in)    :: reverse, due, vdev, taint
    logical,                intent(inout) :: first
    integer,                intent(out)   :: refused
    integer(cuda_stream_kind), intent(in) :: strm
    integer,      intent(out), optional   :: stat
    character(*), intent(out), optional   :: errmsg
    integer :: dir, oi, order(2), speer(2), rpeer(2), te, ntw, tcode, callno
    integer :: slo(3,2), shi(3,2), rlo(3,2), rhi(3,2)
    logical :: slive(2), rlive(2), rskip(2)
    integer(int64) :: q, w, hgt, dpt, off, rs, ps, snpen(2), rnpen(2), boff, nwords
    integer(int32), device, pointer :: wi(:)
    integer(int32) :: bad(4)

    refused = 0
    rskip = .false.
    call halo_ok(stat, errmsg)
    call cut_faces_of(d, ush, uorg, a, width, reverse, slo, shi, slive, speer, &
                      rlo, rhi, rlive, rpeer)
    if (.not. (any(slive) .or. any(rlive))) return
    ! (every rectangle of the call was checked by EDC_CUT_RUN before the first pass)
    call ensure_work_kind(d, EDC_KIND, stat, errmsg)
    if (failed(stat)) return
    q = align_up(d%slot_elems_, EDC_ALIGN)
    te = 0
    ntw = 0
    tcode = DIG_TAINT_NO
    callno = int(iand(d%n_calls_, 2147483647_int64))
    if (due) then
      te  = trailer_elems(EDC_WPE)
      ntw = te * EDC_WPE
      call EDC_WVIEW(d%EDC_WORK, size(d%EDC_WORK, kind=int64) * EDC_WPE, wi)
      if (vdev) then
        tcode = DIG_TAINT_LATCH
      else if (taint) then
        tcode = DIG_TAINT_YES
      end if
    end if

    ! posting order: ascending peer rank, so both ends of every pair agree
    order = [1, 2]
    if (speer(1) >= 0 .and. speer(2) >= 0) then
      if (speer(2) < speer(1)) order = [2, 1]
    else if (speer(1) < 0 .and. speer(2) >= 0) then
      order = [2, 1]
    end if

    ! ---- pack the live send faces into slots 0 / 1 ----
    snpen = 0
    do oi = 1, 2
      dir = order(oi)
      if (.not. slive(dir)) cycle
      call local_desc(ush, uorg, slo(:, dir), shi(:, dir), w, hgt, dpt, off, rs, ps)
      snpen(dir) = w * hgt * dpt
      call halo_copy1(d%EDC_WORK, u, w, hgt, dpt, w, w*hgt, rs, ps, &
                      int(dir - 1, int64) * q, off, d%num_sms_, strm, stat, errmsg)
      if (failed(stat)) return
    end do
    rnpen = 0
    do dir = 1, 2
      if (.not. rlive(dir)) cycle
      call local_desc(ush, uorg, rlo(:, dir), rhi(:, dir), w, hgt, dpt, off, rs, ps)
      rnpen(dir) = w * hgt * dpt
    end do

    ! ---- integrity: hash + trailer on each live send slot, before the group ----
    if (due) then
      do oi = 1, 2
        dir = order(oi)
        if (.not. slive(dir)) cycle
        boff   = int(dir - 1, int64) * q * EDC_WPE
        nwords = snpen(dir) * EDC_WPE
        call dig_seal(wi, boff, nwords, ntw, d%dig_acc_, dir, pair_tag(d%rank_, speer(dir)), &
                      tcode, d%dig_lat_, first, strm, stat, errmsg)
        if (failed(stat)) return
        first = .false.
        if (d%inj_slot_ == dir .and. d%inj_word_ >= 1 .and. &
            int(d%inj_word_, int64) <= nwords + ntw) then
          ! TEST HOOK (halo_inject_corruption): corrupt AFTER the trailer, one-shot
          call dig_flip_bit(wi, boff, int(d%inj_word_, int64), d%inj_bit_, strm, stat, errmsg)
          call disarm_injector(d)
          if (failed(stat)) return
        end if
      end do
    end if

    ! ---- ONE group: send then recv per peer, peers ascending ----
    call begin_group(stat, errmsg)
    if (failed(stat)) return
    do oi = 1, 2
      dir = order(oi)
      if (slive(dir)) then
        call send(d%comm_, d%rank_, &
                  d%EDC_WORK(int(dir-1, int64)*q + 1 : int(dir-1, int64)*q + snpen(dir) + te), &
                  peer=speer(dir), stream=strm, stat=stat, errmsg=errmsg)
        if (failed(stat)) then
          call end_group()
          return
        end if
        d%n_msg_   = d%n_msg_ + 1_int64
        d%n_bytes_ = d%n_bytes_ + 4_int64 * EDC_WPE * (snpen(dir) + te)
        if (due) d%n_dig_ = d%n_dig_ + 1_int64
      end if
      if (rlive(dir)) then
        call recv(d%comm_, d%rank_, &
                  d%EDC_WORK(int(dir+1, int64)*q + 1 : int(dir+1, int64)*q + rnpen(dir) + te), &
                  peer=rpeer(dir), stream=strm, stat=stat, errmsg=errmsg)
        if (failed(stat)) then
          call end_group()
          return
        end if
      end if
    end do
    call end_group(stat, errmsg)
    if (failed(stat)) return

    ! ---- integrity: verify each live receive slot AFTER the group, before any unpack ----
    if (due) then
      do dir = 1, 2
        if (.not. rlive(dir)) cycle
        boff   = int(dir + 1, int64) * q * EDC_WPE
        nwords = rnpen(dir) * EDC_WPE
        call dig_verify(wi, boff, nwords, d%dig_acc_, 2 + dir, d%dig_bad_, &
                        pair_tag(d%rank_, rpeer(dir)), vdev, d%dig_lat_, rpeer(dir), &
                        callno, first, strm, stat, errmsg)
        if (failed(stat)) return
        first = .false.
      end do
      if (.not. vdev) then
        ! host verdict: read the verdicts back (synchronises with the stream)
        call dig_verdict(d, 4, bad, strm, stat, errmsg)
        if (failed(stat)) return
        do dir = 1, 2
          if (rlive(dir) .and. bad(2 + dir) /= 0) then
            rskip(dir) = .true.
            if (bad(2 + dir) == 2) then
              if (refused == 0) refused = 2
            else
              refused = 1
            end if
          end if
        end do
      end if
    end if

    ! ---- unpack AFTER the group closed: overwrite (halo) or ADD (reverse) ----
    do oi = 1, 2
      dir = order(oi)
      if (.not. rlive(dir) .or. rskip(dir)) cycle
      call local_desc(ush, uorg, rlo(:, dir), rhi(:, dir), w, hgt, dpt, off, rs, ps)
      if (due .and. vdev) then
        ! device verdict: the kernel reads this slot's verdict and skips a refused face
        if (reverse) then
          call halo_add1g(u, d%EDC_WORK, w, hgt, dpt, rs, ps, w, w*hgt, &
                          off, int(dir + 1, int64) * q, d%dig_bad_, 2 + dir, &
                          d%num_sms_, strm, stat, errmsg)
        else
          call halo_copy1g(u, d%EDC_WORK, w, hgt, dpt, rs, ps, w, w*hgt, &
                           off, int(dir + 1, int64) * q, d%dig_bad_, 2 + dir, &
                           d%num_sms_, strm, stat, errmsg)
        end if
      else if (reverse) then
        call halo_add1(u, d%EDC_WORK, w, hgt, dpt, rs, ps, w, w*hgt, &
                       off, int(dir + 1, int64) * q, d%num_sms_, strm, stat, errmsg)
      else
        call halo_copy1(u, d%EDC_WORK, w, hgt, dpt, rs, ps, w, w*hgt, &
                        off, int(dir + 1, int64) * q, d%num_sms_, strm, stat, errmsg)
      end if
      if (failed(stat)) return
    end do

    ! ---- reverse: the shipped ghost contributions are zeroed ----
    if (reverse) then
      do oi = 1, 2
        dir = order(oi)
        if (.not. slive(dir)) cycle
        call local_desc(ush, uorg, slo(:, dir), shi(:, dir), w, hgt, dpt, off, rs, ps)
        call halo_fill1(u, w, hgt, dpt, rs, ps, off, d%num_sms_, strm, stat, errmsg)
        if (failed(stat)) return
      end do
    end if
  end subroutine EDC_CUT_PASS

  subroutine EDC_CUT_RUN(d, u, ush, uorg, a0, a1, width, reverse, due, vdev, strm, stat, errmsg)
    !! Forward: the split axes in ascending order (each pass relays what the
    !! previous one delivered, which completes edges and corners).  Reverse:
    !! the mirror order, so a corner contribution reaches its diagonal owner
    !! by the same two hops in reverse.  `due`: this call's integrity verdict
    !! (one per call, every pass); `vdev`: taken on the device.
    !!
    !! Every rectangle of every pass is checked against the field before
    !! anything is posted.  A digest refusal does not end the call: every
    !! pass is still posted, the trailers sent after the refusal carry the
    !! taint mark, and under the host verdict EDC_HALO_EDIGEST is returned
    !! after the last pass.
    type(cartesian_decomp), intent(inout) :: d
    EDC_T, device                          :: u(*)
    integer,                intent(in)    :: ush(3), uorg(3), a0, a1, width
    logical,                intent(in)    :: reverse, due, vdev
    integer(cuda_stream_kind), intent(in) :: strm
    integer,      intent(out), optional   :: stat
    character(*), intent(out), optional   :: errmsg
    integer :: a, dir, refused, why, astep, afirst, alast
    integer :: slo(3,2), shi(3,2), rlo(3,2), rhi(3,2), speer(2), rpeer(2)
    logical :: slive(2), rlive(2), taint, first
    character(24)  :: wh
    character(4)   :: side
    character(200) :: msg
    wh = 'update_halos'
    if (reverse) wh = 'update_halos_reduce'
    call halo_ok(stat, errmsg)
    ! ---- every rectangle of the call must lie inside the field (only origin= can
    !      make one fall outside; without it the field IS the allocation) ----
    do a = a0, a1
      if (d%pdims(a) == 1) cycle
      call cut_faces_of(d, ush, uorg, a, width, reverse, slo, shi, slive, speer, &
                        rlo, rhi, rlive, rpeer)
      do dir = 1, 2
        side = 'low'
        if (dir == 2) side = 'high'
        if (slive(dir)) then
          if (.not. rect_inside(slo(:, dir), shi(:, dir), ush, uorg)) then
            write(msg, '(a,i0,a,a,a)') 'the axis-', a, ' ', trim(side), &
                 ' send rectangle lies outside the field (origin= / extent do not cover it); '// &
                 'nothing was posted by this rank'
            call halo_fail(EDC_HALO_ESHAPE, trim(wh), trim(msg), stat, errmsg)
            return
          end if
        end if
        if (rlive(dir)) then
          if (.not. rect_inside(rlo(:, dir), rhi(:, dir), ush, uorg)) then
            write(msg, '(a,i0,a,a,a)') 'the axis-', a, ' ', trim(side), &
                 ' receive rectangle lies outside the field (origin= / extent do not cover it); '// &
                 'nothing was posted by this rank'
            call halo_fail(EDC_HALO_ESHAPE, trim(wh), trim(msg), stat, errmsg)
            return
          end if
        end if
      end do
    end do
    taint = .false.
    first = .true.
    why = 0
    if (reverse) then
      afirst = a1; alast = a0; astep = -1
    else
      afirst = a0; alast = a1; astep = 1
    end if
    do a = afirst, alast, astep
      if (d%pdims(a) == 1) cycle
      call EDC_CUT_PASS(d, u, ush, uorg, a, width, reverse, due, vdev, first, taint, refused, &
                        strm, stat, errmsg)
      if (failed(stat)) return
      if (refused /= 0) then
        taint = .true.
        if (refused == 1) why = 1
        if (refused == 2 .and. why == 0) why = 2
      end if
    end do
    if (why == 1) then
      call halo_fail(EDC_HALO_EDIGEST, trim(wh), &
           'in-band digest mismatch on a received face: corrupted in transit or from the wrong '// &
           'peer; that face was not unpacked (every pass was still posted)', stat, errmsg)
    else if (why == 2) then
      call halo_fail(EDC_HALO_EDIGEST, trim(wh), &
           'a received face carried the mark of a neighbour that refused a face earlier in this '// &
           'call (its relayed edges would be stale); that face was not unpacked', stat, errmsg)
    end if
  end subroutine EDC_CUT_RUN

  subroutine EDC_UHR(decomp, u, width, stream, stat, errmsg, integrity, origin, verdict)
    !! Reverse scatter-add over an explicit-cut decomposition: every ghost
    !! cell's value is ADDED into the cell's owner (corners by relay), then
    !! the ghost cells are zeroed.  Stream-ordered, not synchronised (unless
    !! integrity is due this call under the host verdict).  `integrity`
    !! overrides the decomp's default cadence for this call, `verdict`
    !! (HALO_VERDICT_*) where a verified call takes its verdict.
    type(cartesian_decomp), intent(inout)     :: decomp
    EDC_T, device, intent(inout)               :: u(:,:,:)
    integer,      intent(in),  optional       :: width
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,      intent(out), optional       :: stat
    character(*), intent(out), optional       :: errmsg
    integer,      intent(in),  optional       :: integrity
    integer,      intent(in),  optional       :: origin(3)
    integer,      intent(in),  optional       :: verdict
    integer :: a0, a1, istat, wd, uorg(3)
    logical :: due, vdev
    integer(cuda_stream_kind) :: strm
    call entry_checks(decomp, shape(u), stat=stat, errmsg=errmsg, a0=a0, a1=a1, origin=origin)
    if (failed(stat)) return
    uorg = decomp%alo
    if (present(origin)) uorg = origin
    if (.not. decomp%explicit_cuts) then
      call halo_fail(EDC_HALO_EINVAL, 'update_halos_reduce', &
           'the reverse scatter-add needs an explicit-cut decomposition '// &
           '(decomp_create with cuts=); block_range decompositions have no '// &
           'reverse form in this release', stat, errmsg)
      return
    end if
    call width_check(decomp, width, 'update_halos_reduce', wd, stat, errmsg)
    if (failed(stat)) return
    call blocking_guard(decomp, a0, a1, 'update_halos_reduce', stat, errmsg)
    if (failed(stat)) return
    call integrity_due(decomp, integrity, 'update_halos_reduce', due, stat, errmsg)
    if (failed(stat)) return
    call verdict_mode(decomp, verdict, 'update_halos_reduce', vdev, stat, errmsg)
    if (failed(stat)) return
    decomp%n_calls_ = decomp%n_calls_ + 1_int64
    istat = cudaSetDevice(decomp%comm_%device(decomp%rank_))
    call check_cuda(istat, 'update_halos_reduce/cudaSetDevice', decomp%rank_, stat, errmsg)
    if (istat /= cudaSuccess) return
    strm = decomp%comm_%stream(decomp%rank_)
    if (present(stream)) strm = stream
    call EDC_CUT_RUN(decomp, u, shape(u), uorg, a0, a1, wd, .true., due, vdev, strm, stat, errmsg)
    call disarm_injector(decomp)
  end subroutine EDC_UHR
