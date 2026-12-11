! Template: rank-3 convenience specifics. Instantiated per
! dtype alongside edc_pencil_ops.inc with the additional names
!   EDC_P_TXY3 .. EDC_P_TYX3, EDC_P_HALO3
! Bodies pass the arrays straight to the same cuDecomp entries — the
! wrapper buffer dummies are !dir$ ignore_tkr, so rank passes exactly
! like the flat forms — plus the pshape validation the flat forms
! cannot have (memory-order, halo/padding-inflated; pcount ==
! product(pshape) so the flat size contract is implied).
!
! Dummies are PLAIN assumed-shape device arrays, deliberately NOT
! `contiguous`: nvfortran 26.3 passes contiguous actuals by base
! address either way, but rejects a non-contiguous device section at
! the call site with a clean fatal ("device array section argument is
! not sequential"), whereas a `contiguous` dummy compiles a HOST-side
! copy-in of device memory that SEGVs undiagnosed (minimal
! reproduction, 2026-08-04; t76_noncontig pins the diagnostic). Caveat: under
! -gpu=managed the copy-in would instead page-migrate silently — the
! standard trees do not compile managed. Both buffers of one call must
! be the same rank (generic resolution is by rank; mixed ranks match
! no specific).

  subroutine EDC_P_TXY3(pd, src, dst, stream, stat, errmsg)
    type(pencil_decomp), intent(inout)  :: pd
    EDC_T, device, intent(in)    :: src(:,:,:)
    EDC_T, device, intent(inout) :: dst(:,:,:)
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,      intent(out), optional :: stat
    character(*), intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: rc
    if (pen_guard(pd, 'transpose_x_to_y', stat, errmsg)) return
    if (pen_shape_guard(pd, shape(src), 1, 'transpose_x_to_y', 'src', &
                        stat, errmsg)) return
    if (pen_shape_guard(pd, shape(dst), 2, 'transpose_x_to_y', 'dst', &
                        stat, errmsg)) return
    strm = 0
    if (present(stream)) strm = stream
    rc = cudecompTransposeXToY(pd%handle_, pd%gd_, src, dst, pd%work_, &
           EDC_P_DT, input_halo_extents=pd%halo, &
           output_halo_extents=pd%halo, stream=strm)
    call pen_rc(rc, 'transpose_x_to_y', stat, errmsg)
  end subroutine EDC_P_TXY3

  subroutine EDC_P_TYZ3(pd, src, dst, stream, stat, errmsg)
    type(pencil_decomp), intent(inout)  :: pd
    EDC_T, device, intent(in)    :: src(:,:,:)
    EDC_T, device, intent(inout) :: dst(:,:,:)
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,      intent(out), optional :: stat
    character(*), intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: rc
    if (pen_guard(pd, 'transpose_y_to_z', stat, errmsg)) return
    if (pen_shape_guard(pd, shape(src), 2, 'transpose_y_to_z', 'src', &
                        stat, errmsg)) return
    if (pen_shape_guard(pd, shape(dst), 3, 'transpose_y_to_z', 'dst', &
                        stat, errmsg)) return
    strm = 0
    if (present(stream)) strm = stream
    rc = cudecompTransposeYToZ(pd%handle_, pd%gd_, src, dst, pd%work_, &
           EDC_P_DT, input_halo_extents=pd%halo, &
           output_halo_extents=pd%halo, stream=strm)
    call pen_rc(rc, 'transpose_y_to_z', stat, errmsg)
  end subroutine EDC_P_TYZ3

  subroutine EDC_P_TZY3(pd, src, dst, stream, stat, errmsg)
    type(pencil_decomp), intent(inout)  :: pd
    EDC_T, device, intent(in)    :: src(:,:,:)
    EDC_T, device, intent(inout) :: dst(:,:,:)
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,      intent(out), optional :: stat
    character(*), intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: rc
    if (pen_guard(pd, 'transpose_z_to_y', stat, errmsg)) return
    if (pen_shape_guard(pd, shape(src), 3, 'transpose_z_to_y', 'src', &
                        stat, errmsg)) return
    if (pen_shape_guard(pd, shape(dst), 2, 'transpose_z_to_y', 'dst', &
                        stat, errmsg)) return
    strm = 0
    if (present(stream)) strm = stream
    rc = cudecompTransposeZToY(pd%handle_, pd%gd_, src, dst, pd%work_, &
           EDC_P_DT, input_halo_extents=pd%halo, &
           output_halo_extents=pd%halo, stream=strm)
    call pen_rc(rc, 'transpose_z_to_y', stat, errmsg)
  end subroutine EDC_P_TZY3

  subroutine EDC_P_TYX3(pd, src, dst, stream, stat, errmsg)
    type(pencil_decomp), intent(inout)  :: pd
    EDC_T, device, intent(in)    :: src(:,:,:)
    EDC_T, device, intent(inout) :: dst(:,:,:)
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,      intent(out), optional :: stat
    character(*), intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: rc
    if (pen_guard(pd, 'transpose_y_to_x', stat, errmsg)) return
    if (pen_shape_guard(pd, shape(src), 2, 'transpose_y_to_x', 'src', &
                        stat, errmsg)) return
    if (pen_shape_guard(pd, shape(dst), 1, 'transpose_y_to_x', 'dst', &
                        stat, errmsg)) return
    strm = 0
    if (present(stream)) strm = stream
    rc = cudecompTransposeYToX(pd%handle_, pd%gd_, src, dst, pd%work_, &
           EDC_P_DT, input_halo_extents=pd%halo, &
           output_halo_extents=pd%halo, stream=strm)
    call pen_rc(rc, 'transpose_y_to_x', stat, errmsg)
  end subroutine EDC_P_TYX3

  subroutine EDC_P_HALO3(pd, u, pencil, dim, stream, stat, errmsg)
    !! Rank-3 form of the one-axis pencil halo refresh. The shape check
    !! runs AFTER the range guards (pshape(:, pencil) with pencil
    !! outside 1..3 would itself be out of bounds — an ordering
    !! constraint, not a style choice).
    type(pencil_decomp), intent(inout)  :: pd
    EDC_T, device, intent(inout) :: u(:,:,:)
    integer, intent(in) :: pencil, dim
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,      intent(out), optional :: stat
    character(*), intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: rc
    if (pen_guard(pd, 'update_pencil_halos', stat, errmsg)) return
    if (all(pd%halo == 0)) then
      call pen_fail(EDC_PEN_EINVAL, 'update_pencil_halos', &
        'decomp was created without halos (halo=[0,0,0])', stat, errmsg)
      return
    end if
    if (pencil < 1 .or. pencil > 3 .or. dim < 1 .or. dim > 3) then
      call pen_fail(EDC_PEN_EINVAL, 'update_pencil_halos', &
        'pencil and dim must be in 1..3', stat, errmsg)
      return
    end if
    if (pen_shape_guard(pd, shape(u), pencil, 'update_pencil_halos', 'u', &
                        stat, errmsg)) return
    strm = 0
    if (present(stream)) strm = stream
    select case (pencil)
    case (1)
      rc = cudecompUpdateHalosX(pd%handle_, pd%gd_, u, pd%work_, EDC_P_DT, &
             pd%halo, pd%periodic, dim, stream=strm)
    case (2)
      rc = cudecompUpdateHalosY(pd%handle_, pd%gd_, u, pd%work_, EDC_P_DT, &
             pd%halo, pd%periodic, dim, stream=strm)
    case (3)
      rc = cudecompUpdateHalosZ(pd%handle_, pd%gd_, u, pd%work_, EDC_P_DT, &
             pd%halo, pd%periodic, dim, stream=strm)
    end select
    call pen_rc(rc, 'update_pencil_halos', stat, errmsg)
  end subroutine EDC_P_HALO3
