! Template: typed pencil transpose + halo operations.
! Instantiated once per datatype by edc_pencil.cuf with:
!   EDC_T      declared type              (e.g. real(real64))
!   EDC_P_DT   cuDecomp datatype constant (e.g. CUDECOMP_DOUBLE)
!   EDC_P_TXY .. EDC_P_TYX, EDC_P_HALO  procedure names for this type
! Buffers are flat rank-1 device arrays, PLAIN assumed-shape
! since 1.0: `contiguous` dummies let nvfortran compile a host-side
! copy-in for non-contiguous device actuals (silent SEGV); plain
! dummies reject them with a clean caller-side fatal and pass
! contiguous actuals identically (minimal reproduction 2026-08-04); the
! shared real64 workspace rides every call (ignore_tkr underneath); the
! create-time halo extents ride EVERY transpose as both input and output
! extents (defaulted [0,0,0] silently corrupts halo-created pencils);
! every entry point refuses inside an open wrapper NCCL group.

  subroutine EDC_P_TXY(pd, src, dst, stream, stat, errmsg)
    type(pencil_decomp), intent(inout)      :: pd
    EDC_T, device, intent(in)    :: src(:)
    EDC_T, device, intent(inout) :: dst(:)
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,      intent(out), optional :: stat
    character(*), intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: rc
    if (pen_guard(pd, 'transpose_x_to_y', stat, errmsg)) return
    strm = 0
    if (present(stream)) strm = stream
    rc = cudecompTransposeXToY(pd%handle_, pd%gd_, src, dst, pd%work_, &
           EDC_P_DT, input_halo_extents=pd%halo, &
           output_halo_extents=pd%halo, stream=strm)
    call pen_rc(rc, 'transpose_x_to_y', stat, errmsg)
  end subroutine EDC_P_TXY

  subroutine EDC_P_TYZ(pd, src, dst, stream, stat, errmsg)
    type(pencil_decomp), intent(inout)      :: pd
    EDC_T, device, intent(in)    :: src(:)
    EDC_T, device, intent(inout) :: dst(:)
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,      intent(out), optional :: stat
    character(*), intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: rc
    if (pen_guard(pd, 'transpose_y_to_z', stat, errmsg)) return
    strm = 0
    if (present(stream)) strm = stream
    rc = cudecompTransposeYToZ(pd%handle_, pd%gd_, src, dst, pd%work_, &
           EDC_P_DT, input_halo_extents=pd%halo, &
           output_halo_extents=pd%halo, stream=strm)
    call pen_rc(rc, 'transpose_y_to_z', stat, errmsg)
  end subroutine EDC_P_TYZ

  subroutine EDC_P_TZY(pd, src, dst, stream, stat, errmsg)
    type(pencil_decomp), intent(inout)      :: pd
    EDC_T, device, intent(in)    :: src(:)
    EDC_T, device, intent(inout) :: dst(:)
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,      intent(out), optional :: stat
    character(*), intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: rc
    if (pen_guard(pd, 'transpose_z_to_y', stat, errmsg)) return
    strm = 0
    if (present(stream)) strm = stream
    rc = cudecompTransposeZToY(pd%handle_, pd%gd_, src, dst, pd%work_, &
           EDC_P_DT, input_halo_extents=pd%halo, &
           output_halo_extents=pd%halo, stream=strm)
    call pen_rc(rc, 'transpose_z_to_y', stat, errmsg)
  end subroutine EDC_P_TZY

  subroutine EDC_P_TYX(pd, src, dst, stream, stat, errmsg)
    type(pencil_decomp), intent(inout)      :: pd
    EDC_T, device, intent(in)    :: src(:)
    EDC_T, device, intent(inout) :: dst(:)
    integer(cuda_stream_kind), intent(in), optional :: stream
    integer,      intent(out), optional :: stat
    character(*), intent(out), optional :: errmsg
    integer(cuda_stream_kind) :: strm
    integer :: rc
    if (pen_guard(pd, 'transpose_y_to_x', stat, errmsg)) return
    strm = 0
    if (present(stream)) strm = stream
    rc = cudecompTransposeYToX(pd%handle_, pd%gd_, src, dst, pd%work_, &
           EDC_P_DT, input_halo_extents=pd%halo, &
           output_halo_extents=pd%halo, stream=strm)
    call pen_rc(rc, 'transpose_y_to_x', stat, errmsg)
  end subroutine EDC_P_TYX

  subroutine EDC_P_HALO(pd, u, pencil, dim, stream, stat, errmsg)
    !! Refresh the `dim` (global-axis) halos of a `pencil`-oriented
    !! buffer (one call, one axis; loop dims for a full refresh).
    type(pencil_decomp), intent(inout)      :: pd
    EDC_T, device, intent(inout) :: u(:)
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
  end subroutine EDC_P_HALO
