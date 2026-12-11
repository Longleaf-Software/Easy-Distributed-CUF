program quickstart_halo
  !! 3D block halo exchange in MPI mode: heuristic process grid, one
  !! overlapped begin/end update, ghost cells verified. mpirun -np 1 or 2.
  !! This file IS the README listing.
  use mpi_f08
  use cudafor
  use edc, only: communicator, cartesian_decomp, decomp_create, decomp_destroy, &
                 update_halos_begin, update_halos_end, sync
  use edc_mpi, only: create_from_mpi
  implicit none
  type(communicator)     :: comm
  type(cartesian_decomp) :: d
  real(8), device, allocatable :: u(:,:,:)
  real(8), allocatable :: h(:,:,:)
  integer :: wrank, stat, istat
  character(256) :: errmsg

  call MPI_Init()
  call MPI_Comm_rank(MPI_COMM_WORLD, wrank)
  call create_from_mpi(comm, MPI_COMM_WORLD, stat=stat, errmsg=errmsg)
  if (stat /= 0) then
    print *, 'create_from_mpi: ', trim(errmsg); call MPI_Finalize(); stop 77
  end if
  call decomp_create(comm, d, gdims=[64, 64, 64], halo=[1, 1, 1], &
                     periodic=[.true., .true., .true.], stat=stat, errmsg=errmsg)  ! pdims: heuristic
  if (stat /= 0) then
    print *, 'decomp_create: ', trim(errmsg); error stop 1
  end if
  istat = cudaSetDevice(comm%device(wrank))
  allocate(u(d%shape(1), d%shape(2), d%shape(3)))          ! owned + 2*halo
  u = -1.0_8
  u(2:d%shape(1)-1, 2:d%shape(2)-1, 2:d%shape(3)-1) = real(wrank + 1, 8)  ! owned cells

  call update_halos_begin(d, u)   ! exchange on the decomp's comm stream
  ! ... interior kernels on your stream, overlapped ...
  call update_halos_end(d, u)     ! your stream now sees fresh halos
  call sync(comm)

  allocate(h(d%shape(1), d%shape(2), d%shape(3))); h = u
  if (any(h < 0.0_8)) error stop 2          ! every ghost cell was filled
  call decomp_destroy(d)
  call comm%destroy()
  if (wrank == 0) print *, 'quickstart_halo: PASS (pdims', d%pdims, ')'
  call MPI_Finalize()
end program quickstart_halo
