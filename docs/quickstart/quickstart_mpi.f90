program quickstart_mpi
  !! MPI bootstrap: mpirun -np <ranks> with one GPU per rank (all node GPUs
  !! visible). This file IS the README listing.
  use mpi_f08
  use cudafor
  use edc, only: communicator, allreduce, sync
  use edc_mpi, only: create_from_mpi
  implicit none
  type(communicator) :: comm
  real(8), device, allocatable :: s(:), r(:)
  real(8) :: h(1024)
  integer :: wrank, wsize, stat
  character(256) :: errmsg

  call MPI_Init()
  call MPI_Comm_rank(MPI_COMM_WORLD, wrank)
  call MPI_Comm_size(MPI_COMM_WORLD, wsize)
  call create_from_mpi(comm, MPI_COMM_WORLD, stat=stat, errmsg=errmsg)  ! device set per rank
  if (stat /= 0) then
    print *, 'rank ', wrank, ': create_from_mpi: ', trim(errmsg)
    call MPI_Finalize()
    stop 77
  end if
  allocate(s(1024), r(1024))
  s = real(wrank + 1, 8); r = 0.0_8

  call allreduce(comm, wrank, s, r)        ! each process issues its own rank
  call sync(comm)
  h = r
  call comm%destroy()
  if (any(h /= real(wsize * (wsize + 1) / 2, 8))) error stop 1
  if (wrank == 0) print *, 'quickstart_mpi: PASS (', wsize, ' ranks)'
  call MPI_Finalize()
end program quickstart_mpi
