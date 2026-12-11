program quickstart_single
  !! Single process, two GPUs: one host thread drives every rank inside a
  !! group. Needs 2 GPUs (exit 77 = skip otherwise). This file IS the
  !! README listing (a maintenance check keeps them identical).
  use cudafor
  use edc, only: communicator, allreduce, begin_group, end_group, sync, edc_version
  implicit none
  type(communicator) :: comm
  real(8), device, allocatable :: s0(:), r0(:), s1(:), r1(:)
  real(8) :: h0(1024), h1(1024)
  integer :: istat, stat
  character(256) :: errmsg

  print *, 'edc ', edc_version()
  call comm%create_all(devices=[0, 1], stat=stat, errmsg=errmsg)  ! discovery + probe + policy
  if (stat /= 0) then
    print *, 'create_all: ', trim(errmsg)
    stop 77                                ! no usable GPU pair here
  end if
  istat = cudaSetDevice(comm%device(0))
  allocate(s0(1024), r0(1024)); s0 = 10.0_8; r0 = 0.0_8
  istat = cudaSetDevice(comm%device(1))
  allocate(s1(1024), r1(1024)); s1 = 32.0_8; r1 = 0.0_8

  call begin_group()                       ! one thread drives every rank
  call allreduce(comm, 0, s0, r0)
  call allreduce(comm, 1, s1, r1)
  call end_group()
  call sync(comm)                          ! r0 == r1 == 42.0 everywhere

  istat = cudaSetDevice(comm%device(0)); h0 = r0
  istat = cudaSetDevice(comm%device(1)); h1 = r1
  call comm%destroy()
  if (any(h0 /= 42.0_8) .or. any(h1 /= 42.0_8)) error stop 1
  print *, 'quickstart_single: PASS (42.0 on both GPUs)'
end program quickstart_single
