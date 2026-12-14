# A launcher can kill the remaining ranks after a process signal. Check
# for MPI_Abort explicitly as well as the expected diagnostic from rank 1.

function(run_case name expect)
  execute_process(
    COMMAND sh ${LAUNCH} 2 ${EXE} --case ${name}
    OUTPUT_VARIABLE output
    ERROR_VARIABLE output
    RESULT_VARIABLE result
    TIMEOUT 40)
  message("${output}")
  if(name STREQUAL "status" AND output MATCHES "halo test request 0:")
    message(FATAL_ERROR "status: a successful request was reported as failed")
  endif()
  if(result MATCHES "timeout")
    message(FATAL_ERROR "${name}: the run did not end: a rank waits for the failed one")
  endif()
  if(result STREQUAL "0" OR output MATCHES "no error ended the run")
    message(FATAL_ERROR "${name}: rank 1 raised no error")
  endif()
  if(NOT output MATCHES "${expect}")
    message(FATAL_ERROR "${name}: no fatal-error message of rank 1 with '${expect}'")
  endif()
  if(NOT output MATCHES
     "MPI_ABORT was invoked|called MPI_Abort|task 1: Exited with exit code")
    message(FATAL_ERROR "${name}: rank 1 did not end the run with MPI_Abort")
  endif()
endfunction()

run_case(task "Fatal error on rank 1[^\n]*test task: injected failure")
run_case(thread "Fatal error on rank 1 [(]on a secondary thread[)]: injected failure")
run_case(status "halo test MPI failure in MPI_Waitall.*halo test request 1: .*halo test request 2: pending")
run_case(truncate "short receive MPI failure in MPI_Waitall")
