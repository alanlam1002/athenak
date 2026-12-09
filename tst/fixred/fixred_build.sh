#!/bin/bash
# R-302 3(a): build fixred_unit_test against a CPU AthenaK build tree's Kokkos (serial). Usage: fixred_build.sh BUILD_DIR OUT
set -e
module load oneapi/release/2025.3.1 >/dev/null 2>&1; hash -r
B=$1; O=$2; S=$(cd "$(dirname "$0")/../.." && pwd)
K=$(grep -o -- '-I[^ ]*/kokkos/core/src' $B/src/CMakeFiles/athena.dir/flags.make | tail -1 | sed 's#^-I##; s#/core/src$##')
icpx -std=c++17 -O2 -fp-model=precise -I$S/src -I$B -I$B/kokkos -I$B/kokkos/core/src -I$K/core/src \
  -I$B/kokkos/containers/src -I$K/containers/src -isystem $K/tpls/desul/include -isystem $K/tpls/mdspan/include \
  $S/tst/fixred/fixred_unit_test.cpp -o $O $B/kokkos/containers/src/libkokkoscontainers.a $B/kokkos/core/src/libkokkoscore.a -ldl -lpthread
echo "built $O"
