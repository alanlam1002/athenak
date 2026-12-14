#!/bin/bash
# amr_thick (R-321): build the host estimator unit test (no Kokkos). Usage: thick_build.sh OUT
set -e
module load oneapi/release/2025.3.1 >/dev/null 2>&1; hash -r
S=$(cd "$(dirname "$0")/../.." && pwd)
icpx -std=c++17 -O2 -fp-model=precise -I$S/src $S/tst/thick/thick_unit_test.cpp -o $1
echo "built $1"
