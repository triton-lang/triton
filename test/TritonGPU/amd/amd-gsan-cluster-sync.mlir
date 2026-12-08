// RUN: triton-opt %s -tritoninstrument-global-sanitizer | FileCheck %s --check-prefix=ORDERS
// RUN: triton-opt %s -tritoninstrument-global-sanitizer=cluster-sync-orders-memory=false | FileCheck %s --check-prefix=EXEC-ONLY

// Cluster barriers that only synchronize execution (AMD) must not be modeled
// as cluster-scope memory ordering: no cluster clock synchronization around
// multi-CTA atomics.

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "hip:gfx1250"} {
  // ORDERS-LABEL: tt.func @cluster_sync
  // ORDERS: tti.experimental_gsan_cluster_barrier_sync
  // EXEC-ONLY-LABEL: tt.func @cluster_sync
  // EXEC-ONLY-NOT: tti.experimental_gsan_cluster_barrier
  // EXEC-ONLY: tt.return
  tt.func @cluster_sync(%ptr: !tt.ptr<i32>) {
    %one = arith.constant 1 : i32
    %old = tt.atomic_rmw add, release, gpu, %ptr, %one : (!tt.ptr<i32>, i32) -> i32
    tt.return
  }
}
