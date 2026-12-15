#ifndef TRITON_ANALYSIS_MEMBAR_SOLVER_H
#define TRITON_ANALYSIS_MEMBAR_SOLVER_H

#include "triton/Analysis/Membar/Dependencies.h"
#include "llvm/ADT/BitVector.h"
#include <array>
#include <cstdint>
#include <optional>

namespace mlir::triton::membar {

// At each insertion point, action order places waits before barriers.
inline constexpr std::array ACTIONS{SyncKind::WaitLoad, SyncKind::WaitStore,
                                    SyncKind::RegionBarrier,
                                    SyncKind::WarpBarrier};

struct CutSolution {
  llvm::BitVector sites;
  uint64_t cost = 0;
  // Lower bound on total cost, independent of rendezvous scope.
  uint64_t lowerBound = 0;
};

// To emit actions[i] before node.op, select site
// node.insertionPointId * actions.size() + i.
template <typename Facts>
std::optional<CutSolution> solveMembarCut(const MembarCFG<Facts> &cfg,
                                          ArrayRef<Demand> demands,
                                          ArrayRef<SyncKind> actions = ACTIONS);

// Report each sink reachable from a producer under the given placement once.
SmallVector<unsigned> findUncoveredSinks(const MembarCFG<OpModel> &cfg,
                                         ArrayRef<Demand> demands,
                                         ArrayRef<SyncKind> actions,
                                         const llvm::BitVector &selected);

} // namespace mlir::triton::membar

#endif // TRITON_ANALYSIS_MEMBAR_SOLVER_H
