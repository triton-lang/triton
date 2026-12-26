#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Parser/Parser.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Analysis/Membar/AsyncFenceModel.h"
#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Analysis/Membar/Solver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <limits>
#include <utility>

using namespace mlir::triton::membar;

namespace {

// Read one normalized cost per block in IR order, followed by the callees.
void checkBlockCosts(llvm::StringRef source,
                     llvm::ArrayRef<unsigned> expected) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::triton::TritonDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  auto kernel = module->lookupSymbol<mlir::triton::FuncOp>("kernel");
  ASSERT_TRUE(kernel);
  // These scalar CFGs have no memory footprints to analyze.
  mlir::DataFlowSolver solver;
  AsyncFenceModel model(*solver.load<mlir::triton::BufferRegionAnalysis>());
  MembarCFGBuilder builder(model, *module);
  auto cfg = builder.build(kernel.getBody(), /*expandWarpRoles=*/false);
  llvm::SmallVector<unsigned> costs;
  for (const auto &node : cfg.nodes)
    if (node.op->hasTrait<mlir::OpTrait::IsTerminator>())
      costs.push_back(node.insertionCost);
  EXPECT_EQ(llvm::ArrayRef<unsigned>(costs), expected);
}

TEST(MembarCFG, NestedLoopTests) {
  // Each inner loop is entered twice. The header test runs 2 * 5 times
  // and the bottom test runs 2 * 4 times. Both paths reach the outer latch.
  // The two header tests call the same helper 5 + 10 times.
  checkBlockCosts(R"mlir(
    tt.func @kernel(%n: i32, %m: i32, %take: i1) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      cf.br ^header(%zero : i32)
    ^header(%i: i32):
      %more = tt.call @less(%i, %n) : (i32, i32) -> i1
      cf.cond_br %more, ^body, ^exit
    ^body:
      cf.cond_br %take, ^inner(%zero : i32), ^bottom(%zero : i32)
    ^inner(%j: i32):
      %again = tt.call @less(%j, %m) : (i32, i32) -> i1
      cf.cond_br %again, ^step, ^latch
    ^step:
      %next = arith.addi %j, %one : i32
      cf.br ^inner(%next : i32)
    ^bottom(%k: i32):
      %advance = arith.addi %k, %one : i32
      %repeat = arith.cmpi slt, %advance, %m : i32
      cf.cond_br %repeat, ^bottom(%advance : i32), ^latch
    ^latch:
      %inc = arith.addi %i, %one : i32
      cf.br ^header(%inc : i32)
    ^exit:
      tt.return
    }
    tt.func private @less(%a: i32, %b: i32) -> i1 attributes {noinline = true} {
      %result = arith.cmpi slt, %a, %b : i32
      tt.return %result : i1
    }
  )mlir",
                  {1, 5, 4, 10, 8, 8, 4, 1, 15});
}

TEST(MembarCFG, MutuallyExclusiveLatches) {
  // Each latch runs twice and sends half a visit to its exit. Normalization
  // doubles all costs, including the single visit to the common return.
  checkBlockCosts(R"mlir(
    tt.func @kernel(%split: i32, %n: i32, %m: i32) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      cf.br ^body(%zero : i32)
    ^body(%i: i32):
      %next = arith.addi %i, %one : i32
      %left = arith.cmpi slt, %i, %split : i32
      cf.cond_br %left, ^first, ^second
    ^first:
      %a = arith.cmpi slt, %next, %n : i32
      cf.cond_br %a, ^body(%next : i32), ^exit_a
    ^second:
      %b = arith.cmpi slt, %next, %m : i32
      cf.cond_br %b, ^body(%next : i32), ^exit_b
    ^exit_a:
      cf.br ^join
    ^exit_b:
      cf.br ^join
    ^join:
      tt.return
    }
  )mlir",
                  {2, 8, 4, 4, 1, 1, 2});
}

constexpr unsigned site(unsigned insertionPointId, SyncKind action) {
  return insertionPointId * ACTIONS.size() + unsigned(action);
}

// Give each node its own insertion point unless a test shares one.
template <typename Facts>
void addPoints(MembarCFG<Facts> &cfg, unsigned count) {
  unsigned first = cfg.nodes.size();
  cfg.nodes.resize(first + count);
  for (unsigned i = first; i < cfg.nodes.size(); ++i)
    cfg.nodes[i].insertionPointId = i;
}

// Node zero is entry. A zero insertion cost marks a node with no legal site.
MembarCFG<OpModel> linearCFG(llvm::ArrayRef<unsigned> costs) {
  MembarCFG<OpModel> cfg;
  addPoints(cfg, costs.size());
  for (unsigned i = 1; i < costs.size(); ++i) {
    cfg.nodes[i - 1].next.push_back({i});
    cfg.nodes[i].insertionCost = costs[i];
  }
  return cfg;
}

TEST(MembarCut, EmptyAndUncuttableDemands) {
  auto cfg = linearCFG({0, 0});
  auto solution = solveMembarCut(cfg, {});
  ASSERT_TRUE(solution);
  EXPECT_EQ(solution->sites.size(), cfg.nodes.size() * ACTIONS.size());
  EXPECT_TRUE(solution->sites.none());
  EXPECT_EQ(solution->cost, 0u);
  EXPECT_EQ(solution->lowerBound, 0u);
  EXPECT_FALSE(solveMembarCut(cfg, {{0, 1, SyncKind::RegionBarrier}}));
}

TEST(MembarCut, SiteIndexesUseTheAvailableActions) {
  auto cfg = linearCFG({0, 1});
  constexpr SyncKind actions[] = {SyncKind::RegionBarrier,
                                  SyncKind::WarpBarrier};
  auto solution = solveMembarCut(cfg, {{0, 1, SyncKind::WarpBarrier}}, actions);
  ASSERT_TRUE(solution);
  EXPECT_EQ(solution->sites.size(), 4u);
  EXPECT_TRUE(solution->sites.test(3));
  EXPECT_FALSE(solveMembarCut(cfg, {{0, 1, SyncKind::WaitStore}}, actions));
}

TEST(MembarCut, TwoActionsAtOneInsertionPointPayTwice) {
  constexpr unsigned cost = std::numeric_limits<unsigned>::max();
  auto cfg = linearCFG({0, cost});
  auto solution =
      solveMembarCut(cfg, {{0, 1, SyncKind::WaitStore, Path::WaitThenOrder}});
  ASSERT_TRUE(solution);
  EXPECT_TRUE(solution->sites.test(site(1, SyncKind::WaitStore)));
  EXPECT_TRUE(solution->sites.test(site(1, SyncKind::RegionBarrier)));
  EXPECT_EQ(solution->cost, uint64_t{2} * cost);
  EXPECT_EQ(solution->lowerBound, solution->cost);
}

TEST(MembarCut, RefreshAfterEachSelectedSite) {
  auto cfg = linearCFG({0, 1, 1, 1});
  const Demand demands[] = {{0, 2, SyncKind::WaitLoad, Path::WaitThenOrder},
                            {1, 3, SyncKind::WaitStore, Path::WaitThenOrder},
                            {2, 3, SyncKind::WarpBarrier}};
  auto solution = solveMembarCut(cfg, demands);
  ASSERT_TRUE(solution);
  // After placing the load's barrier at 2, the store can share it by waiting
  // at 2. This leaves only warp ordering at 3.
  EXPECT_EQ(solution->sites.count(), 4u);
  EXPECT_TRUE(solution->sites.test(site(2, SyncKind::WaitLoad)));
  EXPECT_TRUE(solution->sites.test(site(2, SyncKind::WaitStore)));
  EXPECT_TRUE(solution->sites.test(site(2, SyncKind::RegionBarrier)));
  EXPECT_TRUE(solution->sites.test(site(3, SyncKind::WarpBarrier)));
}

TEST(MembarCut, ShareLoopBarrierWithExit) {
  // Header 1 goes through prefix 2 to consumer 3, or exits to consumer 5.
  // Both overwrite scratch read by 3 on the preceding iteration.
  auto cfg = linearCFG({0, 4, 4, 4, 4, 1});
  for (unsigned i = 1; i <= 4; ++i)
    cfg.nodes[i].loopDepth = 1;
  cfg.nodes[1].next.push_back({5});
  cfg.nodes[4].next = {{1, true}};
  auto solution = solveMembarCut(
      cfg, {{3, 3, SyncKind::RegionBarrier}, {3, 5, SyncKind::RegionBarrier}});
  ASSERT_TRUE(solution);
  // Both greedy orders defer the barrier to 3 and pay again on exit. A
  // barrier before the branch covers both paths at the cost of one trip.
  EXPECT_EQ(solution->sites.count(), 1u);
  EXPECT_TRUE(solution->sites.test(site(1, SyncKind::RegionBarrier)) ||
              solution->sites.test(site(4, SyncKind::RegionBarrier)));
  EXPECT_EQ(solution->cost, 4u);
  EXPECT_EQ(solution->lowerBound, 4u);
}

TEST(MembarCut, CertifyIntegralOptimumPerLoop) {
  // Each pair of sites in a loop needs a barrier. Any two sites suffice,
  // independent of the choices in the other loops.
  constexpr unsigned loops = 32;
  constexpr unsigned cost = std::numeric_limits<unsigned>::max();
  auto cfg = linearCFG(llvm::SmallVector<unsigned>(1 + 3 * loops, cost));
  llvm::SmallVector<Demand> demands;
  for (unsigned i = 1; i < cfg.nodes.size(); i += 3) {
    cfg.nodes[i + 2].next.push_back({i, true});
    demands.push_back({i, i + 2, SyncKind::RegionBarrier});
    demands.push_back({i + 1, i, SyncKind::RegionBarrier});
    demands.push_back({i + 2, i + 1, SyncKind::RegionBarrier});
  }
  auto solution = solveMembarCut(cfg, demands);
  ASSERT_TRUE(solution);
  EXPECT_EQ(solution->sites.count(), 2 * loops);
  EXPECT_EQ(solution->cost, uint64_t{2} * loops * cost);
  EXPECT_EQ(solution->lowerBound, solution->cost);
}

TEST(MembarCut, ShareLoopBarrierAcrossConsumers) {
  // Each trip branches at 2 to either consumer 3 or 4, then reaches producer
  // 5. A single barrier at the fork orders both consumers on the next trip.
  auto cfg = linearCFG({0, 4, 4, 4, 4, 4, 4, 1});
  cfg.nodes[1].next.push_back({7});
  cfg.nodes[2].next.push_back({4});
  cfg.nodes[3].next = {{5}};
  cfg.nodes[6].next = {{1, true}};
  auto solution = solveMembarCut(
      cfg, {{5, 3, SyncKind::RegionBarrier}, {5, 4, SyncKind::RegionBarrier}});
  ASSERT_TRUE(solution);
  EXPECT_EQ(solution->sites.count(), 1u);
  EXPECT_TRUE(solution->sites.test(site(2, SyncKind::RegionBarrier)));
}

TEST(MembarCut, OrderedHandoffUsesFirstBFSArrival) {
  // The short arm 0 -> 2 -> 4 reaches the sink having waited. The longer
  // arm 0 -> 1 -> 3 -> 4 would reach it without waiting.
  auto cfg = linearCFG({0, 1, 1, 1, 4});
  cfg.nodes[0].next.push_back({2});
  cfg.nodes[1].next = {{3}};
  cfg.nodes[2].next = {{4}};
  cfg.nodes[2].fixed.after = bit(SyncKind::WaitStore);
  auto solution =
      solveMembarCut(cfg, {{0, 4, SyncKind::WaitStore, Path::WaitThenOrder}});
  ASSERT_TRUE(solution);
  EXPECT_EQ(solution->sites.count(), 4u);
  for (unsigned insertionPointId : {2u, 3u}) {
    EXPECT_TRUE(
        solution->sites.test(site(insertionPointId, SyncKind::WaitStore)));
    EXPECT_TRUE(
        solution->sites.test(site(insertionPointId, SyncKind::RegionBarrier)));
  }
}

TEST(MembarCut, ReverseInsertionPointTiesKeepWarpBarrier) {
  // Six shared store/read pairs need three barriers with forward ties and two
  // with reverse ties. The independent demand only needs warp ordering.
  auto cfg = linearCFG({0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1});
  const Demand demands[] = {
      {1, 5, SyncKind::RegionBarrier},  {2, 8, SyncKind::RegionBarrier},
      {3, 9, SyncKind::RegionBarrier},  {4, 7, SyncKind::RegionBarrier},
      {6, 11, SyncKind::RegionBarrier}, {10, 12, SyncKind::RegionBarrier},
      {0, 1, SyncKind::WarpBarrier}};
  auto solution = solveMembarCut(cfg, demands);
  ASSERT_TRUE(solution);
  EXPECT_EQ(solution->sites.count(), 3u);
  EXPECT_TRUE(solution->sites.test(site(1, SyncKind::WarpBarrier)));
}

TEST(MembarCut, WeightedSharedSite) {
  // A barrier costs two at each consumer and three at the fork.
  const unsigned costs[] = {0, 1, 3, 2, 2};
  auto cfg = linearCFG(costs);
  cfg.nodes[2].next.push_back({4});
  cfg.nodes[3].next.clear();
  const Demand demands[] = {{1, 3, SyncKind::RegionBarrier},
                            {1, 4, SyncKind::RegionBarrier}};
  auto solution = solveMembarCut(cfg, demands);
  ASSERT_TRUE(solution);
  EXPECT_EQ(solution->sites.count(), 1u);
  EXPECT_EQ(solution->lowerBound, 3u);
  EXPECT_TRUE(solution->sites.test(site(2, SyncKind::RegionBarrier)));
}

TEST(MembarCut, EqualCostPrefersLowerRegionBarrierWeight) {
  // Producers 1 and 3 feed consumer 5. Each arm costs half as much as the join.
  auto cfg = linearCFG({0, 1, 1, 1, 1, 2});
  cfg.nodes[0].next.push_back({3});
  cfg.nodes[2].next = {{5}};
  const Demand demands[] = {{1, 5, SyncKind::RegionBarrier},
                            {3, 5, SyncKind::WarpBarrier}};

  // Forward reaches the lower bound with a region barrier at the join.
  // Reverse synchronizes the whole region only on the left path.
  auto cut = solveMembarCut(cfg, demands);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->cost, 2u);
  EXPECT_EQ(cut->lowerBound, 2u);
  EXPECT_TRUE(cut->sites.test(site(2, SyncKind::RegionBarrier)));
  EXPECT_TRUE(cut->sites.test(site(4, SyncKind::WarpBarrier)));

  // For one warp, a single warp barrier at the join covers both paths.
  cfg.multiWarp = false;
  cut = solveMembarCut(cfg, demands);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->sites.count(), 1u);
  EXPECT_TRUE(cut->sites.test(site(5, SyncKind::WarpBarrier)));
}

TEST(MembarCut, MoveRegionBarrierToCheaperSite) {
  // Both greedy orders pay the optimal total of three but use a region
  // barrier at 3. Putting the region barrier at 1 or 2 covers the first
  // warp demand and leaves only a warp barrier at 3.
  auto cfg = linearCFG({0, 1, 1, 2});
  const Demand demands[] = {{0, 2, SyncKind::WarpBarrier},
                            {0, 3, SyncKind::RegionBarrier},
                            {2, 3, SyncKind::WarpBarrier}};
  auto cut = solveMembarCut(cfg, demands);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->cost, 3u);
  EXPECT_TRUE(cut->sites.test(site(3, SyncKind::WarpBarrier)));
  EXPECT_TRUE(cut->sites.test(site(1, SyncKind::RegionBarrier)) ||
              cut->sites.test(site(2, SyncKind::RegionBarrier)));
}

TEST(MembarCut, HandoffJoinsWaitAndBarrierGroups) {
  // Solving the initial rows separately puts a region barrier at 1 and
  // a wait at 2. The uncovered handoff requires a wait at 1 or a region
  // barrier at 2. The latter lets 1 use a warp barrier.
  auto cfg = linearCFG({0, 2, 1});
  auto cut =
      solveMembarCut(cfg, {{0, 1, SyncKind::WarpBarrier},
                           {0, 2, SyncKind::WaitLoad, Path::WaitThenOrder}});
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->cost, 4u);
  EXPECT_EQ(cut->lowerBound, cut->cost);
  EXPECT_TRUE(cut->sites.test(site(1, SyncKind::WarpBarrier)));
  EXPECT_TRUE(cut->sites.test(site(2, SyncKind::WaitLoad)));
  EXPECT_TRUE(cut->sites.test(site(2, SyncKind::RegionBarrier)));
}

TEST(MembarCut, PruneEquivalentSitesAfterDiscoveringPaths) {
  constexpr unsigned pairs = 32, start = 6 * pairs;
  llvm::SmallVector<unsigned> costs(start + 5, 2);
  costs.append(2, 1);
  auto cfg = linearCFG(costs);
  llvm::SmallVector<Demand> demands;
  for (unsigned i = 0; i < start; i += 6) {
    // Wait for the conditional store on its own arm and share the barrier
    // at the join (cost 3). The load then has three placements of cost 4.
    cfg.nodes[i + 1].next.push_back({i + 4});
    cfg.nodes[i + 2].insertionCost = cfg.nodes[i + 3].insertionCost = 1;
    demands.push_back({i, i + 4, SyncKind::RegionBarrier});
    demands.push_back({i + 2, i + 4, SyncKind::WaitStore, Path::WaitThenOrder});
    demands.push_back({i + 4, i + 6, SyncKind::WaitLoad, Path::WaitThenOrder});
  }
  // A wait before the first barrier costs as much as a late wait and a
  // second barrier. A path discovered during refinement distinguishes them.
  demands.push_back({start, start + 4, SyncKind::RegionBarrier});
  demands.push_back(
      {start + 2, start + 6, SyncKind::WaitLoad, Path::WaitThenOrder});
  auto cut = solveMembarCut(cfg, demands);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->cost, 7 * pairs + 4);
  EXPECT_EQ(cut->lowerBound, cut->cost);
  EXPECT_EQ(cut->sites.count(), 4 * pairs + 2);
}

TEST(MembarCut, ReportEachUncoveredOptionalSinkOnce) {
  auto cfg = linearCFG({0, 0, 0});
  cfg.nodes[2].next.push_back({1, true});
  // Two producers reach 2. Only the backedge carries 1's effect to itself.
  const Demand demands[] = {{0, 2, SyncKind::RegionBarrier},
                            {1, 2, SyncKind::RegionBarrier},
                            {1, 1, SyncKind::RegionBarrier, Path::LoopCarried}};
  auto sinks = findUncoveredSinks(cfg, demands, {}, {});
  llvm::sort(sinks);
  EXPECT_EQ(sinks, (llvm::SmallVector<unsigned>{1, 2}));
}

TEST(MembarCut, OptionalHandoffStillRequiresCompletion) {
  auto cfg = linearCFG({0, 0, 1});
  cfg.nodes[1].fixed.after = fullBarrier;
  auto cut = solveMembarCut(cfg, {{0, 2, SyncKind::WaitLoad}});
  ASSERT_TRUE(cut);
  EXPECT_TRUE(cut->sites.test(site(2, SyncKind::WaitLoad)));
  EXPECT_EQ(cut->cost, 1u);
  auto sinks =
      findUncoveredSinks(cfg, {{0, 2, SyncKind::WaitLoad, Path::WaitThenOrder}},
                         ACTIONS, cut->sites);
  EXPECT_EQ(sinks, llvm::SmallVector<unsigned>{2});
}

TEST(MembarCut, RequiredCutCoversOptionalDemandAtLowerBound) {
  // The region barrier for the longer path also covers the shorter one.
  auto cfg = linearCFG({0, 1, 1, 1});
  auto cut = solveMembarCut(cfg, {{0, 3, SyncKind::RegionBarrier}});
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->cost, cut->lowerBound);
  EXPECT_EQ(cut->sites.count(), 1u);
  EXPECT_TRUE(cut->sites.test(site(3, SyncKind::RegionBarrier)));
  auto sinks = findUncoveredSinks(cfg, {{2, 3, SyncKind::RegionBarrier}},
                                  ACTIONS, cut->sites);
  EXPECT_TRUE(sinks.empty());
}

// Give each node a predecessor for its insertion point so inserted actions
// precede the node's fixed.before.
void checkPlacements(const MembarCFG<OpModel> &cfg, Demand demand,
                     llvm::function_ref<bool(const llvm::BitVector &)> covered,
                     llvm::ArrayRef<SyncKind> offered = ACTIONS) {
  unsigned points = cfg.nodes.size();
  llvm::BitVector legal(points * offered.size());
  auto fixed = cfg;
  addPoints(fixed, points);
  for (unsigned i = 0; i < points; ++i) {
    if (cfg.nodes[i].insertionCost)
      legal.set(i * offered.size(), (i + 1) * offered.size());
    fixed.nodes[i].insertionCost = 0;
    for (auto &edge : fixed.nodes[i].next)
      edge.to += points;
    fixed.nodes[points + i].next.push_back({i});
  }

  auto solution = solveMembarCut(cfg, {demand}, offered);
  ASSERT_EQ(solution.has_value(), covered(legal));
  if (solution) {
    EXPECT_TRUE(covered(solution->sites));
    for (unsigned id : solution->sites.set_bits())
      EXPECT_TRUE(legal.test(id));
  }

  auto score = [&](const llvm::BitVector &sites) {
    uint64_t cost = 0, regionCost = 0;
    for (unsigned id : sites.set_bits()) {
      unsigned price = cfg.nodes[id / offered.size()].insertionCost;
      cost += price;
      if (cfg.multiWarp &&
          offered[id % offered.size()] == SyncKind::RegionBarrier)
        regionCost += price;
    }
    return std::pair(cost, regionCost);
  };
  // With no legal insertion sites, the solver succeeds precisely when the
  // supplied placement covers the demand. Check all placements independently.
  auto optimum = std::pair(std::numeric_limits<uint64_t>::max(), uint64_t{0});
  for (unsigned mask = 0; mask < (1u << legal.count()); ++mask) {
    SCOPED_TRACE(mask);
    for (unsigned i = 0; i < points; ++i)
      fixed.nodes[points + i].fixed.after = 0;
    llvm::BitVector sites(legal.size());
    for (auto [i, id] : llvm::enumerate(legal.set_bits())) {
      if (!(mask & (1u << i)))
        continue;
      sites.set(id);
      unsigned point = id / offered.size();
      fixed.nodes[points + point].fixed.after |=
          coverage(offered[id % offered.size()]);
    }
    bool feasible = covered(sites);
    EXPECT_EQ(solveMembarCut(fixed, {demand}, offered).has_value(), feasible);
    if (feasible)
      optimum = std::min(optimum, score(sites));
  }
  if (solution) {
    EXPECT_EQ(score(solution->sites), optimum);
    EXPECT_EQ(solution->lowerBound, optimum.first);
    EXPECT_EQ(solution->cost, optimum.first);
  }
}

TEST(MembarCut, OrderedWaitAndBarrier) {
  // S -> M -> U.
  auto cfg = linearCFG({0, 1, 1, 1});
  Demand demand{1, 3, SyncKind::WaitStore, Path::WaitThenOrder};
  constexpr unsigned waitM = site(2, SyncKind::WaitStore);
  constexpr unsigned waitU = site(3, SyncKind::WaitStore);
  constexpr unsigned barrierM = site(2, SyncKind::RegionBarrier);
  constexpr unsigned barrierU = site(3, SyncKind::RegionBarrier);
  auto ordered = [](const llvm::BitVector &s) {
    return (s[waitM] && s[barrierM]) || ((s[waitM] || s[waitU]) && s[barrierU]);
  };
  checkPlacements(cfg, demand, ordered);

  // A fixed barrier after S is too early. A fixed wait before U follows
  // U's insertion point, and U's internal rendezvous follows the deadline.
  cfg.nodes[1].fixed.after = fullBarrier;
  cfg.nodes[3].fixed.before = bit(SyncKind::WaitStore);
  cfg.nodes[3].fixed.inside = fullBarrier;
  checkPlacements(cfg, demand, ordered);

  // U's fixed.before rendezvous also covers a wait inserted before U.
  cfg.nodes[3].fixed.before = fullBarrier;
  checkPlacements(cfg, demand, [](const llvm::BitVector &s) {
    return s[waitM] || s[waitU];
  });
  cfg.nodes[3].fixed.before = 0;
  cfg.nodes[2].fixed.inside = fullBarrier;
  cfg.nodes[2].fixed.after = bit(SyncKind::WaitStore);
  checkPlacements(cfg, demand, [](const llvm::BitVector &s) {
    return s[waitM] || s[barrierU];
  });
}

TEST(MembarCut, TMemHandoffAcrossExistingBarrier) {
  auto cfg = linearCFG({0, 1, 1});
  const SyncKind actions[] = {SyncKind::WaitLoad, SyncKind::TMemRelease,
                              SyncKind::RegionBarrier, SyncKind::TMemAcquire};
  Demand handoff{0, 2, SyncKind::WaitLoad, Path::TMemHandoff};
  // Enumerate all ways to split the four steps across the two sites.
  constexpr unsigned count = std::size(actions);
  auto ordered = [](const llvm::BitVector &s) {
    for (unsigned split = 0; split <= count; ++split) {
      bool complete = true;
      for (unsigned step = 0; step < count; ++step)
        complete &= s[(step < split ? count : 2 * count) + step];
      if (complete)
        return true;
    }
    return false;
  };
  checkPlacements(cfg, handoff, ordered, actions);
  // The fixed barrier follows the first insertion point. A release there
  // can use it, but an acquire there is too early.
  cfg.nodes[1].fixed.after = fullBarrier;
  checkPlacements(
      cfg, handoff,
      [&](const llvm::BitVector &s) {
        return ordered(s) || (s[count] && s[count + 1] && s[3 * count - 1]);
      },
      actions);
}

TEST(MembarCut, TMemPublicationAfterEarlyCTABarrier) {
  // The only CTA barrier precedes the wait. Each warp must join its lanes
  // after the release and publish independently.
  auto cfg = linearCFG({0, 0, 0, 1});
  cfg.nodes[1].fixed.after = fullBarrier;
  cfg.nodes[2].fixed.after = bit(SyncKind::WaitStore);
  const SyncKind actions[] = {SyncKind::TMemRelease, SyncKind::WarpBarrier};
  Demand publish{0, 3, SyncKind::WaitStore, Path::TMemPublishWarp};
  auto cut = solveMembarCut(cfg, {publish}, actions);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->sites.count(), 2u);
  publish.path = Path::TMemPublish;
  EXPECT_EQ(findUncoveredSinks(cfg, {publish}, actions, cut->sites),
            llvm::SmallVector<unsigned>{3});
}

TEST(MembarCut, SingleWarpPublicationAfterWait) {
  // A wait inserted at 1 precedes the fixed warp barrier. A wait at 2 is
  // too late to use it for publication.
  auto cfg = linearCFG({0, 1, 1});
  cfg.multiWarp = false;
  cfg.nodes[1].fixed.after = warpBarrier;
  Demand publish{0, 2, SyncKind::WaitStore, Path::WaitThenOrder};
  checkPlacements(cfg, publish, [](const llvm::BitVector &s) {
    return s[site(1, SyncKind::WaitStore)] ||
           (s[site(2, SyncKind::WaitStore)] &&
            (s[site(2, SyncKind::WarpBarrier)] ||
             s[site(2, SyncKind::RegionBarrier)]));
  });
}

TEST(MembarCut, CTAFenceAfterClusterAcquire) {
  // Peer store -> CTA fence -> cluster rendezvous -> local TMA reader.
  // A fence inserted before the rendezvous is still on the writer's side.
  auto cfg = linearCFG({0, 1, 1, 1});
  const SyncKind fences[] = {SyncKind::ClusterProxyFence,
                             SyncKind::CTAProxyFence};
  Demand demand{0, 3, SyncKind::CTAProxyFence, Path::ClusterThenProxy};
  cfg.nodes[1].fixed.after = coverage(SyncKind::CTAProxyFence);

  // A relaxed cluster barrier leaves the remote store in the cluster window.
  checkPlacements(
      cfg, demand,
      [](const llvm::BitVector &s) { return s[2] || s[4] || s[6]; }, fences);

  const unsigned acquire = bit(SyncKind::ClusterBarrier);
  // Peer scratch reads begin after the producer's internal rendezvous.
  cfg.nodes[0].fixed.inside = acquire;
  for (auto fixed : {FixedSync{.before = acquire}, FixedSync{.inside = acquire},
                     FixedSync{.after = acquire}}) {
    cfg.nodes[2].fixed = fixed;
    checkPlacements(
        cfg, demand,
        [](const llvm::BitVector &s) {
          // Cluster at 1/2/3 or CTA at 3.
          return s[2] || s[4] || s[6] || s[7];
        },
        fences);
  }

  auto alreadyCovered = [](const llvm::BitVector &) { return true; };
  cfg.nodes[1].fixed.after = coverage(SyncKind::ClusterProxyFence);
  checkPlacements(cfg, demand, alreadyCovered, fences);
  cfg.nodes[1].fixed.after = coverage(SyncKind::CTAProxyFence);
  cfg.nodes[3].fixed.before = coverage(SyncKind::CTAProxyFence);
  checkPlacements(cfg, demand, alreadyCovered, fences);

  // On the path bypassing the acquire, the fixed CTA fence at the join still
  // excludes the producer's remote write.
  cfg.nodes[1].next.push_back({3});
  checkPlacements(
      cfg, demand,
      [](const llvm::BitVector &s) {
        return s[2] || s[6]; // Cluster at the fork or the join.
      },
      fences);
}

TEST(MembarCut, WorkerFencesFollowTheirIssuerThroughTheJoin) {
  // Two launches in sequence. Each default fences before its join.
  MembarCFG<OpModel> cfg;
  addPoints(cfg, 7);
  cfg.nodes[0].next = {{1}, {2}};
  cfg.nodes[1].fixed.after = coverage(SyncKind::RegionBarrier);
  cfg.nodes[1].next = {{3}};
  cfg.nodes[2].inWorker = true;
  cfg.nodes[2].next = {{.to = 3, .exitsWorker = true}};
  cfg.nodes[3].next = {{4}, {5}};
  cfg.nodes[4].fixed.after = coverage(SyncKind::RegionBarrier);
  cfg.nodes[4].next = {{6}};
  cfg.nodes[5].inWorker = true;
  cfg.nodes[5].next = {{.to = 6, .exitsWorker = true}};

  const SyncKind fences[] = {SyncKind::RegionBarrier};
  // With no legal insertion points, all demands must already be covered.
  auto covered = [&](unsigned from, unsigned to) {
    return solveMembarCut(cfg, {{from, to, SyncKind::RegionBarrier}}, fences)
        .has_value();
  };
  EXPECT_TRUE(covered(0, 3));  // The default orders its own incoming effects.
  EXPECT_FALSE(covered(0, 2)); // The worker can consume an inherited effect.
  EXPECT_FALSE(covered(2, 3)); // The worker's own effects escape its launch.
  EXPECT_FALSE(covered(2, 5)); // They can enter the next launch's worker.
  EXPECT_TRUE(covered(2, 6));  // They cannot escape that worker again.
}

TEST(MembarCut, SharedCalleeFenceIsChargedOnce) {
  MembarCFG<OpModel> cfg;
  addPoints(cfg, 3);
  cfg.nodes[0].next = {{1}, {2}};
  cfg.nodes[2].inWorker = true;
  // Both role contexts execute the same physical instruction.
  cfg.nodes[2].insertionPointId = cfg.nodes[1].insertionPointId;
  cfg.nodes[1].insertionCost = cfg.nodes[2].insertionCost = 4;
  const SyncKind fences[] = {SyncKind::RegionBarrier};
  auto cut = solveMembarCut(
      cfg, {{0, 1, SyncKind::RegionBarrier}, {0, 2, SyncKind::RegionBarrier}},
      fences);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->sites.count(), 1u);
  EXPECT_EQ(cut->cost, 4u);
  EXPECT_EQ(cut->lowerBound, cut->cost);
}

TEST(MembarCut, OrderedPathsThroughAJoin) {
  auto cfg = linearCFG({0, 1, 1, 1, 1});
  cfg.nodes[1].next.push_back({3});
  cfg.nodes[2].next = {{4}};
  cfg.nodes[2].fixed.after = bit(SyncKind::WaitStore);
  cfg.nodes[4].fixed.before = fullBarrier;
  // The left arm has already waited. The right needs a wait there or at
  // the join, so the two arrivals at the join cannot be conflated.
  checkPlacements(cfg, {1, 4, SyncKind::WaitStore, Path::WaitThenOrder},
                  [](const llvm::BitVector &s) {
                    return s[site(3, SyncKind::WaitStore)] ||
                           s[site(4, SyncKind::WaitStore)];
                  });

  Demand self{1, 1, SyncKind::WaitStore, Path::WaitThenOrder};
  checkPlacements(cfg, self, [](const llvm::BitVector &) { return true; });
  cfg.nodes[4].next.push_back({1, true});
  checkPlacements(cfg, self, [](const llvm::BitVector &s) {
    return s[site(3, SyncKind::WaitStore)] || s[site(4, SyncKind::WaitStore)] ||
           (s[site(1, SyncKind::WaitStore)] &&
            s[site(1, SyncKind::RegionBarrier)]);
  });
}

TEST(MembarCut, SelfDependencyAndLoopCarriedPaths) {
  // Node two is inside the restricted arm.
  auto cfg = linearCFG({0, 1, 0, 1});
  Demand self{1, 1, SyncKind::WarpBarrier};
  checkPlacements(cfg, self, [](const llvm::BitVector &) { return true; });

  cfg.nodes[3].next.push_back({1, true});
  // Neither endpoint uses the operation's internal synchronization. The
  // cycle must traverse a real edge and either barrier can order the warp.
  cfg.nodes[1].fixed.inside = fullBarrier;
  checkPlacements(cfg, self, [](const llvm::BitVector &s) {
    return s[site(1, SyncKind::WarpBarrier)] ||
           s[site(1, SyncKind::RegionBarrier)] ||
           s[site(3, SyncKind::WarpBarrier)] ||
           s[site(3, SyncKind::RegionBarrier)];
  });
  cfg.nodes[1].fixed.inside = 0;
  checkPlacements(cfg, {1, 2, SyncKind::RegionBarrier, Path::Any},
                  [](const llvm::BitVector &) { return false; });
  checkPlacements(cfg, {1, 2, SyncKind::RegionBarrier, Path::LoopCarried},
                  [](const llvm::BitVector &s) {
                    return s[site(1, SyncKind::RegionBarrier)] ||
                           s[site(3, SyncKind::RegionBarrier)];
                  });
}

TEST(MembarCut, BranchBypassesOnlyLegalInsertionPoint) {
  // The consumer executes inside a physical guard.
  auto cfg = linearCFG({0, 1, 1, 0});
  Demand demand{1, 3, SyncKind::RegionBarrier};
  checkPlacements(cfg, demand, [](const llvm::BitVector &s) {
    return s[site(2, SyncKind::RegionBarrier)];
  });
  cfg.nodes[1].next.push_back({3});
  checkPlacements(cfg, demand, [](const llvm::BitVector &) { return false; });
}

TEST(MembarCut, DeferSiteCloserToRemainingConsumer) {
  // Node 1 writes A, node 3 writes B, node 4 reads A, node 5 reads B,
  // and node 6 reuses A's storage. A single barrier at node 4 covers both
  // RAW demands (1->4 and 3->5); the remaining WAR demand (4->6) should defer
  // its barrier to node 6 rather than splitting the two sibling reads at 5.
  auto cfg = linearCFG({0, 1, 1, 1, 1, 1, 1});
  const Demand demands[] = {{1, 4, SyncKind::RegionBarrier},
                            {3, 5, SyncKind::RegionBarrier},
                            {4, 6, SyncKind::RegionBarrier}};
  auto solution = solveMembarCut(cfg, demands);
  ASSERT_TRUE(solution);
  EXPECT_EQ(solution->cost, 2u);
  EXPECT_EQ(solution->sites.count(), 2u);
  EXPECT_TRUE(solution->sites.test(site(4, SyncKind::RegionBarrier)));
  EXPECT_TRUE(solution->sites.test(site(6, SyncKind::RegionBarrier)));
  EXPECT_FALSE(solution->sites.test(site(5, SyncKind::RegionBarrier)));
}

} // namespace
