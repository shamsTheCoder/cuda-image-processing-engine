#pragma once

#include <cstddef>
#include <vector>

namespace engine::cuda {

struct ScanLevelPlan {
    std::size_t element_count = 0;
    std::size_t block_count = 0;
    std::size_t local_offset = 0;   // Index inside d_scratch64 (unused for level 0)
    std::size_t totals_offset = 0;  // Index inside d_scratch64 for block totals
};

struct ScanHierarchyPlan {
    std::vector<ScanLevelPlan> levels;
    std::size_t total_scratch64_elems = 0;
};

inline ScanHierarchyPlan build_scan_hierarchy_plan(std::size_t count,
                                                   std::size_t items_per_block) {
    ScanHierarchyPlan plan;
    if (count == 0 || items_per_block == 0) {
        return plan;
    }

    std::size_t cursor = 0;
    const std::size_t lvl0_blocks = (count + items_per_block - 1u) / items_per_block;
    plan.levels.push_back(ScanLevelPlan{count, lvl0_blocks, 0u, cursor});
    cursor += lvl0_blocks;

    while (plan.levels.back().block_count > 1u) {
        const std::size_t prev_blocks = plan.levels.back().block_count;
        const std::size_t next_blocks =
            (prev_blocks + items_per_block - 1u) / items_per_block;
        const std::size_t local_off = cursor;
        cursor += prev_blocks;
        const std::size_t totals_off = cursor;
        cursor += next_blocks;
        plan.levels.push_back(ScanLevelPlan{prev_blocks, next_blocks, local_off, totals_off});
    }

    plan.total_scratch64_elems = cursor;
    return plan;
}

}  // namespace engine::cuda
