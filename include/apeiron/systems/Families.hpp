// include/apeiron/systems/Families.hpp
// ============================================================================
// Apeiron — Evidence families (spec v1.1 Part 05 "Independence is
// conservative", deliverable 16 / T03)
// ============================================================================
//
// A family is a provenance root: the rows that cannot count as independent
// support for one another. Two rows share a family when
//
//   - they come from the same source stream (chunks of one document, or the
//     same file ingested twice: equal source revisions), or
//   - their passage texts are identical (a copy carried by another source),
//
// and the relation is transitive. Text identity is exact: a paraphrase or a
// translation is not detected and counts as independent. That is a
// documented limitation, not a claim of independence.
//
// A row has a family only when the lineage companion records it and the
// arena text still matches the recorded digest. A row without lineage, or
// whose text changed since, has unknown provenance and earns no
// independent-family credit.
//
// A family is named after its earliest live row (the smallest entity id):
// "fam:" and 16 hex digits of a digest of that row's source revision. A copy
// ingested later joins the family without renaming it.
//
// ============================================================================

#pragma once

#include "apeiron/core/Types.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace apeiron {
class ArenaSession;
}

namespace apeiron::systems {

/// One row's provenance keys, as assign_families() reads them.
struct FamilyInput {
    EntityId entity = kInvalidEntity;
    std::string source;  ///< Source revision (stream identity); empty = unknown
    std::string text;    ///< Passage text digest; empty = unknown
};

struct EvidenceFamilies {
    std::unordered_map<EntityId, std::string> family;  ///< Known rows only
    uint64_t known = 0;     ///< Rows with a family
    uint64_t unknown = 0;   ///< Rows without lineage, or whose text changed
    uint64_t families = 0;  ///< Distinct families
    uint64_t copies = 0;    ///< Rows joined to another source's family by identical text

    [[nodiscard]] std::optional<std::string> of(EntityId e) const {
        const auto it = family.find(e);
        if (it == family.end()) return std::nullopt;
        return it->second;
    }
};

/// The families of `rows`. A row with an empty source or text is unknown.
[[nodiscard]] EvidenceFamilies assign_families(const std::vector<FamilyInput>& rows);

/// The families of the session's live rows, from the lineage companion and
/// the arena texts.
[[nodiscard]] EvidenceFamilies evidence_families(const ArenaSession& session);

}  // namespace apeiron::systems
