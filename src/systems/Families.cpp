// src/systems/Families.cpp
// ============================================================================
// Apeiron — Evidence families (see Families.hpp)
// ============================================================================

#include "apeiron/systems/Families.hpp"

#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/Digest.hpp"
#include "apeiron/systems/Lineage.hpp"

#include <algorithm>
#include <limits>
#include <map>

namespace apeiron::systems {

namespace {

/// Union-find over provenance keys.
class Keys {
public:
    std::size_t id(const std::string& key) {
        const auto [it, fresh] = index_.try_emplace(key, parent_.size());
        if (fresh) parent_.push_back(parent_.size());
        return it->second;
    }
    std::size_t find(std::size_t x) {
        while (parent_[x] != x) {
            parent_[x] = parent_[parent_[x]];
            x = parent_[x];
        }
        return x;
    }
    void join(std::size_t a, std::size_t b) {
        a = find(a);
        b = find(b);
        if (a != b) parent_[std::max(a, b)] = std::min(a, b);
    }

private:
    std::map<std::string, std::size_t> index_;
    std::vector<std::size_t> parent_;
};

}  // namespace

EvidenceFamilies assign_families(const std::vector<FamilyInput>& rows) {
    EvidenceFamilies out;
    Keys keys;
    struct Known {
        EntityId entity;
        const std::string* source;
        std::size_t source_key;
        std::size_t text_key;
    };
    std::vector<Known> known;
    for (const auto& r : rows) {
        if (r.entity == kInvalidEntity || r.source.empty() || r.text.empty()) {
            ++out.unknown;
            continue;
        }
        const std::size_t s = keys.id("s:" + r.source);
        const std::size_t t = keys.id("t:" + r.text);
        keys.join(s, t);
        known.push_back({r.entity, &r.source, s, t});
    }
    // The earliest row of each component names it.
    std::map<std::size_t, const Known*> earliest;
    for (const auto& k : known) {
        auto& slot = earliest[keys.find(k.source_key)];
        if (!slot || k.entity < slot->entity) slot = &k;
    }
    std::map<std::size_t, std::string> name;
    for (const auto& [root, k] : earliest) {
        core::FramedDigest d("aprn/family/1");
        d.bytes(*k->source);
        name[root] = "fam:" + core::to_hex(d.finish()).substr(0, 16);
    }
    // A copy: a row whose text first appeared (earliest row) under another source.
    std::map<std::size_t, const Known*> first_text;
    for (const auto& k : known) {
        auto& slot = first_text[k.text_key];
        if (!slot || k.entity < slot->entity) slot = &k;
    }
    for (const auto& k : known) {
        out.family[k.entity] = name[keys.find(k.source_key)];
        const Known* first = first_text[k.text_key];
        if (first->entity != k.entity && *first->source != *k.source) ++out.copies;
    }
    out.known = known.size();
    out.families = name.size();
    return out;
}

EvidenceFamilies evidence_families(const ArenaSession& s) {
    const auto index = LineageIndex::load(s.arena().path());
    const core::Graph& g = s.committed_graph() ? *s.committed_graph() : s.graph();
    std::vector<FamilyInput> rows;
    rows.reserve(g.num_nodes());
    for (uint32_t n = 0; n < g.num_nodes(); ++n) {
        FamilyInput in;
        in.entity = g.node_entity(n);
        if (in.entity == kInvalidEntity) continue;
        if (const LineagePassage* p = index.find(in.entity)) {
            // Only a row whose text still matches its record is vouched for.
            if (core::to_hex(core::Sha256::of(s.get_text(n))) == p->text_sha256) {
                in.text = p->text_sha256;
                if (const LineageSource* src = index.source(*p))
                    in.source = src->revision.empty() ? src->sha256 : src->revision;
            }
        }
        rows.push_back(std::move(in));
    }
    return assign_families(rows);
}

}  // namespace apeiron::systems
