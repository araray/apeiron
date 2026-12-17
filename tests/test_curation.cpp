// ============================================================================
// Apeiron — Curation Tests (T2-11)
// ============================================================================
//
// Coverage:
//   - EdgeType::Manual enum value pinned to 4 (ABI: never renumber)
//   - link: undirected Manual pair, both directions, exact floats; persists
//     (store record type byte == Manual) and reopens byte-exact
//   - link: exact duplicate is a "nothing changed" success
//   - link: dead entity / non-positive weight rejected
//   - unlink: severs ALL types in both directions (exactly 2 after a
//     link), reopens with the pair gone and the rest of the graph
//     untouched; a second unlink is a "nothing changed" success
//   - delete_entity: severs every touching half-edge (count reported),
//     shifts node ids above the old slot down by one (node_of proves
//     it), and the SAME session accepts further ops afterwards
//   - delete_entity: the id vanishes from the session index (node_of /
//     is_alive); deleting twice fails cleanly
//   - tags: replace semantics, escaping, empty list, reopen round-trip
//   - notes: append order, escaping, reopen round-trip
//   - edit_meta: compact round-trip; invalid JSON and non-object
//     rejected; read_meta nullopt before any edit
//   - provenance log: one hand-rolled JSONL line per op, fixed key order
//   - read-only sessions refuse every mutation; the list helpers stay
//     harmless on them
// ============================================================================

#include "apeiron/Apeiron.hpp"
#include "apeiron/systems/Proposals.hpp"

#include "test_helpers.hpp"

#include <confy/Value.hpp>

#include <gtest/gtest.h>

#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <iterator>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;

namespace {

/// Dimension used by the stub embedder.
constexpr uint32_t kDim = 8;

/// Snapshot of every directed half-edge of a graph, keyed by (src, target).
std::map<std::pair<uint32_t, uint32_t>, core::HalfEdge>
snapshot_edges(const core::Graph& g) {
    std::map<std::pair<uint32_t, uint32_t>, core::HalfEdge> out;
    g.for_each_edge([&out](uint32_t src, const core::HalfEdge& e) {
        out[{src, e.target}] = e;
    });
    return out;
}

/// Field-exact comparison of two half-edge snapshots.
::testing::AssertionResult snapshots_equal(
    const std::map<std::pair<uint32_t, uint32_t>, core::HalfEdge>& a,
    const std::map<std::pair<uint32_t, uint32_t>, core::HalfEdge>& b) {
    if (a.size() != b.size()) {
        return ::testing::AssertionFailure()
               << "half-edge counts differ: " << a.size() << " vs "
               << b.size();
    }
    for (const auto& [key, ea] : a) {
        auto it = b.find(key);
        if (it == b.end()) {
            return ::testing::AssertionFailure()
                   << "missing half-edge " << key.first << " -> "
                   << key.second;
        }
        const auto& eb = it->second;
        if (ea.weight != eb.weight || ea.conductivity != eb.conductivity ||
            ea.length != eb.length || ea.type != eb.type) {
            return ::testing::AssertionFailure()
                   << "field mismatch on " << key.first << " -> "
                   << key.second << " (weight " << ea.weight << "/"
                   << eb.weight << ", conductivity " << ea.conductivity << "/"
                   << eb.conductivity << ", length " << ea.length << "/"
                   << eb.length << ", type "
                   << static_cast<int>(ea.type) << "/"
                   << static_cast<int>(eb.type) << ")";
        }
    }
    return ::testing::AssertionSuccess();
}

/// Count half-edges touching `node` in either direction.
uint32_t touching(const core::Graph& g, uint32_t node) {
    uint32_t n = 0;
    g.for_each_edge([&](uint32_t src, const core::HalfEdge& e) {
        if (src == node || e.target == node) ++n;
    });
    return n;
}

/// "YYYY-MM-DDTHH:MM:SSZ" shape check (exactly 20 chars).
bool looks_like_timestamp(const std::string& s) {
    if (s.size() != 20) return false;
    const char pattern[] = "####-##-##T##:##:##Z";
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (pattern[i] == '#') {
            if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        } else if (pattern[i] != s[i]) {
            return false;
        }
    }
    return true;
}

/// A provenance line whose head (up to and including `,"timestamp":"`) is
/// exactly `head`, followed by a 20-char timestamp and the tail `"`}`.
::testing::AssertionResult provenance_line_head_is(
    const std::string& line, const std::string& head) {
    if (line.size() != head.size() + 22 ||
        line.compare(0, head.size(), head) != 0) {
        return ::testing::AssertionFailure()
               << "line head mismatch:\n  got:  " << line << "\n  want: "
               << head << "<timestamp>Z\"}";
    }
    const std::string ts = line.substr(head.size(), 20);
    if (!looks_like_timestamp(ts)) {
        return ::testing::AssertionFailure()
               << "bad timestamp: " << ts;
    }
    if (line.compare(line.size() - 2, 2, "\"}") != 0) {
        return ::testing::AssertionFailure() << "missing tail \"\"}\"";
    }
    return ::testing::AssertionSuccess();
}

/// All chars of `s` are decimal digits and `s` is not empty.
bool all_digits(const std::string& s) {
    if (s.empty()) return false;
    for (const char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Fixture: ingested arena (entity ids 0..n-1, node ids == entity ids)
// ---------------------------------------------------------------------------

class CurationTest : public ::testing::Test {
protected:
    TempFile arena_file_;
    std::unique_ptr<core::HyperArena> arena_;
    uint32_t n_ = 0;  ///< Entities ingested by the fixture document.

    void SetUp() override {
        // Fresh 8 MiB arena, capacity 1024.
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        arena_ = std::make_unique<core::HyperArena>(opts);

        // The test_edge_store.cpp ingest pattern: one document, stub
        // embeddings, k-NN graph, then persist + flush + release.
        TempFile doc(".txt");
        {
            std::ofstream out(doc.path());
            for (int i = 0; i < 20; ++i) {
                out << "This is sentence number " << i
                    << " in our test document. ";
            }
        }
        auto embedder =
            std::make_unique<systems::StubEmbeddingProvider>(kDim, 42);
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 128;
        cfg.chunk.chunk_overlap = 16;
        cfg.chunk.min_chunk_len = 16;
        cfg.build_graph = true;
        cfg.graph_k = 3;
        cfg.hnsw.dim = kDim;
        systems::IngestPipeline pipeline(*arena_, std::move(embedder), cfg);
        auto result = pipeline.ingest_file(doc.path());
        ASSERT_TRUE(result.has_value()) << result.error();
        ASSERT_GT(result->entities_stored, 4u);
        n_ = result->entities_stored;

        auto saved = core::EdgeStore::save_graph(*arena_, pipeline.graph());
        ASSERT_TRUE(saved.ok) << saved.error;
        arena_->flush();
        arena_.reset();
    }

    void TearDown() override {
        arena_.reset();
        // The provenance log lives beside the arena file: TempFile only
        // removes its own path.
        std::filesystem::remove(systems::provenance_log_path(
            arena_file_.path()));
        std::filesystem::remove(systems::AssertionLedger::path_for(arena_file_.path()));
    }

    /// Writable open (mutations allowed).
    std::optional<ArenaSession> open_writable() {
        return ArenaSession::open(arena_file_.string());
    }

    /// Read-only open (the query / list path).
    std::optional<ArenaSession> open_read_only() {
        ArenaSession::Options ropts;
        ropts.read_only = true;
        return ArenaSession::open(arena_file_.string(), ropts);
    }
};

// ---------------------------------------------------------------------------
// EdgeType::Manual
// ---------------------------------------------------------------------------

TEST(ManualEdgeType, EnumValueIsPinnedToFour) {
    EXPECT_EQ(static_cast<int>(core::EdgeType::Manual), 4);
}

// ---------------------------------------------------------------------------
// link
// ---------------------------------------------------------------------------

TEST_F(CurationTest, LinkCreatesPersistedManualPair) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());

    auto r = systems::link(*session, 0, 1, 0.75f);
    ASSERT_TRUE(r.has_value()) << r.error();

    // Exactly one half-edge per direction, all fields exact.
    const auto snap = snapshot_edges(session->graph());
    ASSERT_EQ(snap.count({0, 1}), 1u);
    ASSERT_EQ(snap.count({1, 0}), 1u);
    const auto& fwd = snap.at({0, 1});
    EXPECT_EQ(fwd.type, core::EdgeType::Manual);
    EXPECT_FLOAT_EQ(fwd.weight, 0.75f);
    EXPECT_FLOAT_EQ(fwd.conductivity, 1.0f);
    EXPECT_FLOAT_EQ(fwd.length, 1.0f / 1.75f);
    EXPECT_EQ(snap.at({1, 0}).type, core::EdgeType::Manual);
    EXPECT_FLOAT_EQ(snap.at({1, 0}).weight, 0.75f);

    // The persisted pair is one symmetric Manual record (GRA-01).
    auto store = core::EdgeStore::attach(session->arena());
    ASSERT_TRUE(store.has_value());
    uint32_t manual_pair_records = 0;
    for (const auto& rec : store->records()) {
        const bool pair = (rec.src == 0 && rec.dst == 1) ||
                          (rec.src == 1 && rec.dst == 0);
        if (pair) {
            ++manual_pair_records;
            EXPECT_EQ(core::EdgeStore::record_type(rec), core::EdgeType::Manual);
            EXPECT_TRUE(core::EdgeStore::record_symmetric(rec));
            EXPECT_FLOAT_EQ(rec.weight, 0.75f);
        }
    }
    EXPECT_EQ(manual_pair_records, 1u);

    // Reopen read-only: byte-exact round-trip.
    const auto expected = snapshot_edges(session->graph());
    session.reset();
    auto reloaded = open_read_only();
    ASSERT_TRUE(reloaded.has_value());
    EXPECT_TRUE(snapshots_equal(expected, snapshot_edges(reloaded->graph())));

    bool manual_found = false;
    for (const auto& e : reloaded->graph().neighbors(0)) {
        if (e.target == 1) {
            manual_found = true;
            EXPECT_EQ(e.type, core::EdgeType::Manual);
            EXPECT_FLOAT_EQ(e.weight, 0.75f);
        }
    }
    EXPECT_TRUE(manual_found);
}

TEST_F(CurationTest, DuplicateLinkAddsAnAssertionNotAnArc) {
    // GRA-04: a repeated link is a second reason for the same relation. It
    // adds an assertion; the graph keeps one relation at the same weight.
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    ASSERT_TRUE(systems::link(*session, 0, 1, 0.75f).has_value());
    const auto before = snapshot_edges(session->graph());

    auto again = systems::link(*session, 0, 1, 0.75f);
    ASSERT_TRUE(again.has_value()) << again.error();
    EXPECT_NE(again->find("already present"), std::string::npos) << *again;
    EXPECT_NE(again->find("as assertion 2"), std::string::npos) << *again;

    EXPECT_TRUE(snapshots_equal(before, snapshot_edges(session->graph())));
    auto led = systems::load_assertions(*session);
    ASSERT_TRUE(led.has_value()) << led.error();
    EXPECT_EQ(led->active_count(), 2u);
}

TEST_F(CurationTest, RetryWithTheSameOperationIdChangesNothing) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    systems::AssertOptions opts;
    opts.op_id = "op-1";
    ASSERT_TRUE(systems::link(*session, 0, 1, 0.75f, opts).has_value());
    auto again = systems::link(*session, 0, 1, 0.75f, opts);
    ASSERT_TRUE(again.has_value()) << again.error();
    EXPECT_NE(again->find("nothing changed"), std::string::npos) << *again;
    // The same ID for another link is refused.
    auto other = systems::link(*session, 0, 2, 0.75f, opts);
    ASSERT_FALSE(other.has_value());
    auto led = systems::load_assertions(*session);
    ASSERT_TRUE(led.has_value());
    EXPECT_EQ(led->all().size(), 1u);
}

TEST_F(CurationTest, LinkRejectsDeadEntityAndBadWeight) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());

    auto dead = systems::link(*session, 999999, 1);
    ASSERT_FALSE(dead.has_value());
    EXPECT_NE(dead.error().find("not alive"), std::string::npos)
        << dead.error();

    for (const float bad : {0.0f, -1.5f}) {
        auto r = systems::link(*session, 0, 1, bad);
        ASSERT_FALSE(r.has_value());
        EXPECT_NE(r.error().find("positive"), std::string::npos) << r.error();
    }

    // A rejected op left no trace: no Manual edge exists.
    for (const auto& e : session->graph().neighbors(0)) {
        EXPECT_NE(e.type, core::EdgeType::Manual);
    }
}

// ---------------------------------------------------------------------------
// unlink
// ---------------------------------------------------------------------------

TEST_F(CurationTest, UnlinkSeversAllTypesBothDirections) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    ASSERT_TRUE(systems::link(*session, 0, 1, 0.75f).has_value());
    const auto after_link = snapshot_edges(session->graph());
    // link guarantees exactly one half-edge per direction of the pair.
    EXPECT_EQ(after_link.count({0, 1}), 1u);
    EXPECT_EQ(after_link.count({1, 0}), 1u);

    auto r = systems::unlink(*session, 0, 1);
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_NE(r->find("2 half-edges severed"), std::string::npos) << *r;

    // The pair is gone, everything else is untouched.
    const auto after_unlink = snapshot_edges(session->graph());
    EXPECT_EQ(after_unlink.count({0, 1}), 0u);
    EXPECT_EQ(after_unlink.count({1, 0}), 0u);
    auto rest = after_link;
    rest.erase({0, 1});
    rest.erase({1, 0});
    EXPECT_TRUE(snapshots_equal(rest, after_unlink));

    // Reopen read-only: the severance round-trips.
    session.reset();
    auto reloaded = open_read_only();
    ASSERT_TRUE(reloaded.has_value());
    EXPECT_TRUE(snapshots_equal(after_unlink,
                               snapshot_edges(reloaded->graph())));
    EXPECT_FALSE(reloaded->graph().has_edge(0, 1));
    EXPECT_FALSE(reloaded->graph().has_edge(1, 0));
}

TEST_F(CurationTest, UnlinkRelationRemovesOnlyTheManualOverlay) {
    // A pair joined by a derived relation, then by a manual link: removing
    // only the Manual relation recovers the original typed arc, and the
    // recovery survives a reopen (spec GRA-04, review 7fea3c6 finding 07).
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    ASSERT_TRUE(systems::link_typed(*session, 0, 1, 0.4f,
                                    static_cast<uint8_t>(core::EdgeType::Physarum))
                    .has_value());
    ASSERT_TRUE(systems::link(*session, 0, 1, 0.9f).has_value());
    const auto visible_type = [&](const core::Graph& g) {
        for (const auto& e : g.neighbors(0))
            if (e.target == 1) return static_cast<int>(e.type);
        return -1;
    };
    EXPECT_EQ(visible_type(session->graph()), static_cast<int>(core::EdgeType::Manual));

    auto r = systems::unlink_relation(*session, 0, 1,
                                      static_cast<uint8_t>(core::EdgeType::Manual));
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_NE(r->find("2 half-edges removed"), std::string::npos) << *r;
    EXPECT_EQ(visible_type(session->graph()), static_cast<int>(core::EdgeType::Physarum));
    EXPECT_TRUE(session->graph().suppressed(0, 1).empty());

    auto again = systems::unlink_relation(*session, 0, 1,
                                          static_cast<uint8_t>(core::EdgeType::Manual));
    ASSERT_TRUE(again.has_value());
    EXPECT_NE(again->find("nothing changed"), std::string::npos) << *again;

    session.reset();
    auto reloaded = open_read_only();
    ASSERT_TRUE(reloaded.has_value());
    EXPECT_EQ(visible_type(reloaded->graph()), static_cast<int>(core::EdgeType::Physarum));
    std::ifstream in(systems::provenance_log_path(arena_file_.path()));
    const std::string log((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    EXPECT_NE(log.find("\"type\":\"Manual\",\"severed\":2"), std::string::npos) << log;
}

TEST_F(CurationTest, ReweightChangesOneRelationAndRefusesBeforeAnyChange) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    const auto physarum = static_cast<uint8_t>(core::EdgeType::Physarum);
    const auto manual = static_cast<uint8_t>(core::EdgeType::Manual);
    ASSERT_TRUE(systems::link_typed(*session, 0, 1, 0.4f, physarum).has_value());
    ASSERT_TRUE(systems::link(*session, 0, 1, 0.9f).has_value());
    const auto weight_of = [&](const core::Graph& g, uint8_t type) {
        for (const auto& e : g.neighbors(0))
            if (e.target == 1 && static_cast<uint8_t>(e.type) == type) return e.weight;
        for (const auto& e : g.suppressed(0, 1))
            if (static_cast<uint8_t>(e.type) == type) return e.weight;
        return -1.0f;
    };

    // Reweighting the visible Manual link keeps the Physarum relation.
    auto r = systems::set_relation_weight(*session, 0, 1, manual, 2.0f);
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_FLOAT_EQ(weight_of(session->graph(), manual), 2.0f);
    EXPECT_FLOAT_EQ(weight_of(session->graph(), physarum), 0.4f);

    // Zero, negative, non-finite or absent: refused, nothing changes.
    const auto before = snapshot_edges(session->graph());
    EXPECT_FALSE(systems::set_relation_weight(*session, 0, 1, manual, 0.0f).has_value());
    EXPECT_FALSE(systems::set_relation_weight(*session, 0, 1, manual, -1.0f).has_value());
    EXPECT_FALSE(systems::set_relation_weight(*session, 0, 1, manual, NAN).has_value());
    EXPECT_FALSE(systems::set_relation_weight(
                     *session, 0, 1, static_cast<uint8_t>(core::EdgeType::Hallucinated), 1.0f)
                     .has_value());
    EXPECT_TRUE(snapshots_equal(before, snapshot_edges(session->graph())));
    EXPECT_FLOAT_EQ(weight_of(session->graph(), physarum), 0.4f);

    session.reset();
    auto reloaded = open_read_only();
    ASSERT_TRUE(reloaded.has_value());
    EXPECT_FLOAT_EQ(weight_of(reloaded->graph(), manual), 2.0f);
    EXPECT_FLOAT_EQ(weight_of(reloaded->graph(), physarum), 0.4f);
}

TEST_F(CurationTest, UnlinkWithoutAnyEdgeReportsNothingChanged) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    // link then unlink clears the pair of every type; a second unlink has
    // nothing left to sever.
    ASSERT_TRUE(systems::link(*session, 0, 1).has_value());
    ASSERT_TRUE(systems::unlink(*session, 0, 1).has_value());

    auto again = systems::unlink(*session, 0, 1);
    ASSERT_TRUE(again.has_value()) << again.error();
    EXPECT_NE(again->find("nothing changed"), std::string::npos) << *again;
}

// ---------------------------------------------------------------------------
// delete_entity
// ---------------------------------------------------------------------------

TEST_F(CurationTest, DeleteShiftsNodeIdsAndSessionStaysUsable) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    ASSERT_TRUE(systems::link(*session, 0, 1).has_value());

    // Deterministic sever count: every half-edge touching node 1 now.
    const uint32_t severed_expected = touching(session->graph(), 1);
    ASSERT_GE(severed_expected, 2u);  // at least the Manual pair

    auto r = systems::delete_entity(*session, 1);
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_NE(r->find(std::to_string(severed_expected) +
                      " half-edges severed"),
             std::string::npos)
        << *r;

    // Node ids above the old slot shifted down by one.
    EXPECT_EQ(session->graph().num_nodes(), n_ - 1);
    EXPECT_EQ(session->live_entities().size(), static_cast<std::size_t>(n_ - 1));
    ASSERT_TRUE(session->node_of(2).has_value());
    EXPECT_EQ(*session->node_of(2), 1u);

    // The Manual 0<->1 pair died with the entity (node 1 now holds
    // entity 2's surviving edges, none of them Manual).
    for (const auto& e : session->graph().neighbors(0)) {
        if (e.target == 1) {
            EXPECT_NE(e.type, core::EdgeType::Manual);
        }
    }

    // The SAME session accepts further ops: link 0<->2 (node 0<->1 now).
    auto r2 = systems::link(*session, 0, 2, 0.5f);
    ASSERT_TRUE(r2.has_value()) << r2.error();
    bool relinked = false;
    for (const auto& e : session->graph().neighbors(0)) {
        if (e.target == 1) {
            relinked = true;
            EXPECT_EQ(e.type, core::EdgeType::Manual);
            EXPECT_FLOAT_EQ(e.weight, 0.5f);
        }
    }
    EXPECT_TRUE(relinked);

    // Reopen: everything above round-trips exactly.
    const auto expected = snapshot_edges(session->graph());
    session.reset();
    auto reloaded = open_read_only();
    ASSERT_TRUE(reloaded.has_value());
    EXPECT_EQ(reloaded->graph().num_nodes(), n_ - 1);
    EXPECT_TRUE(snapshots_equal(expected, snapshot_edges(reloaded->graph())));
    ASSERT_TRUE(reloaded->node_of(2).has_value());
    EXPECT_EQ(*reloaded->node_of(2), 1u);
}

TEST_F(CurationTest, DeletedEntityVanishesFromSessionIndex) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    ASSERT_TRUE(systems::link(*session, 0, 1).has_value());
    ASSERT_TRUE(systems::delete_entity(*session, 1).has_value());

    EXPECT_FALSE(session->arena().entities().is_alive(1));
    EXPECT_FALSE(session->node_of(1).has_value());
    session.reset();

    auto reloaded = open_read_only();
    ASSERT_TRUE(reloaded.has_value());
    EXPECT_FALSE(reloaded->arena().entities().is_alive(1));
    EXPECT_FALSE(reloaded->node_of(1).has_value());
    // Raw HNSW staleness after delete is a documented limitation — the
    // index keeps the dead slot until a re-index, so no hnsw search
    // assertion here.
}

TEST_F(CurationTest, DeleteTwiceFailsCleanly) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    ASSERT_TRUE(systems::delete_entity(*session, 1).has_value());
    auto again = systems::delete_entity(*session, 1);
    ASSERT_FALSE(again.has_value());
    EXPECT_NE(again.error().find("is not alive"), std::string::npos)
        << again.error();
}

// ---------------------------------------------------------------------------
// tags
// ---------------------------------------------------------------------------

TEST_F(CurationTest, TagsReplaceWholeListAndRoundTrip) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());

    // read-before-write: empty.
    EXPECT_TRUE(systems::get_tags(*session, 0).empty());

    const std::vector<std::string> first = {"fieldwork", "needs review"};
    ASSERT_TRUE(systems::set_tags(*session, 0, first).has_value());
    EXPECT_EQ(systems::get_tags(*session, 0), first);

    // Replace semantics: the list is wholesale, not appended.
    const std::vector<std::string> second = {"checked"};
    ASSERT_TRUE(systems::set_tags(*session, 0, second).has_value());
    EXPECT_EQ(systems::get_tags(*session, 0), second);

    // Escaping round-trip.
    const std::vector<std::string> tricky = {
        "quote\" back\\slash", "new\nline", "tab\there"};
    ASSERT_TRUE(systems::set_tags(*session, 0, tricky).has_value());
    EXPECT_EQ(systems::get_tags(*session, 0), tricky);

    // Empty replacement clears the list.
    const std::vector<std::string> none;
    ASSERT_TRUE(systems::set_tags(*session, 0, none).has_value());
    EXPECT_TRUE(systems::get_tags(*session, 0).empty());

    // Reopen read-only: the last state survived and further mutation is
    // refused (read-only session).
    session.reset();
    auto reloaded = open_read_only();
    ASSERT_TRUE(reloaded.has_value());
    auto refused = systems::set_tags(*reloaded, 0, first);
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("read-only"), std::string::npos)
        << refused.error();
    EXPECT_TRUE(systems::get_tags(*reloaded, 0).empty());
}

// ---------------------------------------------------------------------------
// notes
// ---------------------------------------------------------------------------

TEST_F(CurationTest, NotesAppendInOrderAndRoundTrip) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());

    EXPECT_TRUE(systems::get_notes(*session, 0).empty());
    ASSERT_TRUE(systems::add_note(*session, 0, "first note").has_value());
    ASSERT_TRUE(
        systems::add_note(*session, 0, "second \"quoted\" note").has_value());

    const std::vector<std::string> expected = {"first note",
                                             "second \"quoted\" note"};
    EXPECT_EQ(systems::get_notes(*session, 0), expected);

    // Reopen read-only: the note log survived, in order.
    session.reset();
    auto reloaded = open_read_only();
    ASSERT_TRUE(reloaded.has_value());
    EXPECT_EQ(systems::get_notes(*reloaded, 0), expected);
}

// ---------------------------------------------------------------------------
// edit-meta
// ---------------------------------------------------------------------------

TEST_F(CurationTest, EditMetaRoundTripsCompactJson) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());

    // Nothing before the first edit.
    EXPECT_FALSE(systems::read_meta(*session, 0).has_value());

    const std::string json = R"({"curator":"araray","priority":3})";
    auto r = systems::edit_meta(*session, 0, json);
    ASSERT_TRUE(r.has_value()) << r.error();
    auto meta = systems::read_meta(*session, 0);
    ASSERT_TRUE(meta.has_value());
    EXPECT_EQ(*meta, confy::Value::parse(json).dump());

    // Invalid JSON is rejected.
    auto bad = systems::edit_meta(*session, 0, "{not json");
    ASSERT_FALSE(bad.has_value());
    EXPECT_NE(bad.error().find("invalid JSON"), std::string::npos)
        << bad.error();

    // Non-object JSON is rejected.
    auto arr = systems::edit_meta(*session, 0, "[1,2]");
    ASSERT_FALSE(arr.has_value());
    EXPECT_NE(arr.error().find("must be a JSON object"), std::string::npos)
        << arr.error();

    // Failed edits left the previous value in place.
    auto after = systems::read_meta(*session, 0);
    ASSERT_TRUE(after.has_value());
    EXPECT_EQ(*after, confy::Value::parse(json).dump());

    // Reopen read-only: the metadata survived.
    session.reset();
    auto reloaded = open_read_only();
    ASSERT_TRUE(reloaded.has_value());
    auto persisted = systems::read_meta(*reloaded, 0);
    ASSERT_TRUE(persisted.has_value());
    EXPECT_EQ(*persisted, confy::Value::parse(json).dump());
}

// ---------------------------------------------------------------------------
// provenance log
// ---------------------------------------------------------------------------

TEST_F(CurationTest, ProvenanceLogRecordsEveryOp) {
    // Six ops, one line each, fixed key order, hand-rolled JSON.
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    ASSERT_TRUE(systems::link(*session, 0, 1, 0.75f).has_value());
    ASSERT_TRUE(systems::unlink(*session, 0, 1).has_value());
    const std::vector<std::string> tags = {"fieldwork"};
    ASSERT_TRUE(systems::set_tags(*session, 0, tags).has_value());
    ASSERT_TRUE(
        systems::add_note(*session, 0, "checked by hand").has_value());
    ASSERT_TRUE(systems::edit_meta(*session, 0,
                                  R"({"curator":"araray"})")
        .has_value());
    ASSERT_TRUE(systems::delete_entity(*session, 2).has_value());
    session.reset();

    const auto log = systems::provenance_log_path(arena_file_.path());
    ASSERT_TRUE(std::filesystem::exists(log));

    std::ifstream in(log);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) lines.push_back(line);
    }
    ASSERT_EQ(lines.size(), 6u);

    EXPECT_TRUE(provenance_line_head_is(
        lines[0],
        "{\"op\":\"link\",\"entity\":0,"
        "\"args\":{\"a\":0,\"b\":1,\"weight\":0.75,\"assertion\":1},\"timestamp\":\""));
    EXPECT_TRUE(provenance_line_head_is(
        lines[1],
        "{\"op\":\"unlink\",\"entity\":0,"
        "\"args\":{\"a\":0,\"b\":1,\"severed\":2},\"timestamp\":\""));
    EXPECT_TRUE(provenance_line_head_is(
        lines[2],
        "{\"op\":\"tag\",\"entity\":0,"
        "\"args\":{\"tags\":[\"fieldwork\"]},\"timestamp\":\""));
    EXPECT_TRUE(provenance_line_head_is(
        lines[3],
        "{\"op\":\"note\",\"entity\":0,"
        "\"args\":{\"note\":\"checked by hand\"},\"timestamp\":\""));
    EXPECT_TRUE(provenance_line_head_is(
        lines[4],
        "{\"op\":\"edit-meta\",\"entity\":0,"
        "\"args\":{\"json\":{\"curator\":\"araray\"}},\"timestamp\":\""));

    // The delete line carries a run-dependent sever count: check the head,
    // require digits for the count, then the same timestamp shape.
    const std::string head5 =
        "{\"op\":\"delete\",\"entity\":2,\"args\":{\"id\":2,\"severed\":";
    ASSERT_LE(head5.size(), lines[5].size());
    EXPECT_EQ(lines[5].compare(0, head5.size(), head5), 0);
    const auto tpos = lines[5].find(",\"timestamp\":\"");
    ASSERT_NE(tpos, std::string::npos);
    // The args body ends with the closing brace of the "args" object; the
    // sever count is everything between the head and that brace.
    ASSERT_GT(tpos, head5.size());
    const std::string count_and_brace =
        lines[5].substr(head5.size(), tpos - head5.size());
    ASSERT_FALSE(count_and_brace.empty());
    EXPECT_EQ(count_and_brace.back(), '}');
    EXPECT_TRUE(all_digits(
        count_and_brace.substr(0, count_and_brace.size() - 1)));
    const std::string ts =
        lines[5].substr(tpos + std::string(",\"timestamp\":\"").size(), 20);
    EXPECT_TRUE(looks_like_timestamp(ts));
    EXPECT_EQ(lines[5].compare(lines[5].size() - 2, 2, "\"}"), 0);
}

// ---------------------------------------------------------------------------
// read-only sessions
// ---------------------------------------------------------------------------

TEST_F(CurationTest, ReadOnlySessionRefusesEveryMutation) {
    auto session = open_read_only();
    ASSERT_TRUE(session.has_value());

    auto link_r = systems::link(*session, 0, 1);
    ASSERT_FALSE(link_r.has_value());
    EXPECT_NE(link_r.error().find("read-only"), std::string::npos)
        << link_r.error();

    const std::vector<std::string> tags = {"nope"};
    auto tag_r = systems::set_tags(*session, 0, tags);
    ASSERT_FALSE(tag_r.has_value());
    EXPECT_NE(tag_r.error().find("read-only"), std::string::npos)
        << tag_r.error();

    auto note_r = systems::add_note(*session, 0, "nope");
    ASSERT_FALSE(note_r.has_value());
    EXPECT_NE(note_r.error().find("read-only"), std::string::npos)
        << note_r.error();

    auto meta_r = systems::edit_meta(*session, 0, "{}");
    ASSERT_FALSE(meta_r.has_value());
    EXPECT_NE(meta_r.error().find("read-only"), std::string::npos)
        << meta_r.error();

    auto del_r = systems::delete_entity(*session, 0);
    ASSERT_FALSE(del_r.has_value());
    EXPECT_NE(del_r.error().find("read-only"), std::string::npos)
        << del_r.error();

    // The list helpers stay harmless on a read-only session.
    EXPECT_TRUE(systems::get_tags(*session, 0).empty());
    EXPECT_TRUE(systems::get_notes(*session, 0).empty());
    EXPECT_FALSE(systems::read_meta(*session, 0).has_value());

    // Nothing was logged for a refused op.
    EXPECT_FALSE(std::filesystem::exists(
        systems::provenance_log_path(arena_file_.path())));
}

// ---------------------------------------------------------------------------
// PRD-04: every mutation states what it changes and how long it lasts
// ---------------------------------------------------------------------------

TEST_F(CurationTest, EveryMutationStatesItsObjectAndLifetime) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    // The effect is the outcome's last line, "effect: changes X; lasts Y".
    const auto effect = [](const systems::CurationResult& r) -> std::string {
        EXPECT_TRUE(r.has_value()) << r.error();
        if (!r) return {};
        const auto at = r->find("\neffect: changes ");
        if (at == std::string::npos) return {};
        EXPECT_EQ(r->find('\n', at + 1), std::string::npos) << *r;
        EXPECT_NE(r->find("; lasts ", at), std::string::npos) << *r;
        return r->substr(at + 1);
    };
    EXPECT_NE(effect(systems::add_note(*session, 2, "checked")).find("entity 2's annotation only"), std::string::npos);
    EXPECT_NE(effect(systems::set_tags(*session, 2, std::vector<std::string>{"a"})).find("entity 2's tags only"), std::string::npos);
    EXPECT_NE(effect(systems::edit_meta(*session, 2, "{\"k\":1}")).find("entity 2's metadata only"), std::string::npos);
    auto e = effect(systems::link(*session, 0, 1, 0.5f));
    EXPECT_NE(e.find("the committed Manual relation 0 <-> 1 and the assertion ledger"), std::string::npos) << e;
    EXPECT_NE(e.find("until its assertions are withdrawn"), std::string::npos) << e;
    e = effect(systems::set_relation_weight(*session, 0, 1, static_cast<uint8_t>(core::EdgeType::Manual), 0.25f));
    EXPECT_NE(e.find("the weight and length of the committed Manual relation 0 <-> 1"), std::string::npos) << e;
    ASSERT_TRUE(systems::link(*session, 0, 1, 0.5f).has_value());  // a second assertion
    e = effect(systems::unlink_assertion(*session, 1));
    EXPECT_NE(e.find("the assertion ledger and, at most, the relation's weight"), std::string::npos) << e;
    e = effect(systems::unlink_assertion(*session, 2));
    EXPECT_NE(e.find("the assertion ledger and the committed relation"), std::string::npos) << e;
    ASSERT_TRUE(systems::link(*session, 0, 1).has_value());
    e = effect(systems::unlink_relation(*session, 0, 1, static_cast<uint8_t>(core::EdgeType::Manual)));
    EXPECT_NE(e.find("the committed Manual relation between 0 and 1 and its assertions"), std::string::npos) << e;
    ASSERT_TRUE(systems::link(*session, 0, 1).has_value());
    e = effect(systems::unlink(*session, 0, 1));
    EXPECT_NE(e.find("every relation between 0 and 1"), std::string::npos) << e;
    e = effect(systems::delete_entity(*session, 3));
    EXPECT_NE(e.find("entity 3: its text, vector"), std::string::npos) << e;
    EXPECT_NE(e.find("cannot be undone"), std::string::npos) << e;
    // Nothing changed, nothing to state.
    EXPECT_EQ(effect(systems::unlink(*session, 0, 1)), "");
    EXPECT_EQ(effect(systems::unlink_relation(*session, 0, 1, static_cast<uint8_t>(core::EdgeType::Manual))), "");
}

TEST(CurationCli, AReviewStatesThatOnlyTheProposalLedgerChanges) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "needs the aprn CLI";
    const std::filesystem::path root = APEIRON_SOURCE_DIR;
    TempFile arena(".aprn");
    std::filesystem::remove(arena.path());
    using apeiron::test::run_aprn;
    ASSERT_EQ(run_aprn("ingest \"" + (root / "docs/examples/fieldnotes.jsonl").string() + "\" -o \"" + arena.string() +
                       "\" --config \"" + (root / "docs/examples/fieldnotes.toml").string() + "\"")
                  .first,
              0);
    const auto [prc, listing] = run_aprn("propose \"" + arena.string() + "\"");
    ASSERT_EQ(prc, 0) << listing;
    const auto at = listing.find("pset:");
    ASSERT_NE(at, std::string::npos) << listing;
    const auto set_end = listing.find_first_of(" \n", at);
    std::string id = listing.substr(at, set_end - at);
    if (id.find('/') == std::string::npos) id += "/1";
    const auto [rc, out] = run_aprn("review \"" + arena.string() + "\" " + id + " --to in_review");
    ASSERT_EQ(rc, 0) << out;
    EXPECT_NE(out.find("\neffect: changes the review state of proposal " + id + " in the proposal ledger; lasts "),
              std::string::npos)
        << out;
    EXPECT_NE(out.find("the corpus is unchanged"), std::string::npos) << out;
    const auto [jrc, json] = run_aprn("review \"" + arena.string() + "\" " + id +
                                      " --to accepted --reason \"same site\" --json");
    ASSERT_EQ(jrc, 0) << json;
    const auto v = confy::Value::parse(json);
    EXPECT_EQ(v["effect"]["object"].get<std::string>(),
              "the review state of proposal " + id + " in the proposal ledger");
    EXPECT_NE(v["effect"]["lifetime"].get<std::string>().find("until the next review"), std::string::npos);
    for (const auto& side : {systems::ProposalStore::path_for(arena.path()), systems::lineage_path(arena.path()),
                             systems::provenance_log_path(arena.path())}) {
        std::error_code ec;
        std::filesystem::remove(side, ec);
    }
}
