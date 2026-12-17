// ============================================================================
// Apeiron — local collection: publication, recovery and offline collection
// (spec v1.1 Part 05 STO-03 and its failure-boundary table)
// ============================================================================

#include "apeiron/core/Collection.hpp"
#include "apeiron/core/Metrics.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

using namespace apeiron;
namespace v2 = apeiron::core::v2;
namespace fs = std::filesystem;

namespace {

/// A fresh directory under the temp dir, removed afterwards.
struct TempDir {
    fs::path path;
    TempDir() {
        static int n = 0;
        path = fs::temp_directory_path() /
               ("aprn-collection-" + std::to_string(::getpid()) + "-" + std::to_string(n++));
        fs::remove_all(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string string() const { return path.string(); }
};

core::Sha256::Digest d(uint8_t b) {
    core::Sha256::Digest x{};
    x[0] = b;
    return x;
}

/// A sealed image; `label` changes only the evidence section.
std::vector<std::byte> image(const std::string& label, const std::string& text = "shared text") {
    v2::WriteSnapshot s;
    s.passages = {{d(1), d(1), text, 0}, {d(2), d(1), std::string("second"), 1}};
    s.sources = {"{\"label\":\"" + label + "\"}", "{\"n\":2}"};
    v2::WriteProfile p;
    p.id = "p";
    p.dimension = 2;
    p.metric = "l2";
    p.vectors = {1, 0, 0, 1};
    p.row_map = {0, 1};
    s.profiles.push_back(p);
    auto img = v2::encode(s);
    EXPECT_TRUE(img.has_value()) << img.error();
    return img.value_or(std::vector<std::byte>{});
}

std::vector<std::byte> slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
    const auto b = std::as_bytes(std::span(raw));
    return {b.begin(), b.end()};
}

void flip_first_byte(const fs::path& p) {
    std::fstream io(p, std::ios::binary | std::ios::in | std::ios::out);
    const char c = static_cast<char>(io.get());
    io.seekp(0);
    io.put(static_cast<char>(c ^ 1));
}

std::size_t count_files(const fs::path& dir) {
    std::size_t n = 0;
    for ([[maybe_unused]] const auto& e : fs::directory_iterator(dir)) ++n;
    return n;
}

} // namespace

TEST(Collection, GenerationsShareObjectsAndAssembleToTheirSealedFiles) {
    TempDir dir;
    auto c = v2::Collection::create(dir.path);
    ASSERT_TRUE(c.has_value()) << c.error();
    EXPECT_FALSE(v2::Collection::create(dir.path).has_value()) << "an existing collection is not recreated";
    ASSERT_TRUE(c->current().has_value());
    EXPECT_FALSE(c->current()->has_value());
    EXPECT_TRUE(c->history().empty());

    const auto a = image("a.txt");
    auto r1 = c->publish(a, "op-1", std::string());
    ASSERT_TRUE(r1.has_value()) << r1.error();
    EXPECT_EQ(r1->outcome, v2::PublishOutcome::Committed);
    EXPECT_EQ(r1->current.ordinal, 1u);
    EXPECT_TRUE(r1->current.predecessor.empty());
    EXPECT_EQ(r1->objects_reused, 0u);
    const uint64_t first_objects = r1->objects_written;

    const auto b = image("b.txt");
    auto r2 = c->publish(b, "op-2", r1->current.generation);
    ASSERT_TRUE(r2.has_value()) << r2.error();
    EXPECT_EQ(r2->current.ordinal, 2u);
    EXPECT_EQ(r2->current.predecessor, r1->current.generation);
    // Only the header, the directory and the evidence section are new.
    EXPECT_EQ(r2->objects_written, 3u);
    EXPECT_EQ(r2->objects_reused, first_objects - 3);
    EXPECT_EQ(count_files(dir.path / "objects"), first_objects + 3);

    const auto cur = c->current();
    ASSERT_TRUE(cur.has_value() && cur->has_value());
    EXPECT_EQ(**cur, r2->current);
    const auto prev = c->previous();
    ASSERT_TRUE(prev.has_value() && prev->has_value());
    EXPECT_EQ(**prev, r1->current);
    const auto hist = c->history();
    ASSERT_EQ(hist.size(), 2u);
    EXPECT_EQ(hist[0], r2->current);
    EXPECT_EQ(hist[1], r1->current);

    // Assembly gives back the submitted file with the collection's ordinal.
    auto want = b;
    v2::reseal_generation(want, 2);
    auto got = c->assemble(r2->current.generation, v2::Level::Full);
    ASSERT_TRUE(got.has_value()) << got.error();
    EXPECT_EQ(*got, want);
    EXPECT_TRUE(v2::verify(want, v2::Level::Full).ok);
    auto snap = c->open_generation(r1->current.generation, v2::Level::Full);
    ASSERT_TRUE(snap.has_value()) << snap.error();
    EXPECT_EQ(snap->verification().header.generation, 1u);
    EXPECT_EQ(snap->source_record(0), "{\"label\":\"a.txt\"}");
    EXPECT_EQ(snap->row(0).text, "shared text");
}

TEST(Collection, ParentsAndOperationIdsAreChecked) {
    TempDir dir;
    auto c = v2::Collection::create(dir.path);
    ASSERT_TRUE(c.has_value());
    auto r1 = c->publish(image("a"), "op-1", std::string());
    ASSERT_TRUE(r1.has_value());

    auto stale = c->publish(image("b"), "op-2", std::string());  // built on an empty collection
    ASSERT_FALSE(stale.has_value());
    EXPECT_NE(stale.error().find("expected parent (empty) but the collection is at " + r1->current.generation),
              std::string::npos) << stale.error();

    auto same = c->publish(image("a"), "op-1");
    ASSERT_TRUE(same.has_value()) << same.error();
    EXPECT_EQ(same->outcome, v2::PublishOutcome::NoChange);
    EXPECT_EQ(same->current, r1->current);

    auto conflict = c->publish(image("other"), "op-1");
    ASSERT_FALSE(conflict.has_value());
    EXPECT_NE(conflict.error().find("already published as generation " + r1->current.generation +
                                    " with different content"), std::string::npos) << conflict.error();

    EXPECT_FALSE(c->publish(image("b"), "").has_value()) << "an operation id is required";
    auto broken = image("b");
    broken[30] ^= std::byte{1};
    auto refused = c->publish(broken, "op-3");
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("the image does not verify"), std::string::npos) << refused.error();
    EXPECT_EQ(c->history().size(), 1u);
}

TEST(Collection, EveryWriteBoundaryLeavesAReadableCollection) {
    TempDir dir;
    auto c = v2::Collection::create(dir.path);
    ASSERT_TRUE(c.has_value());
    auto r1 = c->publish(image("a"), "op-1");
    ASSERT_TRUE(r1.has_value());
    const auto at_first = [&] {
        const auto cur = c->current();
        return cur.has_value() && cur->has_value() && (*cur)->generation == r1->current.generation;
    };

    // Before root replacement: the previous generation stays selected.
    ASSERT_FALSE(c->publish(image("b"), "op-b", std::nullopt, v2::FaultPoint::AfterObjects).has_value());
    EXPECT_TRUE(at_first());
    ASSERT_FALSE(c->publish(image("c"), "op-c", std::nullopt, v2::FaultPoint::AfterManifest).has_value());
    EXPECT_TRUE(at_first());
    EXPECT_EQ(count_files(dir.path / "generations"), 2u);
    ASSERT_FALSE(c->publish(image("d"), "op-d", std::nullopt, v2::FaultPoint::AfterCurrentTemp).has_value());
    EXPECT_TRUE(at_first());
    EXPECT_EQ(c->history().size(), 1u);
    ASSERT_TRUE(c->open_generation(r1->current.generation, v2::Level::Full).has_value());

    // The leftovers are unreferenced: collection removes them.
    auto gc = c->collect(2);
    ASSERT_TRUE(gc.has_value()) << gc.error();
    EXPECT_EQ(gc->generations_removed, 2u);   // the manifests of op-c and op-d
    EXPECT_EQ(gc->objects_removed, 9u);       // header, directory and evidence of b, c and d
    EXPECT_EQ(gc->staging_removed, 1u);       // the temporary CURRENT
    EXPECT_TRUE(at_first());
    ASSERT_TRUE(c->open_generation(r1->current.generation, v2::Level::Full).has_value());

    // After replacement, before the directory sync: uncertain, settled by operation id.
    auto unknown = c->publish(image("e"), "op-e", std::nullopt, v2::FaultPoint::FinalSync);
    ASSERT_TRUE(unknown.has_value()) << unknown.error();
    EXPECT_EQ(unknown->outcome, v2::PublishOutcome::CommitUnknown);
    auto settled = c->resolve("op-e");
    ASSERT_TRUE(settled.has_value() && settled->has_value());
    EXPECT_EQ(**settled, unknown->current);
    auto lost = c->resolve("op-b");
    ASSERT_TRUE(lost.has_value());
    EXPECT_FALSE(lost->has_value()) << "an interrupted operation was never published";
    auto retry = c->publish(image("e"), "op-e");
    ASSERT_TRUE(retry.has_value());
    EXPECT_EQ(retry->outcome, v2::PublishOutcome::NoChange);
    // A retried interrupted operation publishes normally.
    auto again = c->publish(image("b"), "op-b");
    ASSERT_TRUE(again.has_value());
    EXPECT_EQ(again->outcome, v2::PublishOutcome::Committed);
    EXPECT_EQ(again->current.ordinal, 3u);
}

TEST(Collection, AnInvalidRootOrObjectIsReportedAndTheRecoveryPointStaysReadable) {
    TempDir dir;
    auto c = v2::Collection::create(dir.path);
    ASSERT_TRUE(c.has_value());
    auto r1 = c->publish(image("a", "first text"), "op-1");
    auto r2 = c->publish(image("b", "other text"), "op-2");
    ASSERT_TRUE(r1.has_value() && r2.has_value());

    // A damaged object of generation 2 only (its text section).
    std::string text_object;
    {
        std::ifstream in(dir.path / "generations" / r2->current.generation);
        const std::string m((std::istreambuf_iterator<char>(in)), {});
        // The text section is section 3; its object follows "id":3 in the manifest.
        const auto id3 = m.find("\"id\":3,\"object\":\"");
        ASSERT_NE(id3, std::string::npos) << m;
        text_object = m.substr(id3 + 17, 64);
    }
    flip_first_byte(dir.path / "objects" / text_object);
    auto bad = c->open_generation(r2->current.generation, v2::Level::Full);
    ASSERT_FALSE(bad.has_value());
    EXPECT_NE(bad.error().find("section 3 object " + text_object + " does not match its digest"), std::string::npos)
        << bad.error();
    EXPECT_NE(bad.error().find((dir.path / "objects" / text_object).string()), std::string::npos);
    EXPECT_TRUE(c->open_generation(r1->current.generation, v2::Level::Full).has_value());
    // Republishing repairs it.
    auto repaired = c->publish(image("b", "other text"), "op-2b");
    ASSERT_TRUE(repaired.has_value()) << repaired.error();
    EXPECT_EQ(repaired->objects_repaired, 1u);
    EXPECT_TRUE(c->open_generation(r2->current.generation, v2::Level::Full).has_value());

    fs::remove(dir.path / "objects" / text_object);
    auto missing = c->open_generation(r2->current.generation);
    ASSERT_FALSE(missing.has_value());
    EXPECT_NE(missing.error().find("section 3 object " + text_object + " is missing"), std::string::npos)
        << missing.error();

    // A damaged CURRENT: nothing is selected by guessing; the recovery point remains.
    flip_first_byte(dir.path / "CURRENT");
    auto cur = c->current();
    ASSERT_FALSE(cur.has_value());
    EXPECT_NE(cur.error().find("CURRENT"), std::string::npos);
    EXPECT_TRUE(c->history().empty());
    auto prev = c->previous();
    ASSERT_TRUE(prev.has_value() && prev->has_value());
    EXPECT_EQ((*prev)->generation, r2->current.generation);
    EXPECT_FALSE(c->publish(image("z"), "op-z").has_value()) << "no publication over an unverified root";
    EXPECT_FALSE(c->collect().has_value()) << "no collection over an unverified root";
}

TEST(Collection, CollectionKeepsTheChainTheRecoveryPointBranchesAndLeasedGenerations) {
    TempDir dir;
    auto c = v2::Collection::create(dir.path);
    ASSERT_TRUE(c.has_value());
    auto g1 = c->publish(image("1", "text one"), "op-1");
    auto g2 = c->publish(image("2", "text two"), "op-2");
    auto g3 = c->publish(image("3", "text three"), "op-3");
    auto g4 = c->publish(image("4", "text four"), "op-4");
    ASSERT_TRUE(g1 && g2 && g3 && g4);

    auto lease = c->lease(g1->current.generation);
    ASSERT_TRUE(lease.has_value()) << lease.error();
    ASSERT_TRUE(c->set_branch("keep", g2->current.generation).has_value());
    EXPECT_FALSE(c->set_branch("../x", g2->current.generation).has_value());
    EXPECT_FALSE(c->set_branch("y", std::string(64, 'a')).has_value());
    {
        std::ofstream stale(dir.path / "leases" / (g1->current.generation + ".1.999"));
    }

    // The leases as status reports them: the live one held, by this
    // process; the stale one not. Probing removes nothing.
    auto leases = c->leases();
    ASSERT_EQ(leases.size(), 2u);
    const auto& stale = leases[0].pid == std::optional<uint64_t>(1) ? leases[0] : leases[1];
    const auto& live = &stale == &leases[0] ? leases[1] : leases[0];
    EXPECT_EQ(stale.generation, g1->current.generation);
    EXPECT_FALSE(stale.held);
    EXPECT_EQ(live.generation, g1->current.generation);
    EXPECT_TRUE(live.held);
    EXPECT_EQ(live.pid, std::optional<uint64_t>(static_cast<uint64_t>(::getpid())));
    EXPECT_EQ(c->leases().size(), 2u);

    // retain 1: g4 (current), g3 (CURRENT.prev), g2 (branch), g1 (live lease).
    auto gc = c->collect(1);
    ASSERT_TRUE(gc.has_value()) << gc.error();
    EXPECT_EQ(gc->kept.size(), 4u);
    EXPECT_EQ(gc->pinned, (std::vector<std::string>{g1->current.generation}));
    EXPECT_EQ(gc->generations_removed, 0u);
    EXPECT_EQ(gc->leases_removed, 1u);  // the stale one
    ASSERT_TRUE(c->open_generation(g1->current.generation, v2::Level::Full).has_value());

    // The reader leaves: its generation and the objects only it used go.
    { auto gone = std::move(*lease); }
    gc = c->collect(1);
    ASSERT_TRUE(gc.has_value());
    EXPECT_EQ(gc->generations_removed, 1u);
    EXPECT_EQ(gc->objects_removed, 4u);  // header, directory, text and evidence of g1
    EXPECT_FALSE(c->open_generation(g1->current.generation).has_value());
    for (const auto* g : {&g2, &g3, &g4})
        EXPECT_TRUE(c->open_generation((*g)->current.generation, v2::Level::Full).has_value());
    EXPECT_EQ(c->branches(), (std::vector<std::pair<std::string, std::string>>{{"keep", g2->current.generation}}));
    EXPECT_FALSE(c->collect(0).has_value());
}

TEST(Collection, EditedDescriptorsAndManifestsAreRefused) {
    TempDir dir;
    auto c = v2::Collection::create(dir.path);
    ASSERT_TRUE(c.has_value());
    auto g1 = c->publish(image("same"), "op-1");
    auto g2 = c->publish(image("same"), "op-2");  // identical content: only the header differs
    ASSERT_TRUE(g1 && g2);
    const auto read_text = [](const fs::path& p) {
        std::ifstream in(p);
        return std::string((std::istreambuf_iterator<char>(in)), {});
    };
    const auto write_text = [](const fs::path& p, const std::string& t) {
        std::ofstream out(p, std::ios::trunc);
        out << t;
    };

    // A forged manifest: generation 1's pieces with generation 2's header.
    std::string m1 = read_text(dir.path / "generations" / g1->current.generation);
    const std::string m2 = read_text(dir.path / "generations" / g2->current.generation);
    const auto header_of = [](const std::string& m) {
        const auto at = m.find("\"header\":{\"bytes\":4096,\"object\":\"");
        return at == std::string::npos ? std::string() : m.substr(at + 33, 64);
    };
    ASSERT_EQ(header_of(m1).size(), 64u) << m1;
    m1.replace(m1.find(header_of(m1)), 64, header_of(m2));
    core::Sha256 h;
    h.update(std::string_view(m1));
    const std::string forged = core::to_hex(h.finish());
    write_text(dir.path / "generations" / forged, m1);
    auto lazy = c->open_generation(forged, v2::Level::Lazy);
    ASSERT_FALSE(lazy.has_value());
    EXPECT_NE(lazy.error().find("holds ordinal 2, its manifest says 1"), std::string::npos) << lazy.error();
    auto full = c->open_generation(forged, v2::Level::Full);
    ASSERT_FALSE(full.has_value());
    EXPECT_NE(full.error().find("does not assemble to its recorded file digest"), std::string::npos) << full.error();

    // An edited manifest no longer matches its name.
    std::string edited = read_text(dir.path / "generations" / g1->current.generation);
    edited.replace(edited.find("op-1"), 4, "op-9");
    write_text(dir.path / "generations" / g1->current.generation, edited);
    auto described = c->describe(g1->current.generation);
    ASSERT_FALSE(described.has_value());
    EXPECT_NE(described.error().find("does not match its digest"), std::string::npos) << described.error();

    // An edited CURRENT that is still JSON fails its checksum.
    std::string cur = read_text(dir.path / "CURRENT");
    cur.replace(cur.find("\"ordinal\":2"), 11, "\"ordinal\":7");
    write_text(dir.path / "CURRENT", cur);
    auto bad = c->current();
    ASSERT_FALSE(bad.has_value());
    EXPECT_NE(bad.error().find("checksum mismatch"), std::string::npos) << bad.error();
}

#ifndef _WIN32
TEST(Collection, OneWriterAtATime) {
    TempDir dir;
    auto c = v2::Collection::create(dir.path);
    ASSERT_TRUE(c.has_value());
    const int fd = ::open((dir.path / "collection.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::flock(fd, LOCK_EX | LOCK_NB), 0);
    auto r = c->publish(image("a"), "op-1");
    ASSERT_FALSE(r.has_value());
    EXPECT_NE(r.error().find("is being written by another process"), std::string::npos) << r.error();
    EXPECT_FALSE(c->collect().has_value());
    ::close(fd);
    EXPECT_TRUE(c->publish(image("a"), "op-1").has_value());
}

TEST(Collection, TheCollectionCommand) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "aprn binary not built";
    TempDir dir;
    apeiron::test::TempFile file(".aprn"), out(".aprn");
    fs::remove(out.path());
    {
        const auto img = image("cli");
        std::ofstream o(file.path(), std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
    }
    const std::string D = "\"" + dir.string() + "\"", F = "\"" + file.string() + "\"";
    using apeiron::test::run_aprn;
    EXPECT_EQ(run_aprn("collection init " + D).first, 0);
    auto [code, text] = run_aprn("collection status " + D);
    EXPECT_EQ(code, 0);
    EXPECT_NE(text.find("Empty"), std::string::npos) << text;
    EXPECT_EQ(run_aprn("collection publish " + D + " " + F).first, 1) << "--op is required";
    std::tie(code, text) = run_aprn("collection publish " + D + " " + F + " --op first --expect-empty");
    EXPECT_EQ(code, 0) << text;
    EXPECT_NE(text.find("committed: generation 1 "), std::string::npos) << text;
    std::tie(code, text) = run_aprn("collection publish " + D + " " + F + " --op second --expect-empty");
    EXPECT_EQ(code, 2) << text;
    std::tie(code, text) = run_aprn("collection publish " + D + " " + F + " --op first");
    EXPECT_EQ(code, 0);
    EXPECT_NE(text.find("no_change: generation 1"), std::string::npos) << text;
    std::tie(code, text) = run_aprn("collection verify " + D + " --full");
    EXPECT_EQ(code, 0) << text;
    EXPECT_NE(text.find("verified generation 1 "), std::string::npos) << text;
    EXPECT_NE(text.find("(full; 2 rows, 6 sections)"), std::string::npos) << text;
    EXPECT_EQ(run_aprn("collection branch " + D + " main").first, 0);
    std::tie(code, text) = run_aprn("collection status " + D + " --json");
    EXPECT_EQ(code, 0);
    EXPECT_NE(text.find("\"schema\":\"aprn.collection-status/1\""), std::string::npos) << text;
    EXPECT_NE(text.find("\"branches\":{\"main\":"), std::string::npos) << text;
    EXPECT_NE(text.find("\"leases\":[]"), std::string::npos) << text;
    // Settling an uncertain publication: is the operation visible?
    std::tie(code, text) = run_aprn("collection status " + D + " --op first");
    EXPECT_EQ(code, 0);
    EXPECT_NE(text.find("Operation first: published as generation 1 "), std::string::npos) << text;
    std::tie(code, text) = run_aprn("collection status " + D + " --op never --json");
    EXPECT_NE(text.find("\"operation\":{\"id\":\"never\",\"published\":false}"), std::string::npos) << text;
    std::tie(code, text) = run_aprn("collection status " + D + " --op never");
    EXPECT_NE(text.find("Operation never: not published; retrying is safe"), std::string::npos) << text;
    // A lease left by a reader that is gone: listed as stale, kept until gc.
    { std::ofstream(dir.path / "leases" / "feed.4242.0"); }
    std::tie(code, text) = run_aprn("collection status " + D);
    EXPECT_NE(text.find("Lease feed (pid 4242): stale; gc removes it"), std::string::npos) << text;
    std::tie(code, text) = run_aprn("collection status " + D + " --json");
    EXPECT_NE(text.find("\"leases\":[{\"generation\":\"feed\",\"pid\":4242,\"held\":false}]"),
              std::string::npos) << text;
    std::tie(code, text) = run_aprn("collection export " + D + " --branch main --out \"" + out.string() + "\"");
    EXPECT_EQ(code, 0) << text;
    EXPECT_EQ(run_aprn("verify \"" + out.string() + "\" --full").first, 0);
    std::tie(code, text) = run_aprn("collection gc " + D);
    EXPECT_EQ(code, 0) << text;
    EXPECT_NE(text.find("Kept 1 generation(s); removed 0 generation(s)"), std::string::npos) << text;
    flip_first_byte(dir.path / "CURRENT");
    EXPECT_EQ(run_aprn("collection verify " + D).first, 2);
    EXPECT_EQ(run_aprn("collection status " + D).first, 2);
    EXPECT_EQ(run_aprn("collection frobnicate " + D).first, 1);
}
#endif

// Operational signal aprn_publish_total: every publication by outcome.
TEST(Collection, EveryPublicationIsCountedByOutcome) {
    TempDir dir;
    auto c = v2::Collection::create(dir.path);
    ASSERT_TRUE(c.has_value());
    apeiron::core::metrics_reset();
    ASSERT_TRUE(c->publish(image("a"), "op-1", std::string()).has_value());
    ASSERT_TRUE(c->publish(image("a"), "op-1").has_value());               // already published
    EXPECT_FALSE(c->publish(image("b"), "op-2", std::string()).has_value());  // stale parent
    EXPECT_FALSE(c->publish(image("b"), "").has_value());                  // no operation id
    ASSERT_TRUE(c->publish(image("b"), "op-3").has_value());
    const auto n = [](const char* outcome) {
        return apeiron::core::metric_counter("aprn_publish_total", {{"outcome", outcome}});
    };
    EXPECT_EQ(n("confirmed"), 2u);
    EXPECT_EQ(n("no_change"), 1u);
    EXPECT_EQ(n("rejected"), 2u);
    EXPECT_EQ(n("uncertain"), 0u);
    apeiron::core::metrics_reset();
}

// The backup and restore procedure of the operations guide: a named root
// exported, verified, restored into an empty collection, verified in full,
// and exported again byte for byte.
TEST(Collection, TheGuidesBackupAndRestoreRoundTripsByteForByte) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "aprn binary not built";
    using apeiron::test::run_aprn;
    TempDir coll, restore;
    apeiron::test::TempFile file(".aprn"), backup(".aprn"), check(".aprn");
    fs::remove(backup.path());
    fs::remove(check.path());
    {
        const auto img = image("backup", "a passage worth keeping");
        std::ofstream o(file.path(), std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
    }
    const auto q = [](const auto& p) { return "\"" + p.string() + "\""; };
    ASSERT_EQ(run_aprn("collection init " + q(coll.path)).first, 0);
    ASSERT_EQ(run_aprn("collection publish " + q(coll.path) + " " + q(file.path()) + " --op first --expect-empty").first, 0);
    ASSERT_EQ(run_aprn("collection branch " + q(coll.path) + " backup-2026-12").first, 0);
    ASSERT_EQ(run_aprn("collection export " + q(coll.path) + " --branch backup-2026-12 --out " + q(backup.path())).first, 0);
    ASSERT_EQ(run_aprn("verify " + q(backup.path()) + " --full").first, 0);
    fs::remove_all(restore.path);
    ASSERT_EQ(run_aprn("collection init " + q(restore.path)).first, 0);
    ASSERT_EQ(run_aprn("collection publish " + q(restore.path) + " " + q(backup.path()) +
                       " --op restore-2026-12 --expect-empty").first,
              0);
    ASSERT_EQ(run_aprn("collection verify " + q(restore.path) + " --full").first, 0);
    ASSERT_EQ(run_aprn("collection export " + q(restore.path) + " --out " + q(check.path())).first, 0);
    const auto bytes = [](const fs::path& p) {
        std::ifstream in(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), {});
    };
    EXPECT_EQ(bytes(backup.path()), bytes(check.path()));
    EXPECT_FALSE(bytes(check.path()).empty());
}
