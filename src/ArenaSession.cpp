// ============================================================================
// Apeiron — ArenaSession Implementation
// ============================================================================
//
// Consolidates the arena → HNSW → graph → executor-context setup that was
// previously duplicated in cmd_cql() and cmd_tui() within main.cpp.
//
// v0.9.0 — New file (Audit T2-4).
// ============================================================================

#include "apeiron/ArenaSession.hpp"

#include <cstring>
#include <filesystem>
#include <iostream>

namespace apeiron {

// ---------------------------------------------------------------------------
// open()
// ---------------------------------------------------------------------------

std::optional<ArenaSession> ArenaSession::open(const std::string& path) {
    if (!std::filesystem::exists(path)) {
        std::cerr << "Error: arena not found: " << path << "\n";
        return std::nullopt;
    }

    ArenaSession session;

    try {
        auto file_size = std::filesystem::file_size(path);
        core::ArenaOptions opts{
            .path = path,
            .size_mb = static_cast<std::size_t>(
                (file_size + 1024 * 1024 - 1) / (1024 * 1024)),
            .create_if_missing = false,
        };
        session.arena_ = std::make_unique<core::HyperArena>(opts);
    } catch (const std::exception& e) {
        std::cerr << "Error opening arena: " << e.what() << "\n";
        return std::nullopt;
    }

    const auto& sb = session.arena_->superblock();
    if (sb.entity_count == 0) {
        std::cerr << "Warning: arena has no entities.\n";
        return std::nullopt;
    }

    // -----------------------------------------------------------------------
    // Embedding dimension & vector byte size
    // -----------------------------------------------------------------------

    session.embed_dim_ = sb.embedding_dim;

    core::HNSWConfig hnsw_cfg{};
    session.vec_bytes_ = (session.embed_dim_ > 0)
        ? static_cast<std::size_t>(session.embed_dim_) * sizeof(float)
        : static_cast<std::size_t>(hnsw_cfg.dim) * sizeof(float);

    // -----------------------------------------------------------------------
    // HNSW index
    // -----------------------------------------------------------------------

    // Capture raw pointer for lambdas (session.arena_ outlives them).
    auto* arena_raw = session.arena_.get();
    auto  vb        = session.vec_bytes_;

    auto get_vec_fn = [arena_raw, vb](EntityId eid) -> const float* {
        auto data = arena_raw->blob_read(
            static_cast<uint64_t>(eid) * vb,
            static_cast<uint32_t>(vb));
        if (data.empty()) return nullptr;
        return reinterpret_cast<const float*>(data.data());
    };

    try {
        session.hnsw_ = std::make_unique<core::HNSWIndex>(
            *session.arena_, hnsw_cfg, get_vec_fn);
    } catch (const std::exception& e) {
        std::cerr << "Error loading HNSW: " << e.what() << "\n";
        return std::nullopt;
    }

    if (session.embed_dim_ == 0) {
        session.embed_dim_ = session.hnsw_->dim();
        session.vec_bytes_ = static_cast<std::size_t>(session.embed_dim_) * sizeof(float);
        vb = session.vec_bytes_;
    }

    session.node_count_ = session.hnsw_->node_count();
    if (session.node_count_ == 0) {
        std::cerr << "Warning: HNSW has no nodes.\n";
        return std::nullopt;
    }

    // -----------------------------------------------------------------------
    // Graph construction from HNSW k-NN
    // -----------------------------------------------------------------------

    uint32_t n = session.node_count_;
    session.graph_ = core::Graph(n);
    for (uint32_t i = 0; i < n; ++i) {
        session.graph_.set_entity_map(i, session.hnsw_->node_entity(i));
    }
    for (uint32_t i = 0; i < n; ++i) {
        const float* vec = get_vec_fn(session.hnsw_->node_entity(i));
        if (!vec) continue;
        auto results = session.hnsw_->search(vec, 10);
        for (auto& r : results) {
            auto target = static_cast<uint32_t>(r.entity_id);
            if (target == i || target >= n) continue;
            session.graph_.add_edge(
                i, target,
                1.0f / (1.0f + r.distance),
                r.distance,
                core::EdgeType::HNSW);
        }
    }
    session.communities_.resize(n, 0);

    // -----------------------------------------------------------------------
    // Text offset table
    // -----------------------------------------------------------------------

    if (sb.text_offset_count > 0 && sb.text_offset_table > 0) {
        session.text_blob_base_ = static_cast<uint64_t>(n) * session.vec_bytes_;
        auto table_bytes = session.arena_->blob_read(
            sb.text_offset_table,
            static_cast<uint32_t>(sb.text_offset_count * sizeof(TextOffsetEntry)));
        if (!table_bytes.empty()) {
            const auto* entries = reinterpret_cast<const TextOffsetEntry*>(
                table_bytes.data());
            session.text_offsets_.assign(
                entries, entries + sb.text_offset_count);
        }
    }

    // -----------------------------------------------------------------------
    // Build ExecutorContext
    // -----------------------------------------------------------------------

    session.exec_ctx_.graph       = &session.graph_;
    session.exec_ctx_.communities = &session.communities_;
    session.exec_ctx_.hnsw_index  = session.hnsw_.get();
    session.exec_ctx_.embed_dim   = session.embed_dim_;

    // Embedder for query-time text → vector conversion.
    session.embedder_ = std::make_unique<systems::StubEmbeddingProvider>(
        session.embed_dim_);
    auto* emb_ptr = session.embedder_.get();
    session.exec_ctx_.embed_text =
        [emb_ptr](std::string_view text, std::span<float> out) -> bool {
            return emb_ptr->embed(text, out);
        };

    // Vector accessor.
    session.exec_ctx_.get_vector =
        [arena_raw, vb](uint32_t node_id) -> const float* {
            auto data = arena_raw->blob_read(
                static_cast<uint64_t>(node_id) * vb,
                static_cast<uint32_t>(vb));
            if (data.empty()) return nullptr;
            return reinterpret_cast<const float*>(data.data());
        };

    // Text accessor.
    if (!session.text_offsets_.empty()) {
        const auto* offsets_ptr = session.text_offsets_.data();
        auto  offsets_size = session.text_offsets_.size();
        auto  text_base    = session.text_blob_base_;

        session.exec_ctx_.get_text =
            [arena_raw, offsets_ptr, offsets_size, text_base](
                uint32_t node_id) -> std::string {
                if (node_id >= offsets_size) return {};
                auto abs_offset = text_base + offsets_ptr[node_id].offset;
                auto sv = arena_raw->blob_read_string(
                    abs_offset, offsets_ptr[node_id].length);
                return std::string(sv);
            };
    }

    return session;
}

// ---------------------------------------------------------------------------
// Convenience accessors
// ---------------------------------------------------------------------------

const float* ArenaSession::get_vector(EntityId eid) const {
    if (!arena_) return nullptr;
    auto data = arena_->blob_read(
        static_cast<uint64_t>(eid) * vec_bytes_,
        static_cast<uint32_t>(vec_bytes_));
    if (data.empty()) return nullptr;
    return reinterpret_cast<const float*>(data.data());
}

std::string ArenaSession::get_text(uint32_t node_id) const {
    if (node_id >= text_offsets_.size() || !arena_) return {};
    auto abs_offset = text_blob_base_ + text_offsets_[node_id].offset;
    auto sv = arena_->blob_read_string(
        abs_offset, text_offsets_[node_id].length);
    return std::string(sv);
}

}  // namespace apeiron
