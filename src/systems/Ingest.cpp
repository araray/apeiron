// src/systems/Ingest.cpp
// ============================================================================
// Apeiron — Ingestion Pipeline Implementation (Phase 5)
// ============================================================================

#include "apeiron/systems/Ingest.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace apeiron::systems {

// ============================================================================
// StubEmbeddingProvider
// ============================================================================

StubEmbeddingProvider::StubEmbeddingProvider(uint32_t dim, uint64_t seed)
    : dim_(dim), seed_(seed) {}

bool StubEmbeddingProvider::embed(std::string_view text,
                                  std::span<float> out) {
    if (out.size() < dim_) return false;

    // Deterministic seed from text content + base seed
    uint64_t hash = seed_;
    for (char c : text) {
        hash = hash * 6364136223846793005ULL +
               static_cast<uint64_t>(static_cast<unsigned char>(c));
    }

    std::mt19937_64 rng(hash);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // Generate random vector
    float norm_sq = 0.0f;
    for (uint32_t i = 0; i < dim_; ++i) {
        out[i] = dist(rng);
        norm_sq += out[i] * out[i];
    }

    // L2-normalize to unit vector
    if (norm_sq > 0.0f) {
        float inv_norm = 1.0f / std::sqrt(norm_sq);
        for (uint32_t i = 0; i < dim_; ++i) {
            out[i] *= inv_norm;
        }
    }
    return true;
}

// ============================================================================
// FileEmbeddingProvider
// ============================================================================

FileEmbeddingProvider::FileEmbeddingProvider(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open embedding file: " + path.string());
    }

    in.read(reinterpret_cast<char*>(&count_), sizeof(count_));
    in.read(reinterpret_cast<char*>(&dim_), sizeof(dim_));

    if (!in || count_ == 0 || dim_ == 0) {
        throw std::runtime_error("Invalid embedding file header: " + path.string());
    }

    auto total = static_cast<std::size_t>(count_) * dim_;
    data_.resize(total);
    in.read(reinterpret_cast<char*>(data_.data()),
            static_cast<std::streamsize>(total * sizeof(float)));

    if (!in) {
        throw std::runtime_error("Truncated embedding file: expected " +
                                 std::to_string(total) + " floats");
    }
}

bool FileEmbeddingProvider::embed([[maybe_unused]] std::string_view text,
                                  std::span<float> out) {
    if (pos_ >= count_) return false;
    if (out.size() < dim_) return false;

    auto offset = static_cast<std::size_t>(pos_) * dim_;
    std::memcpy(out.data(), data_.data() + offset,
                static_cast<std::size_t>(dim_) * sizeof(float));
    ++pos_;
    return true;
}

// ============================================================================
// ExternalEmbeddingProvider
// ============================================================================

ExternalEmbeddingProvider::ExternalEmbeddingProvider(std::string command,
                                                     uint32_t dim)
    : command_(std::move(command)), dim_(dim) {
    if (command_.empty()) {
        throw std::runtime_error("ExternalEmbeddingProvider: empty command");
    }
    if (dim_ == 0) {
        throw std::runtime_error("ExternalEmbeddingProvider: dimension must be > 0");
    }
}

bool ExternalEmbeddingProvider::embed(std::string_view text,
                                      std::span<float> out) {
    if (out.size() < dim_) return false;

    // Sanitize input: replace newlines with spaces for line protocol
    std::string sanitized(text);
    for (char& c : sanitized) {
        if (c == '\n' || c == '\r') c = ' ';
    }

    // Build command: echo text | command
    // Use a temporary file to avoid shell injection from text content
    auto tmp_path = std::filesystem::temp_directory_path() /
                    ("aprn_embed_" + std::to_string(count_) + ".txt");
    {
        std::ofstream tmp(tmp_path);
        if (!tmp) return false;
        tmp << sanitized << "\n";
    }

    std::string full_cmd = command_ + " < " +
                           "\"" + tmp_path.string() + "\"" + " 2>/dev/null";

    FILE* pipe = popen(full_cmd.c_str(), "r");
    if (!pipe) {
        std::filesystem::remove(tmp_path);
        return false;
    }

    // Read space-separated floats from stdout
    uint32_t read_count = 0;
    char buf[4096];
    std::string output;
    while (fgets(buf, sizeof(buf), pipe) != nullptr) {
        output += buf;
    }
    int status = pclose(pipe);
    std::filesystem::remove(tmp_path);

    if (status != 0) return false;

    // Parse floats
    std::istringstream iss(output);
    for (uint32_t i = 0; i < dim_ && iss; ++i) {
        if (!(iss >> out[i])) return false;
        ++read_count;
    }

    if (read_count < dim_) return false;

    ++count_;
    return true;
}

// ============================================================================
// DocumentChunker
// ============================================================================

DocumentChunker::DocumentChunker(const ChunkConfig& config)
    : config_(config) {}

std::vector<TextChunk> DocumentChunker::chunk(
    std::string_view text, uint32_t source_index) const {

    std::vector<TextChunk> chunks;

    if (text.empty() || config_.chunk_size == 0) return chunks;

    uint64_t offset = 0;
    uint32_t chunk_idx = 0;
    auto text_len = text.size();

    while (offset < text_len) {
        // Determine chunk end
        auto remaining = text_len - offset;
        auto len = std::min(static_cast<std::size_t>(config_.chunk_size),
                            remaining);

        // Try to break at a word boundary (look backward from chunk end)
        if (offset + len < text_len && len > config_.min_chunk_len) {
            auto break_pos = len;
            // Search backward for whitespace
            while (break_pos > config_.min_chunk_len &&
                   !std::isspace(static_cast<unsigned char>(text[offset + break_pos]))) {
                --break_pos;
            }
            // Only use the word boundary if we found one
            if (break_pos > config_.min_chunk_len) {
                len = break_pos;
            }
        }

        auto chunk_text = text.substr(offset, len);

        // Skip chunks that are too short (unless it's the last chunk)
        if (chunk_text.size() >= config_.min_chunk_len ||
            (offset + len >= text_len && !chunk_text.empty())) {
            chunks.push_back(TextChunk{
                .text = std::string(chunk_text),
                .source_index = source_index,
                .chunk_index = chunk_idx,
                .char_offset = offset,
            });
            ++chunk_idx;
        }

        // Advance with overlap (unless we've consumed all remaining text)
        if (offset + len >= text_len) break;
        auto step = (len > config_.chunk_overlap) ?
                    (len - config_.chunk_overlap) : len;
        if (step == 0) step = 1;  // Prevent infinite loop
        offset += step;
    }

    return chunks;
}

// ============================================================================
// File format detection and reading
// ============================================================================

InputFormat detect_format(const std::filesystem::path& path) {
    auto ext = path.extension().string();
    // Normalize to lowercase
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if (ext == ".csv" || ext == ".tsv") return InputFormat::CSV;
    if (ext == ".jsonl" || ext == ".ndjson") return InputFormat::JSONL;
    if (ext == ".md" || ext == ".markdown") return InputFormat::Markdown;
    if (ext == ".html" || ext == ".htm") return InputFormat::HTML;
    if (ext == ".json") return InputFormat::JSON;
    return InputFormat::PlainText;
}

namespace {

/// Simple CSV line parser: split by comma, handle double-quoted fields.
std::vector<std::string> parse_csv_line(std::string_view line) {
    std::vector<std::string> fields;
    std::string field;
    bool in_quotes = false;
    std::size_t i = 0;

    while (i < line.size()) {
        char c = line[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    field += '"';
                    ++i;
                } else {
                    in_quotes = false;
                }
            } else {
                field += c;
            }
        } else {
            if (c == '"') {
                in_quotes = true;
            } else if (c == ',') {
                fields.push_back(std::move(field));
                field.clear();
            } else {
                field += c;
            }
        }
        ++i;
    }
    fields.push_back(std::move(field));
    return fields;
}

/// Trim leading/trailing whitespace.
std::string_view trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
        s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
        s.remove_suffix(1);
    return s;
}

/// Strip Markdown formatting to plain text.
/// Removes: headers (#), emphasis (*/_), links [text](url), code fences,
/// block quotes (>), horizontal rules (---/***), and excessive whitespace.
std::string strip_markdown(std::string_view input) {
    std::string result;
    result.reserve(input.size());

    bool in_code_fence = false;
    std::istringstream stream(std::string(input));
    std::string line;

    while (std::getline(stream, line)) {
        auto trimmed = trim(line);

        // Toggle code fences
        if (trimmed.starts_with("```") || trimmed.starts_with("~~~")) {
            in_code_fence = !in_code_fence;
            continue;
        }
        if (in_code_fence) {
            result += line;
            result += '\n';
            continue;
        }

        // Skip horizontal rules
        if (trimmed.find_first_not_of("-*_ ") == std::string_view::npos &&
            trimmed.size() >= 3) {
            continue;
        }

        // Strip header markers (### Heading → Heading)
        std::string_view sv = trimmed;
        while (!sv.empty() && sv.front() == '#') sv.remove_prefix(1);
        if (sv.size() < trimmed.size()) { // Was a header
            while (!sv.empty() && sv.front() == ' ') sv.remove_prefix(1);
            trimmed = sv;
        }

        // Strip block quote markers
        if (!trimmed.empty() && trimmed.front() == '>') {
            trimmed.remove_prefix(1);
            if (!trimmed.empty() && trimmed.front() == ' ') trimmed.remove_prefix(1);
        }

        // Inline: strip emphasis markers (*bold*, _italic_, **strong**)
        std::string cleaned;
        cleaned.reserve(trimmed.size());
        for (std::size_t i = 0; i < trimmed.size(); ++i) {
            char c = trimmed[i];
            // Skip emphasis markers
            if ((c == '*' || c == '_') && i + 1 < trimmed.size()) {
                // Skip doubled markers too
                if (trimmed[i + 1] == c) { ++i; continue; }
                continue;
            }
            // Convert [text](url) → text
            if (c == '[') {
                auto close = trimmed.find(']', i + 1);
                if (close != std::string_view::npos &&
                    close + 1 < trimmed.size() && trimmed[close + 1] == '(') {
                    auto pclose = trimmed.find(')', close + 2);
                    if (pclose != std::string_view::npos) {
                        cleaned += trimmed.substr(i + 1, close - i - 1);
                        i = pclose;
                        continue;
                    }
                }
            }
            // Strip inline code backticks
            if (c == '`') continue;
            cleaned += c;
        }

        if (!cleaned.empty()) {
            result += cleaned;
            result += '\n';
        }
    }
    return result;
}

/// Strip HTML tags and decode basic entities. Returns plain text content.
std::string strip_html(std::string_view input) {
    std::string result;
    result.reserve(input.size());

    bool in_tag = false;
    bool in_script = false;  // Skip <script>...</script> content
    bool in_style = false;   // Skip <style>...</style> content

    for (std::size_t i = 0; i < input.size(); ++i) {
        char c = input[i];

        if (c == '<') {
            // Check for script/style start/end
            auto remaining = input.substr(i);
            if (remaining.size() >= 7) {
                auto lower_tag = remaining.substr(0, 8);
                std::string lt(lower_tag);
                std::transform(lt.begin(), lt.end(), lt.begin(),
                    [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                if (lt.starts_with("<script"))  { in_script = true; }
                if (lt.starts_with("</script")) { in_script = false; }
                if (lt.starts_with("<style"))   { in_style = true; }
                if (lt.starts_with("</style"))  { in_style = false; }
            }
            in_tag = true;
            continue;
        }

        if (c == '>') {
            in_tag = false;
            // Insert space after block-level closing tags
            result += ' ';
            continue;
        }

        if (in_tag || in_script || in_style) continue;

        // Decode basic HTML entities
        if (c == '&' && i + 1 < input.size()) {
            auto semi = input.find(';', i + 1);
            if (semi != std::string_view::npos && semi - i < 10) {
                auto entity = input.substr(i + 1, semi - i - 1);
                if (entity == "amp")  { result += '&';  i = semi; continue; }
                if (entity == "lt")   { result += '<';  i = semi; continue; }
                if (entity == "gt")   { result += '>';  i = semi; continue; }
                if (entity == "quot") { result += '"';  i = semi; continue; }
                if (entity == "apos") { result += '\''; i = semi; continue; }
                if (entity == "nbsp") { result += ' ';  i = semi; continue; }
            }
        }
        result += c;
    }

    // Collapse multiple whitespace into single spaces
    std::string cleaned;
    cleaned.reserve(result.size());
    bool last_space = false;
    for (char c : result) {
        bool is_space = std::isspace(static_cast<unsigned char>(c));
        if (is_space) {
            if (!last_space) cleaned += ' ';
            last_space = true;
        } else {
            cleaned += c;
            last_space = false;
        }
    }
    return cleaned;
}

/// Extract string values from a JSON structure (simple recursive descent).
/// Finds all string values associated with common text keys
/// ("text", "content", "body", "description", "title", "message").
void extract_json_strings(std::string_view json,
                          std::vector<std::string>& out,
                          const std::string& text_col) {
    // Simple extraction: find all "key": "value" pairs where key is text-like
    static const std::vector<std::string> text_keys = {
        "text", "content", "body", "description", "title", "message"
    };

    // If text_col is non-default, prioritize it
    std::vector<std::string> search_keys;
    if (text_col != "text") {
        search_keys.push_back(text_col);
    }
    for (const auto& k : text_keys) {
        if (k != text_col) search_keys.push_back(k);
    }

    for (const auto& key : search_keys) {
        std::string search_str = "\"" + key + "\"";
        std::size_t pos = 0;
        while ((pos = json.find(search_str, pos)) != std::string_view::npos) {
            pos += search_str.size();
            // Skip to colon
            while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
            if (pos >= json.size() || json[pos] != ':') continue;
            ++pos;
            while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
            if (pos >= json.size() || json[pos] != '"') continue;
            ++pos;

            // Extract string value
            std::string value;
            while (pos < json.size() && json[pos] != '"') {
                if (json[pos] == '\\' && pos + 1 < json.size()) {
                    ++pos;
                    switch (json[pos]) {
                        case 'n':  value += '\n'; break;
                        case 't':  value += '\t'; break;
                        case '\\': value += '\\'; break;
                        case '"':  value += '"';  break;
                        default:   value += json[pos]; break;
                    }
                } else {
                    value += json[pos];
                }
                ++pos;
            }
            if (!value.empty()) {
                out.push_back(std::move(value));
            }
            if (pos < json.size()) ++pos; // Skip closing quote
        }
    }
}

} // anonymous namespace

std::expected<std::vector<std::string>, std::string>
read_documents(const std::filesystem::path& path,
               InputFormat format,
               const std::string& text_col) {

    std::ifstream in(path);
    if (!in) {
        return std::unexpected("Cannot open file: " + path.string());
    }

    std::vector<std::string> docs;

    if (format == InputFormat::PlainText) {
        std::string content{std::istreambuf_iterator<char>(in),
                            std::istreambuf_iterator<char>()};
        if (!content.empty()) {
            docs.push_back(std::move(content));
        }
        return docs;
    }

    if (format == InputFormat::CSV) {
        std::string line;

        // Read header to find the text column
        if (!std::getline(in, line)) {
            return std::unexpected("Empty CSV file");
        }

        auto headers = parse_csv_line(line);
        int text_idx = -1;
        for (int i = 0; i < static_cast<int>(headers.size()); ++i) {
            auto h = trim(headers[static_cast<std::size_t>(i)]);
            if (h == text_col) {
                text_idx = i;
                break;
            }
        }

        // If the target column is not found, use the first column
        if (text_idx < 0) {
            text_idx = 0;
        }

        // Read data rows
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            auto fields = parse_csv_line(line);
            if (text_idx < static_cast<int>(fields.size())) {
                auto& text = fields[static_cast<std::size_t>(text_idx)];
                if (!text.empty()) {
                    docs.push_back(std::move(text));
                }
            }
        }
        return docs;
    }

    if (format == InputFormat::JSONL) {
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;

            // Simple JSON "text" field extraction (avoids full JSON parser dep)
            // Look for "text": "..." or "text": '...'
            std::string search_key = "\"" + text_col + "\"";
            auto key_pos = line.find(search_key);
            if (key_pos == std::string::npos) continue;

            auto colon_pos = line.find(':', key_pos + search_key.size());
            if (colon_pos == std::string::npos) continue;

            // Find the value start (skip whitespace)
            auto val_start = colon_pos + 1;
            while (val_start < line.size() &&
                   std::isspace(static_cast<unsigned char>(line[val_start]))) {
                ++val_start;
            }

            if (val_start >= line.size() || line[val_start] != '"') continue;

            // Extract the string value
            ++val_start;
            std::string value;
            while (val_start < line.size() && line[val_start] != '"') {
                if (line[val_start] == '\\' && val_start + 1 < line.size()) {
                    ++val_start;
                    switch (line[val_start]) {
                        case 'n':  value += '\n'; break;
                        case 't':  value += '\t'; break;
                        case '\\': value += '\\'; break;
                        case '"':  value += '"';  break;
                        default:   value += line[val_start]; break;
                    }
                } else {
                    value += line[val_start];
                }
                ++val_start;
            }

            if (!value.empty()) {
                docs.push_back(std::move(value));
            }
        }
        return docs;
    }

    if (format == InputFormat::Markdown) {
        std::string content{std::istreambuf_iterator<char>(in),
                            std::istreambuf_iterator<char>()};
        if (!content.empty()) {
            auto stripped = strip_markdown(content);
            if (!stripped.empty()) {
                docs.push_back(std::move(stripped));
            }
        }
        return docs;
    }

    if (format == InputFormat::HTML) {
        std::string content{std::istreambuf_iterator<char>(in),
                            std::istreambuf_iterator<char>()};
        if (!content.empty()) {
            auto stripped = strip_html(content);
            if (!stripped.empty()) {
                docs.push_back(std::move(stripped));
            }
        }
        return docs;
    }

    if (format == InputFormat::JSON) {
        std::string content{std::istreambuf_iterator<char>(in),
                            std::istreambuf_iterator<char>()};
        if (!content.empty()) {
            extract_json_strings(content, docs, text_col);
        }
        return docs;
    }

    return std::unexpected("Unsupported file format");
}

// ============================================================================
// IngestPipeline
// ============================================================================

IngestPipeline::IngestPipeline(core::HyperArena& arena,
                               std::unique_ptr<EmbeddingProvider> embedder,
                               const IngestConfig& config)
    : arena_(arena)
    , embedder_(std::move(embedder))
    , config_(config) {

    // Ensure HNSW config dimension matches embedder
    if (embedder_) {
        config_.hnsw.dim = embedder_->dim();
    }
}

std::expected<IngestResult, std::string>
IngestPipeline::ingest_file(const std::filesystem::path& path) {
    auto format = detect_format(path);
    auto docs_result = read_documents(path, format);
    if (!docs_result) {
        return std::unexpected(docs_result.error());
    }
    return ingest_documents(*docs_result);
}

std::expected<IngestResult, std::string>
IngestPipeline::ingest_documents(const std::vector<std::string>& documents) {
    if (!embedder_) {
        return std::unexpected("No embedding provider configured");
    }

    auto t0 = std::chrono::steady_clock::now();
    IngestResult result;
    result.documents_read = static_cast<uint32_t>(documents.size());
    result.embedding_provider = std::string(embedder_->name());

    // Step 1: Chunk all documents
    DocumentChunker chunker(config_.chunk);
    std::vector<TextChunk> all_chunks;
    for (uint32_t i = 0; i < documents.size(); ++i) {
        auto chunks = chunker.chunk(documents[i], i);
        all_chunks.insert(all_chunks.end(),
                          std::make_move_iterator(chunks.begin()),
                          std::make_move_iterator(chunks.end()));
    }
    result.chunks_created = static_cast<uint32_t>(all_chunks.size());

    if (all_chunks.empty()) {
        return std::unexpected("No text chunks produced from input");
    }

    uint32_t dim = embedder_->dim();
    std::size_t vec_bytes = static_cast<std::size_t>(dim) * sizeof(float);
    std::vector<float> vec_buf(dim);
    auto total_chunks = static_cast<uint32_t>(all_chunks.size());

    // Step 2: Embed all chunks and store vectors CONTIGUOUSLY in the blob heap.
    // This ensures entity i's vector is at vec_blob_base_ + i * vec_bytes.
    vec_blob_base_ = arena_.superblock().blob_heap_used;

    for (uint32_t i = 0; i < total_chunks; ++i) {
        // Embed the text
        if (!embedder_->embed(all_chunks[i].text, vec_buf)) {
            return std::unexpected("Embedding failed at chunk " +
                                   std::to_string(i));
        }

        // Store the vector in the blob heap
        auto vec_span = std::as_bytes(
            std::span<const float>{vec_buf.data(), dim});
        auto vec_off = arena_.blob_append(vec_span);
        if (!vec_off) {
            return std::unexpected("Blob heap full at chunk " +
                                   std::to_string(i) + " (vector)");
        }
    }

    // Step 3: Store all text chunks AFTER the vector block.
    text_blob_base_ = arena_.superblock().blob_heap_used;

    // Track per-chunk text offsets relative to text_blob_base_
    struct TextOffsetEntry {
        uint64_t offset;  // Byte offset from text_blob_base_
        uint32_t length;  // Length of the text in bytes
        uint32_t _pad;    // Alignment padding
    };
    std::vector<TextOffsetEntry> text_offsets;
    text_offsets.reserve(total_chunks);

    for (uint32_t i = 0; i < total_chunks; ++i) {
        uint64_t rel_offset = arena_.superblock().blob_heap_used - text_blob_base_;
        auto text_len = static_cast<uint32_t>(all_chunks[i].text.size());
        auto text_off = arena_.blob_append(all_chunks[i].text);
        if (!text_off) {
            return std::unexpected("Blob heap full at chunk " +
                                   std::to_string(i) + " (text)");
        }
        text_offsets.push_back({rel_offset, text_len, 0});
    }

    // Step 3b: Persist the text offset table in the blob heap so that
    //          future sessions can reconstruct TextCallback without
    //          re-ingesting. Write the table location to the superblock.
    {
        uint64_t table_blob_offset = arena_.superblock().blob_heap_used;
        auto table_bytes = std::as_bytes(std::span<const TextOffsetEntry>{
            text_offsets.data(), text_offsets.size()});
        auto table_off = arena_.blob_append(table_bytes);
        if (!table_off) {
            return std::unexpected("Blob heap full (text offset table)");
        }
        auto& sb = arena_.superblock();
        sb.embedding_dim = dim;
        sb.text_offset_count = total_chunks;
        sb.text_offset_table = table_blob_offset;
    }

    // Step 4: Allocate entities (one per chunk)
    for (uint32_t i = 0; i < total_chunks; ++i) {
        auto eid = arena_.entities().allocate();
        if (!eid) {
            return std::unexpected("Entity capacity exceeded at chunk " +
                                   std::to_string(i));
        }
        ++result.entities_stored;

        // Report progress
        if (progress_cb_ && ((i + 1) % 100 == 0 || i + 1 == total_chunks)) {
            progress_cb_(i + 1, total_chunks);
        }
    }

    // Step 5: Build HNSW index
    auto get_vec = vector_accessor();

    hnsw_ = std::make_unique<core::HNSWIndex>(
        arena_, config_.hnsw, get_vec);

    // Insert all entities into the HNSW index
    for (uint32_t i = 0; i < result.entities_stored; ++i) {
        auto node = hnsw_->insert(static_cast<EntityId>(i));
        if (!node) {
            // Index full — stop inserting
            break;
        }
        ++result.hnsw_nodes;
    }

    // Step 6: Build the Graph from HNSW edges
    if (config_.build_graph && result.hnsw_nodes > 0) {
        build_graph_from_hnsw();
        result.graph_nodes = graph_.num_nodes();
        result.graph_edges = graph_.num_edges() / 2;  // undirected
    }

    auto t1 = std::chrono::steady_clock::now();
    result.elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    return result;
}

std::function<const float*(EntityId)>
IngestPipeline::vector_accessor() const {
    uint32_t dim = embedder_ ? embedder_->dim() : 0;
    std::size_t vec_bytes = static_cast<std::size_t>(dim) * sizeof(float);
    uint64_t base = vec_blob_base_;

    // Vectors are stored contiguously: entity i's vector is at
    // vec_blob_base_ + i * vec_bytes.
    return [&arena = arena_, base, vec_bytes](EntityId eid) -> const float* {
        auto data = arena.blob_read(
            base + static_cast<uint64_t>(eid) * vec_bytes,
            static_cast<uint32_t>(vec_bytes));
        if (data.empty()) return nullptr;
        return reinterpret_cast<const float*>(data.data());
    };
}

void IngestPipeline::build_graph_from_hnsw() {
    if (!hnsw_ || hnsw_->node_count() == 0) return;

    uint32_t n = hnsw_->node_count();
    graph_ = core::Graph(n);

    // Set entity mapping
    for (uint32_t i = 0; i < n; ++i) {
        graph_.set_entity_map(i, hnsw_->node_entity(i));
    }

    // For each node, query its k nearest neighbors and create edges
    uint32_t k = config_.graph_k;
    auto get_vec = vector_accessor();

    for (uint32_t i = 0; i < n; ++i) {
        EntityId eid = hnsw_->node_entity(i);
        const float* vec = get_vec(eid);
        if (!vec) continue;

        auto results = hnsw_->search(vec, k);
        for (auto& r : results) {
            // Find the node ID for this entity
            // Since we insert sequentially, node i = entity i
            uint32_t target_node = static_cast<uint32_t>(r.entity_id);
            if (target_node == i) continue;  // Skip self
            if (target_node >= n) continue;

            float weight = 1.0f / (1.0f + r.distance);
            float length = r.distance;
            graph_.add_edge(i, target_node, weight, length,
                            core::EdgeType::HNSW);
        }
    }
}

} // namespace apeiron::systems
