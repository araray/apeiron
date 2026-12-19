// src/systems/Ingest.cpp
// ============================================================================
// Apeiron — Ingestion Pipeline Implementation (Phase 5)
// ============================================================================

#include "apeiron/core/Trace.hpp"
#include "apeiron/core/Workers.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/core/Digest.hpp"
#include "apeiron/systems/Lineage.hpp"

#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/systems/Curation.hpp"

#include <confy/Config.hpp>

#include <algorithm>
#include <optional>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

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

namespace {

/// Write exactly `n` bytes to fd, retrying on EINTR. The caller must block
/// SIGPIPE around the call so a dead server yields EPIPE, not a signal.
bool write_fully(int fd, const void* data, std::size_t n) {
    const char* p = static_cast<const char*>(data);
    std::size_t off = 0;
    while (off < n) {
        auto w = ::write(fd, p + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += static_cast<std::size_t>(w);
    }
    return true;
}

/// Read exactly `n` bytes from fd, retrying on EINTR. Returns false on EOF
/// (server died) or read error.
bool read_fully(int fd, void* dst, std::size_t n) {
    char* p = static_cast<char*>(dst);
    std::size_t off = 0;
    while (off < n) {
        auto r = ::read(fd, p + off, n - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;  // EOF
        off += static_cast<std::size_t>(r);
    }
    return true;
}

/// Byte-order-independent u32 little-endian codecs (the wire protocol is
/// defined little-endian regardless of host byte order).
void put_u32_le(char dst[4], uint32_t v) {
    dst[0] = static_cast<char>(v & 0xFFu);
    dst[1] = static_cast<char>((v >> 8) & 0xFFu);
    dst[2] = static_cast<char>((v >> 16) & 0xFFu);
    dst[3] = static_cast<char>((v >> 24) & 0xFFu);
}

uint32_t get_u32_le(const char src[4]) {
    return static_cast<uint32_t>(static_cast<unsigned char>(src[0])) |
           (static_cast<uint32_t>(static_cast<unsigned char>(src[1])) << 8) |
           (static_cast<uint32_t>(static_cast<unsigned char>(src[2])) << 16) |
           (static_cast<uint32_t>(static_cast<unsigned char>(src[3])) << 24);
}

} // anonymous namespace

ExternalEmbeddingProvider::ExternalEmbeddingProvider(std::string command,
                                                     uint32_t dim,
                                                     bool server_mode)
    : command_(std::move(command)), dim_(dim), server_mode_(server_mode) {
    if (command_.empty()) {
        throw std::runtime_error("ExternalEmbeddingProvider: empty command");
    }
    if (dim_ == 0) {
        throw std::runtime_error("ExternalEmbeddingProvider: dimension must be > 0");
    }
    // Auto-detect: a command carrying the `--server` token opts into the
    // persistent-protocol mode, so `--embed-cmd "... --server"` gets server
    // mode with no change at the call sites.
    if (!server_mode_ && command_.find("--server") != std::string::npos) {
        server_mode_ = true;
    }
}

ExternalEmbeddingProvider::~ExternalEmbeddingProvider() {
    stop_server();
}

bool ExternalEmbeddingProvider::embed(std::string_view text,
                                      std::span<float> out) {
    if (out.size() < dim_) return false;
    if (!server_mode_) return embed_oneshot(text, out);

    // Lazy start on first use.
    if (server_pid_ <= 0) {
        std::string err;
        if (!start_server(err)) {
            last_error_ = "ExternalEmbeddingProvider: failed to spawn server: " +
                          err;
            return false;
        }
    }

    if (server_exchange(text, out)) {
        last_error_.clear();
        ++count_;
        return true;
    }

    // The exchange failed: the server died mid-run (or violated the
    // protocol). Reap it, then allow exactly one restart + retry.
    drain_server_stderr();
    record_server_error(restarted_ ? "server died again after restart"
                                   : "server died or violated the protocol");
    reap_server();

    if (restarted_) {
        return false;
    }

    restarted_ = true;
    std::string err;
    if (!start_server(err)) {
        last_error_ = "ExternalEmbeddingProvider: server restart failed to spawn: " +
                      err;
        return false;
    }
    if (!server_exchange(text, out)) {
        drain_server_stderr();
        record_server_error("server died again after restart");
        reap_server();
        return false;
    }
    last_error_.clear();
    ++count_;
    return true;
}

bool ExternalEmbeddingProvider::embed_oneshot(std::string_view text,
                                              std::span<float> out) {
    // Sanitize input: replace newlines with spaces for line protocol
    std::string sanitized(text);
    for (char& c : sanitized) {
        if (c == '\n' || c == '\r') c = ' ';
    }

    // The text reaches the command through a temporary file, never the
    // shell. mkstemp gives a fresh name created exclusively (mode 0600):
    // a fixed or counter-based name collided between concurrent aprn
    // processes (one run removed or overwrote the other's input) and could
    // be pre-created by another user.
    std::string tmpl = (std::filesystem::temp_directory_path() / "aprn_embed_XXXXXX").string();
    const int tmp_fd = ::mkstemp(tmpl.data());
    if (tmp_fd < 0) return false;
    const std::filesystem::path tmp_path(tmpl);
    {
        sanitized += '\n';
        const char* p = sanitized.data();
        std::size_t left = sanitized.size();
        while (left > 0) {
            const ssize_t w = ::write(tmp_fd, p, left);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) {
                ::close(tmp_fd);
                std::filesystem::remove(tmp_path);
                return false;
            }
            p += w;
            left -= static_cast<std::size_t>(w);
        }
        ::close(tmp_fd);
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

bool ExternalEmbeddingProvider::server_exchange(std::string_view text,
                                                std::span<float> out) {
    drain_server_stderr();

    // Request: u32-LE byte length + raw text bytes (binary-safe; no
    // sanitization, no temp files). SIGPIPE is blocked around the write so a
    // dead server yields EPIPE instead of killing the process.
    char header[4];
    put_u32_le(header, static_cast<uint32_t>(text.size()));

    sigset_t block;
    sigset_t previous;
    sigemptyset(&block);
    sigaddset(&block, SIGPIPE);
    pthread_sigmask(SIG_BLOCK, &block, &previous);
    bool ok = write_fully(server_in_fd_, header, sizeof(header)) &&
              (text.empty() ||
               write_fully(server_in_fd_, text.data(), text.size()));
    pthread_sigmask(SIG_SETMASK, &previous, nullptr);

    if (!ok) return false;

    // Response: u32-LE byte length + exactly dim*4 bytes of float32-LE.
    char resp_header[4];
    if (!read_fully(server_out_fd_, resp_header, sizeof(resp_header))) {
        return false;
    }
    uint32_t payload_len = get_u32_le(resp_header);
    uint32_t expected = dim_ * 4u;
    if (payload_len != expected) {
        server_stderr_ += "protocol error: expected " +
                          std::to_string(expected) + " response bytes, got " +
                          std::to_string(payload_len) + "\n";
        return false;
    }

    std::string payload(expected, '\0');
    if (!read_fully(server_out_fd_, payload.data(), expected)) {
        return false;
    }
    std::memcpy(out.data(), payload.data(), expected);
    return true;
}

bool ExternalEmbeddingProvider::start_server(std::string& err) {
    if (server_pid_ > 0) return true;

    int in_pipe[2] = {-1, -1};
    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    auto cleanup = [&]() {
        for (int fd : {in_pipe[0], in_pipe[1], out_pipe[0], out_pipe[1],
                       err_pipe[0], err_pipe[1]}) {
            if (fd >= 0) ::close(fd);
        }
    };
    auto fail = [&](const char* what) {
        err = std::string(what) + ": " + std::strerror(errno);
        cleanup();
        return false;
    };

    if (::pipe(in_pipe) != 0) return fail("pipe");
    if (::pipe(out_pipe) != 0) return fail("pipe");
    if (::pipe(err_pipe) != 0) return fail("pipe");

    // Non-blocking stderr pipe so drain_server_stderr() can poll it.
    int err_flags = ::fcntl(err_pipe[0], F_GETFL, 0);
    if (err_flags >= 0) {
        ::fcntl(err_pipe[0], F_SETFL, err_flags | O_NONBLOCK);
    }

    pid_t pid = ::fork();
    if (pid < 0) return fail("fork");

    if (pid == 0) {
        // Child: rewire stdio onto the pipes and exec the shell command.
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        ::signal(SIGPIPE, SIG_IGN);
        ::execl("/bin/sh", "sh", "-c", command_.c_str(),
                static_cast<char*>(nullptr));
        ::_exit(127);  // exec failed — sh reports the reason on stderr
    }

    // Parent
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    server_pid_ = static_cast<int>(pid);
    server_in_fd_ = in_pipe[1];
    server_out_fd_ = out_pipe[0];
    server_err_fd_ = err_pipe[0];
    server_stderr_.clear();
    return true;
}

void ExternalEmbeddingProvider::stop_server() {
    if (server_pid_ <= 0) {
        reap_server();
        return;
    }

    // Ask the server to exit: closing its stdin delivers EOF.
    if (server_in_fd_ >= 0) {
        ::close(server_in_fd_);
        server_in_fd_ = -1;
    }

    // Bounded wait (~2 s) for a clean exit, then SIGKILL.
    bool exited = false;
    for (int i = 0; i < 200 && !exited; ++i) {
        pid_t r = ::waitpid(static_cast<pid_t>(server_pid_), nullptr, WNOHANG);
        if (r == static_cast<pid_t>(server_pid_) || r < 0) {
            exited = true;
        } else {
            struct timespec ts {0, 10 * 1000 * 1000};  // 10 ms
            ::nanosleep(&ts, nullptr);
        }
    }
    if (!exited) {
        ::kill(static_cast<pid_t>(server_pid_), SIGKILL);
        ::waitpid(static_cast<pid_t>(server_pid_), nullptr, 0);
    }

    drain_server_stderr();
    if (server_out_fd_ >= 0) ::close(server_out_fd_);
    if (server_err_fd_ >= 0) ::close(server_err_fd_);
    server_pid_ = -1;
    server_out_fd_ = -1;
    server_err_fd_ = -1;
}

void ExternalEmbeddingProvider::reap_server() {
    if (server_pid_ > 0) {
        ::kill(static_cast<pid_t>(server_pid_), SIGKILL);
        int status = 0;
        ::waitpid(static_cast<pid_t>(server_pid_), &status, 0);
    }
    if (server_in_fd_ >= 0) ::close(server_in_fd_);
    if (server_out_fd_ >= 0) ::close(server_out_fd_);
    if (server_err_fd_ >= 0) ::close(server_err_fd_);
    server_pid_ = -1;
    server_in_fd_ = -1;
    server_out_fd_ = -1;
    server_err_fd_ = -1;
}

void ExternalEmbeddingProvider::drain_server_stderr() {
    if (server_err_fd_ < 0) return;

    struct pollfd pfd {server_err_fd_, POLLIN, 0};
    if (::poll(&pfd, 1, 0) <= 0 || (pfd.revents & POLLIN) == 0) return;

    constexpr std::size_t kKeepBytes = 4096;
    char buf[512];
    for (;;) {
        auto r = ::read(server_err_fd_, buf, sizeof(buf));
        if (r > 0) {
            server_stderr_.append(buf, static_cast<std::size_t>(r));
            if (server_stderr_.size() > kKeepBytes * 2) {
                server_stderr_.erase(0, server_stderr_.size() - kKeepBytes);
            }
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            break;  // EAGAIN (non-blocking) or EOF
        }
    }
}

void ExternalEmbeddingProvider::record_server_error(const char* phase) {
    std::string msg = "ExternalEmbeddingProvider: ";
    msg += phase;
    if (server_pid_ > 0) {
        msg += " (pid " + std::to_string(server_pid_) + ")";
    }
    if (!server_stderr_.empty()) {
        msg += "; server stderr: " + server_stderr_;
    }
    last_error_ = std::move(msg);
}

// ============================================================================
// DocumentChunker
// ============================================================================

DocumentChunker::DocumentChunker(const ChunkConfig& config)
    : config_(config) {}


std::vector<TextChunk> DocumentChunker::chunk(
    std::string_view text, uint32_t source_index) const {

    // Spec v1.1 ING-02 / T07: chunks are byte ranges [char_offset,
    // char_offset + text.size()) of the input that (1) begin and end on
    // cluster boundaries, so every chunk is valid UTF-8 when the input
    // is and no character is split; (2) cover the whole input, with
    // consecutive chunks overlapping or touching; (3) start strictly
    // later than the previous chunk. Ends prefer the last ASCII
    // whitespace after min_chunk_len; a single cluster longer than
    // chunk_size is kept whole. min_chunk_len only guides that choice:
    // no chunk is ever dropped, so no text is lost.
    std::vector<TextChunk> chunks;

    if (text.empty() || config_.chunk_size == 0) return chunks;

    const std::size_t n = text.size();
    std::size_t offset = 0;
    uint32_t chunk_idx = 0;

    while (offset < n) {
        std::size_t end = std::min(n, offset + config_.chunk_size);
        if (end < n) {
            // Prefer a whitespace break past the minimum length.
            std::size_t ws = end;
            while (ws > offset + config_.min_chunk_len &&
                   !std::isspace(static_cast<unsigned char>(text[ws]))) {
                --ws;
            }
            if (ws > offset + config_.min_chunk_len) {
                end = ws;
            } else {
                while (end > offset && !grapheme_boundary(text, end)) --end;
                if (end == offset) {
                    // One cluster longer than chunk_size: keep it whole.
                    end = std::min(n, offset + config_.chunk_size);
                    while (end < n && !grapheme_boundary(text, end)) ++end;
                }
            }
        }

        chunks.push_back(TextChunk{
            .text = std::string(text.substr(offset, end - offset)),
            .source_index = source_index,
            .chunk_index = chunk_idx++,
            .char_offset = offset,
        });

        if (end >= n) break;
        const std::size_t len = end - offset;
        std::size_t next = offset + (len > config_.chunk_overlap ? len - config_.chunk_overlap : len);
        while (next < end && !grapheme_boundary(text, next)) ++next;
        if (next <= offset) next = end;  // strictly advance
        offset = next;
    }

    return chunks;
}

// ============================================================================
// File format detection and reading
// ============================================================================

std::string_view input_format_name(InputFormat format) noexcept {
    switch (format) {
        case InputFormat::PlainText: return "plain";
        case InputFormat::CSV:       return "csv";
        case InputFormat::JSONL:     return "jsonl";
        case InputFormat::Markdown:  return "markdown";
        case InputFormat::HTML:      return "html";
        case InputFormat::JSON:      return "json";
        case InputFormat::PDF:       return "pdf";
    }
    return "plain";
}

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
    if (ext == ".pdf") return InputFormat::PDF;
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

/// Wrap a string in single quotes for safe use inside a POSIX shell command
/// (embedded single quotes are escaped via the '"'"' idiom).
std::string shell_single_quote(std::string_view s) {
    std::string quoted;
    quoted.reserve(s.size() + 2);
    quoted += '\'';
    for (char c : s) {
        if (c == '\'') quoted += "'\\''";
        else quoted += c;
    }
    quoted += '\'';
    return quoted;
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
    std::istringstream stream{std::string(input)};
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

/// Recursive-descent JSON scanner. Walks objects and arrays and records the
/// unescaped string values found under any of a set of text-like keys, at
/// any nesting depth. Hand-rolled to avoid an external JSON dependency;
/// malformed input stops the scan at the point of failure (keeping the
/// values found so far).
class JsonScanner {
public:
    JsonScanner(std::string_view json,
                const std::vector<std::string>& keys,
                std::vector<std::pair<std::string, std::string>>& out)
        : json_(json), keys_(keys), out_(out) {}

    void run() { parse_value(std::string_view{}); }

private:
    static constexpr std::size_t kMaxDepth = 128;

    [[nodiscard]] bool is_text_key(std::string_view key) const {
        for (const auto& k : keys_) {
            if (key == k) return true;
        }
        return false;
    }

    void skip_ws() noexcept {
        while (pos_ < json_.size() &&
               std::isspace(static_cast<unsigned char>(json_[pos_]))) {
            ++pos_;
        }
    }

    /// Scan the JSON string at pos_ (which points at the opening quote),
    /// appending the unescaped value to `value`.
    /// @returns true on success (pos_ advanced past the closing quote).
    bool scan_string(std::string& value) {
        ++pos_;  // consume opening '"'
        while (pos_ < json_.size()) {
            char c = json_[pos_];
            if (c == '"') { ++pos_; return true; }
            if (c != '\\') { value += c; ++pos_; continue; }
            ++pos_;
            if (pos_ >= json_.size()) return false;
            switch (json_[pos_]) {
                case '"':  value += '"';  ++pos_; break;
                case '\\': value += '\\'; ++pos_; break;
                case '/':  value += '/';  ++pos_; break;
                case 'b':  value += '\b'; ++pos_; break;
                case 'f':  value += '\f'; ++pos_; break;
                case 'n':  value += '\n'; ++pos_; break;
                case 'r':  value += '\r'; ++pos_; break;
                case 't':  value += '\t'; ++pos_; break;
                case 'u':  if (!scan_unicode_escape(value)) return false; break;
                default:   value += json_[pos_]; ++pos_; break;
            }
        }
        return false;  // unterminated string
    }

    /// Decode a \uXXXX escape (pos_ points at 'u'), combining a surrogate
    /// pair when present, and append the UTF-8 encoding of the code point.
    bool scan_unicode_escape(std::string& value) {
        uint32_t cp = 0;
        if (!read_hex4(pos_ + 1, cp)) return false;
        pos_ += 5;  // consume "\uXXXX"
        // High surrogate followed by a low surrogate?
        if (cp >= 0xD800 && cp <= 0xDBFF &&
            pos_ + 1 < json_.size() && json_[pos_] == '\\' &&
            json_[pos_ + 1] == 'u') {
            uint32_t lo = 0;
            if (read_hex4(pos_ + 2, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                pos_ += 6;  // consume the low-surrogate escape
            }
        }
        append_utf8(value, cp);
        return true;
    }

    /// Read four hex digits at `at` (bounds-checked).
    [[nodiscard]] bool read_hex4(std::size_t at, uint32_t& cp) const {
        if (at + 4 > json_.size()) return false;
        cp = 0;
        for (std::size_t i = 0; i < 4; ++i) {
            char h = json_[at + i];
            cp <<= 4;
            if (h >= '0' && h <= '9')      cp |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
            else return false;
        }
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    /// Parse a JSON value. String values found under a text-like key are
    /// recorded; containers recurse, scalars are skipped.
    void parse_value(std::string_view key) {
        skip_ws();
        if (pos_ >= json_.size()) return;
        switch (json_[pos_]) {
            case '{':
                parse_object();
                break;
            case '[':
                parse_array(key);
                break;
            case '"': {
                std::string value;
                if (scan_string(value) && !value.empty() && is_text_key(key)) {
                    out_.emplace_back(key, std::move(value));
                }
                break;
            }
            default:
                // number / true / false / null — skip to the next delimiter
                while (pos_ < json_.size() && json_[pos_] != ',' &&
                       json_[pos_] != '}' && json_[pos_] != ']' &&
                       !std::isspace(static_cast<unsigned char>(json_[pos_]))) {
                    ++pos_;
                }
                break;
        }
    }

    void parse_object() {
        if (depth_ >= kMaxDepth) return;
        ++depth_;
        ++pos_;  // consume '{'
        skip_ws();
        while (pos_ < json_.size() && json_[pos_] != '}') {
            skip_ws();
            if (pos_ >= json_.size() || json_[pos_] != '"') break;
            std::string key;
            if (!scan_string(key)) break;
            skip_ws();
            if (pos_ >= json_.size() || json_[pos_] != ':') break;
            ++pos_;
            parse_value(key);
            skip_ws();
            if (pos_ < json_.size() && json_[pos_] == ',') {
                ++pos_;
                continue;
            }
            break;
        }
        if (pos_ < json_.size() && json_[pos_] == '}') ++pos_;
        --depth_;
    }

    void parse_array(std::string_view key) {
        if (depth_ >= kMaxDepth) return;
        ++depth_;
        ++pos_;  // consume '['
        skip_ws();
        while (pos_ < json_.size() && json_[pos_] != ']') {
            // Elements inherit the containing key, so strings inside an
            // array under a text-like key are captured too.
            parse_value(key);
            skip_ws();
            if (pos_ < json_.size() && json_[pos_] == ',') {
                ++pos_;
                continue;
            }
            break;
        }
        if (pos_ < json_.size() && json_[pos_] == ']') ++pos_;
        --depth_;
    }

    std::string_view json_;
    const std::vector<std::string>& keys_;
    std::vector<std::pair<std::string, std::string>>& out_;
    std::size_t pos_ = 0;
    std::size_t depth_ = 0;
};

/// Extract string values from a JSON structure (simple recursive descent).
/// Finds all string values associated with common text keys
/// ("text", "content", "body", "description", "title", "message"),
/// at any nesting depth.
void extract_json_strings(std::string_view json,
                          std::vector<std::string>& out,
                          const std::string& text_col) {
    static const std::vector<std::string> text_keys = {
        "text", "content", "body", "description", "title", "message"
    };

    // Keys to match; text_col is always matched and comes first.
    std::vector<std::string> search_keys;
    search_keys.push_back(text_col);
    for (const auto& k : text_keys) {
        if (k != text_col) search_keys.push_back(k);
    }

    // Structure-aware walk: captures text-like string values at any depth.
    std::vector<std::pair<std::string, std::string>> found;
    JsonScanner scanner{json, search_keys, found};
    scanner.run();

    std::stable_partition(found.begin(), found.end(),
                          [&text_col](const auto& kv) { return kv.first == text_col; });
    for (auto& kv : found) {
        out.push_back(std::move(kv.second));
    }
}

/// Legacy JSONL text extraction (T2-07: factored out of read_documents so the
/// structured reader can fall back to exactly the old behavior). Searches the
/// `"text_col"` substring anywhere in the line and hand-decodes the string
/// value that follows. Returns std::nullopt when nothing usable is found
/// (mirroring the historical skip semantics, including empty values).
std::optional<std::string>
extract_jsonl_text_field(std::string_view line, const std::string& text_col) {
    std::string search_key = "\"" + text_col + "\"";
    auto key_pos = line.find(search_key);
    if (key_pos == std::string::npos) return std::nullopt;

    auto colon_pos = line.find(':', key_pos + search_key.size());
    if (colon_pos == std::string::npos) return std::nullopt;

    // Find the value start (skip whitespace)
    auto val_start = colon_pos + 1;
    while (val_start < line.size() &&
           std::isspace(static_cast<unsigned char>(line[val_start]))) {
        ++val_start;
    }

    if (val_start >= line.size() || line[val_start] != '"') {
        return std::nullopt;
    }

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

    if (value.empty()) return std::nullopt;
    return value;
}

/// True for JSON values usable as auto-detected metadata (T2-07): strings,
/// numbers and booleans. Containers and nulls are left out of auto mode
/// (an explicit mapping may still name them).
bool is_json_scalar(const confy::Value& v) {
    return v.is_string() || v.is_number() || v.is_boolean();
}

/// Parse a JSON value as a float array (T2-07). Returns an empty vector
/// when the value is not an array of finite numbers.
std::vector<float> parse_json_float_array(const confy::Value& v) {
    std::vector<float> out;
    if (!v.is_array()) return out;
    out.reserve(v.size());
    for (const auto& e : v) {
        if (!e.is_number()) {
            out.clear();
            return out;
        }
        const double d = e.get<double>();
        if (!std::isfinite(d)) {
            out.clear();
            return out;
        }
        out.push_back(static_cast<float>(d));
    }
    return out;
}

/// Parse a CSV cell as a float array (T2-07 vector-column detection).
/// Accepted forms: bracketed `[a, b, c]`, or at least two bare numbers
/// separated by `;`/`,`/whitespace. A bare single number is a scalar, not a
/// vector, so plain numeric columns ("year") are never misdetected.
std::optional<std::vector<float>>
parse_float_array_cell(std::string_view cell) {
    auto t = trim(cell);
    if (t.empty()) return std::nullopt;

    bool bracketed = false;
    if (t.front() == '[' && t.back() == ']' && t.size() >= 2) {
        bracketed = true;
        t = trim(t.substr(1, t.size() - 2));
        if (t.empty()) return std::nullopt;
    }

    auto is_sep = [](char c) {
        return c == ',' || c == ';' ||
               std::isspace(static_cast<unsigned char>(c)) != 0;
    };

    std::vector<float> values;
    std::size_t i = 0;
    while (i < t.size()) {
        while (i < t.size() && is_sep(t[i])) ++i;
        if (i >= t.size()) break;
        std::size_t j = i;
        while (j < t.size() && !is_sep(t[j])) ++j;

        const std::string token(t.substr(i, j - i));
        char* end = nullptr;
        errno = 0;
        const double d = std::strtod(token.c_str(), &end);
        if (end == nullptr || end != token.c_str() + token.size() ||
            !std::isfinite(d)) {
            return std::nullopt;
        }
        values.push_back(static_cast<float>(d));
        i = j;
    }

    if (values.empty()) return std::nullopt;
    if (!bracketed && values.size() < 2) return std::nullopt;
    return values;
}

/// Convert a CSV metadata cell to a JSON value (T2-07): integer-looking
/// cells become integers, other fully-parsed numerics become floats, and
/// everything else stays a string. Empty cells yield std::nullopt (the
/// field is skipped for that row, mirroring absent JSONL keys).
std::optional<confy::Value> csv_cell_value(std::string_view cell) {
    auto t = trim(cell);
    if (t.empty()) return std::nullopt;

    std::size_t digits_start = (t.front() == '-' || t.front() == '+') ? 1 : 0;
    bool int_like = digits_start < t.size();
    for (std::size_t i = digits_start; int_like && i < t.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(t[i]))) int_like = false;
    }
    if (int_like) {
        try {
            return confy::Value(std::stoll(std::string(t)));
        } catch (const std::exception&) {
            // out of int64 range — fall through to the float parse
        }
    }

    const std::string s(t);
    char* end = nullptr;
    errno = 0;
    const double d = std::strtod(s.c_str(), &end);
    if (end != nullptr && end == s.c_str() + s.size() && std::isfinite(d)) {
        return confy::Value(d);
    }
    return confy::Value(s);
}

/// The embedding column name that applies for a given mapping: an explicit
/// mapping is honored verbatim; the auto convention looks for the field
/// literally named "embedding".
std::string effective_embedding_column(const FieldMapping& mapping) {
    return mapping.from_mapping_file ? mapping.embedding_column
                                    : std::string("embedding");
}

/// Append one record-shaped JSON object as a StructuredDocument (T2-07).
/// Returns false when the object has no usable top-level text string under
/// the mapping's text column — the caller then falls back to the legacy
/// text-only extraction for this record.
bool append_record_from_json_object(const confy::Value& obj,
                                   const FieldMapping& mapping,
                                   std::vector<StructuredDocument>& out) {
    if (!obj.is_object() || !obj.contains(mapping.text_column)) {
        return false;
    }
    const auto& text_value = obj.at(mapping.text_column);
    if (!text_value.is_string()) return false;
    auto text = text_value.get<std::string>();
    if (text.empty()) return false;

    StructuredDocument doc;
    doc.text = std::move(text);

    const std::string embed_col = effective_embedding_column(mapping);
    if (!embed_col.empty() && obj.contains(embed_col)) {
        doc.embedding = parse_json_float_array(obj.at(embed_col));
    }

    confy::Value meta = confy::Value::object();
    if (mapping.from_mapping_file) {
        for (const auto& name : mapping.metadata_columns) {
            if (obj.contains(name)) {
                meta[name] = obj.at(name);
            }
        }
    } else {
        for (auto it = obj.begin(); it != obj.end(); ++it) {
            if (it.key() == mapping.text_column || it.key() == embed_col) {
                continue;
            }
            if (is_json_scalar(it.value())) {
                meta[it.key()] = it.value();
            }
        }
    }
    if (!meta.empty()) {
        doc.metadata_json = meta.dump();
    }

    out.push_back(std::move(doc));
    return true;
}

/// Process one JSONL line: the structured record path when the line is an
/// object with a top-level text column, else the legacy per-line text
/// extraction (text only, any depth).
/// True when the line yielded a document; false when it was rejected.
bool append_jsonl_line(std::string_view line,
                       const FieldMapping& mapping,
                       std::vector<StructuredDocument>& out) {
    confy::Value obj;
    try {
        obj = confy::Value::parse(line);
    } catch (const std::exception&) {
        obj = confy::Value();
    }
    if (append_record_from_json_object(obj, mapping, out)) {
        return true;
    }
    if (auto text = extract_jsonl_text_field(line, mapping.text_column)) {
        StructuredDocument doc;
        doc.text = std::move(*text);
        out.push_back(std::move(doc));
        return true;
    }
    return false;
}

/// Extensions recognized as ingestable inputs by directory scanning (T2-08).
bool is_known_input_extension(std::string_view ext) {
    static constexpr std::array<std::string_view, 11> kKnown = {
        ".txt", ".csv", ".tsv", ".jsonl", ".ndjson", ".md", ".markdown",
        ".html", ".htm", ".json", ".pdf",
    };
    for (const auto& k : kKnown) {
        if (ext == k) return true;
    }
    return false;
}

/// Normalize an --ext-style extension token: lowercase, with a leading dot.
std::string normalize_extension(std::string ext) {
    std::transform(ext.begin(), ext.end(), ext.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (!ext.empty() && ext.front() != '.') ext.insert(ext.begin(), '.');
    return ext;
}

} // anonymous namespace

std::optional<std::vector<float>> csv_float_array(std::string_view cell) {
    return parse_float_array_cell(cell);
}

// T2-06: narrow public wrapper exposing the file-local CSV parser
// above to the schema discoverer (and anyone else needing row-level
// CSV access without the full read_documents pipeline).
std::vector<std::string> parse_csv_row(std::string_view line) {
    return parse_csv_line(line);
}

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

            // Simple JSON "text" field extraction (avoids full JSON parser
            // dependency); same semantics as extract_jsonl_text_field.
            if (auto text = extract_jsonl_text_field(line, text_col)) {
                docs.push_back(std::move(*text));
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

    if (format == InputFormat::PDF) {
        // Text extraction delegates to poppler's pdftotext (subprocess)
        // to avoid pulling in a PDF library dependency.
        in.close();
        std::string cmd = "pdftotext -layout " +
                          shell_single_quote(path.string()) +
                          " - 2>/dev/null";
        FILE* pipe = popen(cmd.c_str(), "r");
        if (!pipe) {
            return std::unexpected("PDF extraction requires pdftotext (poppler-utils)");
        }
        std::string content;
        char buf[4096];
        std::size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) {
            content.append(buf, n);
        }
        int status = pclose(pipe);
        if (status != 0) {
            return std::unexpected("PDF extraction requires pdftotext (poppler-utils)");
        }
        if (!content.empty()) {
            docs.push_back(std::move(content));
        }
        return docs;
    }

    return std::unexpected("Unsupported file format");
}

// ============================================================================
// Structured Field Mapping (T2-07)
// ============================================================================

std::expected<FieldMapping, std::string>
load_field_mapping(const std::filesystem::path& path) {
    FieldMapping mapping;
    mapping.from_mapping_file = true;

    try {
        confy::LoadOptions opts;
        opts.file_path = path.string();
        opts.prefix = std::nullopt;      // no environment loading
        opts.load_dotenv_file = false;
        confy::Config cfg = confy::Config::load(opts);

        // Absent keys/sections keep the defaults (tolerant contract);
        // wrong-typed values surface as errors.
        mapping.text_column =
            cfg.get<std::string>("mapping.text_column", "text");
        mapping.embedding_column =
            cfg.get<std::string>("mapping.embedding_column", "");
        mapping.primary_key =
            cfg.get<std::string>("mapping.primary_key", "");

        if (auto cols = cfg.get_optional("mapping.metadata_columns")) {
            if (!cols->is_array()) {
                return std::unexpected(
                    "mapping.metadata_columns must be an array of strings");
            }
            for (const auto& c : *cols) {
                if (!c.is_string()) {
                    return std::unexpected(
                        "mapping.metadata_columns entries must be strings");
                }
                mapping.metadata_columns.push_back(c.get<std::string>());
            }
        }

        if (auto cats = cfg.get_optional("mapping.categorical_columns")) {
            if (!cats->is_array()) {
                return std::unexpected(
                    "mapping.categorical_columns must be an array of strings");
            }
            for (const auto& c : *cats) {
                if (!c.is_string()) {
                    return std::unexpected(
                        "mapping.categorical_columns entries must be strings");
                }
                mapping.categorical_columns.push_back(c.get<std::string>());
            }
        }

        return mapping;
    } catch (const std::exception& e) {
        return std::unexpected("Cannot load mapping file " + path.string() +
                               ": " + e.what());
    }
}

// ============================================================================
// Structured Readers (T2-07)
// ============================================================================

namespace {

/// Mark docs[first..] as read from one input record (ID-02 locator).
void tag_records(std::vector<StructuredDocument>& docs, std::size_t first, const std::string& key,
                 std::string_view bytes) {
    if (first >= docs.size()) return;
    const std::string digest = core::to_hex(core::Sha256::of(bytes));
    for (std::size_t i = first; i < docs.size(); ++i) {
        docs[i].source_record = key;
        docs[i].record_sha256 = digest;
    }
}

}  // namespace

std::expected<std::vector<SourceRecord>, std::string>
source_records(const std::filesystem::path& path, InputFormat format) {
    std::vector<SourceRecord> out;
    const auto add = [&out](std::string key, std::string_view bytes) {
        out.push_back({std::move(key), core::to_hex(core::Sha256::of(bytes))});
    };
    if (format != InputFormat::JSONL && format != InputFormat::CSV && format != InputFormat::JSON) {
        return out;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::unexpected("Cannot open file: " + path.string());
    if (format == InputFormat::JSONL) {
        std::string line;
        uint64_t n = 0;
        while (std::getline(in, line)) {
            ++n;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.find_first_not_of(" \t") == std::string::npos) continue;
            add("line " + std::to_string(n), line);
        }
        return out;
    }
    if (format == InputFormat::CSV) {
        std::string header;
        if (!std::getline(in, header)) return out;
        std::string line;
        uint64_t n = 1;
        while (std::getline(in, line)) {
            ++n;
            if (line.empty()) continue;
            add("line " + std::to_string(n), header + "\n" + line);
        }
        return out;
    }
    const std::string content{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    if (content.empty()) return out;
    confy::Value root;
    try {
        root = confy::Value::parse(content);
    } catch (const std::exception&) {
        add("document", content);
        return out;
    }
    if (root.is_array()) {
        std::size_t i = 0;
        for (const auto& elem : root) add("element " + std::to_string(i++), elem.dump());
    } else if (root.is_object()) {
        add("record", root.dump());
    } else {
        add("document", content);
    }
    return out;
}

namespace {

std::expected<std::vector<StructuredDocument>, std::string>
read_structured_documents_unlabeled(const std::filesystem::path& path,
                         InputFormat format,
                         const FieldMapping& mapping,
                         std::vector<IngestRejection>* rejected) {
    std::vector<StructuredDocument> docs;

    // Legacy fallback for a JSON record with no usable text column: run the
    // historical any-depth string scan over the record's JSON text (text only).
    auto append_legacy_json = [&docs, &mapping](const std::string& json_text) {
        std::vector<std::string> plain;
        extract_json_strings(json_text, plain, mapping.text_column);
        for (auto& t : plain) {
            docs.push_back({std::move(t), {}, {}});
        }
    };

    if (format == InputFormat::JSONL) {
        std::ifstream in(path);
        if (!in) {
            return std::unexpected("Cannot open file: " + path.string());
        }
        std::string line;
        uint64_t line_no = 0;
        const std::string reason =
            "not a JSON record with a text field (\"" + mapping.text_column + "\")";
        while (std::getline(in, line)) {
            ++line_no;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.find_first_not_of(" \t") == std::string::npos) continue;
            const std::size_t first = docs.size();
            if (append_jsonl_line(line, mapping, docs)) {
                tag_records(docs, first, "line " + std::to_string(line_no), line);
                continue;
            }
            // ING-01: a row that yields no document is a rejection.
            if (rejected == nullptr) {
                return std::unexpected(
                    path.string() + " line " + std::to_string(line_no) + ": " + reason +
                    "; nothing was ingested (all or nothing; partial mode ingests the rest "
                    "and records the rejection)");
            }
            rejected->push_back(IngestRejection{path.string(), "line " + std::to_string(line_no),
                                                "read", reason});
        }
        return docs;
    }

    if (format == InputFormat::JSON) {
        std::ifstream in(path);
        if (!in) {
            return std::unexpected("Cannot open file: " + path.string());
        }
        std::string content{std::istreambuf_iterator<char>(in),
                            std::istreambuf_iterator<char>()};
        if (content.empty()) {
            return docs;
        }

        confy::Value root;
        bool parsed = true;
        try {
            root = confy::Value::parse(content);
        } catch (const std::exception&) {
            parsed = false;
        }

        if (parsed && root.is_array()) {
            std::size_t element = 0;
            for (const auto& elem : root) {
                const std::size_t first = docs.size();
                const std::string dumped = elem.dump();
                if (!append_record_from_json_object(elem, mapping, docs)) {
                    append_legacy_json(dumped);
                }
                tag_records(docs, first, "element " + std::to_string(element++), dumped);
            }
        } else if (parsed && root.is_object()) {
            if (!append_record_from_json_object(root, mapping, docs)) {
                append_legacy_json(content);
            }
            tag_records(docs, 0, "record", root.dump());
        } else {
            append_legacy_json(content);
            tag_records(docs, 0, "document", content);
        }
        return docs;
    }

    if (format == InputFormat::CSV) {
        std::ifstream in(path);
        if (!in) {
            return std::unexpected("Cannot open file: " + path.string());
        }
        std::string line;
        if (!std::getline(in, line)) {
            return std::unexpected("Empty CSV file");
        }
        auto headers = parse_csv_line(line);

        auto find_col = [&headers](const std::string& name) -> int {
            for (int i = 0; i < static_cast<int>(headers.size()); ++i) {
                if (trim(headers[static_cast<std::size_t>(i)]) == name) {
                    return i;
                }
            }
            return -1;
        };

        // Text column: an explicit mapping must name an existing column;
        // the auto convention falls back to the first column.
        int text_idx = find_col(mapping.text_column);
        if (text_idx < 0) {
            if (mapping.from_mapping_file) {
                return std::unexpected(
                    "CSV has no column named '" + mapping.text_column + "'");
            }
            text_idx = 0;
        }

        // Embedding column: an explicit mapping must name an existing column
        // ("" disables vectors); auto detection probes the first data row.
        int embed_idx = -1;
        if (mapping.from_mapping_file) {
            if (!mapping.embedding_column.empty()) {
                embed_idx = find_col(mapping.embedding_column);
                if (embed_idx < 0) {
                    return std::unexpected(
                        "CSV has no column named '" +
                        mapping.embedding_column + "'");
                }
            }
        }

        // Metadata columns only appear with an explicit mapping.
        std::vector<int> meta_idx;
        for (const auto& name : mapping.metadata_columns) {
            int idx = find_col(name);
            if (idx < 0) {
                return std::unexpected(
                    "CSV has no column named '" + name + "'");
            }
            meta_idx.push_back(idx);
        }

        // First non-empty data row (also used by auto vector detection).
        const std::string header_line = line;
        uint64_t csv_line_no = 1;  // the header
        std::string first_row;
        bool have_row = false;
        while (std::getline(in, first_row)) {
            ++csv_line_no;
            if (!first_row.empty()) {
                have_row = true;
                break;
            }
        }
        if (have_row && !mapping.from_mapping_file) {
            auto fields0 = parse_csv_line(first_row);
            for (int i = 0; i < static_cast<int>(headers.size()); ++i) {
                if (i == text_idx || i >= static_cast<int>(fields0.size())) {
                    continue;
                }
                if (parse_float_array_cell(
                        fields0[static_cast<std::size_t>(i)])) {
                    embed_idx = i;
                    break;
                }
            }
        }

        // A row whose metadata cannot be stored is a rejection (ING-01),
        // as a JSONL line that is not a record is: nothing is ingested, or
        // in partial mode the row is recorded and skipped. Returns the
        // reason, or nothing when the row was taken or holds no text.
        auto append_row = [&](std::string_view row) -> std::optional<std::string> {
            auto fields = parse_csv_line(row);
            if (text_idx < 0 || text_idx >= static_cast<int>(fields.size())) {
                return std::nullopt;
            }
            auto& text = fields[static_cast<std::size_t>(text_idx)];
            if (text.empty()) return std::nullopt;

            StructuredDocument doc;
            doc.text = text;

            if (embed_idx >= 0 &&
                embed_idx < static_cast<int>(fields.size())) {
                // A non-parsing cell means no vector for this row; the
                // provider fills it.
                if (auto v = parse_float_array_cell(
                        fields[static_cast<std::size_t>(embed_idx)])) {
                    doc.embedding = std::move(*v);
                }
            }

            confy::Value meta = confy::Value::object();
            for (std::size_t k = 0; k < meta_idx.size(); ++k) {
                const int idx = meta_idx[k];
                if (idx < 0 || idx >= static_cast<int>(fields.size())) {
                    continue;
                }
                if (auto v = csv_cell_value(
                        fields[static_cast<std::size_t>(idx)])) {
                    meta[mapping.metadata_columns[k]] = *v;
                }
            }
            if (!meta.empty()) {
                // Metadata is stored as JSON text, which must be UTF-8: a
                // cell with other bytes used to abort the whole process.
                try {
                    doc.metadata_json = meta.dump();
                } catch (const std::exception&) {
                    return std::string("a metadata cell is not valid UTF-8");
                }
            }

            const std::size_t first = docs.size();
            docs.push_back(std::move(doc));
            tag_records(docs, first, "line " + std::to_string(csv_line_no), header_line + "\n" + std::string(row));
            return std::nullopt;
        };

        const auto take = [&](std::string_view row) -> std::optional<std::string> {
            const auto why = append_row(row);
            if (!why) return std::nullopt;
            if (rejected == nullptr) {
                return path.string() + " line " + std::to_string(csv_line_no) + ": " + *why +
                       "; nothing was ingested (all or nothing; partial mode ingests the rest "
                       "and records the rejection)";
            }
            rejected->push_back(IngestRejection{path.string(), "line " + std::to_string(csv_line_no),
                                                "read", *why});
            return std::nullopt;
        };

        if (have_row) {
            if (auto failed = take(first_row)) return std::unexpected(*failed);
            std::string line;
            while (std::getline(in, line)) {
                ++csv_line_no;
                if (line.empty()) continue;
                if (auto failed = take(line)) return std::unexpected(*failed);
            }
        }
        return docs;
    }

    // Text-only formats (PlainText, Markdown, HTML, PDF) delegate to the
    // legacy reader.
    auto plain = read_documents(path, format, mapping.text_column);
    if (!plain) {
        return std::unexpected(plain.error());
    }
    docs.reserve(plain->size());
    for (auto& t : *plain) {
        docs.push_back({std::move(t), {}, {}});
    }
    return docs;
}

} // namespace

std::expected<std::vector<StructuredDocument>, std::string>
read_structured_documents(const std::filesystem::path& path,
                         InputFormat format,
                         const FieldMapping& mapping,
                         std::vector<IngestRejection>* rejected) {
    auto docs = read_structured_documents_unlabeled(path, format, mapping, rejected);
    if (docs) {
        const std::string label = path.string();
        const std::string fmt(input_format_name(format));
        for (auto& d : *docs) {
            d.source_label = label;
            d.source_format = fmt;
        }
    }
    return docs;
}

std::expected<std::vector<StructuredDocument>, std::string>
read_documents_stream(std::istream& in, const FieldMapping& mapping) {
    std::string content{std::istreambuf_iterator<char>(in),
                        std::istreambuf_iterator<char>()};

    std::size_t start = 0;
    while (start < content.size() &&
           std::isspace(static_cast<unsigned char>(content[start]))) {
        ++start;
    }
    if (start == content.size()) {
        return std::unexpected("Empty input stream");
    }

    std::vector<StructuredDocument> docs;

    // Sniff: a first non-blank line starting with '{' means JSONL records;
    // anything else is one PlainText document (the whole stream).
    if (content[start] == '{') {
        std::size_t pos = 0;
        while (pos < content.size()) {
            const std::size_t nl = content.find('\n', pos);
            const std::size_t end =
                nl == std::string::npos ? content.size() : nl;
            std::string_view line(content.data() + pos, end - pos);
            if (!line.empty()) {
                append_jsonl_line(line, mapping, docs);
            }
            pos = nl == std::string::npos ? content.size() : nl + 1;
        }
    } else {
        docs.push_back({std::move(content), {}, {}});
    }
    return docs;
}

// ============================================================================
// Input Collection (T2-08 directory ingestion)
// ============================================================================

std::expected<std::vector<std::filesystem::path>, std::string>
collect_input_files(const std::filesystem::path& dir,
                    const std::vector<std::string>& extensions) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        return std::unexpected("Not a directory: " + dir.string());
    }

    std::vector<std::string> wanted;
    wanted.reserve(extensions.size());
    for (const auto& e : extensions) {
        auto norm = normalize_extension(e);
        if (!norm.empty()) {
            wanted.push_back(std::move(norm));
        }
    }

    std::vector<std::filesystem::path> files;
    std::filesystem::recursive_directory_iterator it(dir, ec);
    if (ec) {
        return std::unexpected("Cannot scan directory: " + dir.string() +
                               ": " + ec.message());
    }
    const std::filesystem::recursive_directory_iterator end;
    for (; it != end; it.increment(ec)) {
        if (ec) {
            break;
        }
        const std::filesystem::path p = it->path();
        const std::string name = p.filename().string();
        if (!name.empty() && name.front() == '.') {
            // Hidden entry: never ingest, do not descend.
            it.disable_recursion_pending();
            continue;
        }
        if (!it->is_regular_file(ec)) {
            continue;
        }
        std::string ext = p.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                        [](unsigned char c) {
                            return static_cast<char>(std::tolower(c));
                        });
        const bool match =
            wanted.empty()
                ? is_known_input_extension(ext)
                : std::find(wanted.begin(), wanted.end(), ext) !=
                      wanted.end();
        if (match) {
            files.push_back(p);
        }
    }

    std::sort(files.begin(), files.end());
    if (files.empty()) {
        return std::unexpected("No ingestable files found under: " +
                               dir.string());
    }
    return files;
}

// ============================================================================
// MetadataRef persistence (T2-07)
// ============================================================================

std::optional<ComponentTypeId>
ensure_metadata_component(core::HyperArena& arena)
{
    if (auto found = arena.components().find(kMetadataComponentName)) {
        return found;
    }
    if (arena.read_only()) {
        return std::nullopt;
    }
    return arena.components().register_component<components::MetadataRef>(
        kMetadataComponentName);
}

namespace {

// Thread cap for the pipeline's parallel stages, mirroring the
// CannistraciHebb work-stealing convention.
constexpr uint32_t kMaxIngestThreads = 16;

/// Clamp a requested worker-thread count: 0/1 stay sequential, anything
/// larger is capped by the engine's worker limit (ARC-02).
inline uint32_t effective_ingest_threads(uint32_t requested) {
    if (requested <= 1) return 1;
    return std::min({requested, kMaxIngestThreads, core::worker_limit()});
}

/// Run `body(unit)` for every unit in [0, units) across `threads` workers
/// using an atomic work-stealing counter; the calling thread participates.
/// With threads <= 1 (or a single unit) this is a plain sequential loop.
/// `body` must be safe to call concurrently; units run in unspecified
/// order, so callers must not depend on execution order.
template <typename Fn>
void run_units(uint32_t wanted, uint32_t units, Fn&& body) {
    core::WorkerLease lease(units < 2 ? 1u : wanted);  // ARC-02: one budget for the engine
    const uint32_t threads = lease.threads();
    if (threads <= 1 || units < 2) {
        for (uint32_t u = 0; u < units; ++u) body(u);
        return;
    }
    std::atomic<uint32_t> next{0};
    auto worker = [&]() {
        for (;;) {
            const uint32_t u = next.fetch_add(1, std::memory_order_relaxed);
            if (u >= units) break;
            body(u);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    for (uint32_t t = 1; t < threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
}

const char* metric_label(core::simd::Metric m) noexcept {
    switch (m) {
    case core::simd::Metric::L2:     return "l2";
    case core::simd::Metric::Cosine: return "cosine";
    case core::simd::Metric::IP:     return "ip";
    }
    return "unknown";
}

}  // namespace

/// The profile this run's vectors are produced under (ING-04).
RepresentationProfile representation_profile(const EmbeddingProvider& embedder,
                                             const IngestConfig& config) {
    RepresentationProfile p;
    p.producer = std::string(embedder.name());
    p.model = config.embed_model.empty() ? embedder.model_identity() : config.embed_model;
    p.dim = embedder.dim();
    p.metric = metric_label(config.hnsw.metric);
    p.normalization = std::string(embedder.normalization());
    fill_profile_id(p);
    return p;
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
IngestPipeline::ingest_file(const std::filesystem::path& path,
                            const FieldMapping& mapping) {
    auto format = detect_format(path);
    auto docs_result = read_structured_documents(
        path, format, mapping, config_.partial ? &config_.rejections : nullptr);
    if (!docs_result) {
        return std::unexpected(docs_result.error());
    }
    return ingest_structured(*docs_result);
}

std::expected<IngestResult, std::string>
IngestPipeline::ingest_documents(const std::vector<std::string>& documents) {
    std::vector<StructuredDocument> docs;
    docs.reserve(documents.size());
    for (const auto& text : documents) {
        docs.push_back({text, {}, {}});
    }
    return ingest_structured(docs);
}

std::expected<IngestResult, std::string>
IngestPipeline::ingest_structured(
    const std::vector<StructuredDocument>& documents) {
    // Trace: the run is the root of its extraction, embedding and graph
    // build spans. Only counts are recorded, never text or paths.
    core::TraceSpan run_span(core::TraceStage::Ingest);
    run_span.count("documents", documents.size());
    auto r = ingest_structured_traced(documents, run_span);
    run_span.status(r ? "ok" : "error");
    if (r) run_span.count("entities", r->entities_stored);
    return r;
}

std::expected<IngestResult, std::string> IngestPipeline::ingest_structured_traced(
    const std::vector<StructuredDocument>& documents, core::TraceSpan& run_span) {
    (void)run_span;
    if (!embedder_) {
        return std::unexpected("No embedding provider configured");
    }

    // Dimension validation (T2-07): reject the whole input BEFORE any
    // arena writes when structured vectors are inconsistent among
    // themselves, disagree with the embedding provider, or disagree with
    // a dimension already recorded in the arena superblock. Provider
    // vectors are covered by the arena check too.
    const uint32_t dim = embedder_->dim();
    uint32_t input_dim = 0;
    for (std::size_t d = 0; d < documents.size(); ++d) {
        const auto& v = documents[d].embedding;
        if (v.empty()) continue;
        if (input_dim == 0) {
            input_dim = static_cast<uint32_t>(v.size());
        } else if (v.size() != static_cast<std::size_t>(input_dim)) {
            return std::unexpected(
                "Inconsistent embedding dimensions in input: found " +
                std::to_string(v.size()) + " and " +
                std::to_string(input_dim));
        }
    }
    if (input_dim != 0 && input_dim != dim) {
        return std::unexpected(
            "Input embedding dimension (" + std::to_string(input_dim) +
            ") does not match embedding provider dimension (" +
            std::to_string(dim) + ")");
    }
    {
        const uint32_t arena_dim = arena_.superblock().embedding_dim;
        if (arena_dim != 0 && dim != arena_dim) {
            return std::unexpected(
                "Embedding dimension " + std::to_string(dim) +
                " does not match arena embedding dimension " +
                std::to_string(arena_dim));
        }
    }

    // Representation profile (ING-04): equal widths are not enough. A
    // populated arena is extended only under a profile compatible with
    // its last recorded run; refused here, before any write. Runs that
    // predate profiles are compared by provider name. A populated arena
    // without a recorded run has an unknown profile and is refused unless
    // the caller accepts that (accept_unknown_lineage).
    const RepresentationProfile profile = representation_profile(*embedder_, config_);
    if (arena_.superblock().entity_count > 0) {
        auto last = last_recorded_run(arena_.path());
        // The companion must be this arena's (review 7fea3c6 finding 06):
        // a ledger whose digest differs from the one the last recorded run
        // bound into the superblock was copied, edited or left stale, and
        // says nothing about these vectors.
        const uint64_t bound = arena_.superblock().lineage_digest;
        if (bound != 0 && ledger_digest(arena_.path()) != bound) {
            if (!config_.accept_unknown_lineage) {
                return std::unexpected(
                    "unknown lineage: " + lineage_path(arena_.path()).string() +
                    (std::filesystem::exists(lineage_path(arena_.path()))
                         ? " does not match the ledger this arena last recorded (copied from "
                           "another arena, edited, or stale)"
                         : " is missing, but this arena recorded one") +
                    ", so the profile of its vectors is unknown (spec ING-04). Restore the "
                    "arena's own companion, ingest into a new arena, or accept the unknown "
                    "lineage explicitly (--accept-unknown-lineage); this run is then "
                    "recorded and bound");
            }
            last.reset();  // accepted: the mismatched ledger is not evidence
        }
        // Only stored vectors have a profile to conflict with: entities
        // allocated without an ingest (no embedding dimension recorded)
        // carry none.
        if (!last && !config_.accept_unknown_lineage &&
            arena_.superblock().embedding_dim != 0) {
            return std::unexpected(
                "unknown lineage: the arena holds " +
                std::to_string(arena_.superblock().entity_count) + " entities but " +
                lineage_path(arena_.path()).string() +
                " records no run, so the profile of its vectors is unknown (spec ING-04). "
                "Restore the companion, ingest into a new arena, or accept the unknown "
                "lineage explicitly (--accept-unknown-lineage); this run's profile is "
                "then recorded");
        }
        if (last) {
            std::optional<std::string> drift;
            if (last->profile) {
                drift = profile_drift(*last->profile, profile);
            } else if (last->provider != profile.producer) {
                drift = "producer " + last->provider + " vs " + profile.producer;
            }
            if (drift) {
                return std::unexpected(
                    "representation profile drift: this arena's last run and this one differ (" +
                    *drift + "); vectors from different encoders are not comparable even at "
                    "equal width (spec ING-04). Ingest into a new arena, or declare the same "
                    "model on both runs (--emodel)");
            }
        }
    }

    // Re-ingest safety: when the arena already holds a populated HNSW
    // index, the run below publishes THIS run's vector base and text
    // table, orphaning the earlier runs' vectors and texts. Capture the
    // pre-run state now (before any writes) and merge after the run —
    // the same repack / text-merge / graph rebuild
    // ArenaSession::adopt_ingest runs for CQL LOAD, here at the engine
    // level so the plain-CLI and ctypes routes are covered too. The
    // session routes set merge_populated=false: adopt_ingest merges for
    // them after the run, so a double merge would only waste blob space.
    //
    // Populated probe: the persisted HNSW header's magic + node count
    // (the same read ArenaSession::open performs; no index object is
    // constructed, so a fresh arena costs nothing).
    bool merge = false;
    std::vector<EntityId> old_live;        // ascending, pre-run
    uint64_t old_vec_base = 0;             // pre-run canonical base
    std::vector<TextOffsetEntry> old_table; // pre-run table, HNSW-node order
    uint64_t old_text_base = 0;              // pre-run text region base
    uint32_t old_hnsw_nodes = 0;              // pre-run HNSW node count
    struct OldEdge {
        EntityId src;
        EntityId dst;
        float weight;
        float length;
        core::EdgeType type;
        float conductivity;
    };
    std::vector<OldEdge> old_edges;
    if (config_.merge_populated &&
        arena_.graph_capacity() >= sizeof(core::HNSWHeader)) {
        const auto* hdr = reinterpret_cast<const core::HNSWHeader*>(
            arena_.graph_base());
        if (hdr->magic == core::kHNSWMagic && hdr->node_count > 0) {
            merge = true;
            old_hnsw_nodes = hdr->node_count;
            arena_.entities().for_each_alive(
                [&old_live](EntityId eid) { old_live.push_back(eid); });

            // Contiguity gate: the post-run repack lays vectors out by
            // the eid-indexed formula (base + eid * vec_bytes), which
            // needs a hole-free live range starting at 0. The gate also
            // guarantees this run's fresh ids extend the range
            // ascending, so the post-run merge can never fail here.
            // Refused BEFORE any writes — the caller keeps its arena
            // exactly as it was (the adopt_ingest gate's posture).
            for (std::size_t i = 0; i < old_live.size(); ++i) {
                if (old_live[i] != i) {
                    return std::unexpected(
                        "re-ingest refused: live entity ids are not a "
                        "contiguous 0..N-1 range, so the canonical "
                        "vector block cannot be repacked for them");
                }
            }

            const auto& sb0 = arena_.superblock();
            old_vec_base = sb0.vector_base_offset;

            // Pre-run text table + base derivation, exactly the rules
            // ArenaSession::open applies: the table's last entry ends
            // where the table begins (ingest writes [vectors][texts]
            // [table] back to back), with the vector-block formula as
            // the fallback for layouts that violate the invariant.
            if (sb0.text_offset_count > 0 && sb0.text_offset_table > 0) {
                auto table_bytes = arena_.blob_read(
                    sb0.text_offset_table,
                    static_cast<uint32_t>(
                        sb0.text_offset_count * sizeof(TextOffsetEntry)));
                if (!table_bytes.empty()) {
                    old_table = copy_text_offsets(
                        table_bytes, sb0.text_offset_count);
                    const auto& last = old_table.back();
                    const uint64_t text_end = last.offset + last.length;
                    old_text_base =
                        text_end <= sb0.text_offset_table
                            ? sb0.text_offset_table - text_end
                            : old_vec_base +
                                  static_cast<uint64_t>(
                                      sb0.text_offset_count) *
                                      static_cast<std::size_t>(dim) *
                                      sizeof(float);
                }
            }

            // Old graph half-edges as entity pairs. Priority mirrors
            // ArenaSession::open: the persisted edge store first
            // (edges survive restarts), then THIS pipeline's own graph
            // (a same-object re-ingest — its node indexing matches the
            // still-attached run-earlier HNSW index), then open()'s
            // historical k-NN rebuild over the old nodes (only wanted
            // when graph building is on at all).
            //
            // Store state gates the fallbacks (spec v1.1 T14): a committed
            // empty store keeps zero arcs — nothing is derived over it —
            // and a store that fails verification is refused here, before
            // any write, so its records stay recoverable.
            bool have_old_edges = false;
            const auto old_state = core::EdgeStore::classify(sb0);
            if (old_state == core::EdgeStore::State::Invalid) {
                return std::unexpected(std::string{
                    "edge store header is inconsistent — refusing to "
                    "merge over it"});
            }
            if (old_state == core::EdgeStore::State::Populated) {
                auto store = core::EdgeStore::attach(arena_);
                const auto check =
                    store ? store->verify(
                                static_cast<uint32_t>(old_live.size()))
                          : core::EdgeStore::Verification{
                                false, 0, 0, "store cannot be attached"};
                if (!check.ok) {
                    return std::unexpected(
                        "edge store failed verification (record #" +
                        std::to_string(check.first_bad) + ": " +
                        check.reason + ") — refusing to merge over it");
                }
            }
            const bool committed_empty =
                old_state == core::EdgeStore::State::CommittedEmpty;
            if (old_state == core::EdgeStore::State::Populated) {
                if (auto store = core::EdgeStore::attach(arena_)) {
                    core::Graph stored(
                        static_cast<uint32_t>(old_live.size()));
                    for (std::size_t i = 0; i < old_live.size(); ++i) {
                        stored.set_entity_map(
                            static_cast<uint32_t>(i), old_live[i]);
                    }
                    const auto loaded = store->load_into(stored);
                    stored.for_each_edge(
                        [&](uint32_t src, const core::HalfEdge& e) {
                            old_edges.push_back(OldEdge{
                                old_live[src], old_live[e.target],
                                e.weight, e.length, e.type, e.conductivity});
                        });
                    have_old_edges = loaded.applied > 0 &&
                                     !old_edges.empty();
                }
            }
            if (committed_empty) {
                have_old_edges = true;  // zero arcs by declaration
            }
            if (!have_old_edges && graph_.num_edges() > 0) {
                graph_.for_each_edge(
                    [&](uint32_t src, const core::HalfEdge& e) {
                        old_edges.push_back(OldEdge{
                            hnsw_->node_entity(src),
                            hnsw_->node_entity(e.target),
                            e.weight, e.length, e.type, e.conductivity});
                    });
                have_old_edges = !old_edges.empty();
            }
            if (!have_old_edges && config_.build_graph) {
                const std::size_t vb0 =
                    static_cast<std::size_t>(dim) * sizeof(float);
                auto old_get_vec =
                    [&](EntityId eid) -> const float* {
                        auto data = arena_.blob_read(
                            old_vec_base +
                                static_cast<uint64_t>(eid) * vb0,
                            static_cast<uint32_t>(vb0));
                        if (data.empty()) return nullptr;
                        return reinterpret_cast<const float*>(data.data());
                    };
                core::HNSWIndex old_hnsw(arena_, config_.hnsw,
                                           old_get_vec);
                for (uint32_t i = 0; i < old_hnsw_nodes; ++i) {
                    const EntityId e = old_hnsw.node_entity(i);
                    const float* vec = old_get_vec(e);
                    if (!vec) continue;
                    auto results = old_hnsw.search(vec, config_.graph_k);
                    for (const auto& r : results) {
                        auto it = std::lower_bound(
                            old_live.begin(), old_live.end(),
                            r.entity_id);
                        if (it == old_live.end() || *it != r.entity_id) {
                            continue;  // dead or non-live target
                        }
                        if (r.entity_id == e) continue;
                        const float len =
                            old_hnsw.analysis_length(vec, r.entity_id, r.distance);
                        old_edges.push_back(OldEdge{
                            e, r.entity_id,
                            1.0f / (1.0f + len), len,
                            core::EdgeType::HNSW, 0.0f});
                    }
                }
            }
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    IngestResult result;
    result.documents_read = static_cast<uint32_t>(documents.size());
    result.embedding_provider = std::string(embedder_->name());
    const uint32_t threads = effective_ingest_threads(config_.threads);

    std::optional<core::TraceSpan> stage_span;
    stage_span.emplace(core::TraceStage::Extraction);
    // Step 1: Chunk all documents. Chunking is pure CPU work over
    // independent documents, so with threads > 1 the documents are
    // chunked in parallel and the per-document results are flattened
    // in document order — the global chunk sequence is identical to a
    // single-threaded run (T2-04).
    DocumentChunker chunker(config_.chunk);
    std::vector<std::vector<TextChunk>> per_doc(documents.size());
    run_units(threads, static_cast<uint32_t>(documents.size()),
              [&](uint32_t d) {
                  per_doc[d] = chunker.chunk(documents[d].text, d);
              });
    std::vector<TextChunk> all_chunks;
    std::size_t chunk_total = 0;
    for (const auto& chunks : per_doc) chunk_total += chunks.size();
    all_chunks.reserve(chunk_total);
    for (auto& chunks : per_doc) {
        all_chunks.insert(all_chunks.end(),
                          std::make_move_iterator(chunks.begin()),
                          std::make_move_iterator(chunks.end()));
    }
    result.chunks_created = static_cast<uint32_t>(all_chunks.size());

    if (all_chunks.empty()) {
        return std::unexpected("No text chunks produced from input");
    }

    // ARC-03 stop checks. Until the text table publishes (Step 3b) the
    // only arena writes are this run's vector blobs, which a stop rewinds.
    const uint64_t blob_used_at_start = arena_.superblock().blob_heap_used;
    const auto stopped = [&](const char* where) -> std::optional<std::string> {
        const core::StopReason why = config_.control.check();
        if (why == core::StopReason::None) return std::nullopt;
        arena_.blob_rewind(blob_used_at_start);
        return std::string(kIngestStoppedPrefix) + " (" +
               (why == core::StopReason::Cancelled ? "cancelled" : "deadline") +
               ") " + where + "; the arena is unchanged";
    };
    // A failure before the text table publishes rewinds this run's blobs
    // the same way, so a failed run leaves the heap counter where it was
    // (review 7fea3c6 finding 01: a failed append must not change the file).
    const auto abandon = [&](std::string why) -> std::string {
        arena_.blob_rewind(blob_used_at_start);
        return why + "; the arena is unchanged";
    };
    if (auto s = stopped("after chunking")) return std::unexpected(*s);

    const std::size_t vec_bytes =
        static_cast<std::size_t>(dim) * sizeof(float);
    auto total_chunks = static_cast<uint32_t>(all_chunks.size());

    // Which chunks carry a document-level structured vector (T2-07).
    std::vector<uint8_t> from_input(total_chunks);
    uint32_t structured_chunks = 0;
    for (uint32_t i = 0; i < total_chunks; ++i) {
        if (!documents[all_chunks[i].source_index].embedding.empty()) {
            from_input[i] = 1;
            ++structured_chunks;
        }
    }

    stage_span->count("chunks", total_chunks);
    stage_span.reset();
    // Step 1b: Preflight (review 7fea3c6 finding 01, spec STO-01). Every
    // reservation this run makes in the entity table and the blob heap is
    // checked before the first write, so a run that cannot fit is refused
    // with the arena untouched instead of failing halfway through.
    {
        const uint64_t free_slots =
            arena_.entities().capacity() - arena_.entities().count();
        if (total_chunks > free_slots) {
            return std::unexpected(
                "Entity capacity exceeded: the run needs " + std::to_string(total_chunks) +
                " entities and the arena has " + std::to_string(free_slots) +
                " free of " + std::to_string(arena_.entities().capacity()) +
                " (arena.entity_capacity); nothing was written");
        }
        // Two vector blocks may each be padded to alignment: this run's,
        // and the repack an append makes.
        uint64_t blob_need = static_cast<uint64_t>(total_chunks) *
                                 (vec_bytes + sizeof(TextOffsetEntry)) +
                             2u * core::HyperArena::kBlobBlockAlignment;
        for (const auto& c : all_chunks) blob_need += c.text.size();
        for (const auto& d : documents) blob_need += d.metadata_json.size();
        // Every passage needs an index node; an index that fills up
        // midway would leave the rest stored but never searchable.
        const uint64_t room = core::HNSWIndex::node_room(arena_, config_.hnsw);
        if (total_chunks > room) {
            return std::unexpected(
                "HNSW index full: the run needs " + std::to_string(total_chunks) +
                " index nodes and the arena's graph region has room for " +
                std::to_string(room) + " (arena.size_mb); nothing was written");
        }
        if (blob_need > arena_.blob_free()) {
            return std::unexpected(
                "Blob heap too small: the run needs " + std::to_string(blob_need) +
                " bytes and the arena has " + std::to_string(arena_.blob_free()) +
                " free (arena.size_mb); nothing was written");
        }
    }

    stage_span.emplace(core::TraceStage::Embedding);
    // Step 2: Embed all chunks and store vectors CONTIGUOUSLY in the blob heap.
    // This ensures entity i's vector is at vec_blob_base_ + i * (dim * sizeof(float)).
    //
    // With threads > 1 and a concurrent-safe provider the embeddings are
    // computed in parallel into per-chunk slots; the lowest failing chunk
    // index is reported before any blob write, so a failed parallel run
    // leaves the arena untouched. The blob appends then happen serialized
    // in chunk order, so the arena is byte-identical to a sequential
    // run. Providers that are not concurrent-safe (external processes,
    // file-backed) take the sequential interleaved loop below unchanged.
    if (threads > 1 && embedder_->concurrent_embed_safe()) {
        std::vector<float> embeddings(
            static_cast<std::size_t>(total_chunks) * dim, 0.0f);
        std::atomic<uint32_t> failed_chunk{
            std::numeric_limits<uint32_t>::max()};
        run_units(threads, total_chunks, [&](uint32_t i) {
            if (config_.control.check() != core::StopReason::None) return;
            float* out =
                embeddings.data() + static_cast<std::size_t>(i) * dim;
            if (from_input[i]) {
                const StructuredDocument& doc =
                    documents[all_chunks[i].source_index];
                std::memcpy(out, doc.embedding.data(), vec_bytes);
            } else if (!embedder_->embed(
                           all_chunks[i].text,
                           std::span<float>{out, static_cast<std::size_t>(dim)})) {
                uint32_t seen =
                    failed_chunk.load(std::memory_order_relaxed);
                while (i < seen &&
                       !failed_chunk.compare_exchange_weak(
                           seen, i, std::memory_order_relaxed)) {
                }
            }
        });
        const uint32_t failed =
            failed_chunk.load(std::memory_order_relaxed);
        if (auto s = stopped("while embedding")) return std::unexpected(*s);
        if (failed != std::numeric_limits<uint32_t>::max()) {
            return std::unexpected(abandon("Embedding failed at chunk " +
                                           std::to_string(failed)));
        }
        result.structured_vectors = structured_chunks;

        prior_vector_base_ = arena_.superblock().vector_base_offset;
        if (!arena_.blob_align()) {
            return std::unexpected(abandon("Blob heap full (vector block alignment)"));
        }
        vec_blob_base_ = arena_.superblock().blob_heap_used;
        for (uint32_t i = 0; i < total_chunks; ++i) {
            const float* vec =
                embeddings.data() + static_cast<std::size_t>(i) * dim;
            auto vec_span = std::as_bytes(
                std::span<const float>{vec, static_cast<std::size_t>(dim)});
            auto vec_off = arena_.blob_append(vec_span);
            if (!vec_off) {
                return std::unexpected(abandon("Blob heap full at chunk " +
                                       std::to_string(i) + " (vector)"));
            }
        }
    } else {
        // Sequential path (threads == 1 or a serialized-only provider):
        // the historical interleaved embed-and-append loop.
        std::vector<float> vec_buf(dim);
        prior_vector_base_ = arena_.superblock().vector_base_offset;
        if (!arena_.blob_align()) {
            return std::unexpected(abandon("Blob heap full (vector block alignment)"));
        }
        vec_blob_base_ = arena_.superblock().blob_heap_used;
        for (uint32_t i = 0; i < total_chunks; ++i) {
            if (auto s = stopped("while embedding")) return std::unexpected(*s);
            const StructuredDocument& doc =
                documents[all_chunks[i].source_index];
            if (!doc.embedding.empty()) {
                // Structured vector from the input (T2-07): all chunks of a
                // document share the document-level vector.
                std::memcpy(vec_buf.data(), doc.embedding.data(), vec_bytes);
                ++result.structured_vectors;
            } else if (!embedder_->embed(all_chunks[i].text, vec_buf)) {
                return std::unexpected(abandon("Embedding failed at chunk " +
                                               std::to_string(i)));
            }

            // Store the vector in the blob heap
            auto vec_span = std::as_bytes(
                std::span<const float>{vec_buf.data(), dim});
            auto vec_off = arena_.blob_append(vec_span);
            if (!vec_off) {
                return std::unexpected(abandon("Blob heap full at chunk " +
                                       std::to_string(i) + " (vector)"));
            }
        }
    }

    // Last stop point before anything publishes.
    stage_span.reset();
    if (auto s = stopped("before the text table")) return std::unexpected(*s);

    // Step 3: Store all text chunks AFTER the vector block.
    text_blob_base_ = arena_.superblock().blob_heap_used;

    // Track per-chunk text offsets relative to text_blob_base_
    // (core::TextOffsetEntry — the persisted 16-byte table layout).
    std::vector<TextOffsetEntry> text_offsets;
    text_offsets.reserve(total_chunks);

    for (uint32_t i = 0; i < total_chunks; ++i) {
        uint64_t rel_offset = arena_.superblock().blob_heap_used - text_blob_base_;
        auto text_len = static_cast<uint32_t>(all_chunks[i].text.size());
        auto text_off = arena_.blob_append(all_chunks[i].text);
        if (!text_off) {
            return std::unexpected(abandon("Blob heap full at chunk " +
                                   std::to_string(i) + " (text)"));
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
            return std::unexpected(abandon("Blob heap full (text offset table)"));
        }
        auto& sb = arena_.superblock();
        sb.embedding_dim = dim;
        sb.text_offset_count = total_chunks;
        sb.text_offset_table = table_blob_offset;
        sb.vector_base_offset = vec_blob_base_;
    }

    // Step 3c: Append metadata blobs (T2-07). One blob per document that
    // carries metadata; all chunks of that document share the reference.
    std::vector<uint64_t> meta_offsets(documents.size(), 0);
    std::vector<uint32_t> meta_lengths(documents.size(), 0);
    bool any_metadata = false;
    for (std::size_t d = 0; d < documents.size(); ++d) {
        const std::string& mj = documents[d].metadata_json;
        if (mj.empty()) continue;
        auto off = arena_.blob_append(mj);
        if (!off) {
            return std::unexpected("Blob heap full (metadata)");
        }
        meta_offsets[d] = *off;
        meta_lengths[d] = static_cast<uint32_t>(mj.size());
        any_metadata = true;
    }

    // Step 4: Allocate entities (one per chunk). Record the actual entity
    //         ids: after allocate+destroy recycling they are not necessarily
    //         contiguous, so every id→slot translation goes through these
    //         maps rather than arithmetic.
    entity_ids_.clear();
    entity_slot_.clear();
    entity_ids_.reserve(total_chunks);
    for (uint32_t i = 0; i < total_chunks; ++i) {
        auto eid = arena_.entities().allocate();
        if (!eid) {
            return std::unexpected("Entity capacity exceeded at chunk " +
                                   std::to_string(i));
        }
        entity_ids_.push_back(*eid);
        entity_slot_[*eid] = i;
        ++result.entities_stored;

        // Report progress
        if (progress_cb_ && ((i + 1) % 100 == 0 || i + 1 == total_chunks)) {
            progress_cb_(i + 1, total_chunks);
        }
    }

    // Step 4b: Write a MetadataRef component per entity (T2-07). Chunks of a
    // document share one metadata blob. Registration follows the ensure_*
    // pattern; read-only arenas (or failed registration) skip silently.
    if (any_metadata) {
        if (auto comp_id = ensure_metadata_component(arena_)) {
            auto& reg = arena_.components();
            for (uint32_t i = 0; i < total_chunks; ++i) {
                const auto src = all_chunks[i].source_index;
                if (meta_lengths[static_cast<std::size_t>(src)] == 0) {
                    continue;
                }
                if (auto* ref = reg.get<components::MetadataRef>(
                        *comp_id, entity_ids_[i])) {
                    ref->offset = meta_offsets[static_cast<std::size_t>(src)];
                    ref->length = meta_lengths[static_cast<std::size_t>(src)];
                    ref->_pad = 0;
                    ++result.metadata_refs;
                } else {
                    ++result.metadata_dropped;
                }
            }
        } else {
            for (uint32_t i = 0; i < total_chunks; ++i) {
                if (meta_lengths[static_cast<std::size_t>(all_chunks[i].source_index)] != 0) {
                    ++result.metadata_dropped;
                }
            }
        }
    }

    // Publish the entity-indexed vector base (the `aprn index` convention):
    // when this run's entity ids are strictly ascending and contiguous,
    // shift the block base so entity E's vector sits at
    // vector_base_offset + E * vec_bytes for readers outside the pipeline
    // (ArenaSession, C API, cmd_query). Fresh-arena ingests (first id 0)
    // are unaffected. With recycled/non-contiguous ids — or when the shift
    // would run below the blob-heap origin — a linear block cannot satisfy
    // the convention; the raw block base is kept and such arenas must be
    // read through IngestPipeline::vector_accessor().
    if (!entity_ids_.empty()) {
        const uint64_t first_id = entity_ids_.front();
        bool contiguous = true;
        for (size_t i = 1; i < entity_ids_.size(); ++i) {
            if (entity_ids_[i] != first_id + i) {
                contiguous = false;
                break;
            }
        }
        if (contiguous) {
            const uint64_t vec_bytes =
                static_cast<uint64_t>(dim) * sizeof(float);
            const uint64_t shift = first_id * vec_bytes;
            if (shift <= vec_blob_base_) {
                arena_.superblock().vector_base_offset = vec_blob_base_ - shift;
            }
        }
    }

    // Step 5: Build HNSW index
    stage_span.emplace(core::TraceStage::GraphBuild);
    auto get_vec = vector_accessor();

    hnsw_ = std::make_unique<core::HNSWIndex>(
        arena_, config_.hnsw, get_vec);

    // Insert all entities into the HNSW index (keyed by arena entity id)
    constexpr uint32_t kInsertBatch = 64;  // ARC-03: check between HNSW batches
    for (uint32_t i = 0; i < result.entities_stored; ++i) {
        if (config_.stop_in_index_build && i % kInsertBatch == 0) {
            if (const auto why = config_.control.check(); why != core::StopReason::None) {
                return std::unexpected(
                    std::string(kIngestStoppedPrefix) + " (" +
                    (why == core::StopReason::Cancelled ? "cancelled" : "deadline") +
                    ") during the index build after " + std::to_string(i) + " of " +
                    std::to_string(result.entities_stored) +
                    " inserts; the output is incomplete");
            }
        }
        auto node = hnsw_->insert(entity_ids_[i]);
        if (!node) {
            // Index full. The preflight checked node entries; the upper-
            // layer pool, sized by random levels, can still run out. Say
            // so rather than report a complete run.
            std::cerr << "Warning: the HNSW index filled after " << i << " of "
                      << result.entities_stored
                      << " passages; the rest are stored but not searchable "
                         "(enlarge arena.size_mb and re-ingest)\n";
            break;
        }
        ++result.hnsw_nodes;
    }

    // Step 6: Build the Graph from HNSW edges. In the re-ingest merge
    // path the graph is rebuilt from the merged edge set below instead
    // (edges among this run's ids only would drop the old ones).
    if (config_.build_graph && result.hnsw_nodes > 0 && !merge) {
        build_graph_from_hnsw();
        result.graph_nodes = graph_.num_nodes();
        result.graph_edges = graph_.num_edges() / 2;  // undirected
    }

    stage_span.reset();
    // Step 7 (re-ingest merge): repack the canonical vector block, merge
    // the text table and rebuild the graph around the surviving old
    // edges + k-NN edges for the new ids — the run's published
    // bases above would otherwise orphan the earlier runs' data. Mirrors
    // ArenaSession::adopt_ingest steps 1-7; the pre-run gate above
    // keeps every eid-indexed read below in range.
    if (merge) {
        auto& sb = arena_.superblock();
        const uint64_t vb64 =
            static_cast<uint64_t>(dim) * sizeof(float);
        const auto vb32 = static_cast<uint32_t>(vb64);

        // 7a. Merged live list: the gate held pre-run (old ids 0..N-1),
        // and this run's fresh ids extend the range, so live is
        // ascending and hole-free with old nodes keeping positions.
        std::vector<EntityId> live;
        arena_.entities().for_each_alive(
            [&live](EntityId eid) { live.push_back(eid); });
        const uint64_t first_id = live.front();
        if (!arena_.blob_align()) {
            return std::unexpected(
                std::string{"blob heap full (vector repack alignment)"});
        }
        const uint64_t block_start = sb.blob_heap_used;

        // 7b. Vector repack: one fresh block with every live entity's
        //     vector in ascending entity order — old vectors through
        //     the pre-run base, run vectors through the raw block —
        //     then the entity-convention base is published.
        for (EntityId eid : live) {
            std::span<const std::byte> bytes;
            if (auto it = entity_slot_.find(eid);
                it != entity_slot_.end()) {
                bytes = arena_.blob_read(
                    vec_blob_base_ +
                        static_cast<uint64_t>(it->second) * vb64,
                    vb32);
            } else {
                bytes = arena_.blob_read(
                    old_vec_base + static_cast<uint64_t>(eid) * vb64,
                    vb32);
            }
            if (bytes.empty()) {
                return std::unexpected(
                    "vector block for entity " + std::to_string(eid) +
                    " is unreadable — arena state inconsistent");
            }
            if (!arena_.blob_append(bytes)) {
                return std::unexpected(
                    std::string{"blob heap full (vector repack)"});
            }
        }
        const uint64_t repack_base = block_start - first_id * vb64;
        sb.vector_base_offset = repack_base;

        // 7c. Text merge: re-append the old live texts, then this run's
        //     texts, back to back; one merged table keyed by HNSW node
        //     order (old nodes keep their slots — this run's inserts
        //     appended after them; dead old slots keep length-0
        //     placeholders). Same placeholder pinning as adopt_ingest, so
        //     open()'s base derivation stays exact.
        std::vector<TextOffsetEntry> run_table;
        {
            auto table_bytes = arena_.blob_read(
                sb.text_offset_table,
                static_cast<uint32_t>(
                    sb.text_offset_count * sizeof(TextOffsetEntry)));
            if (table_bytes.empty()) {
                return std::unexpected(
                    std::string{"text offset table unreadable"});
            }
            run_table = copy_text_offsets(table_bytes, sb.text_offset_count);
        }
        const uint64_t text_start = sb.blob_heap_used;

        std::vector<std::optional<std::pair<uint64_t, uint32_t>>> cells(
            static_cast<std::size_t>(old_hnsw_nodes) +
            run_table.size());
        auto append_text = [&](std::string_view s,
                               std::size_t slot) -> bool {
            if (s.empty()) return true;
            const uint64_t rel = sb.blob_heap_used - text_start;
            if (!arena_.blob_append(s)) return false;
            cells[slot] =
                std::make_pair(rel, static_cast<uint32_t>(s.size()));
            return true;
        };

        for (uint32_t i = 0; i < old_hnsw_nodes; ++i) {
            const EntityId e = hnsw_->node_entity(i);
            if (!arena_.entities().is_alive(e) ||
                i >= old_table.size() ||
                old_table[static_cast<std::size_t>(i)].length == 0) {
                continue;  // placeholder slot
            }
            const auto& ent = old_table[static_cast<std::size_t>(i)];
            auto sv = arena_.blob_read_string(old_text_base + ent.offset,
                                             ent.length);
            if (!append_text(sv, i)) {
                return std::unexpected(
                    std::string{"blob heap full (text merge)"});
            }
        }
        for (std::size_t j = 0; j < run_table.size(); ++j) {
            const auto& ent = run_table[j];
            if (ent.length == 0) continue;
            auto sv = arena_.blob_read_string(
                text_blob_base_ + ent.offset, ent.length);
            if (!append_text(sv,
                             static_cast<std::size_t>(old_hnsw_nodes) +
                                 j)) {
                return std::unexpected(
                    std::string{"blob heap full (text merge)"});
            }
        }

        const uint64_t pad = sb.blob_heap_used - text_start;
        std::vector<TextOffsetEntry> merged;
        merged.reserve(cells.size());
        for (const auto& cell : cells) {
            merged.push_back(cell
                ? TextOffsetEntry{cell->first, cell->second, 0}
                : TextOffsetEntry{pad, 0, 0});
        }
        const uint64_t table_pos = sb.blob_heap_used;
        auto table_blob = std::as_bytes(
            std::span<const TextOffsetEntry>{merged.data(),
                                             merged.size()});
        if (!arena_.blob_append(table_blob)) {
            return std::unexpected(
                std::string{"blob heap full (text table)"});
        }
        sb.text_offset_count = static_cast<uint32_t>(merged.size());
        sb.text_offset_table = table_pos;
        text_blob_base_ = text_start;

        // 7d. Graph rebuild: surviving old edges keep their entities
        //     (dead endpoints skipped — the store may predate
        //     destroys), k-NN edges are added for the NEW entities
        //     through the repacked base (accepted limitation: older
        //     nodes gain no new edges — adopt_ingest's posture).
        if (config_.build_graph) {
            const uint32_t n2 = static_cast<uint32_t>(live.size());
            std::unordered_map<EntityId, uint32_t> to_node;
            to_node.reserve(static_cast<std::size_t>(n2) * 2);
            graph_ = core::Graph(n2);
            for (uint32_t p = 0; p < n2; ++p) {
                to_node.emplace(live[p], p);
                graph_.set_entity_map(p, live[p]);
            }
            for (const auto& oe : old_edges) {
                auto s = to_node.find(oe.src);
                auto d = to_node.find(oe.dst);
                if (s == to_node.end() || d == to_node.end() ||
                    s->second == d->second) {
                    continue;
                }
                graph_.add_directed_edge(s->second, d->second,
                                         oe.weight, oe.length, oe.type,
                                         oe.conductivity);
            }
            auto get_packed = [&arena = arena_, repack_base, vb32,
                              vb64](EntityId eid) -> const float* {
                auto data = arena.blob_read(
                    repack_base + static_cast<uint64_t>(eid) * vb64,
                    vb32);
                if (data.empty()) return nullptr;
                return reinterpret_cast<const float*>(data.data());
            };
            for (EntityId neid : entity_ids_) {
                const float* vec = get_packed(neid);
                if (!vec) continue;
                const uint32_t src_node = to_node.at(neid);
                auto results = hnsw_->search(vec, config_.graph_k);
                for (const auto& r : results) {
                    auto it = to_node.find(r.entity_id);
                    if (it == to_node.end() || it->second == src_node) {
                        continue;
                    }
                    const float len =
                        hnsw_->analysis_length(vec, r.entity_id, r.distance);
                    graph_.add_edge(src_node, it->second,
                                    1.0f / (1.0f + len),
                                    len, core::EdgeType::HNSW);
                }
            }
            result.graph_nodes = graph_.num_nodes();
            result.graph_edges = graph_.num_edges() / 2;  // undirected

            // 7e. Persist the merged graph (EdgeStore::save_graph,
            //      the same call cmd_ingest makes after a raw run).
            auto saved = core::EdgeStore::save_graph(arena_, graph_);
            if (!saved.ok) {
                return std::unexpected(
                    "edge persistence failed: " + saved.error);
            }
        }

        // 7f. Flush + provenance line (best-effort, the curation
        //      rule: a warning, never a failure).
        arena_.flush();
        std::string prov_args =
            "{\"documents\":" + std::to_string(result.documents_read) +
            ",\"chunks\":" + std::to_string(result.chunks_created) +
            ",\"entities\":" + std::to_string(result.entities_stored) +
            "}";
        (void)systems::append_provenance_line(
            arena_.path(), "ingest", entity_ids_.front(), prov_args);
    }

    // Lineage (spec ID-01 / ID-02, T07): one run record per ingest with
    // every source stream's digest and every passage's byte range, text
    // digest and passage key, appended to <arena>.lineage.jsonl. A
    // companion, so best-effort: a warning, never a failed ingest.
    if (result.entities_stored > 0) {
        LineageRun run;
        run.provider = result.embedding_provider;
        run.dim = embedder_ ? embedder_->dim() : 0;
        run.chunk_size = config_.chunk.chunk_size;
        run.chunk_overlap = config_.chunk.chunk_overlap;
        run.min_chunk_len = config_.chunk.min_chunk_len;
        if (config_.build_graph) run.graph_k = config_.graph_k;
        run.sources.reserve(documents.size());
        for (uint32_t d = 0; d < documents.size(); ++d) {
            run.sources.push_back(LineageSource{
                .index = d,
                .label = documents[d].source_label,
                .format = documents[d].source_format.empty()
                              ? std::string("inline") : documents[d].source_format,
                .sha256 = core::to_hex(core::Sha256::of(documents[d].text)),
                .bytes = documents[d].text.size(),
                .revision = source_revision(documents[d].text, documents[d].metadata_json,
                                            documents[d].embedding),
                .record = documents[d].source_record,
                .record_sha256 = documents[d].record_sha256,
            });
        }
        run.passages.reserve(result.entities_stored);
        for (uint32_t i = 0; i < result.entities_stored; ++i) {
            const TextChunk& c = all_chunks[i];
            LineagePassage p;
            p.entity = entity_ids_[i];
            p.source = c.source_index;
            p.chunk = c.chunk_index;
            p.begin = c.char_offset;
            p.end = c.char_offset + c.text.size();
            p.text_sha256 = core::to_hex(core::Sha256::of(c.text));
            p.passage = passage_key(run.sources[c.source_index].sha256, p.begin, p.end,
                                    p.text_sha256);
            run.passages.push_back(std::move(p));
        }
        // ING-01: a partial run says so and lists what it left out.
        run.profile = profile;
        run.partial = config_.partial;
        for (const auto& r : config_.rejections) {
            run.rejections.push_back(LineageRejection{r.source, r.key, r.stage, r.reason});
        }
        make_run_key(run);
        result.lineage_run = run.run;
        std::string error;
        if (!append_lineage(arena_.path(), run, &error)) {
            std::cerr << "Warning: lineage not recorded: " << error << "\n";
        } else {
            // Bind the companion as it now stands to this arena.
            arena_.superblock().lineage_digest = ledger_digest(arena_.path());
            arena_.flush();
        }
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
    uint64_t prior_base = prior_vector_base_;

    // Vectors are stored contiguously in chunk order: the vector for the
    // entity at chunk slot i is at vec_blob_base_ + i * vec_bytes. Entity
    // ids may be non-contiguous (recycled), so translate id → slot.
    // Entities from earlier runs (re-ingest / LOAD into a populated arena)
    // live at the pre-run canonical base: the vector for eid e is at
    // prior_base + e * vec_bytes — the same formula the session-level
    // merge (ArenaSession::adopt_ingest) relies on for its repack, so the
    // two conventions agree whenever the earlier run published eids.
    return [&arena = arena_, base, prior_base, vec_bytes,
            slots = entity_slot_](EntityId eid) -> const float* {
        auto it = slots.find(eid);
        if (it != slots.end()) {
            auto data = arena.blob_read(
                base + static_cast<uint64_t>(it->second) * vec_bytes,
                static_cast<uint32_t>(vec_bytes));
            if (!data.empty())
                return reinterpret_cast<const float*>(data.data());
        }
        auto data = arena.blob_read(
            prior_base + static_cast<uint64_t>(eid) * vec_bytes,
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

    // For each node, query its k nearest neighbors and create edges.
    // With threads > 1 the HNSW searches run in parallel (search() is
    // const and uses thread_local scratch); workers only collect edge
    // proposals, and the serialized merge replays them in node order,
    // so the resulting Graph is identical to a sequential run (T2-04).
    const uint32_t threads = effective_ingest_threads(config_.threads);
    uint32_t k = config_.graph_k;
    auto get_vec = vector_accessor();
    const auto& slots = entity_slot_;

    struct EdgeProposal {
        uint32_t target;
        float weight;
        float length;
    };
    std::vector<std::vector<EdgeProposal>> proposals(n);

    run_units(threads, n, [&](uint32_t i) {
        EntityId eid = hnsw_->node_entity(i);
        const float* vec = get_vec(eid);
        if (!vec) return;

        auto results = hnsw_->search(vec, k);
        for (auto& r : results) {
            // Translate the result's entity id to a graph node index —
            // entity ids are not contiguous, so node i ≠ entity i in
            // general. Slots map back to the order entities were inserted.
            auto it = slots.find(r.entity_id);
            if (it == slots.end()) continue;
            uint32_t target_node = it->second;
            if (target_node == i) continue;  // Skip self
            if (target_node >= n) continue;

            const float len = hnsw_->analysis_length(vec, r.entity_id, r.distance);
            proposals[i].push_back({target_node, 1.0f / (1.0f + len), len});
        }
    });

    // Serialized merge: the add_edge call sequence is identical to the
    // sequential build.
    for (uint32_t i = 0; i < n; ++i) {
        for (const EdgeProposal& p : proposals[i]) {
            graph_.add_edge(i, p.target, p.weight, p.length,
                            core::EdgeType::HNSW);
        }
    }
}

} // namespace apeiron::systems
