// ============================================================================
// Apeiron — CLI Entry Point (aprn)
// ============================================================================
//
// Phase 1a stub: validates arena creation and basic operations.
// Will evolve into the full TUI application in Phase 3.
//
// ============================================================================

#include "apeiron/Apeiron.hpp"

#include <confy/Config.hpp>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

namespace {

void print_version() {
    std::cout << "aprn (Apeiron) v"
              << APEIRON_VERSION_MAJOR << "."
              << APEIRON_VERSION_MINOR << "."
              << APEIRON_VERSION_PATCH << "\n";
}

void print_usage() {
    print_version();
    std::cout << "\nUsage:\n"
              << "  aprn init <path>     Create a new arena file\n"
              << "  aprn info <path>     Show arena metadata\n"
              << "  aprn --version       Show version\n"
              << "  aprn --help          Show this help\n";
}

int cmd_init(const std::string& path_str) {
    std::filesystem::path path(path_str);

    // Default configuration
    confy::LoadOptions cfg_opts;
    cfg_opts.defaults = {
        {"arena", {
            {"size_mb", 256},
            {"entity_capacity", 1048576}
        }}
    };

    // Load config (from env, defaults, etc.)
    confy::Config cfg = confy::Config::load(cfg_opts);

    auto size_mb  = cfg.get<int>("arena.size_mb", 256);
    auto capacity = cfg.get<int>("arena.entity_capacity", 1048576);

    std::cout << "Creating arena: " << path << "\n"
              << "  Size:     " << size_mb << " MiB\n"
              << "  Capacity: " << capacity << " entities\n";

    try {
        apeiron::core::ArenaOptions arena_opts{
            .path = path,
            .size_mb = static_cast<std::size_t>(size_mb),
            .entity_capacity = static_cast<uint64_t>(capacity),
        };
        apeiron::core::HyperArena arena(arena_opts);
        arena.flush();

        std::cout << "Arena created successfully.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

int cmd_info(const std::string& path_str) {
    std::filesystem::path path(path_str);

    if (!std::filesystem::exists(path)) {
        std::cerr << "Error: file not found: " << path << "\n";
        return 1;
    }

    try {
        apeiron::core::ArenaOptions opts{
            .path = path,
            .size_mb = 0, // Will use existing file size
            .entity_capacity = 0,
            .create_if_missing = false,
            .read_only = true,
        };

        // We need to open with the existing size — read file size first.
        auto file_size = std::filesystem::file_size(path);
        opts.size_mb = static_cast<std::size_t>((file_size + 1024 * 1024 - 1) / (1024 * 1024));

        apeiron::core::HyperArena arena(opts);
        const auto& sb = arena.superblock();

        std::cout << "Arena: " << path << "\n"
                  << "  Version:        " << sb.version << "\n"
                  << "  Entity capacity: " << sb.entity_capacity << "\n"
                  << "  Entity count:    " << sb.entity_count << "\n"
                  << "  Components:      " << arena.components().registered_count() << "\n"
                  << "  Blob heap used:  " << sb.blob_heap_used << " / " << sb.blob_heap_size << " bytes\n"
                  << "  File size:       " << file_size << " bytes ("
                  << (file_size / (1024 * 1024)) << " MiB)\n";

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

} // anonymous namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];

    if (cmd == "--version" || cmd == "-v") {
        print_version();
        return 0;
    }
    if (cmd == "--help" || cmd == "-h") {
        print_usage();
        return 0;
    }
    if (cmd == "init") {
        if (argc < 3) {
            std::cerr << "Error: missing <path> argument\n";
            return 1;
        }
        return cmd_init(argv[2]);
    }
    if (cmd == "info") {
        if (argc < 3) {
            std::cerr << "Error: missing <path> argument\n";
            return 1;
        }
        return cmd_info(argv[2]);
    }

    std::cerr << "Unknown command: " << cmd << "\n";
    print_usage();
    return 1;
}
