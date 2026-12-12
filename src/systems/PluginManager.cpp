// src/systems/PluginManager.cpp
// ============================================================================
// Apeiron — Plugin Architecture Implementation (T2-16)
// ============================================================================
//
// dlopen-based loading of plugin modules through the C ABI declared in
// PluginManager.hpp, plus the in-process registration path used by tests
// and embedded builds. Shared-library loading requires dlfcn.h (Linux,
// macOS); other platforms get a logged stub so the core still builds.
//
// ============================================================================

#include "apeiron/systems/PluginManager.hpp"

#include <confy/Config.hpp>

#include <algorithm>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#define APRN_PLUGIN_HAVE_DLFCN 1
#endif

#if defined(APRN_PLUGIN_HAVE_DLFCN)
#include <dlfcn.h>
#endif

namespace apeiron::systems {

// ----------------------------------------------------------------------------
// Kind naming
// ----------------------------------------------------------------------------

const char* plugin_kind_name(int32_t kind) noexcept {
    switch (kind) {
        case APRN_PLUGIN_KIND_OTHER:           return "other";
        case APRN_PLUGIN_KIND_COMPONENT:       return "component";
        case APRN_PLUGIN_KIND_GRAPH_ALGORITHM: return "graph-algorithm";
        case APRN_PLUGIN_KIND_IMPORTER:        return "importer";
        case APRN_PLUGIN_KIND_VISUAL_LENS:     return "visual-lens";
        default:                                return "unknown";
    }
}

// ----------------------------------------------------------------------------
// Construction / destruction
// ----------------------------------------------------------------------------

PluginManager::PluginManager(core::ComponentRegistry* registry) {
    static_cast<void>(bind_registry(registry));
}

PluginManager::~PluginManager() {
#if defined(APRN_PLUGIN_HAVE_DLFCN)
    // Reverse load order: later modules may borrow from earlier ones.
    for (auto it = plugins_.rbegin(); it != plugins_.rend(); ++it) {
        if (it->handle != nullptr) {
            ::dlclose(it->handle);
        }
    }
#endif
}

PluginManager& PluginManager::process() noexcept {
    static PluginManager manager;
    return manager;
}

// ----------------------------------------------------------------------------
// Loading
// ----------------------------------------------------------------------------

bool PluginManager::load_shared_library(const std::filesystem::path& path) {
#if defined(APRN_PLUGIN_HAVE_DLFCN)
    // Path-based dedup: dlopen would happily refcount the same file twice,
    // which would register its capabilities a second time.
    std::error_code ec;
    const auto canonical = std::filesystem::weakly_canonical(path, ec);
    const std::filesystem::path key = ec ? path : canonical;
    if (std::find(loaded_paths_.begin(), loaded_paths_.end(), key) != loaded_paths_.end()) {
        std::cerr << "Warning: [plugins] " << path << ": already loaded; skipping\n";
        return false;
    }

    void* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* err = ::dlerror();
        std::cerr << "Warning: [plugins] " << path << ": dlopen failed: "
                  << (err != nullptr ? err : "unknown error") << "\n";
        return false;
    }

    void* symbol = ::dlsym(handle, kPluginRegisterSymbol);
    if (symbol == nullptr) {
        const char* err = ::dlerror();
        std::cerr << "Warning: [plugins] " << path << ": missing "
                  << kPluginRegisterSymbol << " symbol"
                  << (err != nullptr ? err : "") << "\n";
        ::dlclose(handle);
        return false;
    }

    const auto entry = reinterpret_cast<RegisterEntry>(symbol);
    if (!finish_registration(entry, handle, path)) {
        ::dlclose(handle);
        return false;
    }

    loaded_paths_.push_back(key);
    return true;
#else
    std::cerr << "Warning: [plugins] shared-library loading requires dlfcn "
                 "(POSIX); cannot load " << path << "\n";
    return false;
#endif
}

std::size_t PluginManager::scan_directory(const std::filesystem::path& directory) {
    std::error_code ec;
    if (!std::filesystem::is_directory(directory, ec) || ec) {
        std::cerr << "Warning: [plugins] drop-in directory not found: "
                  << directory << "\n";
        return 0;
    }

    std::vector<std::filesystem::path> candidates;
    for (std::filesystem::directory_iterator it(directory, ec), end; it != end;
         it.increment(ec)) {
        if (ec) break;
        if (!it->is_regular_file(ec) || ec) continue;
        if (it->path().extension() != ".so") continue;
        candidates.push_back(it->path());
    }
    if (ec) {
        std::cerr << "Warning: [plugins] scanning " << directory << " failed: "
                  << ec.message() << "\n";
        return 0;
    }

    // Deterministic order: drop-in folder contents by file name.
    std::sort(candidates.begin(), candidates.end(),
              [](const std::filesystem::path& a, const std::filesystem::path& b) {
                  return a.filename() < b.filename();
              });

    std::size_t loaded = 0;
    for (const auto& candidate : candidates) {
        if (load_shared_library(candidate)) {
            ++loaded;
        }
    }
    return loaded;
}

std::size_t PluginManager::autoload_from_config(const confy::Config& config) {
    std::size_t loaded = 0;

    // Explicit libraries first, then the drop-in folder (its scan skips
    // anything the explicit list already loaded).
    const auto libraries = config.get<std::vector<std::string>>("plugins.libraries", {});
    for (const auto& library : libraries) {
        if (!library.empty() && load_shared_library(library)) {
            ++loaded;
        }
    }

    const auto directory = config.get<std::string>("plugins.directory", "");
    if (!directory.empty()) {
        loaded += scan_directory(directory);
    }
    return loaded;
}

bool PluginManager::register_in_process(RegisterEntry entry, std::string_view origin) {
    if (entry == nullptr) {
        std::cerr << "Warning: [plugins] " << origin << ": null register entry\n";
        return false;
    }
    return finish_registration(entry, nullptr, std::filesystem::path(origin));
}

// ----------------------------------------------------------------------------
// Component binding
// ----------------------------------------------------------------------------

std::size_t PluginManager::bind_registry(core::ComponentRegistry* registry) {
    registry_ = registry;
    if (registry == nullptr) {
        return 0;
    }

    // Replay deferred registrations: successes are consumed, conflicts stay
    // pending for the next bind (the registry may differ per arena).
    std::size_t applied = 0;
    for (auto it = pending_.begin(); it != pending_.end();) {
        auto id = registry->register_component(it->name, it->element_size,
                                               it->element_align);
        if (id.has_value()) {
            ++applied;
            it = pending_.erase(it);
        } else {
            std::cerr << "Warning: [plugins] component '" << it->name
                      << "' conflicts with the bound registry; keeping pending\n";
            ++it;
        }
    }
    return applied;
}

const LoadedPlugin* PluginManager::find_plugin(std::string_view name) const {
    for (const auto& plugin : plugins_) {
        if (plugin.name == name) {
            return &plugin;
        }
    }
    return nullptr;
}

// ----------------------------------------------------------------------------
// Registration internals
// ----------------------------------------------------------------------------

aprn_plugin_api_t PluginManager::make_api() noexcept {
    return aprn_plugin_api_t{
        kPluginAbiVersion,
        static_cast<void*>(this),
        &PluginManager::hook_register_component,
        &PluginManager::hook_register_graph_algorithm,
        &PluginManager::hook_register_importer,
        &PluginManager::hook_register_visual_lens,
        &PluginManager::hook_log,
    };
}

bool PluginManager::finish_registration(RegisterEntry entry, void* handle,
                                       const std::filesystem::path& source) {
    // Watermarks: if the entry registers capabilities and then fails
    // (bad descriptor, duplicate name, exception), roll the borrowed
    // registries back so no dangling entries survive.
    const std::size_t algorithms_before = algorithms_.size();
    const std::size_t importers_before  = importers_.size();
    const std::size_t lenses_before      = lenses_.size();
    const std::size_t pending_before     = pending_.size();

    const auto rollback = [&] {
        algorithms_.resize(algorithms_before);
        importers_.resize(importers_before);
        lenses_.resize(lenses_before);
        pending_.resize(pending_before);
    };

    current_origin_ = source.string();
    const aprn_plugin_api_t api = make_api();

    const aprn_plugin_descriptor_t* descriptor = nullptr;
    try {
        descriptor = entry(&api);
    } catch (const std::exception& e) {
        std::cerr << "Warning: [plugins] " << source
                  << ": register entry threw: " << e.what() << "\n";
        rollback();
        return false;
    } catch (...) {
        std::cerr << "Warning: [plugins] " << source
                  << ": register entry threw an unknown exception\n";
        rollback();
        return false;
    }

    if (descriptor == nullptr || descriptor->name == nullptr ||
        descriptor->version == nullptr) {
        std::cerr << "Warning: [plugins] " << source
                  << ": rejected (null descriptor or ABI mismatch)\n";
        rollback();
        return false;
    }

    if (find_plugin(descriptor->name) != nullptr) {
        std::cerr << "Warning: [plugins] " << descriptor->name
                  << ": already loaded; skipping duplicate\n";
        rollback();
        return false;
    }

    plugins_.push_back(LoadedPlugin{descriptor->name, descriptor->version,
                                   descriptor->kind, handle, source});
    std::cerr << "[plugins] loaded " << descriptor->name << " v"
              << descriptor->version << " (" << plugin_kind_name(descriptor->kind)
              << ") from " << source << "\n";
    return true;
}

// ----------------------------------------------------------------------------
// Hook implementations (called from inside plugin modules)
// ----------------------------------------------------------------------------

uint32_t PluginManager::hook_register_component(void* host, const char* name,
                                               uint32_t element_size,
                                               uint32_t element_align) noexcept {
    auto* self = static_cast<PluginManager*>(host);
    if (self == nullptr || name == nullptr || name[0] == '\0') {
        return kInvalidComponentType;
    }
    try {
        if (self->registry_ != nullptr) {
            auto id = self->registry_->register_component(name, element_size,
                                                          element_align);
            if (id.has_value()) {
                return *id;
            }
            std::cerr << "Warning: [plugins] " << name
                      << ": size/alignment conflict with the registry\n";
            return kInvalidComponentType;
        }
        // No registry bound yet (e.g. CLI autoload before any arena is
        // open): defer and replay on bind_registry.
        self->pending_.push_back(
            PendingComponent{name, element_size, element_align});
        return kInvalidComponentType;
    } catch (...) {
        return kInvalidComponentType;
    }
}

int32_t PluginManager::hook_register_graph_algorithm(void* host, const char* name,
                                                    void* instance) noexcept {
    auto* self = static_cast<PluginManager*>(host);
    if (self == nullptr || name == nullptr || name[0] == '\0' ||
        instance == nullptr) {
        return -1;
    }
    try {
        auto* algorithm = static_cast<IGraphAlgorithm*>(instance);
        self->algorithms_.push_back(RegisteredGraphAlgorithm{name, algorithm});
        return static_cast<int32_t>(self->algorithms_.size() - 1);
    } catch (...) {
        return -1;
    }
}

int32_t PluginManager::hook_register_importer(void* host, const char* name,
                                             void* instance) noexcept {
    auto* self = static_cast<PluginManager*>(host);
    if (self == nullptr || name == nullptr || name[0] == '\0' ||
        instance == nullptr) {
        return -1;
    }
    try {
        auto* importer = static_cast<IImporter*>(instance);
        self->importers_.push_back(RegisteredImporter{name, importer});
        return static_cast<int32_t>(self->importers_.size() - 1);
    } catch (...) {
        return -1;
    }
}

int32_t PluginManager::hook_register_visual_lens(void* host, const char* name,
                                                void* instance) noexcept {
    auto* self = static_cast<PluginManager*>(host);
    if (self == nullptr || name == nullptr || name[0] == '\0' ||
        instance == nullptr) {
        return -1;
    }
    try {
        auto* lens = static_cast<IVisualLens*>(instance);
        self->lenses_.push_back(RegisteredVisualLens{name, lens});
        return static_cast<int32_t>(self->lenses_.size() - 1);
    } catch (...) {
        return -1;
    }
}

void PluginManager::hook_log(void* host, const char* message) noexcept {
    auto* self = static_cast<PluginManager*>(host);
    if (self == nullptr || message == nullptr) {
        return;
    }
    std::cerr << "[plugins] " << self->current_origin_ << ": " << message << "\n";
}

} // namespace apeiron::systems
