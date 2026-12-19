// include/apeiron/systems/PluginManager.hpp
// ============================================================================
// Apeiron — Plugin Architecture (T2-16)
// ============================================================================
//
// Registry of runtime-loadable plugins (spec v1r1 §Plug-in and Extension
// Mechanisms). A plugin is a shared library that exports one entry
// point, `aprn_plugin_register`, through a stable C ABI:
//
//   - The host hands the entry a table of function pointers
//     (`aprn_plugin_api_t`: register_component / register_graph_algorithm /
//     register_importer / register_visual_lens / log).
//   - The plugin registers its capabilities through that table and returns
//     a borrowed descriptor (`aprn_plugin_descriptor_t`: name, version,
//     kind) that must stay valid for the module's lifetime.
//
// Loading paths:
//   - dlopen: PluginManager::load_shared_library() / scan_directory()
//     (the "drop a .so into a folder" story) / autoload_from_config().
//   - In-process: register_in_process() invokes the same C-ABI entry
//     without dlopen (tests, embedded builds).
//
// Isolation seams (spec §Plug-in Mechanisms: "The core defines interfaces
// or abstract base classes"): IGraphAlgorithm, IImporter and IVisualLens
// are the minimal abstract bases the three plugin kinds implement. Deep
// integration (CQL dispatch to plugin algorithms, TUI lens panes,
// IngestPipeline importers) is a documented follow-up; the interfaces
// are deliberately small.
//
// Same-compiler caveat: interface instances cross the dlopen boundary as
// borrowed `void*` that the host casts back to the abstract base. The
// vtable layout therefore requires host and plugins to be built with the
// same compiler and ABI (in-tree builds always are).
//
// Thread safety: NOT thread-safe (like every other Apeiron subsystem).
//
// ============================================================================

#pragma once

#include "apeiron/core/ComponentRegistry.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace confy {
class Config;
}

// ============================================================================
// Plugin C ABI
// ============================================================================
//
// Everything in this section is standard-layout POD with C-compatible
// field types, mirroring the conventions of apeiron/bindings/apeiron_c.h.
// Only the entry function needs extern "C" linkage; the structs are
// layout-stable by construction. This header is C++-only (the abstract
// interfaces below are C++ classes), so plugins are C++ translation
// units even though they talk through this C-shaped contract.
// ============================================================================

extern "C" {

/// ABI version of the plugin contract. Bump when the layout of
/// aprn_plugin_api_t / aprn_plugin_descriptor_t or the hook signatures
/// change; plugins refuse to register against an incompatible host.
enum {
    APRN_PLUGIN_ABI_VERSION = 1,
};

/// Plugin capability kinds (values are part of the C ABI — append only,
/// never renumber).
enum aprn_plugin_kind {
    APRN_PLUGIN_KIND_OTHER           = 0, ///< Unclassified plugin
    APRN_PLUGIN_KIND_COMPONENT       = 1, ///< Registers component columns
    APRN_PLUGIN_KIND_GRAPH_ALGORITHM = 2, ///< Registers IGraphAlgorithm instances
    APRN_PLUGIN_KIND_IMPORTER        = 3, ///< Registers IImporter instances
    APRN_PLUGIN_KIND_VISUAL_LENS     = 4, ///< Registers IVisualLens instances
};

/// Descriptor every plugin returns from its register entry point.
///
/// All storage is borrowed from the plugin module and must remain valid
/// until the module is unloaded.
typedef struct aprn_plugin_descriptor_t {
    const char* name;    ///< Plugin name (e.g. "sentiment_component")
    const char* version; ///< Version string (e.g. "0.1.0"); never null
    int32_t     kind;    ///< One of enum aprn_plugin_kind
} aprn_plugin_descriptor_t;

/// Host-to-plugin function-pointer table, filled by PluginManager.
///
/// The table a register entry receives belongs to its PluginManager and
/// stays valid, unchanged, for as long as that manager lives: a plugin may
/// keep the pointer and call `log` or the register hooks later.
///
/// `host` is the opaque PluginManager* the hooks pass back as their first
/// argument; plugins must treat it as opaque. Hooks are noexcept on the
/// host side; plugins must not throw out of the register entry either.
typedef struct aprn_plugin_api_t {
    /// ABI version the host was built with (kPluginAbiVersion).
    uint32_t abi_version;

    /// Opaque PluginManager* — pass back as the hooks' first argument.
    void* host;

    /// Register (or find, idempotently) a component column in the
    /// manager's bound arena registry.
    ///
    /// @param name          Component name (max 31 chars + null on disk).
    /// @param element_size   sizeof of one component element.
    /// @param element_align  alignof of one component element.
    /// @returns The ComponentTypeId, or kInvalidComponentType when no
    ///          registry is bound yet (the request is deferred and replayed
    ///          on bind_registry) or on a size/alignment conflict.
    uint32_t (*register_component)(void* host, const char* name,
                                   uint32_t element_size, uint32_t element_align);

    /// Register a graph-algorithm instance (must implement
    /// apeiron::systems::IGraphAlgorithm; borrowed, owned by the plugin).
    /// @returns An algorithm handle (index) >= 0, or -1 on rejection.
    int32_t (*register_graph_algorithm)(void* host, const char* name, void* instance);

    /// Register an importer instance (must implement
    /// apeiron::systems::IImporter; borrowed, owned by the plugin).
    /// @returns An importer handle (index) >= 0, or -1 on rejection.
    int32_t (*register_importer)(void* host, const char* name, void* instance);

    /// Register a visual-lens instance (must implement
    /// apeiron::systems::IVisualLens; borrowed, owned by the plugin).
    /// @returns A lens handle (index) >= 0, or -1 on rejection.
    int32_t (*register_visual_lens)(void* host, const char* name, void* instance);

    /// Structured log line (host prefixes it with the plugin's origin).
    void (*log)(void* host, const char* message);

} aprn_plugin_api_t;

/// The register entry symbol every plugin module exports.
///
/// The plugin receives the host API table, registers its capabilities
/// through it, and returns its descriptor (borrowed storage), or null to
/// refuse registration (e.g. on an ABI mismatch — the host then rejects
/// the module without crashing).
extern "C" const aprn_plugin_descriptor_t*
aprn_plugin_register(const aprn_plugin_api_t* api);

} // extern "C"

namespace apeiron::systems {

/// ABI version paired with aprn_plugin_api_t::abi_version.
inline constexpr uint32_t kPluginAbiVersion = APRN_PLUGIN_ABI_VERSION;

/// The dlsym'ed register symbol name (aprn_plugin_register).
inline constexpr const char* kPluginRegisterSymbol = "aprn_plugin_register";

/// Human-readable name for a plugin kind (out-of-range values → "unknown").
[[nodiscard]] const char* plugin_kind_name(int32_t kind) noexcept;

// ============================================================================
// Isolation Seams — Abstract Plugin Interfaces
// ============================================================================

/// Adjacency snapshot handed to graph-algorithm plugins (CSR layout).
///
/// `offsets` has length node_count + 1 (null → empty graph); the
/// neighbors of node i are targets[offsets[i] .. targets[offsets[i+1]-1].
/// Plain-data POD so the layout is stable across the plugin boundary.
struct GraphSnapshot {
    uint32_t         node_count = 0;  ///< Nodes are ids in [0, node_count)
    const uint64_t*    offsets    = nullptr; ///< Length node_count + 1
    const uint32_t*    targets    = nullptr; ///< Length offsets[node_count]
};

/// Graph-algorithm plugin (e.g. a link predictor).
///
/// Implementations live inside the plugin module; the host borrows the
/// instance from register_graph_algorithm and calls it through this
/// interface until the module is unloaded.
class IGraphAlgorithm {
public:
    virtual ~IGraphAlgorithm() = default;

    /// Score a candidate edge (u, v); higher = more plausible.
    [[nodiscard]] virtual float score_candidate(
        uint32_t u, uint32_t v, const GraphSnapshot& graph) const = 0;
};

/// Importer plugin: parses one file into labeled text records.
///
/// The seam is deliberately minimal; wiring into IngestPipeline
/// (format dispatch, chunking, embedding) is a follow-up.
class IImporter {
public:
    /// Sink receiving one parsed record (label + text payload).
    using Sink = std::function<void(std::string_view label, std::string_view text)>;

    virtual ~IImporter() = default;

    /// @returns true when `path` looks like this importer's format.
    [[nodiscard]] virtual bool accepts(std::string_view path) const = 0;

    /// Parse `path`, emitting records through `sink`.
    /// @returns false on hard errors (skipped records are the
    ///          implementation's choice, reported through log()).
    virtual bool import_file(std::string_view path, const Sink& sink) = 0;
};

/// A 2D point handed to visual-lens plugins.
struct LensPoint {
    float x = 0.0f;  ///< Horizontal position (column space)
    float y = 0.0f;  ///< Vertical position (row space)
};

/// Target frame geometry for visual-lens rendering.
struct LensViewport {
    uint32_t width  = 0;  ///< Frame width in cells
    uint32_t height = 0;  ///< Frame height in cells
};

/// Visual-lens plugin: renders points into a character frame.
///
/// Integration with the TUI's BrailleCanvas is a follow-up; the lens
/// contract is the minimal render call.
class IVisualLens {
public:
    virtual ~IVisualLens() = default;

    /// Render `points` into `out_frame` as exactly
    /// viewport.width * viewport.height row-major characters
    /// (no newlines; the host composes frames).
    virtual void render(std::span<const LensPoint> points,
                        const LensViewport& viewport,
                        std::string& out_frame) const = 0;
};

// ============================================================================
// Registry Entries
// ============================================================================

/// A plugin module loaded into the process.
struct LoadedPlugin {
    std::string             name;    ///< From the descriptor
    std::string             version; ///< From the descriptor
    int32_t                 kind = APRN_PLUGIN_KIND_OTHER; ///< Capability kind
    void*                    handle = nullptr; ///< dlopen handle (null: in-process)
    std::filesystem::path    source;  ///< .so path, or in-process origin label
};

/// A graph algorithm registered by a plugin (instance borrowed from the
/// plugin module — do not use after the manager is destroyed).
struct RegisteredGraphAlgorithm {
    std::string       name;      ///< Registered name (e.g. "common_neighbor")
    IGraphAlgorithm*   algorithm; ///< Borrowed instance
};

/// An importer registered by a plugin (borrowed instance).
struct RegisteredImporter {
    std::string name;
    IImporter*   importer;
};

/// A visual lens registered by a plugin (borrowed instance).
struct RegisteredVisualLens {
    std::string  name;
    IVisualLens*  lens;
};

/// A component registration deferred until a registry is bound.
struct PendingComponent {
    std::string name;          ///< Component name
    uint32_t    element_size;  ///< sizeof of one element
    uint32_t    element_align; ///< alignof of one element
};

// ============================================================================
// PluginManager
// ============================================================================

/// Registry of loaded plugins and the capabilities they registered.
///
/// Component registration model:
///   - With a bound ComponentRegistry (bind_registry / registry ctor),
///     the register_component hook registers straight into the arena and
///     returns the live ComponentTypeId.
///   - Without one (e.g. CLI autoload, which runs before any arena is
///     open), the request is recorded as pending; binding a registry
///     replays every pending request (idempotent; conflicts are logged
///     and stay pending for the next bind).
///
/// Lifetime:
///   - The destructor dlcloses every dlopened module in reverse load
///     order. After destruction, every borrowed instance handed out by
///     the accessors is dangling — keep the manager alive for as long
///     as plugin capabilities are used.
///   - Not copyable (would double-dlclose); not movable for the same
///     reason (plugins cache the API table's `host` pointer).
class PluginManager {
public:
    /// Signature of a plugin register entry (matches aprn_plugin_register).
    using RegisterEntry = const aprn_plugin_descriptor_t* (*)(const aprn_plugin_api_t*);

    /// Construct without a bound registry (component requests defer).
    PluginManager() = default;

    /// Construct with a live component registry bound.
    explicit PluginManager(core::ComponentRegistry* registry);

    /// dlclose every loaded module (see class doc for ordering).
    ~PluginManager();

    PluginManager(const PluginManager&) = delete;
    PluginManager& operator=(const PluginManager&) = delete;
    PluginManager(PluginManager&&) = delete;
    PluginManager& operator=(PluginManager&&) = delete;

    /// The process-lifetime manager: created on first use, destroyed at
    /// exit. Startup autoload and ArenaSession::open's registry binding
    /// both go through it, so autoloaded plugins' deferred components
    /// materialize in the opened writable arena.
    [[nodiscard]] static PluginManager& process() noexcept;

    // -- Loading -------------------------------------------------------------

    /// dlopen one plugin shared library, resolve aprn_plugin_register,
    /// invoke it and record the result.
    ///
    /// Re-loading a path already loaded (or a name already registered)
    /// is rejected with a log line and returns false.
    [[nodiscard]] bool load_shared_library(const std::filesystem::path& path);

    /// Load every *.so in `directory` (the drop-in folder story).
    /// Files are visited in sorted order for determinism.
    /// @returns Number of plugins newly loaded.
    [[nodiscard]] std::size_t scan_directory(const std::filesystem::path& directory);

    /// Read the [plugins] config keys and load what they name:
    ///   plugins.libraries — explicit .so paths (array of strings)
    ///   plugins.directory — folder scanned for *.so (string)
    /// Both default to empty (no autoload).
    /// @returns Number of plugins newly loaded.
    [[nodiscard]] std::size_t autoload_from_config(const confy::Config& config);

    /// Invoke a plugin entry in-process (no dlopen): tests and embedded
    /// builds. Same protocol as the dlopen path.
    /// @param entry  The register entry (e.g. &aprn_plugin_register).
    /// @param origin Label recorded as the plugin's source.
    [[nodiscard]] bool register_in_process(RegisterEntry entry, std::string_view origin);

    // -- Component binding ---------------------------------------------------

    /// Bind a component registry and replay every pending component
    /// registration into it (idempotent; conflicts are logged and stay
    /// pending). Passing null unbinds — later requests defer again.
    /// @returns Number of pending registrations applied.
    [[nodiscard]] std::size_t bind_registry(core::ComponentRegistry* registry);

    /// The bound registry, or null when requests are deferring.
    [[nodiscard]] core::ComponentRegistry* bound_registry() const noexcept {
        return registry_;
    }

    // -- Registry access -----------------------------------------------------

    /// All loaded plugins, in load order.
    [[nodiscard]] std::span<const LoadedPlugin> plugins() const noexcept {
        return plugins_;
    }

    /// Graph algorithms registered so far (instances borrowed).
    [[nodiscard]] std::span<const RegisteredGraphAlgorithm> graph_algorithms() const noexcept {
        return algorithms_;
    }

    /// Importers registered so far (instances borrowed).
    [[nodiscard]] std::span<const RegisteredImporter> importers() const noexcept {
        return importers_;
    }

    /// Visual lenses registered so far (instances borrowed).
    [[nodiscard]] std::span<const RegisteredVisualLens> visual_lenses() const noexcept {
        return lenses_;
    }

    /// Component registrations still waiting for a bound registry.
    [[nodiscard]] std::span<const PendingComponent> pending_components() const noexcept {
        return pending_;
    }

    /// Find a loaded plugin by name, or null.
    [[nodiscard]] const LoadedPlugin* find_plugin(std::string_view name) const;

    /// Number of loaded plugins.
    [[nodiscard]] std::size_t plugin_count() const noexcept {
        return plugins_.size();
    }

private:
    /// Build the host API table for one registration call.
    [[nodiscard]] aprn_plugin_api_t make_api() noexcept;

    /// Shared tail of load_shared_library / register_in_process: build the
    /// API table, invoke the entry, validate and record the descriptor.
    [[nodiscard]] bool finish_registration(RegisterEntry entry, void* handle,
                                          const std::filesystem::path& source);

    // -- Hook implementations (static: match the C fn-pointer types) ---------

    static uint32_t hook_register_component(void* host, const char* name,
                                            uint32_t element_size,
                                            uint32_t element_align) noexcept;
    static int32_t hook_register_graph_algorithm(void* host, const char* name,
                                                void* instance) noexcept;
    static int32_t hook_register_importer(void* host, const char* name,
                                         void* instance) noexcept;
    static int32_t hook_register_visual_lens(void* host, const char* name,
                                             void* instance) noexcept;
    static void hook_log(void* host, const char* message) noexcept;

    core::ComponentRegistry* registry_ = nullptr; ///< Bound registry (nullable)

    std::vector<LoadedPlugin> plugins_;             ///< Load-order plugin list
    std::vector<RegisteredGraphAlgorithm> algorithms_; ///< Borrowed instances
    std::vector<RegisteredImporter> importers_;       ///< Borrowed instances
    std::vector<RegisteredVisualLens> lenses_;         ///< Borrowed instances
    std::vector<PendingComponent> pending_;             ///< Deferred components
    std::vector<std::filesystem::path> loaded_paths_;   ///< dlopen dedup guard
    std::string current_origin_; ///< Log prefix while an entry is running
    /// The table every register entry receives; lives as long as the manager,
    /// so a plugin that keeps the pointer never reads a dead stack frame.
    aprn_plugin_api_t api_ = make_api();
};

} // namespace apeiron::systems
