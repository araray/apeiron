// include/apeiron/viz/VizEngine.hpp
// ============================================================================
// Apeiron — VizEngine (viz spec §3.2)
// ============================================================================
//
// Owns the SDL3 window + OpenGL context + Dear ImGui lifecycle, plus the
// frame loop's fixed skeleton (poll → new-frame → app callback → render →
// swap). The per-frame application logic (canvas, overlay panels, camera
// input) is a callback so the engine stays UI-policy-free.
//
// The header is SDL/ImGui-free (SDL_Window only forward-declared); the
// implementation is the sole SDL3-facing TU of the viz layer.
//
// ============================================================================

#pragma once

#include <functional>

struct SDL_Window;

namespace apeiron::viz {

class VizEngine {
public:
    struct Options {
        const char* title = "Apeiron-Viz";
        int width  = 1280;
        int height = 800;
    };

    /// Per-frame app hook: draw ImGui content / drive the camera. Return
    /// false to end the loop (the ESC / window-close paths are handled
    /// by the engine itself).
    using FrameFn = std::function<bool()>;

    /// SDL3 video init, GL 3.3-core context, window, ImGui context + the
    /// SDL3/OpenGL3 backends, dark theme. On failure the reason is left
    /// in last_error() and nothing needs shutdown().
    // (Two overloads rather than `= {}`: GCC <14 rejects default
    // arguments that need a nested NSDMI'd struct's implicit ctor.)
    bool init();
    bool init(const Options& options);

    /// Run the frame loop until quit (window close / ESC / callback).
    void run(FrameFn per_frame);

    /// Full teardown in reverse init order (idempotent).
    void shutdown();

    /// Drawable size in pixels (call once per frame for the viewport).
    void drawable_size(int& w, int& h) const;

    /// Failure reason of the last init() ("" on success).
    [[nodiscard]] const char* last_error() const { return error_; }

private:
    SDL_Window* window_ = nullptr;
    void* gl_context_ = nullptr;
    bool imgui_up_ = false;
    const char* error_ = "";
};

} // namespace apeiron::viz
