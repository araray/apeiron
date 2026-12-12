// include/apeiron/viz/VizEngine.hpp
// ============================================================================
// Apeiron — VizEngine (viz spec §3.2, §4.7, §7.1)
// ============================================================================
//
// Owns the SDL3 window + OpenGL context + Dear ImGui lifecycle, plus the
// frame loop's fixed skeleton (poll → new-frame → app callback → render →
// swap). The per-frame application logic (layout stepping, canvas, overlay
// panels, camera input) is a callback so the engine stays UI-policy-free.
//
// The engine also paces itself per §7.1: target_fps = 0 lets vsync drive
// the loop; a positive cap turns vsync off and delays each frame to the
// frame period. The GL clear color is theme-owned (§4.7 canvas
// background) and set through set_clear_color().
//
// The header is SDL/ImGui-free (SDL_Window only forward-declared); the
// implementation is the sole SDL3-facing TU of the viz layer.
//
// ============================================================================

#pragma once

#include <functional>
#include <string>

struct SDL_Window;

namespace apeiron::viz {

class VizEngine {
public:
    struct Options {
        const char* title = "Apeiron-Viz";
        int width  = 1280;
        int height = 800;
        /// §4.7 theme name: "dark" (default), "light", "solarized".
        const char* theme = "dark";
        /// §7.1 target frame rate: 0 = vsync; > 0 = cap via delay (vsync off).
        int target_fps = 0;
        /// §7.1 MSAA sample count: 0 = off, 2/4/8 = MSAA.
        int msaa_samples = 0;
    };

    /// Per-frame app hook: draw ImGui content / drive the camera. Return
    /// false to end the loop (the ESC / window-close paths are handled
    /// by the engine itself).
    using FrameFn = std::function<bool()>;

    /// SDL3 video init, GL 3.3-core context, window, ImGui context + the
    /// SDL3/OpenGL3 backends, theme. On failure the reason is left
    /// in last_error() and nothing needs shutdown().
    // (Two overloads rather than `= {}`: GCC <14 rejects default
    // arguments that need a nested NSDMI'd struct's implicit ctor.)
    bool init();
    bool init(const Options& options);

    /// Run the frame loop until quit (window close / ESC / callback).
    /// With Options::target_fps > 0 the loop is paced to the cap.
    void run(FrameFn per_frame);

    /// Full teardown in reverse init order (idempotent).
    void shutdown();

    /// Drawable size in pixels (call once per frame for the viewport).
    void drawable_size(int& w, int& h) const;

    /// GL clear color (the theme's canvas background, §4.7).
    void set_clear_color(float r, float g, float b, float a);

    /// Capture the current default framebuffer to `path` as a PNG
    /// (viz spec phase 10 item 4): glReadPixels of the whole drawable,
    /// rows flipped to PNG's top-down order, encoded through
    /// apeiron::viz::write_png. Reads the framebuffer AS IT IS NOW —
    /// for a complete frame (canvas + every floating window) use
    /// request_screenshot(), which run() flushes at the right point in
    /// the frame. false when the engine is down, the drawable is
    /// degenerate, or the write refuses (see write_png). With MSAA
    /// granted, the read resolves one sample per pixel — good enough
    /// for a screenshot.
    [[nodiscard]] bool screenshot_png(const std::string& path);

    /// Queue `path` for capture: run() performs it at the end of the
    /// next completed frame — after ImGui's draw data is submitted,
    /// before the buffer swap — so the PNG holds exactly the frame the
    /// user just saw. A new request replaces an older unflushed one.
    void request_screenshot(const std::string& path) {
        pending_screenshot_ = path;
    }

    /// Failure reason of the last init() ("" on success).
    [[nodiscard]] const char* last_error() const { return error_; }

private:
    SDL_Window* window_ = nullptr;
    void* gl_context_ = nullptr;
    bool imgui_up_ = false;
    int target_fps_ = 0;
    float clear_color_[4] = {0.039f, 0.055f, 0.102f, 1.0f};
    std::string pending_screenshot_;  // request_screenshot() → run()'s flush
    const char* error_ = "";
};

} // namespace apeiron::viz
