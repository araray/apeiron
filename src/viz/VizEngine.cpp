// src/viz/VizEngine.cpp
// ============================================================================
// Apeiron — VizEngine implementation (viz spec §3.2, §4.7, §7.1)
// ============================================================================
//
// The SDL3-facing TU: window, OpenGL 3.3-core context, ImGui lifecycle and
// the fixed frame-loop skeleton. All application drawing happens in the
// per-frame callback the caller installs. Frame pacing: vsync when
// target_fps = 0, otherwise a drift-free delay deadline per §7.1.
//
// ============================================================================

#include "apeiron/viz/VizEngine.hpp"

#include "apeiron/viz/GraphExport.hpp"
#include "apeiron/viz/Theme.hpp"

// SDL3 + ImGui under the project's -Wconversion/-Wsign-conversion regime:
// wrap the includes (the msgpack precedent).
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include <SDL3/SDL.h>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_opengl3.h>
#include <implot.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <GL/gl.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace apeiron::viz {

bool VizEngine::init() { return init(Options{}); }

bool VizEngine::init(const Options& options) {
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        error_ = SDL_GetError();
        return false;
    }

    // OpenGL 3.3 core (spec §3.2.2 minimum).
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, 0);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);

    // §7.1 msaa_samples: 0 = off; otherwise request an MSAA buffer.
    if (options.msaa_samples > 0) {
        SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 1);
        SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, options.msaa_samples);
    } else {
        SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 0);
        SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 0);
    }

    window_ = SDL_CreateWindow(options.title, options.width, options.height,
                              SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
    if (!window_) {
        error_ = SDL_GetError();
        SDL_Quit();
        return false;
    }

    gl_context_ = SDL_GL_CreateContext(window_);
    if (!gl_context_) {
        error_ = SDL_GetError();
        SDL_DestroyWindow(window_);
        window_ = nullptr;
        SDL_Quit();
        return false;
    }
    if (!SDL_GL_MakeCurrent(window_, static_cast<SDL_GLContext>(gl_context_))) {
        error_ = SDL_GetError();
        SDL_GL_DestroyContext(static_cast<SDL_GLContext>(gl_context_));
        gl_context_ = nullptr;
        SDL_DestroyWindow(window_);
        window_ = nullptr;
        SDL_Quit();
        return false;
    }
    if (options.msaa_samples > 0) {
        glEnable(GL_MULTISAMPLE);  // harmless if the driver granted no buffer
    }

    // Frame pacing (§7.1): vsync unless a target-fps cap paces us itself.
    target_fps_ = options.target_fps;
    SDL_GL_SetSwapInterval(target_fps_ > 0 ? 0 : 1);  // ignore failure

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    if (!ImGui_ImplSDL3_InitForOpenGL(window_, gl_context_)) {
        error_ = "ImGui SDL3 backend init failed";
        ImGui::DestroyContext();
        SDL_GL_DestroyContext(static_cast<SDL_GLContext>(gl_context_));
        gl_context_ = nullptr;
        SDL_DestroyWindow(window_);
        window_ = nullptr;
        SDL_Quit();
        return false;
    }
    if (!ImGui_ImplOpenGL3_Init("#version 330")) {
        error_ = "ImGui OpenGL3 backend init failed";
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        SDL_GL_DestroyContext(static_cast<SDL_GLContext>(gl_context_));
        gl_context_ = nullptr;
        SDL_DestroyWindow(window_);
        window_ = nullptr;
        SDL_Quit();
        return false;
    }
    imgui_up_ = true;
    ImPlot::CreateContext();

    // §4.7 theme: palette into the ImGui style, canvas background into the
    // GL clear color (unknown theme names fall back to dark).
    const Theme& theme = theme_by_name(options.theme);
    apply_theme(theme);
    set_clear_color(theme.background.x, theme.background.y,
                    theme.background.z, theme.background.w);
    error_ = "";
    return true;
}

void VizEngine::run(FrameFn per_frame) {
    bool done = false;

    // §7.1 target_fps: a positive cap paces the loop with a deadline that
    // advances one frame period per frame (no drift accumulation). SDL_Delay
    // has millisecond granularity, so the cap lands within ~1 ms.
    const bool cap_fps = target_fps_ > 0;
    const auto frame_period =
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(1.0) /
            static_cast<double>(std::max(target_fps_, 1)));
    auto deadline = std::chrono::steady_clock::now();

    while (!done) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            ImGui_ImplSDL3_ProcessEvent(&event);
            if (event.type == SDL_EVENT_QUIT) {
                done = true;
            } else if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED &&
                       event.window.windowID == SDL_GetWindowID(window_)) {
                done = true;
            } else if (event.type == SDL_EVENT_KEY_DOWN &&
                       event.key.key == SDLK_ESCAPE) {
                done = true;
            }
        }

        int pw = 0;
        int ph = 0;
        SDL_GetWindowSizeInPixels(window_, &pw, &ph);
        glViewport(0, 0, pw, ph);
        glClearColor(clear_color_[0], clear_color_[1], clear_color_[2],
                    clear_color_[3]);
        glClear(GL_COLOR_BUFFER_BIT);

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        if (per_frame && !per_frame()) done = true;

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        // Phase 10 item 4: flush a queued screenshot now — the back
        // buffer holds the complete frame (canvas + every window) and
        // the swap would leave it undefined.
        if (!pending_screenshot_.empty()) {
            if (!screenshot_png(pending_screenshot_)) {
                std::fprintf(stderr,
                              "aprn-viz: screenshot '%s' failed\n",
                              pending_screenshot_.c_str());
            }
            pending_screenshot_.clear();
        }
        SDL_GL_SwapWindow(window_);

        if (cap_fps) {
            deadline += frame_period;
            const auto now = std::chrono::steady_clock::now();
            if (deadline > now) {
                const double rem_ms =
                    std::chrono::duration<double, std::milli>(deadline - now)
                        .count();
                SDL_Delay(static_cast<Uint32>(rem_ms));
            } else {
                deadline = now;  // behind schedule: drop the debt
            }
        }
    }
}

void VizEngine::shutdown() {
    if (imgui_up_) {
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        imgui_up_ = false;
    }
    if (ImPlot::GetCurrentContext()) ImPlot::DestroyContext();
    if (ImGui::GetCurrentContext()) ImGui::DestroyContext();
    if (gl_context_) {
        SDL_GL_DestroyContext(static_cast<SDL_GLContext>(gl_context_));
        gl_context_ = nullptr;
    }
    if (window_) {
        SDL_DestroyWindow(window_);
        window_ = nullptr;
    }
    SDL_Quit();
}

void VizEngine::drawable_size(int& w, int& h) const {
    SDL_GetWindowSizeInPixels(window_, &w, &h);
}

void VizEngine::set_clear_color(float r, float g, float b, float a) {
    clear_color_[0] = r;
    clear_color_[1] = g;
    clear_color_[2] = b;
    clear_color_[3] = a;
}

bool VizEngine::screenshot_png(const std::string& path) {
    if (!window_ || !gl_context_) return false;
    int pw = 0;
    int ph = 0;
    SDL_GetWindowSizeInPixels(window_, &pw, &ph);
    if (pw <= 0 || ph <= 0) return false;

    // 3 bytes per pixel, tightly packed: GL's default PACK_ALIGNMENT of 4
    // would pad every row whose byte width is not a multiple of 4.
    std::vector<std::uint8_t> pixels(
        static_cast<std::size_t>(pw) * static_cast<std::size_t>(ph) * 3u);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, pw, ph, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());

    // GL's origin is bottom-left; PNG rows run top-down. Flip in place.
    const std::size_t row_bytes = static_cast<std::size_t>(pw) * 3u;
    const std::size_t rows = static_cast<std::size_t>(ph);
    for (std::size_t y = 0; y < rows / 2; ++y) {
        const auto front = pixels.begin() +
                         static_cast<std::ptrdiff_t>(y * row_bytes);
        const auto back =
            pixels.begin() +
            static_cast<std::ptrdiff_t>((rows - 1u - y) * row_bytes);
        std::swap_ranges(front, front + static_cast<std::ptrdiff_t>(row_bytes),
                         back);
    }
    return apeiron::viz::write_png(pixels, pw, ph, path);
}

} // namespace apeiron::viz
