// src/viz/VizEngine.cpp
// ============================================================================
// Apeiron — VizEngine implementation (viz spec §3.2)
// ============================================================================
//
// The SDL3-facing TU: window, OpenGL 3.3-core context, ImGui lifecycle and
// the fixed frame-loop skeleton. All application drawing happens in the
// per-frame callback the caller installs.
//
// ============================================================================

#include "apeiron/viz/VizEngine.hpp"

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
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <GL/gl.h>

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
    SDL_GL_SetSwapInterval(1);  // vsync; ignore failure (unsupported drivers)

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
    apply_dark_theme();
    error_ = "";
    return true;
}

void VizEngine::run(FrameFn per_frame) {
    bool done = false;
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
        glClearColor(0.07f, 0.07f, 0.09f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        if (per_frame && !per_frame()) done = true;

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        SDL_GL_SwapWindow(window_);
    }
}

void VizEngine::shutdown() {
    if (imgui_up_) {
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        imgui_up_ = false;
    }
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

} // namespace apeiron::viz
