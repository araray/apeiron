// src/ui/BrailleCanvas.cpp
// ============================================================================
// Apeiron — BrailleCanvas Implementation
// ============================================================================

#include "apeiron/ui/BrailleCanvas.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace apeiron::ui {

// ---- Braille bit mapping ---------------------------------------------------
//
//   Dot positions (row, col) → bit mask:
//     (0,0)=0x01  (0,1)=0x08
//     (1,0)=0x02  (1,1)=0x10
//     (2,0)=0x04  (2,1)=0x20
//     (3,0)=0x40  (3,1)=0x80
//
// Unicode Braille base codepoint: U+2800

static constexpr char32_t kBrailleBase = U'\u2800';

static constexpr uint8_t kBrailleMap[4][2] = {
    {0x01, 0x08},
    {0x02, 0x10},
    {0x04, 0x20},
    {0x40, 0x80},
};

// ---- Construction ----------------------------------------------------------

BrailleCanvas::BrailleCanvas(uint32_t width_px, uint32_t height_px)
    : width_px_(width_px)
    , height_px_(height_px)
    , char_w_((width_px + 1) / 2)
    , char_h_((height_px + 3) / 4)
{
    const auto total = static_cast<std::size_t>(char_w_) * char_h_;
    cells_.resize(total, 0);
    colors_vec_.resize(total, colors::kWhite);
}

// ---- Pixel mapping ---------------------------------------------------------

bool BrailleCanvas::pixel_to_cell(uint32_t x, uint32_t y,
                                   uint32_t& cx, uint32_t& cy,
                                   uint8_t& mask) const
{
    if (x >= width_px_ || y >= height_px_) {
        return false;
    }
    cx = x / 2;
    cy = y / 4;
    const uint32_t sub_x = x % 2;
    const uint32_t sub_y = y % 4;
    mask = kBrailleMap[sub_y][sub_x];
    return true;
}

// ---- Pixel operations ------------------------------------------------------

void BrailleCanvas::set(uint32_t x, uint32_t y, Color color) {
    uint32_t cx, cy;
    uint8_t mask;
    if (!pixel_to_cell(x, y, cx, cy, mask)) return;
    const auto idx = cell_index(cx, cy);
    cells_[idx] |= mask;
    colors_vec_[idx] = color;
}

void BrailleCanvas::clear_pixel(uint32_t x, uint32_t y) {
    uint32_t cx, cy;
    uint8_t mask;
    if (!pixel_to_cell(x, y, cx, cy, mask)) return;
    cells_[cell_index(cx, cy)] &= static_cast<uint8_t>(~mask);
}

bool BrailleCanvas::get(uint32_t x, uint32_t y) const {
    uint32_t cx, cy;
    uint8_t mask;
    if (!pixel_to_cell(x, y, cx, cy, mask)) return false;
    return (cells_[cell_index(cx, cy)] & mask) != 0;
}

void BrailleCanvas::clear() {
    std::fill(cells_.begin(), cells_.end(), uint8_t{0});
    std::fill(colors_vec_.begin(), colors_vec_.end(), colors::kWhite);
}

// ---- Drawing primitives ----------------------------------------------------

void BrailleCanvas::draw_line(int32_t x0, int32_t y0,
                               int32_t x1, int32_t y1,
                               Color color)
{
    // Bresenham's line algorithm (all-octant)
    const int32_t dx = std::abs(x1 - x0);
    const int32_t dy = -std::abs(y1 - y0);
    const int32_t sx = (x0 < x1) ? 1 : -1;
    const int32_t sy = (y0 < y1) ? 1 : -1;
    int32_t err = dx + dy;

    for (;;) {
        if (x0 >= 0 && y0 >= 0) {
            set(static_cast<uint32_t>(x0), static_cast<uint32_t>(y0), color);
        }
        if (x0 == x1 && y0 == y1) break;
        const int32_t e2 = 2 * err;
        if (e2 >= dy) {
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx) {
            err += dx;
            y0 += sy;
        }
    }
}

void BrailleCanvas::draw_circle(int32_t cx, int32_t cy, int32_t r,
                                 Color color)
{
    // Midpoint circle algorithm
    if (r <= 0) {
        if (cx >= 0 && cy >= 0) {
            set(static_cast<uint32_t>(cx), static_cast<uint32_t>(cy), color);
        }
        return;
    }

    int32_t x = r;
    int32_t y = 0;
    int32_t d = 1 - r;

    auto plot8 = [&](int32_t px, int32_t py) {
        // Plot all 8 symmetric points
        const int32_t pts[8][2] = {
            {cx + px, cy + py}, {cx - px, cy + py},
            {cx + px, cy - py}, {cx - px, cy - py},
            {cx + py, cy + px}, {cx - py, cy + px},
            {cx + py, cy - px}, {cx - py, cy - px},
        };
        for (auto& [sx, sy] : pts) {
            if (sx >= 0 && sy >= 0) {
                set(static_cast<uint32_t>(sx), static_cast<uint32_t>(sy), color);
            }
        }
    };

    while (x >= y) {
        plot8(x, y);
        y++;
        if (d <= 0) {
            d += 2 * y + 1;
        } else {
            x--;
            d += 2 * (y - x) + 1;
        }
    }
}

void BrailleCanvas::fill_circle(int32_t cx, int32_t cy, int32_t r,
                                 Color color)
{
    if (r <= 0) {
        if (cx >= 0 && cy >= 0) {
            set(static_cast<uint32_t>(cx), static_cast<uint32_t>(cy), color);
        }
        return;
    }

    for (int32_t dy = -r; dy <= r; dy++) {
        const int32_t half_w = static_cast<int32_t>(
            std::sqrt(static_cast<double>(r * r - dy * dy)));
        for (int32_t dx = -half_w; dx <= half_w; dx++) {
            const int32_t px = cx + dx;
            const int32_t py = cy + dy;
            if (px >= 0 && py >= 0) {
                set(static_cast<uint32_t>(px), static_cast<uint32_t>(py), color);
            }
        }
    }
}

void BrailleCanvas::draw_marker(int32_t cx, int32_t cy, Color color) {
    // Fill the entire 2×4 Braille cell that contains pixel (cx, cy).
    const int32_t cell_x = (cx / 2) * 2;
    const int32_t cell_y = (cy / 4) * 4;
    for (int32_t dy = 0; dy < 4; dy++) {
        for (int32_t dx = 0; dx < 2; dx++) {
            const int32_t px = cell_x + dx;
            const int32_t py = cell_y + dy;
            if (px >= 0 && py >= 0) {
                set(static_cast<uint32_t>(px), static_cast<uint32_t>(py), color);
            }
        }
    }
}

// ---- Cell-level access -----------------------------------------------------

char32_t BrailleCanvas::cell_char(uint32_t cx, uint32_t cy) const {
    if (cx >= char_w_ || cy >= char_h_) return kBrailleBase;
    return kBrailleBase + cells_[cell_index(cx, cy)];
}

Color BrailleCanvas::cell_color(uint32_t cx, uint32_t cy) const {
    if (cx >= char_w_ || cy >= char_h_) return colors::kWhite;
    return colors_vec_[cell_index(cx, cy)];
}

// ---- Rendering -------------------------------------------------------------

std::vector<std::u32string> BrailleCanvas::render() const {
    std::vector<std::u32string> rows;
    rows.reserve(char_h_);
    for (uint32_t cy = 0; cy < char_h_; cy++) {
        std::u32string row;
        row.reserve(char_w_);
        for (uint32_t cx = 0; cx < char_w_; cx++) {
            row += cell_char(cx, cy);
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

// ---- UTF-8 encoding helper -------------------------------------------------

/// Encode a single char32_t codepoint to UTF-8, appending to `out`.
static void append_utf8(std::string& out, char32_t cp) {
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

/// ANSI 24-bit foreground color escape: \033[38;2;R;G;Bm
static void append_ansi_fg(std::string& out, Color c) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "\033[38;2;%u;%u;%um", c.r, c.g, c.b);
    out += buf;
}

std::string BrailleCanvas::render_row_utf8(uint32_t row, bool ansi_color) const {
    if (row >= char_h_) return {};
    std::string out;
    out.reserve(static_cast<std::size_t>(char_w_) * (ansi_color ? 20 : 3));

    Color prev_color = {0, 0, 0}; // Force first color write
    for (uint32_t cx = 0; cx < char_w_; cx++) {
        const auto idx = cell_index(cx, row);
        const auto bits = cells_[idx];
        const auto color = colors_vec_[idx];

        if (ansi_color && bits != 0 && !(color == prev_color)) {
            append_ansi_fg(out, color);
            prev_color = color;
        }

        append_utf8(out, kBrailleBase + bits);
    }

    if (ansi_color) {
        out += "\033[0m"; // Reset
    }

    return out;
}

std::string BrailleCanvas::render_utf8(bool ansi_color) const {
    std::string out;
    const auto est_row_size = static_cast<std::size_t>(char_w_) * (ansi_color ? 20 : 3);
    out.reserve(char_h_ * (est_row_size + 1));

    for (uint32_t cy = 0; cy < char_h_; cy++) {
        if (cy > 0) out += '\n';
        out += render_row_utf8(cy, ansi_color);
    }
    return out;
}

// ---- Community color palette -----------------------------------------------

Color community_color(uint32_t community_id) {
    // Golden ratio hue walk in HSV space, full saturation, full value.
    // This distributes hues maximally apart for sequential IDs.
    constexpr float kGoldenRatio = 1.6180339887f;
    const float hue = std::fmod(
        static_cast<float>(community_id) * (1.0f / kGoldenRatio), 1.0f);
    const float saturation = 0.75f;
    const float value = 0.95f;

    // HSV → RGB conversion
    const float h = hue * 6.0f;
    const int sector = static_cast<int>(h);
    const float frac = h - static_cast<float>(sector);
    const float p = value * (1.0f - saturation);
    const float q = value * (1.0f - saturation * frac);
    const float t = value * (1.0f - saturation * (1.0f - frac));

    float r, g, b;
    switch (sector % 6) {
        case 0: r = value; g = t;     b = p;     break;
        case 1: r = q;     g = value; b = p;     break;
        case 2: r = p;     g = value; b = t;     break;
        case 3: r = p;     g = q;     b = value; break;
        case 4: r = t;     g = p;     b = value; break;
        default: r = value; g = p;    b = q;     break;
    }

    return Color{
        static_cast<uint8_t>(r * 255.0f),
        static_cast<uint8_t>(g * 255.0f),
        static_cast<uint8_t>(b * 255.0f),
    };
}

} // namespace apeiron::ui
