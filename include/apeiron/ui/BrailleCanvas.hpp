// include/apeiron/ui/BrailleCanvas.hpp
// ============================================================================
// Apeiron — BrailleCanvas (Terminal Pixel Rasterizer)
// ============================================================================
//
// A boolean framebuffer that renders to Unicode Braille characters (U+2800 –
// U+28FF). Each terminal cell encodes a 2×4 dot matrix, turning an 80×25
// character region into a 160×100 pixel canvas.
//
// Braille dot layout per character cell:
//
//   Column:  0   1         Bit pattern:
//   Row 0:  [1] [4]        0x01  0x08
//   Row 1:  [2] [5]        0x02  0x10
//   Row 2:  [3] [6]        0x04  0x20
//   Row 3:  [7] [8]        0x40  0x80
//
// Color model:
//   Each character cell can carry a foreground color (ANSI 24-bit RGB).
//   When multiple colored pixels share a cell, the last-written color wins
//   (suitable for layered rendering: edges first, then nodes on top).
//
// Thread safety:
//   NOT thread-safe. External synchronization required.
//
// ============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace apeiron::ui {

// ---- Color ----------------------------------------------------------------

/// 24-bit RGB color for terminal output.
struct Color {
    uint8_t r = 255;
    uint8_t g = 255;
    uint8_t b = 255;

    bool operator==(const Color& rhs) const noexcept = default;
};

/// Predefined colors for graph elements.
namespace colors {
    inline constexpr Color kWhite   {255, 255, 255};
    inline constexpr Color kGray    {128, 128, 128};
    inline constexpr Color kRed     {255,  80,  80};
    inline constexpr Color kGreen   { 80, 255,  80};
    inline constexpr Color kBlue    { 80, 130, 255};
    inline constexpr Color kCyan    { 80, 220, 220};
    inline constexpr Color kMagenta {220,  80, 220};
    inline constexpr Color kYellow  {255, 220,  80};
    inline constexpr Color kOrange  {255, 160,  60};
} // namespace colors

// ---- BrailleCanvas --------------------------------------------------------

/// A high-resolution terminal canvas using Unicode Braille characters.
///
/// Coordinate system: (0,0) is top-left. X increases rightward, Y downward.
/// Pixel dimensions must be even in X and a multiple of 4 in Y for clean
/// Braille cell boundaries, but the canvas handles arbitrary sizes by
/// padding internally.
class BrailleCanvas {
public:
    /// Construct a canvas with the given pixel dimensions.
    ///
    /// @param width_px   Horizontal pixel count (Braille columns = ⌈width/2⌉).
    /// @param height_px  Vertical pixel count (Braille rows = ⌈height/4⌉).
    BrailleCanvas(uint32_t width_px, uint32_t height_px);

    // -- Dimensions -----------------------------------------------------------

    /// Pixel width of the canvas.
    [[nodiscard]] uint32_t width() const noexcept { return width_px_; }

    /// Pixel height of the canvas.
    [[nodiscard]] uint32_t height() const noexcept { return height_px_; }

    /// Character width (number of Braille columns).
    [[nodiscard]] uint32_t char_width() const noexcept { return char_w_; }

    /// Character height (number of Braille rows).
    [[nodiscard]] uint32_t char_height() const noexcept { return char_h_; }

    // -- Pixel manipulation ---------------------------------------------------

    /// Set a single pixel. No-op if out of bounds.
    void set(uint32_t x, uint32_t y, Color color = colors::kWhite);

    /// Clear a single pixel. No-op if out of bounds.
    void clear_pixel(uint32_t x, uint32_t y);

    /// Test whether a pixel is set.
    [[nodiscard]] bool get(uint32_t x, uint32_t y) const;

    /// Clear the entire framebuffer (all pixels off, all colors reset).
    void clear();

    // -- Drawing primitives ---------------------------------------------------

    /// Draw a line from (x0,y0) to (x1,y1) using Bresenham's algorithm.
    void draw_line(int32_t x0, int32_t y0, int32_t x1, int32_t y1,
                   Color color = colors::kWhite);

    /// Line shape (spec v1.1 "Visual language": shape in addition to
    /// color). Solid sets every step; Paired sets two steps of every three
    /// ("pairs of marks"); Dotted sets one step of every three.
    enum class LinePattern : uint8_t { Solid, Paired, Dotted };

    /// Draw a line with a pattern counted in Bresenham steps from (x0,y0).
    void draw_line(int32_t x0, int32_t y0, int32_t x1, int32_t y1, Color color,
                   LinePattern pattern);

    /// Draw a circle outline centered at (cx,cy) with radius r
    /// using the midpoint circle algorithm.
    void draw_circle(int32_t cx, int32_t cy, int32_t r,
                     Color color = colors::kWhite);

    /// Draw a filled circle (disk) centered at (cx,cy) with radius r.
    void fill_circle(int32_t cx, int32_t cy, int32_t r,
                     Color color = colors::kWhite);

    /// Draw a single-character marker at (cx,cy) — fills a 2×4 Braille cell.
    void draw_marker(int32_t cx, int32_t cy, Color color = colors::kWhite);

    // -- Rendering ------------------------------------------------------------

    /// Render the framebuffer to a vector of Braille character rows.
    /// Each row is a std::u32string of char32_t codepoints in [U+2800, U+28FF].
    [[nodiscard]] std::vector<std::u32string> render() const;

    /// Render to a UTF-8 encoded string (rows separated by newlines).
    /// Includes ANSI 24-bit color escape codes if `ansi_color` is true.
    [[nodiscard]] std::string render_utf8(bool ansi_color = false) const;

    /// Render a single row to UTF-8, with optional ANSI color.
    [[nodiscard]] std::string render_row_utf8(uint32_t row,
                                              bool ansi_color = false) const;

    // -- Cell-level access (for FTXUI integration) ----------------------------

    /// Get the Braille codepoint for a character cell.
    [[nodiscard]] char32_t cell_char(uint32_t cx, uint32_t cy) const;

    /// Get the foreground color for a character cell.
    [[nodiscard]] Color cell_color(uint32_t cx, uint32_t cy) const;

private:
    uint32_t width_px_;   ///< Pixel width
    uint32_t height_px_;  ///< Pixel height
    uint32_t char_w_;     ///< Braille character columns
    uint32_t char_h_;     ///< Braille character rows

    /// Framebuffer: one byte per Braille cell stores the 8-bit dot pattern.
    /// Layout: cells_[row * char_w_ + col].
    std::vector<uint8_t> cells_;

    /// Color per Braille cell: colors_[row * char_w_ + col].
    std::vector<Color> colors_vec_;

    /// Map a pixel (x,y) to cell index and bit mask.
    /// Returns false if out of bounds.
    [[nodiscard]] bool pixel_to_cell(uint32_t x, uint32_t y,
                                     uint32_t& cx, uint32_t& cy,
                                     uint8_t& mask) const;

    /// Index into cells_ / colors_vec_.
    [[nodiscard]] std::size_t cell_index(uint32_t cx, uint32_t cy) const {
        return static_cast<std::size_t>(cy) * char_w_ + cx;
    }
};

// ---- Utility: Color palette for communities --------------------------------

/// Generate a visually distinct color for a community/cluster index.
/// Uses a golden-ratio hue walk for perceptual uniformity.
[[nodiscard]] Color community_color(uint32_t community_id);

} // namespace apeiron::ui
