// tests/test_braille_canvas.cpp
// ============================================================================
// Apeiron — BrailleCanvas Tests
// ============================================================================

#include "apeiron/ui/BrailleCanvas.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <set>
#include <string>

using namespace apeiron::ui;

// ============================================================================
// Construction & Dimensions
// ============================================================================

TEST(BrailleCanvas, ConstructionDimensions) {
    BrailleCanvas c(160, 100);
    EXPECT_EQ(c.width(), 160u);
    EXPECT_EQ(c.height(), 100u);
    // 160/2 = 80 char columns, 100/4 = 25 char rows
    EXPECT_EQ(c.char_width(), 80u);
    EXPECT_EQ(c.char_height(), 25u);
}

TEST(BrailleCanvas, OddDimensionsRoundUp) {
    // 7/2 = 4 (ceil), 5/4 = 2 (ceil)
    BrailleCanvas c(7, 5);
    EXPECT_EQ(c.char_width(), 4u);
    EXPECT_EQ(c.char_height(), 2u);
}

TEST(BrailleCanvas, MinimalCanvas) {
    BrailleCanvas c(2, 4);
    EXPECT_EQ(c.char_width(), 1u);
    EXPECT_EQ(c.char_height(), 1u);
}

// ============================================================================
// Pixel Set/Get/Clear
// ============================================================================

TEST(BrailleCanvas, SetGetPixel) {
    BrailleCanvas c(10, 12);
    EXPECT_FALSE(c.get(0, 0));
    c.set(0, 0);
    EXPECT_TRUE(c.get(0, 0));
    EXPECT_FALSE(c.get(1, 0));
}

TEST(BrailleCanvas, ClearPixel) {
    BrailleCanvas c(10, 12);
    c.set(3, 5);
    EXPECT_TRUE(c.get(3, 5));
    c.clear_pixel(3, 5);
    EXPECT_FALSE(c.get(3, 5));
}

TEST(BrailleCanvas, OutOfBoundsIgnored) {
    BrailleCanvas c(10, 12);
    // Should not crash
    c.set(100, 200);
    c.clear_pixel(100, 200);
    EXPECT_FALSE(c.get(100, 200));
}

TEST(BrailleCanvas, ClearAll) {
    BrailleCanvas c(10, 12);
    c.set(0, 0);
    c.set(5, 5);
    c.set(9, 11);
    c.clear();
    EXPECT_FALSE(c.get(0, 0));
    EXPECT_FALSE(c.get(5, 5));
    EXPECT_FALSE(c.get(9, 11));
}

// ============================================================================
// Braille Encoding
// ============================================================================

TEST(BrailleCanvas, EmptyCellIsBlankBraille) {
    // U+2800 = ⠀ (Braille Pattern Blank — all dots off)
    BrailleCanvas c(2, 4);
    EXPECT_EQ(c.cell_char(0, 0), U'\u2800');
}

TEST(BrailleCanvas, SingleDotEncoding_TopLeft) {
    // Pixel (0,0) → dot 1 → bit 0x01 → U+2801
    BrailleCanvas c(2, 4);
    c.set(0, 0);
    EXPECT_EQ(c.cell_char(0, 0), U'\u2801');
}

TEST(BrailleCanvas, SingleDotEncoding_TopRight) {
    // Pixel (1,0) → dot 4 → bit 0x08 → U+2808
    BrailleCanvas c(2, 4);
    c.set(1, 0);
    EXPECT_EQ(c.cell_char(0, 0), U'\u2808');
}

TEST(BrailleCanvas, SingleDotEncoding_BottomLeft) {
    // Pixel (0,3) → dot 7 → bit 0x40 → U+2840
    BrailleCanvas c(2, 4);
    c.set(0, 3);
    EXPECT_EQ(c.cell_char(0, 0), U'\u2840');
}

TEST(BrailleCanvas, SingleDotEncoding_BottomRight) {
    // Pixel (1,3) → dot 8 → bit 0x80 → U+2880
    BrailleCanvas c(2, 4);
    c.set(1, 3);
    EXPECT_EQ(c.cell_char(0, 0), U'\u2880');
}

TEST(BrailleCanvas, AllDotsOn) {
    // All 8 dots: 0x01|0x02|0x04|0x08|0x10|0x20|0x40|0x80 = 0xFF → U+28FF
    BrailleCanvas c(2, 4);
    for (uint32_t y = 0; y < 4; y++)
        for (uint32_t x = 0; x < 2; x++)
            c.set(x, y);
    EXPECT_EQ(c.cell_char(0, 0), U'\u28FF');
}

TEST(BrailleCanvas, MultiCellIndependence) {
    // Pixels in different cells don't interfere
    BrailleCanvas c(4, 4); // 2 cells wide, 1 cell tall
    c.set(0, 0); // Cell (0,0), dot 1
    c.set(2, 0); // Cell (1,0), dot 1

    EXPECT_EQ(c.cell_char(0, 0), U'\u2801');
    EXPECT_EQ(c.cell_char(1, 0), U'\u2801');
}

// ============================================================================
// Rendering
// ============================================================================

TEST(BrailleCanvas, RenderReturnsCorrectDimensions) {
    BrailleCanvas c(20, 16);
    auto rows = c.render();
    EXPECT_EQ(rows.size(), 4u);  // 16/4
    for (auto& row : rows) {
        EXPECT_EQ(row.size(), 10u); // 20/2
    }
}

TEST(BrailleCanvas, RenderUTF8_NoColor) {
    BrailleCanvas c(2, 4); // 1 cell
    c.set(0, 0);
    auto utf8 = c.render_utf8(false);
    // Should be 3-byte UTF-8 for U+2801
    EXPECT_FALSE(utf8.empty());
    // Braille chars are in BMP → 3 bytes each in UTF-8
    EXPECT_GE(utf8.size(), 3u);
}

TEST(BrailleCanvas, RenderUTF8_WithANSIColor) {
    BrailleCanvas c(2, 4);
    c.set(0, 0, colors::kRed);
    auto utf8 = c.render_utf8(true);
    // Should contain ANSI escape
    EXPECT_NE(utf8.find("\033[38;2;"), std::string::npos);
    // Should end with reset
    EXPECT_NE(utf8.find("\033[0m"), std::string::npos);
}

// ============================================================================
// Drawing Primitives
// ============================================================================

TEST(BrailleCanvas, DrawLine_Horizontal) {
    BrailleCanvas c(20, 8);
    c.draw_line(0, 4, 19, 4);
    // All pixels along y=4 should be set
    for (uint32_t x = 0; x < 20; x++) {
        EXPECT_TRUE(c.get(x, 4)) << "Pixel (" << x << ",4) should be set";
    }
    // A pixel away from the line should not be set
    EXPECT_FALSE(c.get(10, 0));
}

TEST(BrailleCanvas, DrawLine_Vertical) {
    BrailleCanvas c(8, 20);
    c.draw_line(4, 0, 4, 19);
    for (uint32_t y = 0; y < 20; y++) {
        EXPECT_TRUE(c.get(4, y)) << "Pixel (4," << y << ") should be set";
    }
}

TEST(BrailleCanvas, DrawLine_Diagonal) {
    BrailleCanvas c(20, 20);
    c.draw_line(0, 0, 19, 19);
    // At least the endpoints should be set
    EXPECT_TRUE(c.get(0, 0));
    EXPECT_TRUE(c.get(19, 19));
    // Diagonal should cross roughly through (10,10)
    EXPECT_TRUE(c.get(10, 10));
}

TEST(BrailleCanvas, DrawCircle_SmallRadius) {
    BrailleCanvas c(20, 20);
    c.draw_circle(10, 10, 5);
    // The circle should set some pixels around the perimeter
    // Check cardinal points
    EXPECT_TRUE(c.get(15, 10)); // right
    EXPECT_TRUE(c.get(5, 10));  // left
    EXPECT_TRUE(c.get(10, 15)); // bottom
    EXPECT_TRUE(c.get(10, 5));  // top
    // Center should NOT be set (outline only)
    EXPECT_FALSE(c.get(10, 10));
}

TEST(BrailleCanvas, FillCircle) {
    BrailleCanvas c(20, 20);
    c.fill_circle(10, 10, 3);
    // Center should be set
    EXPECT_TRUE(c.get(10, 10));
    // Some points within radius should be set
    EXPECT_TRUE(c.get(11, 10));
    EXPECT_TRUE(c.get(10, 11));
    // Points outside radius should not be set
    EXPECT_FALSE(c.get(0, 0));
}

TEST(BrailleCanvas, DrawMarker) {
    BrailleCanvas c(10, 12);
    c.draw_marker(4, 4);
    // Marker fills the 2x4 cell containing (4,4).
    // Cell (4/2=2, 4/4=1) → pixels (4..5, 4..7)
    for (uint32_t dy = 0; dy < 4; dy++) {
        for (uint32_t dx = 0; dx < 2; dx++) {
            EXPECT_TRUE(c.get(4 + dx, 4 + dy))
                << "Marker pixel (" << 4+dx << "," << 4+dy << ") should be set";
        }
    }
}

// ============================================================================
// Community Colors
// ============================================================================

TEST(BrailleCanvas, CommunityColors_Distinct) {
    // First 10 community colors should all be distinct
    std::set<uint32_t> seen;
    for (uint32_t i = 0; i < 10; i++) {
        auto c = community_color(i);
        uint32_t packed = (uint32_t(c.r) << 16) | (uint32_t(c.g) << 8) | c.b;
        seen.insert(packed);
    }
    EXPECT_EQ(seen.size(), 10u);
}

TEST(BrailleCanvas, CommunityColors_ValidRGB) {
    for (uint32_t i = 0; i < 100; i++) {
        auto c = community_color(i);
        // All values should be valid uint8_t (0-255), which is guaranteed by type
        // But check they're not all zero (black) or all white
        bool nonzero = (c.r > 0 || c.g > 0 || c.b > 0);
        EXPECT_TRUE(nonzero) << "Community " << i << " color is black";
    }
}

// ============================================================================
// Cell-Level Access (for FTXUI integration)
// ============================================================================

TEST(BrailleCanvas, CellColor_DefaultWhite) {
    BrailleCanvas c(4, 4);
    EXPECT_EQ(c.cell_color(0, 0), colors::kWhite);
}

TEST(BrailleCanvas, CellColor_SetUpdatesColor) {
    BrailleCanvas c(4, 4);
    c.set(0, 0, colors::kRed);
    EXPECT_EQ(c.cell_color(0, 0), colors::kRed);
}
