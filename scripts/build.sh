#!/usr/bin/env bash
# ============================================================================
# Apeiron Build Script
# ============================================================================

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="${PROJECT_ROOT}/build"

BUILD_TYPE="${BUILD_TYPE:-Release}"
JOBS=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

log_info()    { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[OK]${NC} $1"; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error()   { echo -e "${RED}[ERROR]${NC} $1"; }

cmd_config() {
    log_info "Configuring (${BUILD_TYPE})..."
    cmake -B "${BUILD_DIR}" \
          -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
          -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
          "${PROJECT_ROOT}"
    log_success "Configuration complete"
}

cmd_build() {
    [ -d "${BUILD_DIR}" ] || cmd_config
    log_info "Building (${JOBS} jobs)..."
    cmake --build "${BUILD_DIR}" --config "${BUILD_TYPE}" -j "${JOBS}"
    log_success "Build complete"
}

cmd_test() {
    [ -d "${BUILD_DIR}" ] || cmd_build
    log_info "Running tests..."
    ctest --test-dir "${BUILD_DIR}" --output-on-failure -j "${JOBS}"
    log_success "All tests passed"
}

cmd_clean() {
    log_info "Cleaning build directory..."
    rm -rf "${BUILD_DIR}"
    log_success "Clean complete"
}

cmd_rebuild() {
    cmd_clean
    cmd_config
    cmd_build
}

print_usage() {
    cat << EOF
Apeiron Build Script

Usage: $0 [command] [options]

Commands:
  config     Configure CMake
  build      Build the project
  test       Run all tests
  clean      Remove build directory
  rebuild    Clean + configure + build

Environment:
  BUILD_TYPE=Debug|Release (default: Release)
EOF
}

case "${1:-help}" in
    config)  cmd_config ;;
    build)   cmd_build ;;
    test)    cmd_test ;;
    clean)   cmd_clean ;;
    rebuild) cmd_rebuild ;;
    help|*)  print_usage ;;
esac
