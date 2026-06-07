#!/usr/bin/env bash
# build_all.sh
#
# Builds shared libraries for ALL Fortran PESs in pyhami.
# Run from the repo root:
#
#   bash build_all.sh          # build everything
#   bash build_all.sh h2s      # build one molecule
#
# Every molecule is built from a committed, Enzyme-clean source exposing the
# unified ABI `subroutine poten(x, f)` (x in Å/rad, f in cm^-1), via the single
# generic bridge pair bridge/enzyme_bridge.c + bridge/ffi_bridge.cpp.  There is
# no per-molecule bridge code and no build-time source munging.
#
# ── Tool paths ────────────────────────────────────────────────────────────────
# This script loads build_config.local.sh if it exists.  That file is
# gitignored and should export the four variables below for your machine:
#
#   export LLVM_BIN=...    # directory containing opt, llvm-link, clang, clang++
#   export FLANG_BIN=...   # directory containing flang-new
#   export ENZYME_SO=...   # path to LLVMEnzyme-*.{dylib,so}
#   export FORTRAN_RT=...  # path to libflang_rt.runtime.{dylib,so}
#
# Example build_config.local.sh for macOS + Homebrew:
#
#   export LLVM_BIN=$(brew --prefix llvm)/bin
#   export FLANG_BIN=$(brew --prefix flang)/bin
#   export ENZYME_SO=$(ls $(brew --prefix enzyme)/lib/LLVMEnzyme-*.dylib | head -1)
#   export FORTRAN_RT=$(ls $(brew --prefix flang)/lib/libflang_rt.runtime.dylib | head -1)
#
# If you are on a different system, create your own build_config.local.sh
# exporting the same four variables pointing to your LLVM/Enzyme installation.
# The variables can also be passed directly as environment variables without
# the file, e.g. from a CI workflow.
#
# ── Output ────────────────────────────────────────────────────────────────────
# Compiled libraries land in src/pyhami/build/ so they are bundled into the
# wheel by setuptools package-data.  This directory is gitignored.  For each
# molecule <mol> two libraries are produced, with uniform names:
#
#   src/pyhami/build/libpes_<mol>.{dylib,so}        (Part A: PES + Enzyme grad)
#   src/pyhami/build/libpes_ffi_<mol>.{dylib,so}    (Part B: XLA FFI bridge)
#
# ── Optional env vars ─────────────────────────────────────────────────────────
#   SKIP_FFI=1   — build libpes_<mol> only; skip XLA FFI bridges (Part B)
#
# ── Targets ──────────────────────────────────────────────────────────────────
#   bash build_all.sh [all | <mol>]   (default: all)
#
# Molecules are auto-discovered: any molecules/<mol>/pes/*.{f,f90} source
# exposing `subroutine poten(x, f)` is built.  No per-molecule edits to this
# script are needed to add a surface.

set -euo pipefail

# ── Locate repo root (the directory containing this script) ──────────────────
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Load local tool-path config if present ───────────────────────────────────
LOCAL_CFG="${REPO_ROOT}/build_config.local.sh"
if [[ -f "$LOCAL_CFG" ]]; then
    # shellcheck source=/dev/null
    source "$LOCAL_CFG"
else
    echo "Note: build_config.local.sh not found — using environment variables."
    echo "      Create ${LOCAL_CFG} to set LLVM_BIN, FLANG_BIN, ENZYME_SO, FORTRAN_RT."
fi

# ── Directories ──────────────────────────────────────────────────────────────
BRIDGE_DIR="${REPO_ROOT}/bridge"
BUILD_DIR="${REPO_ROOT}/src/pyhami/build"
SRC_DIR="${REPO_ROOT}/src/pyhami/molecules"

# ── Tool defaults (empty → resolved from PATH or build_config.local.sh) ──────
LLVM_BIN="${LLVM_BIN:-}"
FLANG_BIN="${FLANG_BIN:-}"
ENZYME_SO="${ENZYME_SO:-}"
FORTRAN_RT="${FORTRAN_RT:-}"

# ── Derived tool paths ────────────────────────────────────────────────────────
FLANG="${FLANG_BIN:+${FLANG_BIN}/}flang-new"
OPT="${LLVM_BIN:+${LLVM_BIN}/}opt"
LLVM_LINK="${LLVM_BIN:+${LLVM_BIN}/}llvm-link"
CLANG="${LLVM_BIN:+${LLVM_BIN}/}clang"
CLANGXX="${LLVM_BIN:+${LLVM_BIN}/}clang++"

LIBEXT="dylib"; case "$(uname)" in Linux*) LIBEXT="so" ;; esac

# ── Locate jaxlib XLA FFI headers ────────────────────────────────────────────
# Honour a pre-set JAX_INCLUDE (e.g. exported by CI) so the headers can come
# from a jaxlib that this shell's python3 cannot import — needed when the build
# runs inside an environment (nix-shell, container) whose python3 differs from
# the one that pip-installed jaxlib.  Falls back to auto-detection otherwise.
JAX_INCLUDE="${JAX_INCLUDE:-$(python3 -c \
    "import jaxlib, pathlib; \
     print(pathlib.Path(jaxlib.__file__).parent / 'include')" 2>/dev/null || echo "")}"

# ════════════════════════════════════════════════════════════════════════════
#  build_pes <molecule>
#
#  Generic, data-free builder — identical for every molecule.  Given a molecule
#  directory name it:
#    • discovers the Fortran source(s) at molecules/<mol>/pes/*.{f,f90}
#      (fixed-form .f and free-form .f90 are auto-detected by extension);
#    • compiles them, links the generic Enzyme bridge (bridge/enzyme_bridge.c),
#      runs the Enzyme AD pass, then links the generic XLA FFI bridge
#      (bridge/ffi_bridge.cpp);
#    • produces libpes_<mol>.{so,dylib} and libpes_ffi_<mol>.{so,dylib}.
#
#  Every surface exposes the unified ABI `subroutine poten(x, f)` and ships as a
#  single self-contained source (concatenate any module dependencies into it —
#  see nh3/pes/polyansky.f90).
# ════════════════════════════════════════════════════════════════════════════

build_pes() {
    local MOL="$1"
    local LABEL; LABEL=$(echo "$MOL" | tr '[:lower:]' '[:upper:]')
    local LIB_PES="libpes_${MOL}"
    local LIB_FFI="libpes_ffi_${MOL}"
    local PES_DIR="${SRC_DIR}/${MOL}/pes"

    # Discover Fortran sources (.f = fixed-form, .f90 = free-form; order preserved).
    local SOURCES=() s
    for s in "${PES_DIR}"/*.f "${PES_DIR}"/*.f90; do
        [[ -e "$s" ]] && SOURCES+=("$s")
    done
    [[ ${#SOURCES[@]} -gt 0 ]] || { echo "ERROR: no *.{f,f90} source in ${PES_DIR}"; exit 1; }

    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  pyhami build — ${LABEL}"
    echo "  Sources     : ${SOURCES[*]}"
    echo "  Enzyme      : ${ENZYME_SO}"
    echo "════════════════════════════════════════════════════════════════"

    for tool in "$FLANG" "$OPT" "$LLVM_LINK" "$CLANG"; do
        command -v "$tool" > /dev/null 2>&1 || { echo "ERROR: $tool not found"; exit 1; }
    done
    [[ -f "$ENZYME_SO" ]] || { echo "ERROR: Enzyme plugin not found: $ENZYME_SO"; exit 1; }
    [[ -n "$FORTRAN_RT" && ! -f "$FORTRAN_RT" ]] && { echo "ERROR: Fortran runtime not found: $FORTRAN_RT"; exit 1; }
    [[ -z "$FORTRAN_RT" ]] && echo "  Note: FORTRAN_RT not set — linking without Fortran runtime"

    mkdir -p "$BUILD_DIR"
    local IR_FLAGS="-O1 -fno-vectorize -fno-slp-vectorize -fno-unroll-loops -emit-llvm -c"
    local MOD_FLAGS="-module-dir ${BUILD_DIR} -I${BUILD_DIR}"   # harmless when no modules

    # ── Part A: Fortran PES + Enzyme gradient ─────────────────────────────
    echo ""
    echo "── Part A: ${LIB_PES}.${LIBEXT} ────────────────────────────────"

    local BCS=() idx=0
    for s in "${SOURCES[@]}"; do
        idx=$((idx + 1))
        echo "[A${idx}] Compiling $(basename "$s")"
        # shellcheck disable=SC2086
        "$FLANG" $IR_FLAGS $MOD_FLAGS "$s" -o "${BUILD_DIR}/${MOL}_src${idx}.bc"
        BCS+=("${BUILD_DIR}/${MOL}_src${idx}.bc")
    done

    echo "[A$((idx + 1))] Compiling generic C Enzyme bridge..."
    "$CLANG" $IR_FLAGS "${BRIDGE_DIR}/enzyme_bridge.c" -o "${BUILD_DIR}/${MOL}_bridge.bc"

    echo "[link] Linking IR modules..."
    "$LLVM_LINK" "${BCS[@]}" "${BUILD_DIR}/${MOL}_bridge.bc" -o "${BUILD_DIR}/combined_${MOL}.bc"

    echo "[enzyme] Running Enzyme differentiation pass..."
    "$OPT" --load-pass-plugin="$ENZYME_SO" -passes=enzyme \
        "${BUILD_DIR}/combined_${MOL}.bc" -o "${BUILD_DIR}/combined_${MOL}_enzyme.bc"

    echo "[lib] Compiling to shared library..."
    local SDK; SDK=$(xcrun --show-sdk-path 2>/dev/null || echo "")
    local INSTALL_NAME_FLAG="" DEAD_STRIP_FLAG=""
    if [[ "$(uname)" == "Darwin" ]]; then
        INSTALL_NAME_FLAG="-install_name @rpath/${LIB_PES}.${LIBEXT}"
        DEAD_STRIP_FLAG="-Wl,-dead_strip_dylibs"
    else
        DEAD_STRIP_FLAG="-Wl,--as-needed"
    fi
    "$CLANG" -O2 -shared -fPIC $DEAD_STRIP_FLAG $INSTALL_NAME_FLAG \
        ${SDK:+-isysroot "$SDK"} \
        "${BUILD_DIR}/combined_${MOL}_enzyme.bc" \
        ${FORTRAN_RT:+"$FORTRAN_RT"} \
        -o "${BUILD_DIR}/${LIB_PES}.${LIBEXT}"
    echo "✓  Part A done: ${BUILD_DIR}/${LIB_PES}.${LIBEXT}"

    # ── Part B: XLA FFI bridge ────────────────────────────────────────────
    if [[ "${SKIP_FFI:-0}" == "1" ]]; then
        echo "   SKIP_FFI=1 — skipping Part B"; return
    fi
    echo ""
    echo "── Part B: ${LIB_FFI}.${LIBEXT} (XLA FFI bridge) ───────────────"
    if [[ -z "$JAX_INCLUDE" || ! -f "${JAX_INCLUDE}/xla/ffi/api/ffi.h" ]]; then
        echo "WARNING: jaxlib XLA FFI headers not found at ${JAX_INCLUDE}/xla/ffi/api/ffi.h"
        echo "         Install jaxlib >= 0.4.24 or set JAX_INCLUDE manually."
        echo "         Skipping Part B for ${LABEL}."; return
    fi
    local RPATH_FLAG
    if [[ "$(uname)" == "Darwin" ]]; then RPATH_FLAG="-Wl,-rpath,@loader_path"; else RPATH_FLAG="-Wl,-rpath,\$ORIGIN"; fi
    local SDK2; SDK2=$(xcrun --show-sdk-path 2>/dev/null || echo "")
    "$CLANGXX" -O2 -shared -fPIC -std=c++17 \
        -I"${JAX_INCLUDE}" ${SDK2:+-isysroot "$SDK2"} \
        "${BRIDGE_DIR}/ffi_bridge.cpp" \
        -L"${BUILD_DIR}" -l"${LIB_PES#lib}" \
        $RPATH_FLAG \
        -o "${BUILD_DIR}/${LIB_FFI}.${LIBEXT}"
    echo "✓  Part B done: ${BUILD_DIR}/${LIB_FFI}.${LIBEXT}"
}

# ════════════════════════════════════════════════════════════════════════════
#  Auto-discovery — any molecule with a Fortran source is buildable, with no
#  per-molecule configuration.  A molecule qualifies when it has at least one
#  molecules/<mol>/pes/*.{f,f90} source exposing `subroutine poten(x, f)`.
# ════════════════════════════════════════════════════════════════════════════

discover_molecules() {
    local d mol s found
    for d in "${SRC_DIR}"/*/; do
        mol=$(basename "$d")
        found=0
        for s in "${d}pes/"*.f "${d}pes/"*.f90; do
            [[ -e "$s" ]] && found=1
        done
        [[ $found -eq 1 ]] && printf '%s\n' "$mol"
    done
}

# ════════════════════════════════════════════════════════════════════════════
#  Entry point
# ════════════════════════════════════════════════════════════════════════════

TARGET="${1:-all}"

MOLS=()
if [[ "$TARGET" == "all" ]]; then
    while IFS= read -r m; do MOLS+=("$m"); done < <(discover_molecules)
    [[ ${#MOLS[@]} -gt 0 ]] || { echo "ERROR: no Fortran PES sources (molecules/*/pes/*.{f,f90}) found."; exit 1; }
    echo "Discovered Fortran PESs: ${MOLS[*]}"
else
    MOLS=("$(echo "$TARGET" | tr '[:upper:]' '[:lower:]')")
fi

for m in "${MOLS[@]}"; do
    build_pes "$m"
done

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "  Build complete — libraries in ${BUILD_DIR}/"
for m in "${MOLS[@]}"; do
    echo "    ${m}:  libpes_${m}.${LIBEXT}   libpes_ffi_${m}.${LIBEXT}"
done
echo "════════════════════════════════════════════════════════════════"