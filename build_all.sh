#!/usr/bin/env bash
# build_all.sh
#
# Builds shared libraries for ALL Fortran PESs in pyhami.
# Run from the repo root:
#
#   bash build_all.sh                 # build every surface of every molecule
#   bash build_all.sh h2s             # build every surface of one molecule
#   bash build_all.sh h2s:tyuterev    # build one specific surface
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
#   export FLANG_BIN=...   # directory containing flang (or flang-new)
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
# surface <mol>/<surface> two libraries are produced, with uniform names:
#
#   src/pyhami/build/libpes_<mol>_<surface>.{dylib,so}      (Part A: PES + Enzyme grad)
#   src/pyhami/build/libpes_ffi_<mol>_<surface>.{dylib,so}  (Part B: XLA FFI bridge)
#
# ── Optional env vars ─────────────────────────────────────────────────────────
#   SKIP_FFI=1   — build libpes_<mol> only; skip XLA FFI bridges (Part B)
#
# ── Targets ──────────────────────────────────────────────────────────────────
#   bash build_all.sh [all | <mol> | <mol>:<surface>]   (default: all)
#
# Surfaces are auto-discovered: every molecules/<mol>/pes/*.{f,f90} source is
# built as its own surface, and every molecules/<mol>/pes/<surface>/ directory
# of Fortran sources is built as one multi-file surface.  Each exposes
# `subroutine poten(x, f)`.  No per-surface edits to this script are needed.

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
# Flang >= 20 installs its driver as `flang`; older releases call it
# `flang-new`.  Prefer flang-new when present, else flang.  An explicit
# FLANG=/path/to/driver in the environment overrides both.
if [ -z "${FLANG:-}" ]; then
    if [ -n "$FLANG_BIN" ]; then
        if [ -x "${FLANG_BIN}/flang-new" ]; then FLANG="${FLANG_BIN}/flang-new"
        else FLANG="${FLANG_BIN}/flang"; fi
    else
        FLANG="$(command -v flang-new 2>/dev/null || command -v flang 2>/dev/null || echo flang)"
    fi
fi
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
#  build_surface <molecule> <surface> <source...>
#
#  Generic, data-free builder — identical for every surface.  Given a molecule
#  name, a surface name and one or more Fortran sources it:
#    • compiles the source(s) (fixed-form .f and free-form .f90 auto-detected by
#      extension; for a multi-file surface the files are compiled in sorted
#      order, so name them modules-first);
#    • compiles and links the generic Enzyme bridge (bridge/enzyme_bridge.c),
#      runs the Enzyme AD pass, then links the generic XLA FFI bridge
#      (bridge/ffi_bridge.cpp);
#    • produces libpes_<mol>_<surface>.{so,dylib} and
#      libpes_ffi_<mol>_<surface>.{so,dylib}.
#
#  Every surface exposes the unified ABI `subroutine poten(x, f)`.
# ════════════════════════════════════════════════════════════════════════════

build_surface() {
    local MOL="$1"; local SURF="$2"; shift 2
    local SOURCES=("$@")
    local LABEL; LABEL=$(echo "${MOL}/${SURF}" | tr '[:lower:]' '[:upper:]')
    local TAG="${MOL}_${SURF}"
    local LIB_PES="libpes_${TAG}"
    local LIB_FFI="libpes_ffi_${TAG}"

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

    local BCS=() idx=0 s
    for s in "${SOURCES[@]}"; do
        idx=$((idx + 1))
        echo "[A${idx}] Compiling $(basename "$s")"
        # shellcheck disable=SC2086
        "$FLANG" $IR_FLAGS $MOD_FLAGS "$s" -o "${BUILD_DIR}/${TAG}_src${idx}.bc"
        BCS+=("${BUILD_DIR}/${TAG}_src${idx}.bc")
    done

    echo "[A$((idx + 1))] Compiling generic C Enzyme bridge..."
    "$CLANG" $IR_FLAGS "${BRIDGE_DIR}/enzyme_bridge.c" -o "${BUILD_DIR}/${TAG}_bridge.bc"

    echo "[link] Linking IR modules..."
    "$LLVM_LINK" "${BCS[@]}" "${BUILD_DIR}/${TAG}_bridge.bc" -o "${BUILD_DIR}/combined_${TAG}.bc"

    echo "[enzyme] Running Enzyme differentiation pass..."
    "$OPT" --load-pass-plugin="$ENZYME_SO" -passes=enzyme \
        "${BUILD_DIR}/combined_${TAG}.bc" -o "${BUILD_DIR}/combined_${TAG}_enzyme.bc"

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
        "${BUILD_DIR}/combined_${TAG}_enzyme.bc" \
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
#  Discovery
#
#  • discover_molecules  — every molecule with at least one Fortran source,
#    whether a top-level pes/*.{f,f90} file or a pes/<surface>/ subdirectory.
#  • discover_surfaces <mol> — emits one TAB-separated line per surface:
#        <surface>\t<space-separated source paths>
#    A top-level pes/<surface>.{f,f90} is a single-file surface; a
#    pes/<surface>/ subdirectory containing Fortran sources is one multi-file
#    surface built as a unit.
# ════════════════════════════════════════════════════════════════════════════

discover_molecules() {
    local d mol s sub found
    for d in "${SRC_DIR}"/*/; do
        mol=$(basename "$d")
        found=0
        for s in "${d}pes/"*.f "${d}pes/"*.f90; do
            [[ -e "$s" ]] && found=1
        done
        for sub in "${d}pes/"*/; do
            [[ -d "$sub" ]] || continue
            for s in "${sub}"*.f "${sub}"*.f90; do
                [[ -e "$s" ]] && found=1
            done
        done
        [[ $found -eq 1 ]] && printf '%s\n' "$mol"
    done
}

discover_surfaces() {
    local mol="$1"
    local pes="${SRC_DIR}/${mol}/pes"
    local s surf d srcs
    # single-file surfaces (top-level sources)
    for s in "${pes}"/*.f "${pes}"/*.f90; do
        [[ -e "$s" ]] || continue
        surf=$(basename "$s"); surf="${surf%.*}"
        printf '%s\t%s\n' "$surf" "$s"
    done
    # multi-file surfaces (one per subdirectory containing Fortran sources)
    for d in "${pes}"/*/; do
        [[ -d "$d" ]] || continue
        srcs=()
        for s in "${d}"*.f "${d}"*.f90; do
            [[ -e "$s" ]] && srcs+=("$s")
        done
        [[ ${#srcs[@]} -gt 0 ]] || continue
        surf=$(basename "$d")
        printf '%s\t%s\n' "$surf" "${srcs[*]}"
    done
}

# ════════════════════════════════════════════════════════════════════════════
#  Entry point
#
#  Targets:
#     bash build_all.sh                 # build every surface of every molecule
#     bash build_all.sh <mol>           # build every surface of one molecule
#     bash build_all.sh <mol>:<surface> # build one specific surface
# ════════════════════════════════════════════════════════════════════════════

TARGET="${1:-all}"

# JOBS entries are TAB-separated: "<mol>\t<surface>\t<space-separated sources>"
JOBS=()

collect_mol() {
    local mol="$1" surf srcs
    while IFS=$'\t' read -r surf srcs; do
        [[ -n "$surf" ]] && JOBS+=("${mol}"$'\t'"${surf}"$'\t'"${srcs}")
    done < <(discover_surfaces "$mol")
}

if [[ "$TARGET" == "all" ]]; then
    MOLS=()
    while IFS= read -r m; do MOLS+=("$m"); done < <(discover_molecules)
    [[ ${#MOLS[@]} -gt 0 ]] || { echo "ERROR: no Fortran PES sources (molecules/*/pes/*.{f,f90}) found."; exit 1; }
    for m in "${MOLS[@]}"; do collect_mol "$m"; done
    echo "Discovered Fortran PES surfaces:"
    for j in "${JOBS[@]}"; do IFS=$'\t' read -r mol surf srcs <<< "$j"; echo "    ${mol}/${surf}"; done
elif [[ "$TARGET" == *:* ]]; then
    mol=$(echo "${TARGET%%:*}" | tr '[:upper:]' '[:lower:]')
    want="${TARGET#*:}"
    while IFS=$'\t' read -r surf srcs; do
        [[ "$surf" == "$want" ]] && JOBS+=("${mol}"$'\t'"${surf}"$'\t'"${srcs}")
    done < <(discover_surfaces "$mol")
    [[ ${#JOBS[@]} -gt 0 ]] || { echo "ERROR: surface '${want}' not found for molecule '${mol}'."; exit 1; }
else
    mol=$(echo "$TARGET" | tr '[:upper:]' '[:lower:]')
    collect_mol "$mol"
    [[ ${#JOBS[@]} -gt 0 ]] || { echo "ERROR: no Fortran PES sources for molecule '${mol}'."; exit 1; }
fi

for j in "${JOBS[@]}"; do
    IFS=$'\t' read -r mol surf srcs <<< "$j"
    # shellcheck disable=SC2086
    build_surface "$mol" "$surf" $srcs
done

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "  Build complete — libraries in ${BUILD_DIR}/"
for j in "${JOBS[@]}"; do
    IFS=$'\t' read -r mol surf srcs <<< "$j"
    echo "    ${mol}/${surf}:  libpes_${mol}_${surf}.${LIBEXT}   libpes_ffi_${mol}_${surf}.${LIBEXT}"
done
echo "════════════════════════════════════════════════════════════════"
