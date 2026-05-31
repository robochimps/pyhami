#!/usr/bin/env bash
# build_all.sh
#
# Builds shared libraries for ALL Fortran PESs in pyhami.
# Run from the repo root:
#
#   bash build_all.sh          # build everything
#   bash build_all.sh h2s      # build one molecule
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
# wheel by setuptools package-data.  This directory is gitignored.
#
#   H2S : src/pyhami/build/libpes.{dylib,so}
#          src/pyhami/build/libpes_ffi.{dylib,so}
#   HCN : src/pyhami/build/libpes_hcn.{dylib,so}
#          src/pyhami/build/libpes_ffi_hcn.{dylib,so}
#   NH3 : src/pyhami/build/libpes_nh3.{dylib,so}
#          src/pyhami/build/libpes_ffi_nh3.{dylib,so}
#
# ── Optional env vars ─────────────────────────────────────────────────────────
#   SKIP_FFI=1   — build libpes_* only; skip XLA FFI bridges (Part B)
#
# ── Targets ──────────────────────────────────────────────────────────────────
#   bash build_all.sh [h2s|hcn|nh3|iresnet_h2s|all]   (default: all)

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
JAX_INCLUDE=$(python3 -c \
    "import jaxlib, pathlib; \
     print(pathlib.Path(jaxlib.__file__).parent / 'include')" 2>/dev/null || echo "")

# ════════════════════════════════════════════════════════════════════════════
#  build_molecule <label> <fortran_src> <extra_flang_flags>
#                 <c_bridge> <cpp_ffi> <libpes_name> <libpes_ffi_name>
#
#  All source paths are absolute.
# ════════════════════════════════════════════════════════════════════════════

build_molecule() {
    local LABEL="$1"
    local FORTRAN_SRC="$2"
    local FLANG_EXTRA="$3"
    local C_BRIDGE="$4"
    local CPP_FFI="$5"
    local LIB_PES="$6"
    local LIB_FFI="$7"

    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  pyhami build — ${LABEL}"
    echo "  Fortran src : ${FORTRAN_SRC}"
    echo "  LLVM bin    : ${LLVM_BIN:-<from PATH>}"
    echo "  Enzyme      : ${ENZYME_SO}"
    echo "  Fortran RT  : ${FORTRAN_RT}"
    echo "════════════════════════════════════════════════════════════════"

    for tool in "$FLANG" "$OPT" "$LLVM_LINK" "$CLANG"; do
        command -v "$tool" > /dev/null 2>&1 || { echo "ERROR: $tool not found"; exit 1; }
    done
    [[ -f "$ENZYME_SO"   ]] || { echo "ERROR: Enzyme plugin not found: $ENZYME_SO";    exit 1; }
    [[ -n "$FORTRAN_RT" && ! -f "$FORTRAN_RT" ]] && \
        { echo "ERROR: Fortran runtime not found: $FORTRAN_RT"; exit 1; }
    [[ -z "$FORTRAN_RT" ]] && echo "  Note: FORTRAN_RT not set — linking without Fortran runtime (safe if no runtime symbols used)"
    [[ -f "$FORTRAN_SRC" ]] || { echo "ERROR: Fortran source not found: $FORTRAN_SRC"; exit 1; }

    mkdir -p "$BUILD_DIR"

    local TAG; TAG=$(echo "$LABEL" | tr '[:upper:]' '[:lower:]')
    local IR_FLAGS="-O1 -fno-vectorize -fno-slp-vectorize -fno-unroll-loops -emit-llvm -c"

    # ── Part A: Fortran PES + Enzyme gradient ─────────────────────────────
    echo ""
    echo "── Part A: ${LIB_PES}.${LIBEXT} ────────────────────────────────"

    echo "[1/5] Compiling Fortran PES..."
    # shellcheck disable=SC2086
    "$FLANG" $IR_FLAGS $FLANG_EXTRA \
        "${FORTRAN_SRC}" \
        -o "${BUILD_DIR}/pes_${TAG}.bc"

    echo "[2/5] Compiling C Enzyme bridge..."
    "$CLANG" $IR_FLAGS \
        "${C_BRIDGE}" \
        -o "${BUILD_DIR}/bridge_${TAG}.bc"

    echo "[3/5] Linking IR modules..."
    "$LLVM_LINK" \
        "${BUILD_DIR}/pes_${TAG}.bc" \
        "${BUILD_DIR}/bridge_${TAG}.bc" \
        -o "${BUILD_DIR}/combined_${TAG}.bc"

    echo "[4/5] Running Enzyme differentiation pass..."
    "$OPT" \
        --load-pass-plugin="$ENZYME_SO" \
        -passes=enzyme \
        "${BUILD_DIR}/combined_${TAG}.bc" \
        -o "${BUILD_DIR}/combined_${TAG}_enzyme.bc"

    echo "[5/5] Compiling to shared library..."
    local SDK; SDK=$(xcrun --show-sdk-path 2>/dev/null || echo "")
    local INSTALL_NAME_FLAG="" DEAD_STRIP_FLAG=""
    if [[ "$(uname)" == "Darwin" ]]; then
        INSTALL_NAME_FLAG="-install_name @rpath/${LIB_PES}.${LIBEXT}"
        DEAD_STRIP_FLAG="-Wl,-dead_strip_dylibs"
    else
        DEAD_STRIP_FLAG="-Wl,--as-needed"
    fi
    "$CLANG" \
        -O2 -shared -fPIC \
        $DEAD_STRIP_FLAG \
        $INSTALL_NAME_FLAG \
        ${SDK:+-isysroot "$SDK"} \
        "${BUILD_DIR}/combined_${TAG}_enzyme.bc" \
        ${FORTRAN_RT:+"$FORTRAN_RT"} \
        -o "${BUILD_DIR}/${LIB_PES}.${LIBEXT}"

    echo ""
    echo "✓  Part A done: ${BUILD_DIR}/${LIB_PES}.${LIBEXT}"

    # ── Part B: XLA FFI bridge ────────────────────────────────────────────
    if [[ "${SKIP_FFI:-0}" == "1" ]]; then
        echo "   SKIP_FFI=1 — skipping Part B"
        return
    fi

    echo ""
    echo "── Part B: ${LIB_FFI}.${LIBEXT} (XLA FFI bridge) ───────────────"

    if [[ -z "$JAX_INCLUDE" || ! -f "${JAX_INCLUDE}/xla/ffi/api/ffi.h" ]]; then
        echo "WARNING: jaxlib XLA FFI headers not found at ${JAX_INCLUDE}/xla/ffi/api/ffi.h"
        echo "         Install jaxlib >= 0.4.24 or set JAX_INCLUDE manually."
        echo "         Skipping Part B for ${LABEL}."
        return
    fi

    echo "  JAX include : ${JAX_INCLUDE}"

    local RPATH_FLAG
    if [[ "$(uname)" == "Darwin" ]]; then
        RPATH_FLAG="-Wl,-rpath,@loader_path"
    else
        RPATH_FLAG="-Wl,-rpath,\$ORIGIN"
    fi

    local SDK2; SDK2=$(xcrun --show-sdk-path 2>/dev/null || echo "")
    "$CLANGXX" \
        -O2 -shared -fPIC -std=c++17 \
        -I"${JAX_INCLUDE}" \
        ${SDK2:+-isysroot "$SDK2"} \
        "${CPP_FFI}" \
        -L"${BUILD_DIR}" -l"${LIB_PES#lib}" \
        $RPATH_FLAG \
        -o "${BUILD_DIR}/${LIB_FFI}.${LIBEXT}"

    echo ""
    echo "✓  Part B done: ${BUILD_DIR}/${LIB_FFI}.${LIBEXT}"
}

# ════════════════════════════════════════════════════════════════════════════
#  Molecule build functions
# ════════════════════════════════════════════════════════════════════════════

build_h2s() {
    build_molecule \
        "H2S" \
        "${SRC_DIR}/h2s/pes/tyuterev.f90" \
        "" \
        "${BRIDGE_DIR}/enzyme_bridge.c" \
        "${BRIDGE_DIR}/ffi_bridge.cpp" \
        "libpes" \
        "libpes_ffi"
}

build_hcn() {
    local HCN_ORIG="${SRC_DIR}/hcn/pes/VQZANO+.f90"
    mkdir -p "$BUILD_DIR"
    local HCN_CLEAN="${BUILD_DIR}/vqzano_sub.f90"

    awk '/^[[:space:]]*subroutine[[:space:]]/,0 { print }' "${HCN_ORIG}" \
        | sed 's/^[[:space:]]*write([^)]*)[[:space:]].*$/! &/' \
        | sed 's/^[[:space:]]*WRITE([^)]*)[[:space:]].*$/! &/' \
        > "${HCN_CLEAN}"
    echo "  HCN: stripped main program + commented I/O → ${HCN_CLEAN}"

    python3 - "${HCN_CLEAN}" << 'PYEOF'
import re, sys

def fix_line(line):
    if re.match(r'^[Cc*]', line) or re.match(r'^\s*!', line):
        return line
    parts = line.split('!', 1)
    code = parts[0]
    comment = ('!' + parts[1]) if len(parts) > 1 else ''
    code = re.sub(r'(\d+\.?\d*|\.\d+)[Ee]([+-]?\d+)', r'\1D\2', code)
    code = re.sub(r'(\d+\.\d+|\.\d+)(?![DEde\d])', r'\1D0', code)
    return code + comment

fn = sys.argv[1]
with open(fn) as f:
    lines = f.readlines()
with open(fn, 'w') as f:
    for line in lines:
        f.write(fix_line(line))
print("  HCN: promoted float literals to D-notation in", fn)
PYEOF

    build_molecule \
        "HCN" \
        "${HCN_CLEAN}" \
        "-ffixed-form" \
        "${BRIDGE_DIR}/enzyme_bridge_hcn.c" \
        "${BRIDGE_DIR}/ffi_bridge_hcn.cpp" \
        "libpes_hcn" \
        "libpes_ffi_hcn"
}

build_nh3() {
    local LIB_PES="libpes_nh3"
    local LIB_FFI="libpes_ffi_nh3"

    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  pyhami build — NH3"
    echo "  LLVM bin    : ${LLVM_BIN:-<from PATH>}"
    echo "  Enzyme      : ${ENZYME_SO}"
    echo "  Fortran RT  : ${FORTRAN_RT}"
    echo "════════════════════════════════════════════════════════════════"

    for tool in "$FLANG" "$OPT" "$LLVM_LINK" "$CLANG"; do
        command -v "$tool" > /dev/null 2>&1 || { echo "ERROR: $tool not found"; exit 1; }
    done
    [[ -f "$ENZYME_SO"  ]] || { echo "ERROR: Enzyme plugin not found: $ENZYME_SO";    exit 1; }
    [[ -n "$FORTRAN_RT" && ! -f "$FORTRAN_RT" ]] && \
        { echo "ERROR: Fortran runtime not found: $FORTRAN_RT"; exit 1; }
    [[ -z "$FORTRAN_RT" ]] && echo "  Note: FORTRAN_RT not set — linking without Fortran runtime"

    mkdir -p "$BUILD_DIR"

    local IR_FLAGS="-O1 -fno-vectorize -fno-slp-vectorize -fno-unroll-loops -emit-llvm -c"
    local MOD_FLAGS="-module-dir ${BUILD_DIR} -I${BUILD_DIR}"

    echo ""
    echo "── Part A: ${LIB_PES}.${LIBEXT} ────────────────────────────────"

    echo "[1/6] Compiling accuracy stub..."
    # shellcheck disable=SC2086
    "$FLANG" $IR_FLAGS $MOD_FLAGS \
        "${BRIDGE_DIR}/nh3_accuracy.f90" \
        -o "${BUILD_DIR}/nh3_accuracy.bc"

    echo "[2/6] Compiling moltype stub..."
    # shellcheck disable=SC2086
    "$FLANG" $IR_FLAGS $MOD_FLAGS \
        "${BRIDGE_DIR}/nh3_moltype.f90" \
        -o "${BUILD_DIR}/nh3_moltype.bc"

    echo "[3/6] Cleaning and compiling NH3 PES (polyansky.f90)..."
    local NH3_ORIG="${SRC_DIR}/nh3/pes/polyansky.f90"
    local NH3_CLEAN="${BUILD_DIR}/polyansky_clean.f90"
    [[ -f "$NH3_ORIG" ]] || { echo "ERROR: NH3 source not found: $NH3_ORIG"; exit 1; }

    sed \
        -e 's/^\([[:space:]]*\)\(write[[:space:]]*(out\)/\1! &/' \
        -e 's/^\([[:space:]]*\)\(WRITE[[:space:]]*(out\)/\1! &/' \
        -e 's/^\([[:space:]]*\)\(write[[:space:]]*(6\)/\1! &/' \
        -e 's/^\([[:space:]]*\)\(print\)/\1! &/' \
        -e 's/^\([[:space:]]*\)\(stop[[:space:]]\)/\1! &/' \
        -e "s/^\([[:space:]]*\)\(stop '\)/\1! &/" \
        "${NH3_ORIG}" > "${NH3_CLEAN}"

    python3 - "${NH3_CLEAN}" << 'PYEOF'
import re, sys

fn = sys.argv[1]
with open(fn) as f:
    lines = f.readlines()

def is_comment(line):
    return bool(re.match(r'^[Cc*]', line) or re.match(r'^\s*!', line))

def disable(line):
    indent = line[:len(line) - len(line.lstrip())]
    return indent + '! [enzyme-disabled] ' + line.lstrip()

result        = []
in_char_select = False
select_depth   = 0
in_trim_if     = False   # True while inside an if(...trim...)then block
trim_if_depth  = 0

for line in lines:
    if is_comment(line):
        result.append(line)
        continue

    # ── Already inside a trim()-bearing if block: disable until end if ───
    if in_trim_if:
        if re.search(r'\bif\b.+\bthen\b', line, re.IGNORECASE):
            trim_if_depth += 1
        elif re.search(r'\bend\s*if\b', line, re.IGNORECASE):
            trim_if_depth -= 1
            if trim_if_depth == 0:
                in_trim_if = False
        result.append(disable(line))
        continue

    # ── Already inside a select case(trim(...)) block ────────────────────
    if in_char_select:
        if re.search(r'\bselect\s+case\b', line, re.IGNORECASE):
            select_depth += 1
        elif re.search(r'\bend\s+select\b', line, re.IGNORECASE):
            select_depth -= 1
            if select_depth == 0:
                in_char_select = False
        result.append(disable(line))
        continue

    # ── Any remaining stop statement (inline or standalone) ─────────────────
    # Catches inline stops like: if (dim/=3) stop 'message'
    # BSD sed \b is unreliable on macOS, so this is handled here in Python.
    if re.search(r'\bstop\b', line, re.IGNORECASE):
        result.append(disable(line))
        continue

    # ── select case(trim(...)) — must come before generic trim handler ───────
    # Otherwise the single-line trim handler below fires first, comments out
    # only the opening line, and leaves all case/end select live.
    if re.search(r'\bselect\s+case\s*\(\s*trim\s*\(', line, re.IGNORECASE):
        in_char_select = True
        select_depth   = 1
        result.append(disable(line))
        continue

    # ── if (...trim...) then: disable entire block through end if ─────────
    if (re.search(r'\btrim\s*\(', line, re.IGNORECASE)
            and re.search(r'\bif\b', line, re.IGNORECASE)
            and re.search(r'\bthen\b', line, re.IGNORECASE)):
        in_trim_if    = True
        trim_if_depth = 1
        result.append(disable(line))
        continue

    # ── Single-line trim() use (no block) — disable just this line ───────
    if re.search(r'\btrim\s*\(', line, re.IGNORECASE):
        result.append(disable(line))
        continue

    result.append(line)

with open(fn, 'w') as f:
    f.writelines(result)
print("  NH3: disabled trim() blocks and character select-case for Enzyme in", fn)
PYEOF

    # shellcheck disable=SC2086
    "$FLANG" $IR_FLAGS $MOD_FLAGS \
        "${NH3_CLEAN}" \
        -o "${BUILD_DIR}/pes_nh3.bc"

    echo "[4/6] Compiling NH3 wrapper..."
    # shellcheck disable=SC2086
    "$FLANG" $IR_FLAGS $MOD_FLAGS \
        "${BRIDGE_DIR}/poten_nh3_wrapper.f90" \
        -o "${BUILD_DIR}/wrapper_nh3.bc"

    echo "[5/6] Compiling C Enzyme bridge..."
    "$CLANG" $IR_FLAGS \
        "${BRIDGE_DIR}/enzyme_bridge_nh3.c" \
        -o "${BUILD_DIR}/bridge_nh3.bc"

    echo "[6/6a] Linking IR modules..."
    "$LLVM_LINK" \
        "${BUILD_DIR}/nh3_accuracy.bc" \
        "${BUILD_DIR}/nh3_moltype.bc" \
        "${BUILD_DIR}/pes_nh3.bc" \
        "${BUILD_DIR}/wrapper_nh3.bc" \
        "${BUILD_DIR}/bridge_nh3.bc" \
        -o "${BUILD_DIR}/combined_nh3.bc"

    echo "[6/6b] Running Enzyme differentiation pass..."
    "$OPT" \
        --load-pass-plugin="$ENZYME_SO" \
        -passes=enzyme \
        "${BUILD_DIR}/combined_nh3.bc" \
        -o "${BUILD_DIR}/combined_nh3_enzyme.bc"

    echo "[6/6c] Compiling to shared library..."
    local SDK; SDK=$(xcrun --show-sdk-path 2>/dev/null || echo "")
    local INSTALL_NAME_FLAG="" DEAD_STRIP_FLAG=""
    if [[ "$(uname)" == "Darwin" ]]; then
        INSTALL_NAME_FLAG="-install_name @rpath/${LIB_PES}.${LIBEXT}"
        DEAD_STRIP_FLAG="-Wl,-dead_strip_dylibs"
    else
        DEAD_STRIP_FLAG="-Wl,--as-needed"
    fi
    "$CLANG" \
        -O2 -shared -fPIC \
        $DEAD_STRIP_FLAG \
        $INSTALL_NAME_FLAG \
        ${SDK:+-isysroot "$SDK"} \
        "${BUILD_DIR}/combined_nh3_enzyme.bc" \
        "$FORTRAN_RT" \
        -o "${BUILD_DIR}/${LIB_PES}.${LIBEXT}"

    echo ""
    echo "✓  Part A done: ${BUILD_DIR}/${LIB_PES}.${LIBEXT}"

    if [[ "${SKIP_FFI:-0}" == "1" ]]; then
        echo "   SKIP_FFI=1 — skipping Part B"
        return
    fi

    echo ""
    echo "── Part B: ${LIB_FFI}.${LIBEXT} (XLA FFI bridge) ───────────────"

    if [[ -z "$JAX_INCLUDE" || ! -f "${JAX_INCLUDE}/xla/ffi/api/ffi.h" ]]; then
        echo "WARNING: jaxlib XLA FFI headers not found. Skipping Part B for NH3."
        return
    fi

    echo "  JAX include : ${JAX_INCLUDE}"

    local RPATH_FLAG
    if [[ "$(uname)" == "Darwin" ]]; then
        RPATH_FLAG="-Wl,-rpath,@loader_path"
    else
        RPATH_FLAG="-Wl,-rpath,\$ORIGIN"
    fi

    local SDK2; SDK2=$(xcrun --show-sdk-path 2>/dev/null || echo "")
    "$CLANGXX" \
        -O2 -shared -fPIC -std=c++17 \
        -I"${JAX_INCLUDE}" \
        ${SDK2:+-isysroot "$SDK2"} \
        "${BRIDGE_DIR}/ffi_bridge_nh3.cpp" \
        -L"${BUILD_DIR}" -l"${LIB_PES#lib}" \
        $RPATH_FLAG \
        -o "${BUILD_DIR}/${LIB_FFI}.${LIBEXT}"

    echo ""
    echo "✓  Part B done: ${BUILD_DIR}/${LIB_FFI}.${LIBEXT}"
}

build_iresnet_h2s() {
    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  pyhami build — H2S iResNet coordinate transformation (MyPyC)"
    echo "════════════════════════════════════════════════════════════════"

    # MyPyC resolves the package root from cwd, so we run it from src/
    # so that the module is seen as pyhami.molecules.h2s.coords._iresnet_h2s
    # and the output lands in src/pyhami/molecules/h2s/coords/ (next to the .py).
    local SRC_REL="pyhami/molecules/h2s/coords/_iresnet_h2s.py"
    local SRC_ABS="${REPO_ROOT}/src/${SRC_REL}"

    [[ -f "$SRC_ABS" ]] || { echo "ERROR: source not found: ${SRC_ABS}"; exit 1; }

    if ! python3 -m mypyc --version > /dev/null 2>&1; then
        echo "ERROR: mypyc not found.  Install with:  pip install mypy"
        exit 1
    fi

    local EXT
    EXT=$(python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")

    echo "[1/1] Compiling ${SRC_REL} with MyPyC (from src/)..."
    echo ""

    (
        cd "${REPO_ROOT}/src"
        python3 -m mypyc --ignore-missing-imports "$SRC_REL"
    )

    local OUT="${REPO_ROOT}/src/pyhami/molecules/h2s/coords/_iresnet_h2s${EXT}"
    if [[ ! -f "$OUT" ]]; then
        echo "ERROR: expected output not found: ${OUT}"
        exit 1
    fi

    echo ""
    echo "✓  iResNet build done: ${OUT}"
}

# ════════════════════════════════════════════════════════════════════════════
#  Entry point
# ════════════════════════════════════════════════════════════════════════════

TARGET="${1:-all}"

case "$TARGET" in
    h2s|H2S)       build_h2s ;;
    hcn|HCN)       build_hcn ;;
    nh3|NH3)       build_nh3 ;;
    iresnet_h2s)   build_iresnet_h2s ;;
    all)
        build_h2s
        build_hcn
        build_nh3
        build_iresnet_h2s
        ;;
    *)
        echo "Usage: bash build_all.sh [h2s|hcn|nh3|iresnet_h2s|all]"
        exit 1
        ;;
esac

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "  Build complete — libraries in src/pyhami/build/"
echo ""
echo "  H2S  libpes               : ${BUILD_DIR}/libpes.${LIBEXT}"
echo "  H2S  libpes_ffi           : ${BUILD_DIR}/libpes_ffi.${LIBEXT}"
echo "  HCN  libpes_hcn           : ${BUILD_DIR}/libpes_hcn.${LIBEXT}"
echo "  HCN  libpes_ffi_hcn       : ${BUILD_DIR}/libpes_ffi_hcn.${LIBEXT}"
echo "  NH3  libpes_nh3           : ${BUILD_DIR}/libpes_nh3.${LIBEXT}"
echo "  NH3  libpes_ffi_nh3       : ${BUILD_DIR}/libpes_ffi_nh3.${LIBEXT}"
echo "  H2S  iResNet coords       : src/pyhami/molecules/h2s/coords/_iresnet_h2s*.so"
echo ""
echo "  Python interfaces:"
echo "    from pyhami.molecules.h2s.pes import TyuterevFortran"
echo "    from pyhami.molecules.hcn.pes import HarrisFortran"
echo "    from pyhami.molecules.nh3.pes import PolyanskiFortran"
echo "    from pyhami.molecules.h2s.coords import H2SIResNetTransformation"
echo "════════════════════════════════════════════════════════════════"
