#!/bin/sh -ex

git config --global --add safe.directory '*'

CPU_ARCH="${1:-x86_64}"
MSYS2="${2:-clang64}"

# Pull all the submodules except some
# Note: Tried to use git submodule status, but it takes over 20 seconds
# shellcheck disable=SC2046
git submodule -q update --init $(awk '/path/ && !/llvm/ && !/opencv/ && !/ffmpeg/ && !/curl/ && !/FAudio/ && !/zlib/ { print $3 }' .gitmodules)

# vanillad1 (X536): MSYS2 clang64's libc++ 23 made unique_ptr::operator* a template (LWG 4324), so openal-soft's
# views::transform(&EffectSlotCluster::operator*) no longer deduces. Upstream openal-soft 7f9c6de (al::dereference) applied
# to the pinned submodule; it fails loudly when it does not apply (a new pin: drop the patch if the pin has 7f9c6de).
# This build only: the MSVC build has its own rewrite (.ci/fix-openal-msvc.py), the Linux twin builds unpatched.
git -C 3rdparty/OpenAL/openal-soft apply --verbose "$PWD/.ci/patches/openal-soft-libcxx23.patch" ||
    { echo "::error::.ci/patches/openal-soft-libcxx23.patch does not apply to 3rdparty/OpenAL/openal-soft"; exit 1; }

# vanillad1 (X536): libc++ 23 dropped many transitive includes; this macro (honoured by libc++ 23 only, to be removed in
# LLVM 24) puts them back, so code that relied on them still compiles. C++ only.
VD1_CXXFLAGS="$CFLAGS -D_LIBCPP_KEEP_TRANSITIVE_INCLUDES_LLVM23"

mkdir build && cd build || exit 1

export CC="clang"
export CXX="clang++"
export LINKER=lld
export LINKER_FLAG="-fuse-ld=${LINKER}"

if [ -n "$LLVMVER" ]; then
  export AR="llvm-ar-$LLVMVER"
  export RANLIB="llvm-ranlib-$LLVMVER"
else
  export AR="llvm-ar"
  export RANLIB="llvm-ranlib"
fi

cmake ..                                               \
    -DCMAKE_PREFIX_PATH=/"${MSYS2}"                    \
    -DCMAKE_INSTALL_PREFIX=/usr                        \
    -DUSE_NATIVE_INSTRUCTIONS=OFF                      \
    -DUSE_PRECOMPILED_HEADERS=OFF                      \
    -DCMAKE_C_FLAGS="$CFLAGS"                          \
    -DCMAKE_CXX_FLAGS="$VD1_CXXFLAGS"                  \
    -DCMAKE_EXE_LINKER_FLAGS="${LINKER_FLAG}"          \
    -DCMAKE_MODULE_LINKER_FLAGS="${LINKER_FLAG}"       \
    -DCMAKE_SHARED_LINKER_FLAGS="${LINKER_FLAG}"       \
    -DCMAKE_AR="$AR"                                   \
    -DCMAKE_RANLIB="$RANLIB"                           \
    -DUSE_SYSTEM_CURL=ON                               \
    -DUSE_FAUDIO=OFF                                   \
    -DUSE_SDL=ON                                       \
    -DUSE_SYSTEM_SDL=OFF                               \
    -DUSE_SYSTEM_FFMPEG=ON                             \
    -DUSE_SYSTEM_OPENCV=ON                             \
    -DUSE_SYSTEM_OPENAL=OFF                            \
    -DUSE_DISCORD_RPC=ON                               \
    -DOpenGL_GL_PREFERENCE=LEGACY                      \
    -DWITH_LLVM=ON                                     \
    -DLLVM_DIR=/"${MSYS2}"/lib/cmake/llvm              \
    -DVulkan_LIBRARY=/"${MSYS2}"/lib/libvulkan-1.dll.a \
    -DSTATIC_LINK_LLVM=ON                              \
    -DBUILD_RPCS3_TESTS=OFF                            \
    -DRUN_RPCS3_TESTS=OFF                              \
    -G Ninja

# vanillad1 (X536): the clang PGO entries keep ninja's output in a file (the workflow reads clang's profile warnings
# from it); unset = upstream's plain ninja. Both run ninja -k 0 (go on past failed steps) so one run lists every
# compile error; a failure prints the list of failed steps and errors at the end.
if [ -n "$VD1_NINJA_LOG" ]; then
    ninja -k 0 > "$VD1_NINJA_LOG" 2>&1 || {
        tail -n 100 "$VD1_NINJA_LOG"
        echo "=== vanillad1: failed steps and errors (ninja -k 0)"
        grep -E '^FAILED:|error:' "$VD1_NINJA_LOG" | head -n 400
        exit 1
    }
    tail -n 5 "$VD1_NINJA_LOG"
    build_status=0
else
    vd1_log="$PWD/ninja_vd1.log"
    build_status=0
    ninja -k 0 > "$vd1_log" 2>&1 || build_status=$?
    cat "$vd1_log"
    if [ "$build_status" -ne 0 ]; then
        echo "=== vanillad1: failed steps and errors (ninja -k 0)"
        grep -E '^FAILED:|error:' "$vd1_log" | head -n 400
        exit 1
    fi
fi

cd ..

# If it compiled succesfully let's deploy.
if [ "$build_status" -eq 0 ]; then
    .ci/deploy-windows-clang.sh "${CPU_ARCH}" "${MSYS2}"
fi
