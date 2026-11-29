#pragma once

// vanillad1 (X527.17 D2): forced include of the AVX2 exe (msbuild /p:VD1_ARCH=AVX2, see ci_only.targets), RPCS3's own
// projects only. MSVC's /arch:AVX2 defines __AVX__ and __AVX2__ but (unlike clang and gcc) not the older feature macros
// the code also gates on (util/simd.hpp: 37 __SSE4_1__ and 6 __SSSE3__ paths, 2 __FMA__; BufferUtils.cpp, cellAdec.cpp).
// Every AVX2 CPU (Intel Haswell and later, AMD Excavator / Zen and later, the Steam Deck's Zen 2) has all of these.
// Each is guarded and defined as 1, the same token Qt's qsimd.h uses, so no redefinition warning either way.
// Not defined on purpose: __BMI2__ (no gate in RPCS3; PDEP/PEXT are microcoded and slow on Zen 1 / Zen 2) and the rest.

#ifdef __AVX2__
#ifndef __SSE3__
#define __SSE3__ 1
#endif
#ifndef __SSSE3__
#define __SSSE3__ 1
#endif
#ifndef __SSE4_1__
#define __SSE4_1__ 1
#endif
#ifndef __SSE4_2__
#define __SSE4_2__ 1
#endif
#ifndef __FMA__
#define __FMA__ 1
#endif
#endif
