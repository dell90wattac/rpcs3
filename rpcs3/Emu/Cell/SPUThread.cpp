#include "stdafx.h"
#include "Emu/vd1_live.h" // vanillad1: X301 p24: PUTU
#include "Utilities/JIT.h"
#include "Utilities/date_time.h"
#include "Emu/Memory/vm.h"
#include "Emu/Memory/vm_ptr.h"
#include "Emu/Memory/vm_reservation.h"

#include "Loader/ELF.h"
#include "Emu/VFS.h"
#include "Emu/IdManager.h"
#include "Emu/System.h"
#include "Emu/perf_meter.hpp"
#include "Emu/Cell/PPUThread.h"
#include "Emu/Cell/ErrorCodes.h"
#include "Emu/Cell/lv2/sys_spu.h"
#include "Emu/Cell/lv2/sys_event_flag.h"
#include "Emu/Cell/lv2/sys_event.h"
#include "Emu/Cell/lv2/sys_interrupt.h"

#include "Emu/Cell/SPUDisAsm.h"
#include "Emu/Cell/SPUAnalyser.h"
#include "Emu/Cell/SPUThread.h"
#include "Emu/Cell/SPURecompiler.h"
#include "Emu/Cell/timers.hpp"

#include "Emu/RSX/Core/RSXReservationLock.hpp"

#include <cmath>
#include <cfenv>
#include <thread>
#include <shared_mutex>
#include <span>
#include <mutex>
#include <optional>
#include <bit>
#include <atomic> // vanillad1 (X527.16e)
#ifdef __linux__
#include <time.h> // vanillad1 (X549 build 2): clock_gettime(CLOCK_THREAD_CPUTIME_ID) for JQSW's SP85=2
#endif
#include "util/vm.hpp"
#include "util/asm.hpp"
#include "util/v128.hpp"
#include "util/simd.hpp"
#include "util/sysinfo.hpp"
#include "util/serialization.hpp"

#if defined(ARCH_X64)
#ifdef _MSC_VER
#include <intrin.h>
#include <immintrin.h>
#else
#include <x86intrin.h>
#endif
#endif

// LUTs for SPU instructions

const u32 spu_frest_fraction_lut[32] =
{
	0x7FFBE0, 0x7F87A6, 0x70EF72, 0x708B40, 0x638B12, 0x633AEA, 0x5792C4, 0x574AA0,
	0x4CCA7E, 0x4C9262, 0x430A44, 0x42D62A, 0x3A2E12, 0x39FDFA, 0x3215E4, 0x31F1D2,
	0x2AA9BE, 0x2A85AC, 0x23D59A, 0x23BD8E, 0x1D8576, 0x1D8576, 0x17AD5A, 0x17AD5A,
	0x124543, 0x124543, 0x0D392D, 0x0D392D, 0x08851A, 0x08851A, 0x041D07, 0x041D07
};

const u32 spu_frest_exponent_lut[256] =
{
	0x7F800000, 0x7E000000, 0x7D800000, 0x7D000000, 0x7C800000, 0x7C000000, 0x7B800000, 0x7B000000, 0x7A800000, 0x7A000000, 0x79800000, 0x79000000, 0x78800000, 0x78000000, 0x77800000, 0x77000000,
	0x76800000, 0x76000000, 0x75800000, 0x75000000, 0x74800000, 0x74000000, 0x73800000, 0x73000000, 0x72800000, 0x72000000, 0x71800000, 0x71000000, 0x70800000, 0x70000000, 0x6F800000, 0x6F000000,
	0x6E800000, 0x6E000000, 0x6D800000, 0x6D000000, 0x6C800000, 0x6C000000, 0x6B800000, 0x6B000000, 0x6A800000, 0x6A000000, 0x69800000, 0x69000000, 0x68800000, 0x68000000, 0x67800000, 0x67000000,
	0x66800000, 0x66000000, 0x65800000, 0x65000000, 0x64800000, 0x64000000, 0x63800000, 0x63000000, 0x62800000, 0x62000000, 0x61800000, 0x61000000, 0x60800000, 0x60000000, 0x5F800000, 0x5F000000,
	0x5E800000, 0x5E000000, 0x5D800000, 0x5D000000, 0x5C800000, 0x5C000000, 0x5B800000, 0x5B000000, 0x5A800000, 0x5A000000, 0x59800000, 0x59000000, 0x58800000, 0x58000000, 0x57800000, 0x57000000,
	0x56800000, 0x56000000, 0x55800000, 0x55000000, 0x54800000, 0x54000000, 0x53800000, 0x53000000, 0x52800000, 0x52000000, 0x51800000, 0x51000000, 0x50800000, 0x50000000, 0x4F800000, 0x4F000000,
	0x4E800000, 0x4E000000, 0x4D800000, 0x4D000000, 0x4C800000, 0x4C000000, 0x4B800000, 0x4B000000, 0x4A800000, 0x4A000000, 0x49800000, 0x49000000, 0x48800000, 0x48000000, 0x47800000, 0x47000000,
	0x46800000, 0x46000000, 0x45800000, 0x45000000, 0x44800000, 0x44000000, 0x43800000, 0x43000000, 0x42800000, 0x42000000, 0x41800000, 0x41000000, 0x40800000, 0x40000000, 0x3F800000, 0x3F000000,
	0x3E800000, 0x3E000000, 0x3D800000, 0x3D000000, 0x3C800000, 0x3C000000, 0x3B800000, 0x3B000000, 0x3A800000, 0x3A000000, 0x39800000, 0x39000000, 0x38800000, 0x38000000, 0x37800000, 0x37000000,
	0x36800000, 0x36000000, 0x35800000, 0x35000000, 0x34800000, 0x34000000, 0x33800000, 0x33000000, 0x32800000, 0x32000000, 0x31800000, 0x31000000, 0x30800000, 0x30000000, 0x2F800000, 0x2F000000,
	0x2E800000, 0x2E000000, 0x2D800000, 0x2D000000, 0x2C800000, 0x2C000000, 0x2B800000, 0x2B000000, 0x2A800000, 0x2A000000, 0x29800000, 0x29000000, 0x28800000, 0x28000000, 0x27800000, 0x27000000,
	0x26800000, 0x26000000, 0x25800000, 0x25000000, 0x24800000, 0x24000000, 0x23800000, 0x23000000, 0x22800000, 0x22000000, 0x21800000, 0x21000000, 0x20800000, 0x20000000, 0x1F800000, 0x1F000000,
	0x1E800000, 0x1E000000, 0x1D800000, 0x1D000000, 0x1C800000, 0x1C000000, 0x1B800000, 0x1B000000, 0x1A800000, 0x1A000000, 0x19800000, 0x19000000, 0x18800000, 0x18000000, 0x17800000, 0x17000000,
	0x16800000, 0x16000000, 0x15800000, 0x15000000, 0x14800000, 0x14000000, 0x13800000, 0x13000000, 0x12800000, 0x12000000, 0x11800000, 0x11000000, 0x10800000, 0x10000000, 0x0F800000, 0x0F000000,
	0x0E800000, 0x0E000000, 0x0D800000, 0x0D000000, 0x0C800000, 0x0C000000, 0x0B800000, 0x0B000000, 0x0A800000, 0x0A000000, 0x09800000, 0x09000000, 0x08800000, 0x08000000, 0x07800000, 0x07000000,
	0x06800000, 0x06000000, 0x05800000, 0x05000000, 0x04800000, 0x04000000, 0x03800000, 0x03000000, 0x02800000, 0x02000000, 0x01800000, 0x01000000, 0x00800000, 0x00000000, 0x00000000, 0x00000000
};

const u32 spu_frsqest_fraction_lut[64] =
{
	0x350160, 0x34E954, 0x2F993D, 0x2F993D, 0x2AA523, 0x2AA523, 0x26190D, 0x26190D, 0x21E4F9, 0x21E4F9, 0x1E00E9, 0x1E00E9, 0x1A5CD9, 0x1A5CD9, 0x16F8CB, 0x16F8CB,
	0x13CCC0, 0x13CCC0, 0x10CCB3, 0x10CCB3, 0x0E00AA, 0x0E00AA, 0x0B58A1, 0x0B58A1, 0x08D498, 0x08D498, 0x067491, 0x067491, 0x043089, 0x043089, 0x020C83, 0x020C83,
	0x7FFDF4, 0x7FD1DE, 0x7859C8, 0x783DBA, 0x71559C, 0x71559C, 0x6AE57C, 0x6AE57C, 0x64F561, 0x64F561, 0x5F7149, 0x5F7149, 0x5A4D33, 0x5A4D33, 0x55811F, 0x55811F,
	0x51050F, 0x51050F, 0x4CC8FE, 0x4CC8FE, 0x48D0F0, 0x48D0F0, 0x4510E4, 0x4510E4, 0x4180D7, 0x4180D7, 0x3E24CC, 0x3E24CC, 0x3AF4C3, 0x3AF4C3, 0x37E8BA, 0x37E8BA
};

const u32 spu_frsqest_exponent_lut[256] =
{
	0x7F800000, 0x5E800000, 0x5E800000, 0x5E000000, 0x5E000000, 0x5D800000, 0x5D800000, 0x5D000000, 0x5D000000, 0x5C800000, 0x5C800000, 0x5C000000, 0x5C000000, 0x5B800000, 0x5B800000, 0x5B000000,
	0x5B000000, 0x5A800000, 0x5A800000, 0x5A000000, 0x5A000000, 0x59800000, 0x59800000, 0x59000000, 0x59000000, 0x58800000, 0x58800000, 0x58000000, 0x58000000, 0x57800000, 0x57800000, 0x57000000,
	0x57000000, 0x56800000, 0x56800000, 0x56000000, 0x56000000, 0x55800000, 0x55800000, 0x55000000, 0x55000000, 0x54800000, 0x54800000, 0x54000000, 0x54000000, 0x53800000, 0x53800000, 0x53000000,
	0x53000000, 0x52800000, 0x52800000, 0x52000000, 0x52000000, 0x51800000, 0x51800000, 0x51000000, 0x51000000, 0x50800000, 0x50800000, 0x50000000, 0x50000000, 0x4F800000, 0x4F800000, 0x4F000000,
	0x4F000000, 0x4E800000, 0x4E800000, 0x4E000000, 0x4E000000, 0x4D800000, 0x4D800000, 0x4D000000, 0x4D000000, 0x4C800000, 0x4C800000, 0x4C000000, 0x4C000000, 0x4B800000, 0x4B800000, 0x4B000000,
	0x4B000000, 0x4A800000, 0x4A800000, 0x4A000000, 0x4A000000, 0x49800000, 0x49800000, 0x49000000, 0x49000000, 0x48800000, 0x48800000, 0x48000000, 0x48000000, 0x47800000, 0x47800000, 0x47000000,
	0x47000000, 0x46800000, 0x46800000, 0x46000000, 0x46000000, 0x45800000, 0x45800000, 0x45000000, 0x45000000, 0x44800000, 0x44800000, 0x44000000, 0x44000000, 0x43800000, 0x43800000, 0x43000000,
	0x43000000, 0x42800000, 0x42800000, 0x42000000, 0x42000000, 0x41800000, 0x41800000, 0x41000000, 0x41000000, 0x40800000, 0x40800000, 0x40000000, 0x40000000, 0x3F800000, 0x3F800000, 0x3F000000,
	0x3F000000, 0x3E800000, 0x3E800000, 0x3E000000, 0x3E000000, 0x3D800000, 0x3D800000, 0x3D000000, 0x3D000000, 0x3C800000, 0x3C800000, 0x3C000000, 0x3C000000, 0x3B800000, 0x3B800000, 0x3B000000,
	0x3B000000, 0x3A800000, 0x3A800000, 0x3A000000, 0x3A000000, 0x39800000, 0x39800000, 0x39000000, 0x39000000, 0x38800000, 0x38800000, 0x38000000, 0x38000000, 0x37800000, 0x37800000, 0x37000000,
	0x37000000, 0x36800000, 0x36800000, 0x36000000, 0x36000000, 0x35800000, 0x35800000, 0x35000000, 0x35000000, 0x34800000, 0x34800000, 0x34000000, 0x34000000, 0x33800000, 0x33800000, 0x33000000,
	0x33000000, 0x32800000, 0x32800000, 0x32000000, 0x32000000, 0x31800000, 0x31800000, 0x31000000, 0x31000000, 0x30800000, 0x30800000, 0x30000000, 0x30000000, 0x2F800000, 0x2F800000, 0x2F000000,
	0x2F000000, 0x2E800000, 0x2E800000, 0x2E000000, 0x2E000000, 0x2D800000, 0x2D800000, 0x2D000000, 0x2D000000, 0x2C800000, 0x2C800000, 0x2C000000, 0x2C000000, 0x2B800000, 0x2B800000, 0x2B000000,
	0x2B000000, 0x2A800000, 0x2A800000, 0x2A000000, 0x2A000000, 0x29800000, 0x29800000, 0x29000000, 0x29000000, 0x28800000, 0x28800000, 0x28000000, 0x28000000, 0x27800000, 0x27800000, 0x27000000,
	0x27000000, 0x26800000, 0x26800000, 0x26000000, 0x26000000, 0x25800000, 0x25800000, 0x25000000, 0x25000000, 0x24800000, 0x24800000, 0x24000000, 0x24000000, 0x23800000, 0x23800000, 0x23000000,
	0x23000000, 0x22800000, 0x22800000, 0x22000000, 0x22000000, 0x21800000, 0x21800000, 0x21000000, 0x21000000, 0x20800000, 0x20800000, 0x20000000, 0x20000000, 0x1F800000, 0x1F800000, 0x1F000000
};

using spu_rdata_t = decltype(spu_thread::rdata);

template <>
void fmt_class_string<mfc_atomic_status>::format(std::string& out, u64 arg)
{
	format_enum(out, arg, [](mfc_atomic_status arg)
	{
		switch (arg)
		{
		case MFC_PUTLLC_SUCCESS: return "PUTLLC";
		case MFC_PUTLLC_FAILURE: return "PUTLLC-FAIL";
		case MFC_PUTLLUC_SUCCESS: return "PUTLLUC";
		case MFC_GETLLAR_SUCCESS: return "GETLLAR";
		}

		return unknown;
	});
}

template <>
void fmt_class_string<mfc_tag_update>::format(std::string& out, u64 arg)
{
	format_enum(out, arg, [](mfc_tag_update arg)
	{
		switch (arg)
		{
		case MFC_TAG_UPDATE_IMMEDIATE: return "empty";
		case MFC_TAG_UPDATE_ANY: return "ANY";
		case MFC_TAG_UPDATE_ALL: return "ALL";
		}

		return unknown;
	});
}

template <>
void fmt_class_string<spu_type>::format(std::string& out, u64 arg)
{
	format_enum(out, arg, [](spu_type arg)
	{
		switch (arg)
		{
		case spu_type::threaded: return "Threaded";
		case spu_type::raw: return "Raw";
		case spu_type::isolated: return "Isolated";
		}

		return unknown;
	});
}

template <>
void fmt_class_string<spu_block_hash>::format(std::string& out, u64 arg)
{
	fmt::append(out, "%s", fmt::base57(be_t<u64>{arg}));

	// Print only 7 hash characters out of 11 (which covers roughly 48 bits)
	out.resize(out.size() - 4);

	// Print chunk address from lowest 16 bits
	fmt::append(out, "-0x%05x", (arg & 0xffff) * 4);
}

enum class spu_block_hash_short : u64{};

template <>
void fmt_class_string<spu_block_hash_short>::format(std::string& out, u64 arg)
{
	fmt::append(out, "%s", fmt::base57(be_t<u64>{arg}));

	// Print only 7 hash characters out of 11 (which covers roughly 48 bits)
	out.resize(out.size() - 4);
}

// Verify AVX availability for TSX transactions
static const bool s_tsx_avx = utils::has_avx();

// Threshold for when rep mosvb is expected to outperform simd copies
// The threshold will be 0xFFFFFFFF when the performance of rep movsb is expected to be bad
static const u32 s_rep_movsb_threshold = utils::get_rep_movsb_threshold();

#if defined(_M_X64)
extern "C" void __movsb(uchar*, const uchar*, size_t);
#elif defined(ARCH_X64)
static FORCE_INLINE void __movsb(unsigned char * Dst, const unsigned char * Src, size_t Size)
{
	__asm__ __volatile__
	(
		"rep; movsb" :
		[Dst] "=D" (Dst), [Src] "=S" (Src), [Size] "=c" (Size) :
		"[Dst]" (Dst), "[Src]" (Src), "[Size]" (Size)
	);
}
#else
#define s_rep_movsb_threshold umax
#define __movsb std::memcpy
#endif

#if defined(ARCH_X64)
static FORCE_INLINE bool cmp_rdata_avx(const __m256i* lhs, const __m256i* rhs)
{
#if defined(_MSC_VER) || defined(__AVX__)
	// Interleave 2 cache line accesses (optimization)
	const __m256 x0 = _mm256_xor_ps(_mm256_castsi256_ps(_mm256_loadu_si256(lhs + 0)), _mm256_castsi256_ps(_mm256_loadu_si256(rhs + 0)));
	const __m256 x2 = _mm256_xor_ps(_mm256_castsi256_ps(_mm256_loadu_si256(lhs + 2)), _mm256_castsi256_ps(_mm256_loadu_si256(rhs + 2)));
	const __m256 x1 = _mm256_xor_ps(_mm256_castsi256_ps(_mm256_loadu_si256(lhs + 1)), _mm256_castsi256_ps(_mm256_loadu_si256(rhs + 1)));
	const __m256 x3 = _mm256_xor_ps(_mm256_castsi256_ps(_mm256_loadu_si256(lhs + 3)), _mm256_castsi256_ps(_mm256_loadu_si256(rhs + 3)));
	const __m256 c0 = _mm256_or_ps(x0, x1);
	const __m256 c1 = _mm256_or_ps(x2, x3);
	const __m256 c2 = _mm256_or_ps(c0, c1);
	return _mm256_testz_si256(_mm256_castps_si256(c2), _mm256_castps_si256(c2)) != 0;
#else
	bool result = 0;
	__asm__(
		"vmovups 0*32(%[lhs]), %%ymm0;" // load
		"vmovups 2*32(%[lhs]), %%ymm2;"
		"vmovups 1*32(%[lhs]), %%ymm1;"
		"vmovups 3*32(%[lhs]), %%ymm3;"
		"vxorps 0*32(%[rhs]), %%ymm0, %%ymm0;" // compare
		"vxorps 2*32(%[rhs]), %%ymm2, %%ymm2;"
		"vxorps 1*32(%[rhs]), %%ymm1, %%ymm1;"
		"vxorps 3*32(%[rhs]), %%ymm3, %%ymm3;"
		"vorps %%ymm0, %%ymm1, %%ymm0;" // merge
		"vorps %%ymm2, %%ymm3, %%ymm2;"
		"vorps %%ymm0, %%ymm2, %%ymm0;"
		"vptest %%ymm0, %%ymm0;" // test
		"vzeroupper"
		: "=@ccz" (result)
		: [lhs] "r" (lhs)
		, [rhs] "r" (rhs)
		: "cc" // Clobber flags
		, "xmm0" // Clobber registers ymm0-ymm3 (see mov_rdata_avx)
		, "xmm1"
		, "xmm2"
		, "xmm3"
	);
	return result;
#endif
}
#endif

// Insane idea to accelerate comparisons on Neon with a fixed length
// Common ARM chips like the a78 and a715 can Perform 3 128b loads/clock
// But only execute 2 128b instructions on the ALU per clock
// To consume data any faster, we need to use ALU instructions that take 3 inputs
// Idea: compare data, filling each lane with either -1 or 0
// Then multiply each pair of comparisons together, resulting in 1 if both pairs were -1
// Accummulate those results, and compare the accumulated value to the expected count
// Benchmarks showed this to be faster even on arm machines that aren't capable of more loads than ALU operations
// Tested on Tensor G1, Snapdragon 8 gen 2, and the Snapdragon 8 Elite gen 5
#if defined(ARCH_ARM64)
static FORCE_INLINE int16x8_t cmp16_pair_accum_arm64(
	int16x8_t acc, const v128& lhs0, const v128& rhs0, const v128& lhs1, const v128& rhs1)
{
	const int16x8_t eq0 = vreinterpretq_s16_u16(vceqq_u16(static_cast<uint16x8_t>(lhs0), static_cast<uint16x8_t>(rhs0)));
	const int16x8_t eq1 = vreinterpretq_s16_u16(vceqq_u16(static_cast<uint16x8_t>(lhs1), static_cast<uint16x8_t>(rhs1)));
	return vmlaq_s16(acc, eq0, eq1);
}

#endif

#ifdef _MSC_VER
__forceinline
#endif
extern bool cmp_rdata(const spu_rdata_t& _lhs, const spu_rdata_t& _rhs)
{
#if defined(ARCH_X64)
#ifndef __AVX__
	if (s_tsx_avx) [[likely]]
#endif
	{
		return cmp_rdata_avx(reinterpret_cast<const __m256i*>(_lhs), reinterpret_cast<const __m256i*>(_rhs));
	}
#endif

	const auto lhs = reinterpret_cast<const v128*>(_lhs);
	const auto rhs = reinterpret_cast<const v128*>(_rhs);
#if defined(ARCH_ARM64)
	int16x8_t hits = vdupq_n_s16(0);
	hits = cmp16_pair_accum_arm64(hits, lhs[0], rhs[0], lhs[1], rhs[1]);
	hits = cmp16_pair_accum_arm64(hits, lhs[2], rhs[2], lhs[3], rhs[3]);
	hits = cmp16_pair_accum_arm64(hits, lhs[4], rhs[4], lhs[5], rhs[5]);
	hits = cmp16_pair_accum_arm64(hits, lhs[6], rhs[6], lhs[7], rhs[7]);

	return vaddvq_s16(hits) == 32;
#else
	const v128 a = (lhs[0] ^ rhs[0]) | (lhs[1] ^ rhs[1]);
	const v128 c = (lhs[4] ^ rhs[4]) | (lhs[5] ^ rhs[5]);
	const v128 b = (lhs[2] ^ rhs[2]) | (lhs[3] ^ rhs[3]);
	const v128 d = (lhs[6] ^ rhs[6]) | (lhs[7] ^ rhs[7]);
	const v128 r = (a | b) | (c | d);
	return gv_testz(r);
#endif
}

#if defined(ARCH_X64)
static FORCE_INLINE void mov_rdata_avx(__m256i* dst, const __m256i* src)
{
#ifdef _MSC_VER
	_mm256_storeu_si256(dst + 0, _mm256_loadu_si256(src + 0));
	_mm256_storeu_si256(dst + 2, _mm256_loadu_si256(src + 2));
	_mm256_storeu_si256(dst + 1, _mm256_loadu_si256(src + 1));
	_mm256_storeu_si256(dst + 3, _mm256_loadu_si256(src + 3));
#else
	__asm__(
		"vmovdqu 0*32(%[src]), %%ymm0;" // load
		"vmovdqu %%ymm0, 0*32(%[dst]);" // store
		"vmovdqu 2*32(%[src]), %%ymm0;"
		"vmovdqu %%ymm0, 2*32(%[dst]);"
		"vmovdqu 1*32(%[src]), %%ymm0;"
		"vmovdqu %%ymm0, 1*32(%[dst]);"
		"vmovdqu 3*32(%[src]), %%ymm0;"
		"vmovdqu %%ymm0, 3*32(%[dst]);"
#ifndef __AVX__
		"vzeroupper" // Don't need in AVX mode (should be emitted automatically)
#endif
		:
		: [src] "r" (src)
		, [dst] "r" (dst)
#ifdef __AVX__
		: "ymm0" // Clobber ymm0 register (acknowledge its modification)
#else
		: "xmm0" // ymm0 is "unknown" if not compiled in AVX mode, so clobber xmm0 only
#endif
	);
#endif
}
#endif

// Check if only a single 16-bytes block has changed
// Returning its position, or -1 if that is not the situation
static inline usz scan16_rdata(const decltype(spu_thread::rdata)& _lhs, const decltype(spu_thread::rdata)& _rhs)
{
	const auto lhs = reinterpret_cast<const v128*>(_lhs);
	const auto rhs = reinterpret_cast<const v128*>(_rhs);

	u32 mask = 0;

	for (usz i = 0; i < 8; i += 4)
	{
		const u32 a = (lhs[i + 0] != rhs[i + 0]) ? 1 : 0;
		const u32 b = (lhs[i + 1] != rhs[i + 1]) ? 1 : 0;
		const u32 c = (lhs[i + 2] != rhs[i + 2]) ? 1 : 0;
		const u32 d = (lhs[i + 3] != rhs[i + 3]) ? 1 : 0;

		mask |= ((a << 0) + (b << 1) + (c << 2) + (d << 3)) << i;
	}

	if (mask && (mask & (mask - 1)) == 0)
	{
		return std::countr_zero(mask);
	}

	return umax;
}

#ifdef _MSC_VER
__forceinline
#endif
extern void mov_rdata(spu_rdata_t& _dst, const spu_rdata_t& _src)
{
#if defined(ARCH_X64)
#ifndef __AVX__
	if (s_tsx_avx) [[likely]]
#endif
	{
		mov_rdata_avx(reinterpret_cast<__m256i*>(_dst), reinterpret_cast<const __m256i*>(_src));
		return;
	}

	{
		const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_src + 0));
		const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_src + 16));
		const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_src + 32));
		const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_src + 48));
		_mm_storeu_si128(reinterpret_cast<__m128i*>(_dst + 0), v0);
		_mm_storeu_si128(reinterpret_cast<__m128i*>(_dst + 16), v1);
		_mm_storeu_si128(reinterpret_cast<__m128i*>(_dst + 32), v2);
		_mm_storeu_si128(reinterpret_cast<__m128i*>(_dst + 48), v3);
	}

	const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_src + 64));
	const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_src + 80));
	const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_src + 96));
	const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_src + 112));
	_mm_storeu_si128(reinterpret_cast<__m128i*>(_dst + 64), v0);
	_mm_storeu_si128(reinterpret_cast<__m128i*>(_dst + 80), v1);
	_mm_storeu_si128(reinterpret_cast<__m128i*>(_dst + 96), v2);
	_mm_storeu_si128(reinterpret_cast<__m128i*>(_dst + 112), v3);
#else
	std::memcpy(_dst, _src, 128);
#endif
}

#ifdef _MSC_VER
__forceinline
#endif
extern u32 compute_rdata_hash32(const spu_rdata_t& _src)
{
	const auto rhs = reinterpret_cast<const v128*>(_src);
	const v128 a = gv_add32(rhs[0], rhs[1]);
	const v128 c = gv_add32(rhs[4], rhs[5]);
	const v128 b = gv_add32(rhs[2], rhs[3]);
	const v128 d = gv_add32(rhs[6], rhs[7]);
	const v128 r = gv_add32(gv_add32(a, b), gv_add32(c, d));
	const v128 r1 = gv_add32(r, gv_shuffle32<1, 0, 3, 2>(r));
	return r1._u32[0] + r1._u32[2];
}

#if defined(ARCH_X64)
static FORCE_INLINE void mov_rdata_nt_avx(__m256i* dst, const __m256i* src)
{
#ifdef _MSC_VER
	_mm256_stream_si256(dst + 0, _mm256_load_si256(src + 0));
	_mm256_stream_si256(dst + 2, _mm256_load_si256(src + 2));
	_mm256_stream_si256(dst + 1, _mm256_load_si256(src + 1));
	_mm256_stream_si256(dst + 3, _mm256_load_si256(src + 3));
#else
	__asm__(
		"vmovdqa 0*32(%[src]), %%ymm0;" // load
		"vmovntdq %%ymm0, 0*32(%[dst]);" // store
		"vmovdqa 2*32(%[src]), %%ymm0;"
		"vmovntdq %%ymm0, 2*32(%[dst]);"
		"vmovdqa 1*32(%[src]), %%ymm0;"
		"vmovntdq %%ymm0, 1*32(%[dst]);"
		"vmovdqa 3*32(%[src]), %%ymm0;"
		"vmovntdq %%ymm0, 3*32(%[dst]);"
#ifndef __AVX__
		"vzeroupper" // Don't need in AVX mode (should be emitted automatically)
#endif
		:
		: [src] "r" (src)
		, [dst] "r" (dst)
#ifdef __AVX__
		: "ymm0" // Clobber ymm0 register (acknowledge its modification)
#else
		: "xmm0" // ymm0 is "unknown" if not compiled in AVX mode, so clobber xmm0 only
#endif
	);
#endif
}
#endif

extern void mov_rdata_nt(spu_rdata_t& _dst, const spu_rdata_t& _src)
{
#if defined(ARCH_X64)
#ifndef __AVX__
	if (s_tsx_avx) [[likely]]
#endif
	{
		mov_rdata_nt_avx(reinterpret_cast<__m256i*>(_dst), reinterpret_cast<const __m256i*>(_src));
		return;
	}

	{
		const __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(_src + 0));
		const __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(_src + 16));
		const __m128i v2 = _mm_load_si128(reinterpret_cast<const __m128i*>(_src + 32));
		const __m128i v3 = _mm_load_si128(reinterpret_cast<const __m128i*>(_src + 48));
		_mm_stream_si128(reinterpret_cast<__m128i*>(_dst + 0), v0);
		_mm_stream_si128(reinterpret_cast<__m128i*>(_dst + 16), v1);
		_mm_stream_si128(reinterpret_cast<__m128i*>(_dst + 32), v2);
		_mm_stream_si128(reinterpret_cast<__m128i*>(_dst + 48), v3);
	}

	const __m128i v0 = _mm_load_si128(reinterpret_cast<const __m128i*>(_src + 64));
	const __m128i v1 = _mm_load_si128(reinterpret_cast<const __m128i*>(_src + 80));
	const __m128i v2 = _mm_load_si128(reinterpret_cast<const __m128i*>(_src + 96));
	const __m128i v3 = _mm_load_si128(reinterpret_cast<const __m128i*>(_src + 112));
	_mm_stream_si128(reinterpret_cast<__m128i*>(_dst + 64), v0);
	_mm_stream_si128(reinterpret_cast<__m128i*>(_dst + 80), v1);
	_mm_stream_si128(reinterpret_cast<__m128i*>(_dst + 96), v2);
	_mm_stream_si128(reinterpret_cast<__m128i*>(_dst + 112), v3);
#else
	std::memcpy(_dst, _src, 128);
#endif
}

#if defined(_MSC_VER)
#define mwaitx_func
#define waitpkg_func
#else
#define mwaitx_func __attribute__((__target__("mwaitx")))
#define waitpkg_func __attribute__((__target__("waitpkg")))
#endif

#if defined(ARCH_X64)
// Waits for a number of TSC clock cycles in power optimized state
// Cstate is represented in bits [7:4]+1 cstate. So C0 requires bits [7:4] to be set to 0xf, C1 requires bits [7:4] to be set to 0.
template <typename T, typename... Args>
mwaitx_func static void __mwaitx(u32 cycles, u32 cstate, const void* cline, const Args&... args)
{
	constexpr u32 timer_enable = 0x2;

	// monitorx will wake if the cache line is written to, use it for reservations which fits it almost perfectly
	_mm_monitorx(const_cast<void*>(cline), 0, 0);

	// Use static function to force inline
	if (T::needs_wait(args...))
	{
		_mm_mwaitx(timer_enable, cstate, cycles);
	}
}

// First bit indicates cstate, 0x0 for C.02 state (lower power) or 0x1 for C.01 state (higher power)
waitpkg_func static void __tpause(u32 cycles, u32 cstate)
{
	const u64 tsc = utils::get_tsc() + cycles;
	_tpause(cstate, tsc);
}
#endif

namespace vm
{
	std::array<atomic_t<reservation_waiter_t, 128>, 1024> g_resrv_waiters_count{};

	// vanillad1 (X549.2, SPUOUT = SP70): the TSC of the last notification of each waiter variable (written by
	// reservation_notifier_notify only while SP70 is on), so an SPU's OS wait can tell how late it ran after the change
	u64 g_vd1_notify_tsc[1024]{};
}

void do_cell_atomic_128_store(u32 addr, const void* to_write);

extern thread_local u64 g_tls_fault_spu;

const extern spu_decoder<spu_itype> g_spu_itype;
const extern spu_decoder<spu_iflag> g_spu_iflag;

namespace vm
{
	extern atomic_t<u64, 128> g_range_lock_set[64];

	// Defined here for performance reasons
	writer_lock::~writer_lock() noexcept
	{
		if (range_lock)
		{
			g_range_lock_bits[1] &= ~(1ull << (range_lock - g_range_lock_set));
			range_lock->release(0);
			return;
		}

		g_range_lock_bits[1].release(0);
	}
}

namespace spu
{
	namespace scheduler
	{
		std::array<atomic_t<u8>, 65536> atomic_instruction_table = {};
		constexpr u32 native_jiffy_duration_us = 1500; //About 1ms resolution with a half offset

		void acquire_pc_address(spu_thread& spu, u32 pc, u32 timeout_ms, u32 max_concurrent_instructions)
		{
			const u32 pc_offset = pc >> 2;

			if (atomic_instruction_table[pc_offset].observe() >= max_concurrent_instructions)
			{
				spu.state += cpu_flag::wait + cpu_flag::temp;

				if (timeout_ms > 0)
				{
					const u64 timeout = timeout_ms * 1000u; //convert to microseconds
					const u64 start = get_system_time();
					auto remaining = timeout;

					while (atomic_instruction_table[pc_offset].observe() >= max_concurrent_instructions)
					{
						if (remaining >= native_jiffy_duration_us)
							std::this_thread::sleep_for(1ms);
						else
							std::this_thread::yield();

						const auto now = get_system_time();
						const auto elapsed = now - start;

						if (elapsed > timeout) break;
						remaining = timeout - elapsed;
					}
				}
				else
				{
					//Slight pause if function is overburdened
					const auto count = atomic_instruction_table[pc_offset].observe() * 100ull;
					busy_wait(count);
				}

				ensure(!spu.check_state());
			}

			atomic_instruction_table[pc_offset]++;
		}

		void release_pc_address(u32 pc)
		{
			const u32 pc_offset = pc >> 2;

			atomic_instruction_table[pc_offset]--;
		}

		struct concurrent_execution_watchdog
		{
			u32 pc = 0;
			bool active = false;

			concurrent_execution_watchdog(spu_thread& spu)
				:pc(spu.pc)
			{
				if (const u32 max_concurrent_instructions = g_cfg.core.preferred_spu_threads)
				{
					acquire_pc_address(spu, pc, g_cfg.core.spu_delay_penalty, max_concurrent_instructions);
					active = true;
				}
			}

			~concurrent_execution_watchdog()
			{
				if (active)
					release_pc_address(pc);
			}
		};
	}
}

std::array<u32, 2> op_branch_targets(u32 pc, spu_opcode_t op)
{
	std::array<u32, 2> res{spu_branch_target(pc + 4), umax};

	switch (const auto type = g_spu_itype.decode(op.opcode))
	{
	case spu_itype::BR:
	case spu_itype::BRA:
	case spu_itype::BRNZ:
	case spu_itype::BRZ:
	case spu_itype::BRHNZ:
	case spu_itype::BRHZ:
	case spu_itype::BRSL:
	case spu_itype::BRASL:
	{
		const int index = (type == spu_itype::BR || type == spu_itype::BRA || type == spu_itype::BRSL || type == spu_itype::BRASL ? 0 : 1);
		res[index] = (spu_branch_target(type == spu_itype::BRASL || type == spu_itype::BRA ? 0 : pc, op.i16));

		if (res[0] == res[1])
		{
			res[1] = umax;
		}

		break;
	}
	case spu_itype::IRET:
	case spu_itype::BI:
	case spu_itype::BISLED:
	case spu_itype::BISL:
	case spu_itype::BIZ:
	case spu_itype::BINZ:
	case spu_itype::BIHZ:
	case spu_itype::BIHNZ: // TODO (detect constant address branches, such as for interrupts enable/disable pattern)

	case spu_itype::UNK:
	{
		res[0] = umax;
		break;
	}
	default: break;
	}

	return res;
}

std::tuple<u32, std::array<u32, 3>, u32> op_register_targets(u32 /*pc*/, spu_opcode_t op)
{
	std::tuple<u32, std::array<u32, 3>, u32> result{u32{umax}, std::array<u32, 3>{128, 128, 128}, op.opcode};

	const auto type = g_spu_itype.decode(op.opcode);

	if (type & spu_itype::zregmod)
	{
		std::get<2>(result) = 0;
		return result;
	}

	std::get<0>(result) = type & spu_itype::_quadrop ? op.rt4 : op.rt;

	spu_opcode_t op_masked = op;

	if (type & spu_itype::_quadrop)
	{
		op_masked.rt4 = 0;
	}
	else
	{
		op_masked.rt = 0;
	}

	std::get<2>(result) = op_masked.opcode;

	if (auto iflags = g_spu_iflag.decode(op.opcode))
	{
		if (+iflags & +spu_iflag::use_ra)
		{
			std::get<1>(result)[0] = op.ra;
		}

		if (+iflags & +spu_iflag::use_rb)
		{
			std::get<1>(result)[1] = op.rb;
		}

		if (+iflags & +spu_iflag::use_rc)
		{
			std::get<1>(result)[2] = op.rc;
		}
	}

	return result;
}

void spu_int_ctrl_t::set(u64 ints)
{
	// leave only enabled interrupts
	ints &= mask;

	// notify if at least 1 bit was set
	if (ints && ~stat.fetch_or(ints) & ints)
	{
		std::shared_lock rlock(id_manager::g_mutex);

		if (lv2_obj::check(tag))
		{
			if (auto handler = tag->handler; lv2_obj::check(handler))
			{
				rlock.unlock();
				thread_ctrl::notify(*handler->thread);
			}
		}
	}
}

const spu_imm_table_t g_spu_imm;

spu_imm_table_t::scale_table_t::scale_table_t()
{
	for (s32 i = -155; i < 174; i++)
	{
		m_data[i + 155] = v128::fromf32p(static_cast<float>(std::exp2(i)));
	}
}

spu_imm_table_t::spu_imm_table_t()
{
	for (u32 i = 0; i < std::size(sldq_pshufb); i++)
	{
		for (u32 j = 0; j < 16; j++)
		{
			sldq_pshufb[i]._u8[j] = static_cast<u8>(j - i);
		}
	}

	for (u32 i = 0; i < std::size(srdq_pshufb); i++)
	{
		const u32 im = (0u - i) & 0x1f;

		for (u32 j = 0; j < 16; j++)
		{
			srdq_pshufb[i]._u8[j] = (j + im > 15) ? 0xff : static_cast<u8>(j + im);
		}
	}

	for (u32 i = 0; i < std::size(rldq_pshufb); i++)
	{
		for (u32 j = 0; j < 16; j++)
		{
			rldq_pshufb[i]._u8[j] = static_cast<u8>((j - i) & 0xf);
		}
	}
}

void spu_thread::dump_regs(std::string& ret, std::any& /*custom_data*/) const
{
	const system_state emu_state = Emu.GetStatus(false);
	const bool is_stopped_or_frozen = state & cpu_flag::exit || emu_state == system_state::frozen || emu_state <= system_state::stopping;
	const spu_debugger_mode mode = debugger_mode.load();

	const bool floats_only = !is_stopped_or_frozen && mode == spu_debugger_mode::is_float;
	const bool is_decimal = !is_stopped_or_frozen && mode == spu_debugger_mode::is_decimal;

	SPUDisAsm dis_asm(cpu_disasm_mode::normal, ls);

	std::vector<v128> gpr_saved(128);
	be_t<u32> rdata_saved[32]{};
	be_t<u32> lsa_saved[32]{};
	spu_mfc_cmd mfc_regs_saved{};
	u32 saved_pc = umax;
	const u8* lsa_state_ptr = nullptr;

	// Load PC, GPRs and reservation data atomically
	// We may not load the entire context atomically, but there is importance their state being intact for debugging
	do
	{
		saved_pc = pc;

		// Account for list transfer: record EAL instead
		mfc_regs_saved = ch_mfc_cmd;
		lsa_state_ptr = _ptr<const u8>(mfc_regs_saved.eal < SPU_LS_SIZE && mfc_regs_saved.eal % 8 == 0 ? mfc_regs_saved.eal : mfc_regs_saved.lsa);

		std::memcpy(gpr_saved.data(), gpr.data(), sizeof(v128) * gpr.size());
		std::memcpy(rdata_saved, rdata, sizeof(rdata));
		std::memcpy(lsa_saved, lsa_state_ptr, std::min<usz>(128, SPU_LS_SIZE - (lsa_state_ptr - _ptr<u8>(0))));
		atomic_fence_acquire();
	}
	while (saved_pc != pc || std::memcmp(rdata_saved, rdata, sizeof(rdata)) != 0 || std::memcmp(gpr_saved.data(), gpr.data(), sizeof(v128) * gpr.size()) != 0
		|| std::memcmp(&mfc_regs_saved, &ch_mfc_cmd, sizeof(mfc_regs_saved)) != 0 || std::memcmp(lsa_saved, lsa_state_ptr, std::min<usz>(128, SPU_LS_SIZE - (lsa_state_ptr - _ptr<u8>(0)))) != 0);

	for (u32 i = 0; i < 128; i++, ret += '\n')
	{
		const auto r = gpr_saved[i];

		auto [is_const, const_value] = dis_asm.try_get_const_value(i, saved_pc & ~3);

		if (const_value != r)
		{
			// Expectation of predictable code path has not been met (such as a branch directly to the instruction)
			is_const = false;
		}

		fmt::append(ret, "%s%s ", spu_reg_name[i], is_const ? "©" : ":");

		if (auto [size, dst, src] = SPUDisAsm::try_get_insert_mask_info(r); size)
		{
			// Special: insertion masks

			const std::string_view type =
				size == 1 ? "byte" :
				size == 2 ? "half" :
				size == 4 ? "word" :
				size == 8 ? "dword" : "error";

			if ((size >= 4u && !src) || (size == 2u && src == 1u) || (size == 1u && src == 3u))
			{
				fmt::append(ret, "insert -> %s[%u]", type, dst);
				continue;
			}
		}

		auto to_f64 = [](u32 bits)
		{
			const u32 abs = bits & 0x7fff'ffff;
			constexpr u32 scale = (1 << 23);
			return std::copysign(abs < scale ? 0 : std::ldexp((scale + (abs % scale)) / f64{scale}, static_cast<int>(abs >> 23) - 127), bits >> 31 ? -1 : 1);
		};

		const double array[]{to_f64(r.u32r[0]), to_f64(r.u32r[1]), to_f64(r.u32r[2]), to_f64(r.u32r[3])};

		const u32 i3 = r._u32[3];
		const bool is_packed = v128::from32p(i3) == r;

		if (floats_only)
		{
			fmt::append(ret, "%g, %g, %g, %g", array[0], array[1], array[2], array[3]);
			continue;
		}

		if (is_packed)
		{
			bool printed_error = false;

			if (i3 >> 31)
			{
				const usz old_size = ret.size();

				fmt::append(ret, "%s (0x%x)", CellError{i3}, i3);

				// Test if failed to format (appended " 0x8".. in such case)
				if (ret[old_size] == '0')
				{
					// Failed
					ret.resize(old_size);
				}
				else
				{
					printed_error = true;
				}
			}

			if (!printed_error)
			{
				// Shortand formatting
				if (is_decimal)
				{
					fmt::append(ret, "%-11d", i3);
				}
				else
				{
					fmt::append(ret, "%08x", i3);
				}
			}
		}
		else
		{
			if (is_decimal)
			{
				fmt::append(ret, "%-11d %-11d %-11d %-11d", r.u32r[0], r.u32r[1], r.u32r[2], r.u32r[3]);
			}
			else
			{
				fmt::append(ret, "%08x %08x %08x %08x", r.u32r[0], r.u32r[1], r.u32r[2], r.u32r[3]);
			}
		}

		if (i3 >= 0x80 && is_exec_code(i3, { ls, SPU_LS_SIZE }))
		{
			dis_asm.disasm(i3);
			fmt::append(ret, " -> %s", dis_asm.last_opcode);
		}

		if (std::any_of(std::begin(array), std::end(array), [](f64 v){ return v != 0; }))
		{
			if (is_packed)
			{
				fmt::append(ret, " (%g)", array[0]);
			}
			else
			{
				fmt::append(ret, " (%g, %g, %g, %g)", array[0], array[1], array[2], array[3]);
			}
		}
	}

	const auto events = ch_events.load();

	fmt::append(ret, "\nEvent Stat: 0x%x\n", events.events);
	fmt::append(ret, "Event Mask: 0x%x\n", events.mask);
	fmt::append(ret, "Event Count: %u\n", events.count);
	fmt::append(ret, "SRR0: 0x%05x\n", srr0);
	fmt::append(ret, "Stall Stat: %s\n", ch_stall_stat);
	fmt::append(ret, "Stall Mask: 0x%x\n", ch_stall_mask);
	fmt::append(ret, "Tag Stat: %s\n", ch_tag_stat);
	fmt::append(ret, "Tag Update: %s\n", mfc_tag_update{ch_tag_upd});
	fmt::append(ret, "Atomic Stat: %s\n", ch_atomic_stat); // TODO: use mfc_atomic_status formatting
	fmt::append(ret, "Interrupts: %s\n", interrupts_enabled ? "Enabled" : "Disabled");
	fmt::append(ret, "Inbound Mailbox: %s\n", ch_in_mbox);
	fmt::append(ret, "Out Mailbox: %s\n", ch_out_mbox);
	fmt::append(ret, "Out Interrupts Mailbox: %s\n", ch_out_intr_mbox);
	fmt::append(ret, "SNR config: 0x%llx\n", snr_config);
	fmt::append(ret, "SNR1: %s\n", ch_snr1);
	fmt::append(ret, "SNR2: %s\n", ch_snr2);
	fmt::append(ret, "Last WrDec: %-9d (0x%08x) (%s)\n", ch_dec_value, ch_dec_value, is_dec_frozen ? "suspend" : "running");

	if (get_type() != spu_type::threaded)
	{
		for (usz i = 0; i < int_ctrl.size(); i++)
		{
			fmt::append(ret, "Int Ctrl[%u]: stat=0x%x, mask=0x%x\n", i, +int_ctrl[i].stat, +int_ctrl[i].mask);
		}

		fmt::append(ret, "MFC Prxy Cmd: [%s written: %x]\n", mfc_prxy_cmd, mfc_prxy_write_state.all);
		fmt::append(ret, "MFC Prxy Mask: 0x%x\n", +mfc_prxy_mask);
	}

	const u32 addr = raddr;
	const u64 rtime0 = rtime;

	if (vm::check_addr(addr))
	{
		fmt::append(ret, "Reservation Addr: 0x%x\n", addr);
		fmt::append(ret, "Reservation Time: 0x%x\n", rtime0 & 0xff'ff'ff);
	}
	else if (addr)
	{
		fmt::append(ret, "Reservation Addr: 0x%x (unmapped)\n", addr);
		fmt::append(ret, "Reservation Time: 0x%x\n", rtime0 & 0xff'ff'ff);
	}
	else
	{
		fmt::append(ret, "Reservation Addr: N/A\n");
		fmt::append(ret, "Reservation Time: N/A\n");
	}

	fmt::append(ret, "Reservation Data:\n");

	for (usz i = 0; i < std::size(rdata_saved); i += 4)
	{
		fmt::append(ret, "[0x%02x] %08x %08x %08x %08x\n", i * sizeof(rdata_saved[0])
			, rdata_saved[i + 0], rdata_saved[i + 1], rdata_saved[i + 2], rdata_saved[i + 3]);
	}

	fmt::append(ret, "\nLSA Data:\n");

	for (usz i = 0; i < std::size(lsa_saved); i += 4)
	{
		fmt::append(ret, "[0x%02x] %08x %08x %08x %08x\n", i * sizeof(lsa_saved[0])
			, lsa_saved[i + 0], lsa_saved[i + 1], lsa_saved[i + 2], lsa_saved[i + 3]);
	}
}

std::string spu_thread::dump_callstack() const
{
	std::string ret;

	fmt::append(ret, "Call stack:\n=========\n0x%08x (0x0) called\n", pc);

	for (const auto& sp : dump_callstack_list())
	{
		// TODO: function addresses too
		fmt::append(ret, "> from 0x%08x (sp=0x%08x)\n", sp.first, sp.second);
	}

	return ret;
}

std::vector<std::pair<u32, u32>> spu_thread::dump_callstack_list() const
{
	std::vector<std::pair<u32, u32>> call_stack_list;

	bool first = true;

	const v128 gpr0 = gpr[0];
	const u32 _pc = pc;

	// Declare first 128-bytes as invalid for stack (common values such as 0 do not make sense here)
	for (u32 sp = gpr[1]._u32[3]; (sp & 0xF) == 0u && sp >= 0x80u && sp <= 0x3FFE0u; first = false)
	{
		v128 lr = _ref<v128>(sp + 16);

		auto is_invalid = [this](v128 v)
		{
			const u32 addr = v._u32[3] & 0x3FFFC;

			if (v != v128::from32r(addr))
			{
				// 1) Non-zero lower words are invalid (because BRSL-like instructions generate only zeroes)
				// 2) Bits normally masked out by indirect branches are considered invalid
				return true;
			}

			return !addr || !is_exec_code(addr, { ls, SPU_LS_SIZE });
		};

		if (first && lr._u32[3] != gpr0._u32[3] && !is_invalid(gpr0))
		{
			// Detect functions with no stack or before LR has been stored
			std::vector<bool> passed(_pc / 4);

			// Start with PC
			std::vector<u32> start_points{_pc};

			bool is_ok = false;
			bool all_failed = false;

			for (usz start = 0; !all_failed && start < start_points.size(); start++)
			{
				for (u32 i = start_points[start]; i < SPU_LS_SIZE;)
				{
					if (i / 4 >= passed.size())
					{
						passed.resize(i / 4 + 1);
					}
					else if (passed[i / 4])
					{
						// Already passed
						break;
					}

					passed[i / 4] = true;

					const spu_opcode_t op{_ref<u32>(i)};
					const auto type = g_spu_itype.decode(op.opcode);

					if (start == 0 && type == spu_itype::STQD && op.ra == 1u && op.rt == 0u)
					{
						// Saving LR to stack: this is indeed a new function (ok because LR has not been saved yet)
						is_ok = true;
						break;
					}

					if (type == spu_itype::LQD && op.rt == 0u)
					{
						// Loading LR from stack: this is not a leaf function
						all_failed = true;
						break;
					}

					if (type == spu_itype::UNK)
					{
						// Ignore for now
						break;
					}

					if ((type == spu_itype::BRSL || type == spu_itype::BRASL || type == spu_itype::BISL) && op.rt == 0u)
					{
						// Gave up on link before saving
						all_failed = true;
						break;
					}

					if (type & spu_itype::branch && type >= spu_itype::BI && op.ra == 0u)
					{
						// Returned
						is_ok = true;
						break;
					}

					const auto results = op_branch_targets(i, op);

					bool proceeded = false;
					for (usz res_i = 0; res_i < results.size(); res_i++)
					{
						const u32 route_pc = results[res_i];

						if (route_pc >= SPU_LS_SIZE)
						{
							continue;
						}

						if (route_pc / 4 >= passed.size())
						{
							passed.resize(route_pc / 4 + 1);
						}

						if (!passed[route_pc / 4])
						{
							if (proceeded)
							{
								// Remember next route start point
								start_points.push_back(route_pc);
							}
							else
							{
								// Next PC
								i = route_pc;
								proceeded = true;
							}
						}
					}
				}
			}

			if (is_ok && !all_failed)
			{
				// Same stack as far as we know (for now)
				call_stack_list.emplace_back(gpr0._u32[3], sp);
			}
		}

		if (!is_invalid(lr))
		{
			// TODO: function addresses too
			call_stack_list.emplace_back(lr._u32[3], sp);
		}
		else if (!first)
		{
			break;
		}

		const u32 temp_sp = _ref<u32>(sp);

		if (temp_sp <= sp)
		{
			// Ensure ascending stack frame pointers
			break;
		}

		sp = temp_sp;
	}

	return call_stack_list;
}

void spu_thread::dump_misc(std::string& ret, std::any& custom_data) const
{
	cpu_thread::dump_misc(ret, custom_data);

	struct dump_misc_data_t
	{
		u32 cpu_id = umax;
		u64 last_read_time = umax;
		u64 last_block_counter = umax;
		u64 update_count = 0;

		std::pair<u64, u64> update(u64 current_block_counter, u64 current_timestamp = get_system_time())
		{
			const u64 diff_time = current_timestamp <= last_read_time ? 0 : current_timestamp - last_read_time;
			const u64 diff_block = current_block_counter <= last_block_counter ? 0 : current_block_counter - last_block_counter;

			if (last_read_time == umax || update_count >= 1000)
			{
				last_read_time = current_timestamp;
				last_block_counter = current_block_counter;
				update_count = 0;
			}
			else if (diff_time >= 100000 && diff_block >= 100)
			{
				// Update values to measure rate (but not fully so rate can be measured later)
				last_read_time += diff_time / 10 * 9;
				last_block_counter += diff_block / 10 * 9;
				update_count++;
			}

			return {diff_time, diff_block};
		}
	};

	dump_misc_data_t* func_data = std::any_cast<dump_misc_data_t>(&custom_data);

	if (!func_data)
	{
		custom_data.reset();
		custom_data = std::make_any<dump_misc_data_t>();
		func_data = ensure(std::any_cast<dump_misc_data_t>(&custom_data));
	}

	if (func_data->cpu_id != this->id)
	{
		*func_data = {};
		func_data->cpu_id = this->id;
	}

	const u64 current_block_counter = atomic_storage<u64>::load(block_counter);

	const auto [diff_time, diff_block] = func_data->update(current_block_counter);

	const u64 rate_of_diff = diff_block ? std::max<u64>(1, utils::rational_mul<u64>(diff_block, 1'000'000, std::max<u64>(diff_time, 1))) : 0;

	fmt::append(ret, "Block Weight: log10(%u/second): %.1f (Retreats: %u)", rate_of_diff, std::log10(std::max<u64>(rate_of_diff, 10)), block_failure);

	if (u64 hash = atomic_storage<u64>::load(block_hash))
	{
		// Get short function hash and position in chunk
		fmt::append(ret, "\nCurrent block: %s", spu_block_hash{hash});
	}
	else if (g_cfg.core.spu_prof || g_cfg.core.spu_debug)
	{
		fmt::append(ret, "\nCurrent block: N/A");
	}

	const u32 offset = group ? SPU_FAKE_BASE_ADDR + (id & 0xffffff) * SPU_LS_SIZE : RAW_SPU_BASE_ADDR + index * RAW_SPU_OFFSET;

	fmt::append(ret, "\n[%s]", ch_mfc_cmd);
	fmt::append(ret, "\nLocal Storage: 0x%08x..0x%08x", offset, offset + 0x3ffff);

	if (const u64 _time = start_time)
	{
		if (const auto func = current_func)
		{
			ret += "\nIn function: ";
			ret += func;
		}
		else
		{
			ret += '\n';
		}


		fmt::append(ret, "\nWaiting: %fs", (get_system_time() - _time) / 1000000.);
	}
	else
	{
		ret += "\n\n";
	}

	fmt::append(ret, "\nTag Mask: 0x%08x", ch_tag_mask);
	fmt::append(ret, "\nMFC Queue Size: %u", mfc_size);

	for (u32 i = 0; i < 16; i++)
	{
		if (i < mfc_size)
		{
			fmt::append(ret, "\n%s", mfc_queue[i]);
		}
		else
		{
			break;
		}
	}
}

void spu_thread::cpu_on_stop()
{
	if (current_func && is_stopped(state - cpu_flag::stop))
	{
		if (start_time)
		{
			ppu_log.warning("'%s' aborted (%fs)", current_func, (get_system_time() - start_time) / 1000000.);
		}
		else
		{
			ppu_log.warning("'%s' aborted", current_func);
		}

		current_func = {};
	}

	// TODO: More conditions
	if (Emu.IsStopped() && g_cfg.core.spu_debug)
	{
		std::string ret;
		dump_all(ret);
		spu_log.notice("thread context: %s", ret);
	}

	if (is_stopped(state - cpu_flag::stop))
	{
		if (stx == 0 && ftx == 0 && last_succ == 0 && last_fail == 0)
		{
			perf_log.notice("SPU thread perf stats are not available.");
		}
		else
		{
			perf_log.notice("Perf stats for transactions: success %u, failure %u", stx, ftx);
			perf_log.notice("Perf stats for PUTLLC reload: success %u, failure %u", last_succ, last_fail);
		}
	}
}

void spu_thread::cpu_init()
{
	vd1_ent_memo.fill({}); // vanillad1 (X550 R1a): a (re)started thread remembers no entry check

	std::memset(gpr.data(), 0, gpr.size() * sizeof(gpr[0]));
	fpscr.Reset();

	ch_mfc_cmd = {};

	srr0 = 0;
	mfc_size = 0;
	mfc_barrier = 0;
	mfc_fence = 0;
	ch_tag_upd = 0;
	ch_tag_mask = 0;
	ch_tag_stat.data.raw() = {};
	ch_stall_mask = 0;
	ch_stall_stat.data.raw() = {};
	ch_atomic_stat.data.raw() = {};

	ch_out_mbox.data.raw() = {};
	ch_out_intr_mbox.data.raw() = {};

	ch_events.raw() = {};
	interrupts_enabled = false;
	raddr = 0;

	ch_dec_start_timestamp = get_timebased_time();
	ch_dec_value = option & SYS_SPU_THREAD_OPTION_DEC_SYNC_TB_ENABLE ? ~static_cast<u32>(ch_dec_start_timestamp) : 0;
	is_dec_frozen = false;

	if (get_type() >= spu_type::raw)
	{
		ch_in_mbox.clear();
		ch_snr1.data.raw() = {};
		ch_snr2.data.raw() = {};

		snr_config = 0;

		mfc_prxy_mask.raw() = 0;
		mfc_prxy_write_state = {};
	}

	status_npc.raw() = {get_type() == spu_type::isolated ? SPU_STATUS_IS_ISOLATED : 0, 0};
	run_ctrl.raw() = 0;

	spurs_last_task_timestamp = 0;
	spurs_wait_duration_last = 0;
	spurs_average_task_duration = 0;
	spurs_waited = false;
	spurs_entered_wait = false;

	int_ctrl[0].clear();
	int_ctrl[1].clear();
	int_ctrl[2].clear();

	gpr[1]._u32[3] = 0x3FFF0; // initial stack frame pointer
}

void spu_thread::cpu_return()
{
	if (get_type() >= spu_type::raw)
	{
		if (status_npc.fetch_op([this](status_npc_sync_var& state)
		{
			if (state.status & SPU_STATUS_RUNNING)
			{
				// Save next PC and current SPU Interrupt Status
				// Used only by RunCtrl stop requests
				state.status &= ~SPU_STATUS_RUNNING;
				state.npc = pc | +interrupts_enabled;
				return true;
			}

			return false;
		}).second)
		{
			status_npc.notify_one();
		}
	}
	else if (is_stopped())
	{
		ch_in_mbox.clear();

		if (ensure(group->running)-- == 1)
		{
			u32 last_stop = 0;
			{
				lv2_obj::notify_all_t notify;
				std::lock_guard lock(group->mutex);
				group->run_state = SPU_THREAD_GROUP_STATUS_INITIALIZED;

				if (!group->join_state)
				{
					group->join_state = SYS_SPU_THREAD_GROUP_JOIN_ALL_THREADS_EXIT;
				}

				for (const auto& thread : group->threads)
				{
					if (thread && thread.get() != this && thread->status_npc.load().status >> 16 == SYS_SPU_THREAD_STOP_THREAD_EXIT)
					{
						// Wait for all threads to have error codes if exited by sys_spu_thread_exit
						for (u32 status; !thread->exit_status.try_read(status)
							|| status != thread->last_exit_status;)
						{
							utils::pause();
						}
					}
				}

				if (status_npc.load().status >> 16 == SYS_SPU_THREAD_STOP_THREAD_EXIT)
				{
					// Set exit status now, in conjunction with group state changes
					exit_status.set_value(last_exit_status);
				}

				last_stop = group->stop_count;

				if (last_stop == umax)
				{
					// Restart with some high count to preserve some meaning
					group->stop_count = 1000;
				}
				else
				{
					group->stop_count++;
				}

				if (const auto ppu = std::exchange(group->waiter, nullptr))
				{
					// Send exit status directly to the joining thread
					ppu->gpr[4] = group->join_state;
					ppu->gpr[5] = group->exit_status;
					group->join_state.release(0);
					lv2_obj::awake(ppu);
				}
			}

			// Notify on last thread stopped
			group->stop_count.notify_all();

			// Wait for terminators manually if needed (ensuring they quit before value-wrapping)
			while (last_stop == umax && group->wait_term_count)
			{
				std::this_thread::yield();
			}
		}
		else if (status_npc.load().status >> 16 == SYS_SPU_THREAD_STOP_THREAD_EXIT)
		{
			exit_status.set_value(last_exit_status);
		}
	}
}

extern thread_local std::string(*g_tls_log_prefix)();

void spu_thread::cpu_task()
{
#ifdef __APPLE__
	pthread_jit_write_protect_np(true);
#endif
	start_time = 0;

	// vanillad1 (X529): VANILLAD1_SPU_PRIO, once a host thread
	thread_ctrl::vd1_apply_spu_prio();

	// vanillad1: the X549 join's boot proof (once a process, at the first SPU thread's start): its switches' boot values
	static atomic_t<u32> s_vd1_x549_proof{0};

	if (!s_vd1_x549_proof && !s_vd1_x549_proof.exchange(1))
	{
		spu_log.notice("vanillad1: X549 join: SPUOUT 10s (SP70=%u), JQOUT 10s (SP74=%u), gpu sdsm also below a 100 %% scale, the census's idle cut at its window",
			vd1::live(vd1::lf::SP70), vd1::live(vd1::lf::SP74));
		spu_log.notice("vanillad1: X549 build 2: JQSW 10s (SP85=%u), kept-out tell filter KOTELL 10s (SP86=%u), the census's idle reset when SP49 comes back",
			vd1::live(vd1::lf::SP85), vd1::live(vd1::lf::SP86));
	}

	// Get next PC and SPU Interrupt status
	pc = status_npc.load().npc;

	// Note: works both on RawSPU and threaded SPU!
	set_interrupt_status((pc & 1) != 0);

	pc &= 0x3fffc;

	std::fesetround(FE_TOWARDZERO);

	gv_set_zeroing_denormals();

	g_tls_log_prefix = []
	{
		const auto cpu = static_cast<spu_thread*>(get_current_cpu_thread());

		static thread_local shared_ptr<std::string> name_cache;

		if (!cpu->spu_tname.is_equal(name_cache)) [[unlikely]]
		{
			cpu->spu_tname.peek_op([&](const shared_ptr<std::string>& ptr)
			{
				if (ptr != name_cache)
				{
					name_cache = ptr;
				}
			});
		}

		const auto type = cpu->get_type();

		if (u64 hash = cpu->block_hash)
		{
			return fmt::format("%sSPU[0x%07x] Thread (%s) [0x%05x: %s]", type >= spu_type::raw ? type == spu_type::isolated ? "Iso" : "Raw" : "", cpu->lv2_id, *name_cache.get(), cpu->pc, spu_block_hash_short{atomic_storage<u64>::load(hash)});
		}

		return fmt::format("%sSPU[0x%07x] Thread (%s) [0x%05x]", type >= spu_type::raw ? type == spu_type::isolated ? "Iso" : "Raw" : "", cpu->lv2_id, *name_cache.get(), cpu->pc);
	};

	if (get_type() == spu_type::threaded)
	{
		// Update thread name (spu_thread::lv2_id update)
		thread_ctrl::set_name(*group->threads[group->threads_map[index]], thread_name);
	}

	constexpr u32 invalid_spurs = 0u - 0x80;

	if (spurs_addr == 0)
	{
		// Evaluate it
		if (!group)
		{
			spurs_addr = invalid_spurs; // Some invalid non-0 address
		}
		else
		{
			const u32 arg = static_cast<u32>(group->args[group->threads_map[index]][1]);

			if (group->name.ends_with("CellSpursKernelGroup"sv) && vm::check_addr(arg))
			{
				spurs_addr = arg;
				group->spurs_running++;
			}
			else
			{
				spurs_addr = invalid_spurs;
			}
		}
	}

	if (jit)
	{
		while (true)
		{
			if (state) [[unlikely]]
			{
				if (check_state())
					break;
			}

			if (_ref<u32>(pc) == 0x0u)
			{
				if (spu_thread::stop_and_signal(0x0))
					pc += 4;
				continue;
			}

			spu_runtime::g_gateway(*this, _ptr<u8>(0), nullptr);
		}

		if (unsavable && is_stopped(state - cpu_flag::stop))
		{
			spu_log.warning("Aborting unsaveable state");
		}

		// Print some stats
		(!group || group->stop_count < 5 ? spu_log.notice : spu_log.trace)("Stats: Block Weight: %u (Retreats: %u);", block_counter, block_failure);
	}
	else
	{
		ensure(spu_runtime::g_interpreter);

		allow_interrupts_in_cpu_work = true;

		while (true)
		{
			if (state) [[unlikely]]
			{
				if (check_state())
					break;
			}

			spu_runtime::g_interpreter(*this, _ptr<u8>(0), nullptr);
		}

		allow_interrupts_in_cpu_work = false;
	}

	if (spurs_addr != invalid_spurs)
	{
		if (group->spurs_running.exchange(0))
		{
			group->spurs_running.notify_all();
		}
	}
}

void spu_thread::cpu_work()
{
	if (std::exchange(in_cpu_work, true))
	{
		return;
	}

	const u32 old_iter_count = cpu_work_iteration_count++;

	bool work_left = false;

	if (has_active_local_bps)
	{
		const u32 pos_at = pc / 4;
		const u32 pos_bit = 1u << (pos_at % 8);

		if (local_breakpoints[pos_at / 8] & pos_bit)
		{
			// Ignore repeatations until a different instruction is issued
			if (pc != current_bp_pc)
			{
				// Breakpoint hit
				state += cpu_flag::dbg_pause;
			}
		}

		current_bp_pc = pc;
		work_left = true;
	}
	else
	{
		current_bp_pc = umax;
	}

	const auto timeout = +g_cfg.core.mfc_transfers_timeout;

	if (u32 shuffle_count = g_cfg.core.mfc_transfers_shuffling)
	{
		// If either MFC size exceeds limit or timeout has been reached execute pending MFC commands
		if (mfc_size > shuffle_count || (timeout && get_system_time() - mfc_last_timestamp >= timeout))
		{
			work_left = do_mfc(false, false);
		}
		else
		{
			work_left = mfc_size != 0; // TODO: Optimize
		}
	}

	bool gen_interrupt = false;

	// Check interrupts every 16 iterations
	if (!(old_iter_count % 16) && allow_interrupts_in_cpu_work)
	{
		if (u32 mask = ch_events.load().mask & SPU_EVENT_INTR_BUSY_CHECK)
		{
			// LR check is expensive, do it once in a while
			if (old_iter_count /*% 256*/)
			{
				mask &= ~SPU_EVENT_LR;
			}

			get_events(mask);
		}

		gen_interrupt = check_mfc_interrupts(pc);
		work_left |= interrupts_enabled;
	}

	in_cpu_work = false;

	if (!work_left)
	{
		// No more pending work
		state.atomic_op([](bs_t<cpu_flag>& flags)
		{
			if (flags & cpu_flag::pending_recheck)
			{
				// Do not really remove ::pending because external thread may have pushed more pending work
				flags -= cpu_flag::pending_recheck;
			}
			else
			{
				flags -= cpu_flag::pending;
			}
		});
	}

	if (gen_interrupt)
	{
		// Interrupt! escape everything and restart execution
		spu_runtime::g_escape(this);
	}
}

struct raw_spu_cleanup
{
	raw_spu_cleanup() = default;

	raw_spu_cleanup(const raw_spu_cleanup&) = delete;

	raw_spu_cleanup& operator =(const raw_spu_cleanup&) = delete;

	~raw_spu_cleanup()
	{
		std::memset(spu_thread::g_raw_spu_id, 0, sizeof(spu_thread::g_raw_spu_id));
		spu_thread::g_raw_spu_ctr = 0;
		g_fxo->get<raw_spu_cleanup>(); // Register destructor
	}
};

void spu_thread::cleanup()
{
	// Deallocate local storage
	ensure(vm::dealloc(vm_offset(), vm::spu, &shm));

	// Deallocate RawSPU ID
	if (get_type() >= spu_type::raw)
	{
		g_raw_spu_id[index] = 0;
		g_raw_spu_ctr--;
	}

	// Free range lock (and signals cleanup was called to the destructor)
	vm::free_range_lock(range_lock);

	// Terminate and join thread
	static_cast<named_thread<spu_thread>&>(*this) = thread_state::finished;
}

enum : s64
{
	SIGNED_LS_SIZE = SPU_LS_SIZE
};

spu_thread::~spu_thread()
{
	// Unmap LS and its mirrors
	for (s64 ls_offs = 0 - SIGNED_LS_SIZE * 2; ls_offs <= SIGNED_LS_SIZE * 2; ls_offs += SIGNED_LS_SIZE)
	{
		shm->unmap(ls + ls_offs);
	}

	utils::memory_release(ls - SIGNED_LS_SIZE * 3, SIGNED_LS_SIZE * 7);
}

u8* spu_thread::map_ls(utils::shm& shm, void* ptr)
{
	const auto ls = ptr ? static_cast<u8*>(ptr) : static_cast<u8*>(ensure(utils::memory_reserve(SIGNED_LS_SIZE * 7, nullptr, true))) + SIGNED_LS_SIZE * 3;

	vm::writer_lock mlock;

	for (s64 ls_offs = 0 - SIGNED_LS_SIZE * 2; ls_offs <= SIGNED_LS_SIZE * 2; ls_offs += SIGNED_LS_SIZE)
	{
		const auto [ptr_ret, str] = shm.map_critical(ls + ls_offs);

		if (!ptr_ret)
		{
			fmt::throw_exception("spu_thread::map_ls() failed: map_critical returned error (error=%s) [ls_offs=0x%x]", str, ls_offs);
		}

		if (ptr_ret != ls + ls_offs)
		{
			fmt::throw_exception("spu_thread::map_ls() failed: map_critical returned a different address: 0x%llx vs 0x%llx (error=%s) [ls_offs=0x%x]", ptr_ret, ls + ls_offs, str, ls_offs);
		}

		if (!str.empty())
		{
			fmt::throw_exception("spu_thread::map_ls() failed: map_critical returned unexpected error (error=%s) [ls_offs=0x%x]", str, ls_offs);
		}
	}

	return ls;
}

void spu_thread::init_spu_decoder()
{
	ensure(!jit);

#if !defined(ARCH_X64) && !defined(ARCH_ARM64)
#error "Unimplemented"
#else
	const spu_decoder_type spu_decoder = g_cfg.core.spu_decoder;

#if defined(ARCH_X64)
	if (spu_decoder == spu_decoder_type::asmjit)
	{
		jit = spu_recompiler_base::make_asmjit_recompiler();
	}
	else
#endif
	if (spu_decoder == spu_decoder_type::llvm)
	{
#if defined(ARCH_X64)
		jit = spu_recompiler_base::make_fast_llvm_recompiler();
#elif defined(ARCH_ARM64)
		jit = spu_recompiler_base::make_llvm_recompiler();
#endif
	}
	else if (spu_decoder == spu_decoder_type::_static || spu_decoder == spu_decoder_type::dynamic)
	{
		//
	}
	else
	{
		fmt::throw_exception("Unsupported spu decoder '%s'", g_cfg.core.spu_decoder);
	}
#endif
}

spu_thread::spu_thread(lv2_spu_group* group, u32 index, std::string_view name, u32 lv2_id, bool is_isolated, u32 option)
	: cpu_thread(idm::last_id<spu_thread>())
	, group(group)
	, index(index)
	, thread_type(group ? spu_type::threaded : is_isolated ? spu_type::isolated : spu_type::raw)
	, shm(std::make_shared<utils::shm>(SPU_LS_SIZE))
	, ls(static_cast<u8*>(utils::memory_reserve(SPU_LS_SIZE * 7, nullptr, true)) + SPU_LS_SIZE * 3)
	, option(option)
	, lv2_id(lv2_id)
	, spu_tname(make_single<std::string>(name))
{
	init_spu_decoder();

	if (g_cfg.core.mfc_debug)
	{
		utils::memory_commit(vm::g_stat_addr + vm_offset(), SPU_LS_SIZE);
		mfc_history.resize(max_mfc_dump_idx);
	}

	if (g_cfg.core.spu_decoder == spu_decoder_type::asmjit || g_cfg.core.spu_decoder == spu_decoder_type::llvm)
	{
		if (g_cfg.core.spu_block_size != spu_block_size_type::safe)
		{
			// Initialize stack mirror
			std::memset(stack_mirror.data(), 0xff, sizeof(stack_mirror));
		}
	}

	if (get_type() >= spu_type::raw)
	{
		cpu_init();
	}

	range_lock = vm::alloc_range_lock();

	memset(&hv_ctx, 0, sizeof(hv_ctx));
}

void spu_thread::serialize_common(utils::serial& ar)
{
	ar(gpr, pc, ch_mfc_cmd, mfc_size, mfc_barrier, mfc_fence, mfc_prxy_cmd, mfc_prxy_mask, mfc_prxy_write_state.all
		, srr0, ch_tag_upd, ch_tag_mask, ch_tag_stat.data, ch_stall_mask, ch_stall_stat.data, ch_atomic_stat.data
		, ch_out_mbox.data, ch_out_intr_mbox.data, snr_config, ch_snr1.data, ch_snr2.data, ch_events.raw().all, interrupts_enabled
		, run_ctrl, exit_status.data, status_npc.raw().status, ch_dec_start_timestamp, ch_dec_value, is_dec_frozen);

	ar(std::span(mfc_queue, mfc_size));

	u32 vals[4]{};

	if (ar.is_writing())
	{
		const u8 count = ch_in_mbox.try_read(vals);
		ar(count, std::span(vals, count));
	}
	else
	{
		const u8 count{ar};
		ar(std::span(vals, count));
		ch_in_mbox.set_values(count, vals[0], vals[1], vals[2], vals[3]);
	}
}

spu_thread::spu_thread(utils::serial& ar, lv2_spu_group* group)
	: cpu_thread(idm::last_id<spu_thread>())
	, group(group)
	, index(ar)
	, thread_type(group ? spu_type::threaded : ar.pop<u8>() ? spu_type::isolated : spu_type::raw)
	, shm(ensure(vm::get(vm::spu)->peek(vm_offset()).second))
	, ls(map_ls(*this->shm))
	, option(ar)
	, lv2_id(ar)
	, spu_tname(make_single<std::string>(ar.operator std::string()))
{
	init_spu_decoder();

	if (g_cfg.core.mfc_debug)
	{
		utils::memory_commit(vm::g_stat_addr + vm_offset(), SPU_LS_SIZE);
		mfc_history.resize(max_mfc_dump_idx);
	}

	if (g_cfg.core.spu_decoder != spu_decoder_type::_static && g_cfg.core.spu_decoder != spu_decoder_type::dynamic)
	{
		if (g_cfg.core.spu_block_size != spu_block_size_type::safe)
		{
			// Initialize stack mirror
			std::memset(stack_mirror.data(), 0xff, sizeof(stack_mirror));
		}
	}

	range_lock = vm::alloc_range_lock();

	serialize_common(ar);

	raddr = ::narrow<u32>(ar.pop<u64>());

	if (raddr)
	{
		// Acquire reservation
		if (!vm::check_addr(raddr))
		{
			fmt::throw_exception("SPU Serialization: Reservation address is not accessible! (addr=0x%x)", raddr);
		}

		rtime = vm::reservation_acquire(raddr);
		mov_rdata(rdata, *vm::get_super_ptr<spu_rdata_t>(raddr));
	}

	status_npc.raw().npc = pc | u8{interrupts_enabled};

	if (get_type() == spu_type::threaded)
	{
		for (auto& pair : spuq)
		{
			ar(pair.first);
			pair.second = idm::get_unlocked<lv2_obj, lv2_event_queue>(ar.pop<u32>());
		}

		for (auto& q : spup)
		{
			q = idm::get_unlocked<lv2_obj, lv2_event_queue>(ar.pop<u32>());
		}
	}
	else
	{
		for (spu_int_ctrl_t& ctrl : int_ctrl)
		{
			ar(ctrl.mask, ctrl.stat);
			ctrl.tag = idm::get_unlocked<lv2_obj, lv2_int_tag>(ar.pop<u32>());
		}

		g_raw_spu_ctr++;
		g_raw_spu_id[index] = id;
	}

	ar(stop_flag_removal_protection);
}

void spu_thread::save(utils::serial& ar)
{
	USING_SERIALIZATION_VERSION(spu);

	if (raddr)
	{
		// Last check for reservation-lost event
		get_events(SPU_EVENT_LR);
	}

	ar(index);

	if (get_type() != spu_type::threaded)
	{
		ar(u8{get_type() == spu_type::isolated});
	}

	ar(option, lv2_id, *spu_tname.load());

	serialize_common(ar);

	// Let's save it as u64 for future proofing
	ar(u64{raddr});

	if (get_type() == spu_type::threaded)
	{
		for (const auto& [key, q] : spuq)
		{
			ar(key);
			ar(lv2_obj::check(q) ? q->id : 0);
		}

		for (auto& p : spup)
		{
			ar(lv2_obj::check(p) ? p->id : 0);
		}
	}
	else
	{
		for (const spu_int_ctrl_t& ctrl : int_ctrl)
		{
			ar(ctrl.mask, ctrl.stat, lv2_obj::check(ctrl.tag) ? ctrl.tag->id : 0);
		}
	}

	ar(!!(state & cpu_flag::stop));
}

void spu_thread::push_snr(u32 number, u32 value)
{
	// Get channel
	const auto channel = number & 1 ? &ch_snr2 : &ch_snr1;

	// Prepare some data
	const u32 event_bit = SPU_EVENT_S1 >> (number & 1);
	const bool bitor_bit = !!((snr_config >> number) & 1);

	// Lock event channel in case it needs event notification
	ch_events.atomic_op([](ch_events_t& ev)
	{
		ev.locks++;
	});

	// Check corresponding SNR register settings
	auto push_state = channel->push(value, bitor_bit);

	if (push_state.old_count < push_state.count)
	{
		set_events(event_bit);
	}
	else if (!push_state.op_done)
	{
		ensure(is_stopped());

		if (auto cpu = cpu_thread::get_current())
		{
			cpu->state += cpu_flag::again;
		}
	}

	ch_events.atomic_op([](ch_events_t& ev)
	{
		ev.locks--;
	});
}

void spu_thread::do_dma_transfer(spu_thread* _this, const spu_mfc_cmd& args, u8* ls)
{
	// vanillad1 (X550 R2): the meter starts disabled and reads the clock only when the perf report is on. Stock reads it at
	// every transfer and throws it away (its destructor, and those of the three meters copied from it below, return at once
	// unless the report is on; nothing else in this function reads it): on the Deck that rdtsc was 7 % of this function,
	// 0.25 % of every SPU thread (order 003 boot 8). The game sees no difference; the report's sums are as before.
	perf_meter<"DMA"_u32> perf_(0);

	if (g_cfg.core.perf_report) [[unlikely]]
	{
		perf_.restart();
	}

	const bool is_get = (args.cmd & ~(MFC_BARRIER_MASK | MFC_FENCE_MASK | MFC_START_MASK)) == MFC_GET_CMD;

	u32 eal = args.eal;
	u32 lsa = args.lsa & 0x3ffff;

	// Keep src point to const
	u8* dst = nullptr;
	const u8* src = nullptr;

	std::tie(dst, src) = [&]() -> std::pair<u8*, const u8*>
	{
		u8* dst = vm::_ptr<u8>(eal);
		u8* src = ls + lsa;

		if (is_get)
		{
			std::swap(src, dst);
		}

		return {dst, src};
	}();

	// vanillad1 (X550 R1a): a PUT into ANOTHER thread's local store is counted before the copy (below) and again when this
	// function leaves, after the copy: the owner may read its counters between the two
	struct vd1_wr_t
	{
		spu_thread* t = nullptr;
		u32 lsa = 0;
		u32 size = 0;

		~vd1_wr_t()
		{
			if (t)
			{
				t->vd1_ls_written(lsa, size);
			}
		}
	} vd1_wr;

	// SPU Thread Group MMIO (LS and SNR) and RawSPU MMIO
	if (_this && eal >= RAW_SPU_BASE_ADDR)
	{
		if (g_cfg.core.mfc_debug && _this)
		{
			// TODO
		}

		const u32 index = (eal - SYS_SPU_THREAD_BASE_LOW) / SYS_SPU_THREAD_OFFSET; // thread number in group
		const u32 offset = (eal - SYS_SPU_THREAD_BASE_LOW) % SYS_SPU_THREAD_OFFSET; // LS offset or MMIO register

		if (eal < SYS_SPU_THREAD_BASE_LOW)
		{
			// RawSPU MMIO
			auto thread = idm::get_unlocked<named_thread<spu_thread>>(find_raw_spu((eal - RAW_SPU_BASE_ADDR) / RAW_SPU_OFFSET));

			if (!thread)
			{
				// Access Violation
			}
			else if ((eal - RAW_SPU_BASE_ADDR) % RAW_SPU_OFFSET + args.size - 1 < SPU_LS_SIZE) // LS access
			{
				if (!is_get)
				{
					// vanillad1 (X550 R1a): a PUT into a raw SPU's local store
					vd1_wr.t = thread.get();
					vd1_wr.lsa = (eal - RAW_SPU_BASE_ADDR) % RAW_SPU_OFFSET;
					vd1_wr.size = args.size;
					thread->vd1_ls_written(vd1_wr.lsa, args.size);
				}
			}
			else if (u32 value; args.size == 4 && is_get && thread->read_reg(eal, value))
			{
				_this->vd1_ls_written(lsa, 4); // vanillad1 (X550 R1a)
				_this->_ref<u32>(lsa) = value;
				return;
			}
			else if (args.size == 4 && !is_get && thread->write_reg(eal, args.cmd != MFC_SDCRZ_CMD ? + _this->_ref<u32>(lsa) : 0))
			{
				return;
			}
			else
			{
				fmt::throw_exception("Invalid RawSPU MMIO offset (cmd=[%s])", args);
			}
		}
		else if (_this->get_type() >= spu_type::raw)
		{
			// Access Violation
		}
		else if (_this->group && _this->group->threads_map[index] != -1)
		{
			auto& spu = static_cast<spu_thread&>(*_this->group->threads[_this->group->threads_map[index]]);

			if (offset + args.size <= SPU_LS_SIZE) // LS access
			{
				// redirect access
				if (auto ptr = spu.ls + offset; is_get)
					src = ptr;
				else
				{
					dst = ptr;
					// vanillad1 (X550 R1a): a PUT into another thread's local store
					vd1_wr.t = &spu;
					vd1_wr.lsa = offset;
					vd1_wr.size = args.size;
					spu.vd1_ls_written(offset, args.size);
				}
			}
			else if (!is_get && args.size == 4 && (offset == SYS_SPU_THREAD_SNR1 || offset == SYS_SPU_THREAD_SNR2))
			{
				spu.push_snr(SYS_SPU_THREAD_SNR2 == offset, args.cmd != MFC_SDCRZ_CMD ? +_this->_ref<u32>(lsa) : 0);
				return;
			}
			else
			{
				fmt::throw_exception("Invalid MMIO offset (cmd=[%s])", args);
			}
		}
		else
		{
			// Access Violation
		}
	}

	// Cleanup: if PUT or GET happens after PUTLLC failure, it's too complicated and it's easier to just give up
	if (_this)
	{
		_this->last_faddr = 0;

		if (is_get)
		{
			_this->vd1_ls_written(lsa, args.size); // vanillad1 (X550 R1a): a GET lands in this thread's local store
		}
	}

	// It is so rare that optimizations are not implemented (TODO)
	alignas(64) static constexpr u8 zero_buf[0x10000]{};

	if (args.cmd == MFC_SDCRZ_CMD)
	{
		src = zero_buf;
	}

	rsx::reservation_lock<false, 1> rsx_lock(eal, args.size, !is_get && (g_cfg.video.strict_rendering_mode || (g_cfg.core.rsx_fifo_accuracy && !g_cfg.core.spu_accurate_dma && eal < rsx::constants::local_mem_base)));

	if (!is_get || g_cfg.core.spu_accurate_dma)  [[unlikely]]
	{
		perf_meter<"ADMA_GET"_u64> perf_get = perf_;
		perf_meter<"ADMA_PUT"_u64> perf_put = perf_;

		cpu_thread* _cpu = _this ? _this : get_current_cpu_thread();

		atomic_t<u64, 128>* range_lock = nullptr;

		if (!_this) [[unlikely]]
		{
			if (_cpu->get_class() == thread_class::spu)
			{
				// Use range_lock of current SPU thread for range locks
				range_lock = static_cast<spu_thread*>(_cpu)->range_lock;
			}
			else
			{
				goto plain_access;
			}
		}
		else
		{
			range_lock = _this->range_lock;
		}

		utils::prefetch_write(range_lock);

		for (u32 size = args.size, size0; is_get; size -= size0, dst += size0, src += size0, eal += size0)
		{
			size0 = std::min<u32>(128 - (eal & 127), std::min<u32>(size, 128));

			for (u64 i = 0;; [&]()
			{
				if (_cpu->state)
				{
					_cpu->check_state();
				}
				else if (++i < 25) [[likely]]
				{
					busy_wait(300);
				}
				else
				{
					_cpu->state += cpu_flag::wait + cpu_flag::temp;
					std::this_thread::yield();
					_cpu->check_state();
				}
			}())
			{
				const u64 time0 = vm::reservation_acquire(eal);

				if (time0 & 127)
				{
					continue;
				}

				const auto cpu = get_current_cpu_thread<spu_thread>();

				alignas(64) u8 temp[128];
				u8* dst0 = cpu && (eal & -128) == cpu->raddr ? temp : dst;

				if (dst0 == +temp && time0 != cpu->rtime)
				{
					// Validate rtime for read data
					cpu->set_events(SPU_EVENT_LR);
					cpu->raddr = 0;
				}

				switch (size0)
				{
				case 1:
				{
					*reinterpret_cast<u8*>(dst0) = *reinterpret_cast<const u8*>(src);
					break;
				}
				case 2:
				{
					*reinterpret_cast<u16*>(dst0) = *reinterpret_cast<const u16*>(src);
					break;
				}
				case 4:
				{
					*reinterpret_cast<u32*>(dst0) = *reinterpret_cast<const u32*>(src);
					break;
				}
				case 8:
				{
					*reinterpret_cast<u64*>(dst0) = *reinterpret_cast<const u64*>(src);
					break;
				}
				case 128:
				{
					mov_rdata(*reinterpret_cast<spu_rdata_t*>(dst0), *reinterpret_cast<const spu_rdata_t*>(src));
					break;
				}
				default:
				{
					auto dst1 = dst0;
					auto src1 = src;
					auto size1 = size0;

					while (size1)
					{
						*reinterpret_cast<v128*>(dst1) = *reinterpret_cast<const v128*>(src1);

						dst1 += 16;
						src1 += 16;
						size1 -= 16;
					}

					break;
				}
				}

				if (time0 != vm::reservation_acquire(eal) || (size0 == 128 && !cmp_rdata(*reinterpret_cast<spu_rdata_t*>(dst0), *reinterpret_cast<const spu_rdata_t*>(src))))
				{
					continue;
				}

				if (dst0 == +temp)
				{
					// Write to LS
					std::memcpy(dst, dst0, size0);

					// Validate data
					if (std::memcmp(dst0, &cpu->rdata[eal & 127], size0) != 0)
					{
						cpu->set_events(SPU_EVENT_LR);
						cpu->raddr = 0;
					}
				}

				break;
			}

			if (size == size0)
			{
				if (g_cfg.core.mfc_debug && _this)
				{
					auto& dump = _this->mfc_history[_this->mfc_dump_idx++ % spu_thread::max_mfc_dump_idx];
					dump.cmd = args;
					dump.cmd.eah = _this->pc;
					dump.block_hash = _this->block_hash;
					std::memcpy(dump.data, is_get ? dst : src, std::min<u32>(args.size, 128));
				}

				return;
			}
		}

		if (g_cfg.core.spu_accurate_dma) [[unlikely]]
		{
			for (u32 size0, size = args.size;; size -= size0, dst += size0, src += size0, eal += size0)
			{
				size0 = std::min<u32>(128 - (eal & 127), std::min<u32>(size, 128));

				if (size0 == 128u && g_cfg.core.accurate_cache_line_stores)
				{
					// As atomic as PUTLLUC
					do_cell_atomic_128_store(eal, src);

					if (size == size0)
					{
						break;
					}

					continue;
				}

				// Lock each cache line
				auto& res = vm::reservation_acquire(eal);

				// Lock each bit corresponding to a byte being written, using some free space in reservation memory
				auto* bits = utils::bless<atomic_t<u128>>(vm::g_reservations + ((eal & 0xff80) / 2 + 16));

				// Get writing mask
				const u128 wmask = (~u128{} << (eal & 127)) & (~u128{} >> (127 - ((eal + size0 - 1) & 127)));
				//const u64 start = (eal & 127) / 2;
				//const u64 _end_ = ((eal + size0 - 1) & 127) / 2;
				//const u64 wmask = (UINT64_MAX << start) & (UINT64_MAX >> (63 - _end_));

				u128 old = 0;

				for (u64 i = 0; i != umax; [&]()
				{
					if (_cpu->state & cpu_flag::pause)
					{
						const bool ok = cpu_thread::if_suspended<0>(_cpu, {dst, dst + 64, &res}, [&]
						{
							std::memcpy(dst, src, size0);
							res += 128;
						});

						if (ok)
						{
							// Exit loop and function
							i = -1;
							bits = nullptr;
							return;
						}
					}

					if (true || ++i < 10)
					{
						busy_wait(500);
					}
					else
					{
						// Wait
						_cpu->state += cpu_flag::wait + cpu_flag::temp;
						// bits->wait(old, wmask);
						_cpu->check_state();
					}
				}())
				{
					// Completed in suspend_all()
					if (!bits)
					{
						break;
					}

					bool ok = false;

					std::tie(old, ok) = bits->fetch_op([&](u128& v)
					{
						if (v & wmask)
						{
							return false;
						}

						v |= wmask;
						return true;
					});

					if (ok) [[likely]]
					{
						break;
					}
				}

				if (!bits)
				{
					if (size == size0)
					{
						break;
					}

					continue;
				}

				// Lock reservation (shared)
				auto [_oldd, _ok] = res.fetch_op([&](u64& r)
				{
					if (r & vm::rsrv_unique_lock)
					{
						return false;
					}

					r += 1;
					return true;
				});

				if (!_ok)
				{
					vm::reservation_shared_lock_internal(res);
				}

				// Obtain range lock as normal store
				vm::range_lock(range_lock, eal, size0);

				switch (size0)
				{
				case 1:
				{
					*reinterpret_cast<u8*>(dst) = *reinterpret_cast<const u8*>(src);
					break;
				}
				case 2:
				{
					*reinterpret_cast<u16*>(dst) = *reinterpret_cast<const u16*>(src);
					break;
				}
				case 4:
				{
					*reinterpret_cast<u32*>(dst) = *reinterpret_cast<const u32*>(src);
					break;
				}
				case 8:
				{
					*reinterpret_cast<u64*>(dst) = *reinterpret_cast<const u64*>(src);
					break;
				}
				case 128:
				{
					mov_rdata(*reinterpret_cast<spu_rdata_t*>(dst), *reinterpret_cast<const spu_rdata_t*>(src));
					break;
				}
				default:
				{
					auto _dst = dst;
					auto _src = src;
					auto _size = size0;

					while (_size)
					{
						*reinterpret_cast<v128*>(_dst) = *reinterpret_cast<const v128*>(_src);

						_dst += 16;
						_src += 16;
						_size -= 16;
					}

					break;
				}
				}

				range_lock->release(0);

				res += 127;

				// Release bits and notify
				bits->atomic_op([&](u128& v)
				{
					v &= ~wmask;
				});

				// bits->notify_all(wmask);

				if (size == size0)
				{
					break;
				}
			}

			//atomic_fence_seq_cst();

			if (g_cfg.core.mfc_debug && _this)
			{
				auto& dump = _this->mfc_history[_this->mfc_dump_idx++ % spu_thread::max_mfc_dump_idx];
				dump.cmd = args;
				dump.cmd.eah = _this->pc;
				dump.block_hash = _this->block_hash;
				std::memcpy(dump.data, is_get ? dst : src, std::min<u32>(args.size, 128));
			}

			return;
		}
		else
		{
			perf_put.reset();
			perf_get.reset();
		}

		perf_meter<"DMA_PUT"_u64> perf2 = perf_;

		switch (u32 size = args.size)
		{
		case 1:
		{
			vm::range_lock<1>(range_lock, eal, 1);
			*reinterpret_cast<u8*>(dst) = *reinterpret_cast<const u8*>(src);
			range_lock->release(0);
			break;
		}
		case 2:
		{
			vm::range_lock<2>(range_lock, eal, 2);
			*reinterpret_cast<u16*>(dst) = *reinterpret_cast<const u16*>(src);
			range_lock->release(0);
			break;
		}
		case 4:
		{
			vm::range_lock<4>(range_lock, eal, 4);
			*reinterpret_cast<u32*>(dst) = *reinterpret_cast<const u32*>(src);
			range_lock->release(0);
			break;
		}
		case 8:
		{
			vm::range_lock<8>(range_lock, eal, 8);
			*reinterpret_cast<u64*>(dst) = *reinterpret_cast<const u64*>(src);
			range_lock->release(0);
			break;
		}
		default:
		{
			if (eal >> 28 == rsx::constants::local_mem_base >> 28)
			{
				if (size > s_rep_movsb_threshold)
				{
					__movsb(dst, src, size);
				}
				else
				{
					// Avoid unaligned stores in mov_rdata_avx
					if (reinterpret_cast<u64>(dst) & 0x10)
					{
						*reinterpret_cast<v128*>(dst) = *reinterpret_cast<const v128*>(src);

						dst += 16;
						src += 16;
						size -= 16;
					}

					while (size >= 128)
					{
						mov_rdata(*reinterpret_cast<spu_rdata_t*>(dst), *reinterpret_cast<const spu_rdata_t*>(src));

						dst += 128;
						src += 128;
						size -= 128;
					}

					while (size)
					{
						*reinterpret_cast<v128*>(dst) = *reinterpret_cast<const v128*>(src);

						dst += 16;
						src += 16;
						size -= 16;
					}
				}

				break;
			}

			if (((eal & 127) + size) <= 128)
			{
				vm::range_lock(range_lock, eal, size);

				while (size)
				{
					*reinterpret_cast<v128*>(dst) = *reinterpret_cast<const v128*>(src);

					dst += 16;
					src += 16;
					size -= 16;
				}

				range_lock->release(0);
				break;
			}

			u32 range_addr = eal & -128;
			u32 range_end = utils::align(eal + size, 128);

			// Handle the case of crossing 64K page borders (TODO: maybe split in 4K fragments?)
			if (range_addr >> 16 != (range_end - 1) >> 16)
			{
				u32 nexta = range_end & -65536;
				u32 size0 = nexta - eal;
				size -= size0;

				// Split locking + transfer in two parts (before 64K border, and after it)
				vm::range_lock(range_lock, range_addr, size0);

				if (size > s_rep_movsb_threshold)
				{
					__movsb(dst, src, size0);
					dst += size0;
					src += size0;
				}
				else
				{
					// Avoid unaligned stores in mov_rdata_avx
					if (reinterpret_cast<u64>(dst) & 0x10)
					{
						*reinterpret_cast<v128*>(dst) = *reinterpret_cast<const v128*>(src);

						dst += 16;
						src += 16;
						size0 -= 16;
					}

					while (size0 >= 128)
					{
						mov_rdata(*reinterpret_cast<spu_rdata_t*>(dst), *reinterpret_cast<const spu_rdata_t*>(src));

						dst += 128;
						src += 128;
						size0 -= 128;
					}

					while (size0)
					{
						*reinterpret_cast<v128*>(dst) = *reinterpret_cast<const v128*>(src);

						dst += 16;
						src += 16;
						size0 -= 16;
					}
				}

				range_lock->release(0);
				range_addr = nexta;
			}

			vm::range_lock(range_lock, range_addr, range_end - range_addr);

			if (size > s_rep_movsb_threshold)
			{
				__movsb(dst, src, size);
			}
			else
			{
				// Avoid unaligned stores in mov_rdata_avx
				if (reinterpret_cast<u64>(dst) & 0x10)
				{
					*reinterpret_cast<v128*>(dst) = *reinterpret_cast<const v128*>(src);

					dst += 16;
					src += 16;
					size -= 16;
				}

				while (size >= 128)
				{
					mov_rdata(*reinterpret_cast<spu_rdata_t*>(dst), *reinterpret_cast<const spu_rdata_t*>(src));

					dst += 128;
					src += 128;
					size -= 128;
				}

				while (size)
				{
					*reinterpret_cast<v128*>(dst) = *reinterpret_cast<const v128*>(src);

					dst += 16;
					src += 16;
					size -= 16;
				}
			}

			range_lock->release(0);
			break;
		}
		}

		if (g_cfg.core.mfc_debug && _this)
		{
			auto& dump = _this->mfc_history[_this->mfc_dump_idx++ % spu_thread::max_mfc_dump_idx];
			dump.cmd = args;
			dump.cmd.eah = _this->pc;
			dump.block_hash = _this->block_hash;
			std::memcpy(dump.data, is_get ? dst : src, std::min<u32>(args.size, 128));
		}

		return;
	}

plain_access:

	switch (u32 size = args.size)
	{
	case 1:
	{
		*reinterpret_cast<u8*>(dst) = *reinterpret_cast<const u8*>(src);
		break;
	}
	case 2:
	{
		*reinterpret_cast<u16*>(dst) = *reinterpret_cast<const u16*>(src);
		break;
	}
	case 4:
	{
		*reinterpret_cast<u32*>(dst) = *reinterpret_cast<const u32*>(src);
		break;
	}
	case 8:
	{
		*reinterpret_cast<u64*>(dst) = *reinterpret_cast<const u64*>(src);
		break;
	}
	default:
	{
		if (size > s_rep_movsb_threshold)
		{
			__movsb(dst, src, size);
		}
		else
		{
			// Avoid unaligned stores in mov_rdata_avx
			if (reinterpret_cast<u64>(dst) & 0x10)
			{
				*reinterpret_cast<v128*>(dst) = *reinterpret_cast<const v128*>(src);

				dst += 16;
				src += 16;
				size -= 16;
			}

			while (size >= 128)
			{
				mov_rdata(*reinterpret_cast<spu_rdata_t*>(dst), *reinterpret_cast<const spu_rdata_t*>(src));

				dst += 128;
				src += 128;
				size -= 128;
			}

			while (size)
			{
				*reinterpret_cast<v128*>(dst) = *reinterpret_cast<const v128*>(src);

				dst += 16;
				src += 16;
				size -= 16;
			}
		}

		break;
	}
	}

	if (g_cfg.core.mfc_debug && _this)
	{
		auto& dump = _this->mfc_history[_this->mfc_dump_idx++ % spu_thread::max_mfc_dump_idx];
		dump.cmd = args;
		dump.cmd.eah = _this->pc;
		dump.block_hash = _this->block_hash;
		std::memcpy(dump.data, is_get ? dst : src, std::min<u32>(args.size, 128));
	}
}

bool spu_thread::do_dma_check(const spu_mfc_cmd& args)
{
	const u32 mask = std::rotl<u32>(1, args.tag);

	if (mfc_barrier & mask || (args.cmd & (MFC_BARRIER_MASK | MFC_FENCE_MASK) && mfc_fence & mask)) [[unlikely]]
	{
		// Check for special value combination (normally impossible)
		if (false)
		{
			// Update barrier/fence masks if necessary
			mfc_barrier = 0;
			mfc_fence = 0;

			for (u32 i = 0; i < mfc_size; i++)
			{
				if ((mfc_queue[i].cmd & ~0xc) == MFC_BARRIER_CMD)
				{
					mfc_barrier |= -1;
					mfc_fence |= std::rotl<u32>(1, mfc_queue[i].tag);
					continue;
				}

				if (true)
				{
					const u32 _mask = std::rotl<u32>(1u, mfc_queue[i].tag);

					// A command with barrier hard blocks that tag until it's been dealt with
					if (mfc_queue[i].cmd & MFC_BARRIER_MASK)
					{
						mfc_barrier |= _mask;
					}

					// A new command that has a fence can't be executed until the stalled list has been dealt with
					mfc_fence |= _mask;
				}
			}

			if (mfc_barrier & mask || (args.cmd & MFC_FENCE_MASK && mfc_fence & mask))
			{
				return false;
			}

			return true;
		}

		return false;
	}

	return true;
}

// vanillad1 (X300.3): MFC list statistics and a prefetch for GET lists (both read once, inert unset).
//   VANILLAD1_DMA_STATS=<seconds>    the list shapes (per job, command, element size, layout), logged every
//                                    <seconds> as spu_log warnings "vanillad1 dma: ..."; the job is the SPU
//                                    profiler's program hash (SPU Profiler on), else "pc" = the SPU's pc
//   VANILLAD1_DMA_PREFETCH=<n>       GET / PUT lists: prefetch each element's source (GET) or destination (PUT,
//                                    for writing) <n> elements ahead (1-64)
namespace vd1_dma
{
	static u32 env_u32(const char* name, u32 lo, u32 hi)
	{
		const char* env = std::getenv(name);

		if (!env || !*env)
		{
			return 0;
		}

		return std::clamp<u32>(static_cast<u32>(std::strtoul(env, nullptr, 0)), lo, hi);
	}

	static const u32 s_stats_secs = env_u32("VANILLAD1_DMA_STATS", 1, 600);
	static const u32 s_prefetch = env_u32("VANILLAD1_DMA_PREFETCH", 1, 64);

	// shape: bits 0-1 command (1 GET, 2 PUT, 3 other), 2-3 region (1 main, 2 RSX local, 3 mixed or MMIO),
	// 4-5 layout (0 one element, 1 contiguous, 2 constant stride, 3 other), 6 sizes equal, 7 upstream's
	// six-element GET fast path applies, 8-23 the element size (the largest when they differ), 24-31 bit
	// width of the element count, 32-63 the stride (constant-stride lists)
	struct key
	{
		u64 job;
		u64 shape;

		bool operator==(const key&) const = default;
	};

	struct key_hash
	{
		usz operator()(const key& k) const noexcept
		{
			return static_cast<usz>((k.job * 0x9e3779b97f4a7c15ull) ^ k.shape ^ (k.shape >> 29));
		}
	};

	struct value
	{
		u64 calls = 0, elems = 0, bytes = 0, ticks = 0, stalls = 0, slow = 0; // slow: PUT elements whose range lock took the slow path (X527.16d)
	};

	struct table
	{
		std::mutex mtx;
		std::unordered_map<key, value, key_hash> map;
	};

	static std::mutex s_reg_mtx;
	static std::vector<std::shared_ptr<table>> s_tables;
	static atomic_t<u64> s_next_dump{0};

	static table& local_table()
	{
		thread_local const std::shared_ptr<table> t = []()
		{
			auto p = std::make_shared<table>();
			std::lock_guard lock(s_reg_mtx);
			s_tables.push_back(p);
			return p;
		}();

		return *t;
	}

	static void maybe_dump(u64 now)
	{
		const u64 freq = utils::get_tsc_freq() ? utils::get_tsc_freq() : 1'000'000'000;
		// vanillad1 (X527.16d): live SP29 without the boot env: a 10-s window
		const u32 secs = s_stats_secs ? s_stats_secs : 10;
		const u64 period = freq * secs;
		const u64 next = s_next_dump.load();

		if (!next)
		{
			s_next_dump.compare_and_swap(0, now + period);
			return;
		}

		if (now < next || !s_next_dump.compare_and_swap_test(next, now + period))
		{
			return;
		}

		std::unordered_map<key, value, key_hash> all;
		{
			std::lock_guard lock(s_reg_mtx);

			for (const auto& t : s_tables)
			{
				std::lock_guard lock2(t->mtx);

				for (const auto& [k, v] : t->map)
				{
					auto& a = all[k];
					a.calls += v.calls;
					a.elems += v.elems;
					a.bytes += v.bytes;
					a.ticks += v.ticks;
					a.stalls += v.stalls;
					a.slow += v.slow;
				}

				t->map.clear();
			}
		}

		std::vector<std::pair<key, value>> rows(all.begin(), all.end());
		std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ticks > b.second.ticks; });

		value tot;

		for (const auto& [k, v] : rows)
		{
			tot.calls += v.calls;
			tot.elems += v.elems;
			tot.bytes += v.bytes;
			tot.ticks += v.ticks;
		}

		const double ms = 1000.0 / static_cast<double>(freq);
		spu_log.warning("vanillad1 dma: %u s: %llu lists, %llu elements, %llu KB, %.1f ms in do_list_transfer (%u shapes)",
			secs, tot.calls, tot.elems, tot.bytes / 1024, static_cast<double>(tot.ticks) * ms, static_cast<u32>(rows.size()));

		static constexpr const char* s_cmd[] = {"?", "GET", "PUT", "other"};
		static constexpr const char* s_region[] = {"?", "main", "local", "mixed"};
		static constexpr const char* s_layout[] = {"single", "contig", "stride", "scatter"};

		for (usz i = 0; i < rows.size() && i < 16; i++)
		{
			const auto& [k, v] = rows[i];
			const u64 s = k.shape;
			const bool is_pc = !!(k.job >> 63);

			spu_log.warning("vanillad1 dma: %s %s %s %s %s n<%u %s%u stride 0x%x%s: %llu lists %llu elems %llu KB %.2f ms (%.2f us/list, %.0f ns/elem) stalls %llu slow locks %llu",
				is_pc ? "pc" : "job", is_pc ? fmt::format("0x%05x", k.job & 0x3ffff) : fmt::format("%016x", k.job),
				s_cmd[s & 3], s_region[(s >> 2) & 3], s_layout[(s >> 4) & 3], 1u << ((s >> 24) & 0x1f), (s >> 6) & 1 ? "size " : "max ",
				static_cast<u32>((s >> 8) & 0xffff), static_cast<u32>(s >> 32), (s >> 7) & 1 ? " fast6" : "", v.calls, v.elems, v.bytes / 1024,
				static_cast<double>(v.ticks) * ms, static_cast<double>(v.ticks) * ms * 1000.0 / static_cast<double>(std::max<u64>(v.calls, 1)),
				static_cast<double>(v.ticks) * ms * 1e6 / static_cast<double>(std::max<u64>(v.elems, 1)), v.stalls, v.slow);
		}
	}

	// Scans the list (the part this call will run: up to and including the first stall-and-notify element)
	// on entry and records the time on exit
	struct recorder
	{
		key k{};
		u64 elems = 0, bytes = 0, stalls = 0, slow = 0, t0 = 0;

		recorder(const spu_thread& spu, const spu_mfc_cmd& args)
		{
			const u32 base = args.eal & 0x3fff8;
			const u32 n_all = std::min<u32>(args.size / 8, (SPU_LS_SIZE - base) / 8);
			const u8* it = spu.ls + base;

			u32 max_s = 0, first_s = 0, stride = 0, prev_ea = 0, prev_ts = 0;
			bool eq = true, contig = true, const_stride = true, main = false, local = false, other = false;
			u32 n = 0;

			for (u32 i = 0; i < n_all; i++)
			{
				be_t<u16> ts_be;
				be_t<u32> ea_be;
				std::memcpy(&ts_be, it + i * 8 + 2, 2);
				std::memcpy(&ea_be, it + i * 8 + 4, 4);
				const u32 ts = ts_be & 0x7fff;
				const u32 ea = ea_be;

				if (i == 0)
				{
					first_s = ts;
				}
				else
				{
					eq = eq && ts == first_s;
					contig = contig && ea == prev_ea + prev_ts;

					if (i == 1)
					{
						stride = ea - prev_ea;
					}
					else
					{
						const_stride = const_stride && ea - prev_ea == stride;
					}
				}

				max_s = std::max(max_s, ts);
				(ea >= RAW_SPU_BASE_ADDR ? other : ea >> 28 == rsx::constants::local_mem_base >> 28 ? local : main) = true;
				bytes += ts;
				prev_ea = ea;
				prev_ts = ts;
				n++;

				if (it[i * 8] & 0x80)
				{
					stalls++;
					break;
				}
			}

			elems = n;

			const u32 cmd = args.cmd & ~0xf;
			const u64 c = cmd == MFC_GET_CMD ? 1 : cmd == MFC_PUT_CMD ? 2 : 3;
			const u64 region = other || (main && local) ? 3 : local ? 2 : 1;
			const u64 layout = n <= 1 ? 0 : contig ? 1 : const_stride ? 2 : 3;
			// upstream's sizes: 0, 1, 2, 4, 8, 16, 32, 48, 64, 128, 256, 512
			const bool fast_size = first_s <= 128 ? (first_s & (first_s - 1)) == 0 || first_s == 48 : first_s == 256 || first_s == 512;
			const bool fast6 = c == 1 && eq && !stalls && !other && n >= 6 && fast_size;

			k.job = spu.block_hash ? spu.block_hash : (1ull << 63) | (spu.pc & 0x3ffff);
			k.shape = c | region << 2 | layout << 4 | u64{eq} << 6 | u64{fast6} << 7 | u64{max_s & 0xffff} << 8 |
				u64{static_cast<u8>(std::bit_width(n))} << 24 | (layout == 2 ? u64{stride} << 32 : 0);
			t0 = utils::get_tsc();
		}

		~recorder()
		{
			const u64 t1 = utils::get_tsc();
			auto& t = local_table();
			{
				std::lock_guard lock(t.mtx);
				auto& v = t.map[k];
				v.calls++;
				v.elems += elems;
				v.bytes += bytes;
				v.ticks += t1 - t0;
				v.stalls += stalls;
				v.slow += slow;
			}

			maybe_dump(t1);
		}
	};
}

bool spu_thread::do_list_transfer(spu_mfc_cmd& args)
{
	perf_meter<"MFC_LIST"_u64> perf0;

	// vanillad1 (X300.3): VANILLAD1_DMA_STATS
	std::optional<vd1_dma::recorder> vd1_rec;

	if (vd1_dma::s_stats_secs || vd1::live(vd1::lf::SP29)) [[unlikely]] // vanillad1 (X527.16d): live SP29 = the same stats
	{
		vd1_rec.emplace(*this, args);
	}

	// vanillad1 (X300.3): VANILLAD1_DMA_PREFETCH: the first fetch prefetches elements [0, n + 6), each later one
	// [n, n + 6) ahead of the six it loads, so every element is prefetched once
	bool vd1_first_fetch = true;

	// Amount of elements to fetch in one go
	constexpr u32 fetch_size = 6;

	struct alignas(8) list_element
	{
		u8 sb; // Stall-and-Notify bit (0x80)
		u8 pad;
		be_t<u16> ts; // List Transfer Size
		be_t<u32> ea; // External Address Low
	};

	alignas(16) list_element items[fetch_size];
	static_assert(sizeof(v128) % sizeof(list_element) == 0);

	spu_mfc_cmd transfer;
	transfer.eah  = 0;
	transfer.tag  = args.tag;
	transfer.cmd  = MFC{static_cast<u8>(args.cmd & ~0xf)};

	u32 index = fetch_size;

	auto item_ptr = _ptr<const list_element>(args.eal & 0x3fff8);
	u32 arg_lsa = args.lsa & 0x3fff0;
	u32 arg_size = args.size;

	u8 optimization_compatible = transfer.cmd & (MFC_GET_CMD | MFC_PUT_CMD);

	if (spu_log.trace || g_cfg.core.spu_accurate_dma || g_cfg.core.mfc_debug)
	{
		optimization_compatible = 0;
	}

	rsx::reservation_lock<false, 1> rsx_lock(0, 128, optimization_compatible == MFC_PUT_CMD && (g_cfg.video.strict_rendering_mode || (g_cfg.core.rsx_fifo_accuracy && !g_cfg.core.spu_accurate_dma)));

	constexpr u32 ts_mask = 0x7fff;

	// Assume called with size greater than 0
	while (true)
	{
		// Check if fetching is needed
		if (index == fetch_size)
		{
			const v128 data0 = v128::loadu(item_ptr, 0);
			const v128 data1 = v128::loadu(item_ptr, 1);
			const v128 data2 = v128::loadu(item_ptr, 2);

			// In a perfect world this would not be needed until after the if but relying on the compiler to keep the elements in SSE registers through it all is unrealistic
			std::memcpy(&items[sizeof(v128) / sizeof(list_element) * 0], &data0, sizeof(v128));
			std::memcpy(&items[sizeof(v128) / sizeof(list_element) * 1], &data1, sizeof(v128));
			std::memcpy(&items[sizeof(v128) / sizeof(list_element) * 2], &data2, sizeof(v128));

			// vanillad1 (X300.3): VANILLAD1_DMA_PREFETCH
			// vanillad1 (X527.16d): live SP28 = the distance (capped at 64) over the boot env's
			const u32 vd1_pf = vd1::live(vd1::lf::SP28) ? std::min<u32>(vd1::live(vd1::lf::SP28), 64) : vd1_dma::s_prefetch;

			if (vd1_pf && optimization_compatible) [[unlikely]]
			{
				const u32 left = arg_size / 8;
				const u32 end = std::min<u32>(left, vd1_pf + fetch_size);
				const bool put = optimization_compatible == MFC_PUT_CMD;

				for (u32 k = vd1_first_fetch ? 0 : vd1_pf; k < end; k++)
				{
					const u32 ea = item_ptr[k].ea;

					if (ea < RAW_SPU_BASE_ADDR)
					{
						// a prefetch never faults: a protected or unmapped page is skipped by the CPU
						const u8* p = vm::_ptr<u8>(ea);
						const bool two = (ea & 63) + (item_ptr[k].ts & ts_mask) > 64;

						if (put)
						{
							utils::prefetch_write(p);
							if (two) utils::prefetch_write(p + 64);
						}
						else
						{
							utils::prefetch_read(p);
							if (two) utils::prefetch_read(p + 64);
						}
					}
				}

				vd1_first_fetch = false;
			}

			u32 s_size = data0._u32[0];

			// We need to verify matching between odd and even elements (vector test is position independent)
			// 0-5 is the most unlikely couple match for many reasons so it skips the entire check very efficiently in most cases
			// Assumes padding bits should match
			if (optimization_compatible == MFC_GET_CMD && s_size == data0._u32[2] && arg_size >= fetch_size * 8)
			{
				const v128 ored = (data0 | data1 | data2) & v128::from64p(std::bit_cast<be_t<u64>>(1ull << 63 | (u64{ts_mask} << 32) | 0xe000'0000));
				const v128 anded = (data0 & data1 & data2) & v128::from64p(std::bit_cast<be_t<u64>>(0xe000'0000 | (u64{ts_mask} << 32)));

				// Tests:
				// 1. Unset stall-and-notify bit on all 6 elements
				// 2. Equality of transfer size across all 6 elements
				// 3. Be in the same 512mb region, this is because this case is not expected to be broken usually and we need to ensure MMIO is not involved in any of the transfers (assumes MMIO to be so rare that this is the last check)
				if (ored == anded && items[0].ea < RAW_SPU_BASE_ADDR && items[1].ea < RAW_SPU_BASE_ADDR)
				{
					// Execute the postponed byteswapping and masking
					s_size = std::bit_cast<be_t<u32>>(s_size) & ts_mask;

					u8* src = vm::_ptr<u8>(0);
					u8* dst = this->ls + arg_lsa;
					vd1_ls_written(arg_lsa, fetch_size * utils::align<u32>(s_size, 16)); // vanillad1 (X550 R1a): the list's batched GET

					// Assume success, prepare the next elements
					arg_lsa += fetch_size * utils::align<u32>(s_size, 16);
					item_ptr += fetch_size;
					arg_size -= fetch_size * 8;

					// Type which is friendly for fused address calculations
					constexpr usz _128 = 128;

					// This whole function relies on many constraints to be met (crashes real MFC), we can a have minor optimization assuming EA alignment to be +16 with +16 byte transfers
#define MOV_T(type, index, _ea) { const usz ea = _ea; *reinterpret_cast<type*>(dst + index * utils::align<u32>(sizeof(type), 16) + ea % (sizeof(type) < 16 ? 16 : 1)) = *reinterpret_cast<const type*>(src + ea); } void()
#define MOV_128(index, ea) mov_rdata(*reinterpret_cast<decltype(rdata)*>(dst + index * _128), *reinterpret_cast<const decltype(rdata)*>(src + (ea)))

					switch (s_size)
					{
					case 0:
					{
						if (!arg_size)
						{
							return true;
						}

						continue;
					}
					case 1:
					{
						MOV_T(u8, 0, items[0].ea);
						MOV_T(u8, 1, items[1].ea);
						MOV_T(u8, 2, items[2].ea);
						MOV_T(u8, 3, items[3].ea);
						MOV_T(u8, 4, items[4].ea);
						MOV_T(u8, 5, items[5].ea);

						if (!arg_size)
						{
							return true;
						}

						continue;
					}
					case 2:
					{
						MOV_T(u16, 0, items[0].ea);
						MOV_T(u16, 1, items[1].ea);
						MOV_T(u16, 2, items[2].ea);
						MOV_T(u16, 3, items[3].ea);
						MOV_T(u16, 4, items[4].ea);
						MOV_T(u16, 5, items[5].ea);

						if (!arg_size)
						{
							return true;
						}

						continue;
					}
					case 4:
					{
						MOV_T(u32, 0, items[0].ea);
						MOV_T(u32, 1, items[1].ea);
						MOV_T(u32, 2, items[2].ea);
						MOV_T(u32, 3, items[3].ea);
						MOV_T(u32, 4, items[4].ea);
						MOV_T(u32, 5, items[5].ea);

						if (!arg_size)
						{
							return true;
						}

						continue;
					}
					case 8:
					{
						MOV_T(u64, 0, items[0].ea);
						MOV_T(u64, 1, items[1].ea);
						MOV_T(u64, 2, items[2].ea);
						MOV_T(u64, 3, items[3].ea);
						MOV_T(u64, 4, items[4].ea);
						MOV_T(u64, 5, items[5].ea);

						if (!arg_size)
						{
							return true;
						}

						continue;
					}
					case 16:
					{
						MOV_T(v128, 0, items[0].ea);
						MOV_T(v128, 1, items[1].ea);
						MOV_T(v128, 2, items[2].ea);
						MOV_T(v128, 3, items[3].ea);
						MOV_T(v128, 4, items[4].ea);
						MOV_T(v128, 5, items[5].ea);

						if (!arg_size)
						{
							return true;
						}

						continue;
					}
					case 32:
					{
						struct mem
						{
							v128 a[2];
						};

						MOV_T(mem, 0, items[0].ea);
						MOV_T(mem, 1, items[1].ea);
						MOV_T(mem, 2, items[2].ea);
						MOV_T(mem, 3, items[3].ea);
						MOV_T(mem, 4, items[4].ea);
						MOV_T(mem, 5, items[5].ea);

						if (!arg_size)
						{
							return true;
						}

						continue;
					}
					case 48:
					{
						struct mem
						{
							v128 a[3];
						};

						MOV_T(mem, 0, items[0].ea);
						MOV_T(mem, 1, items[1].ea);
						MOV_T(mem, 2, items[2].ea);
						MOV_T(mem, 3, items[3].ea);
						MOV_T(mem, 4, items[4].ea);
						MOV_T(mem, 5, items[5].ea);

						if (!arg_size)
						{
							return true;
						}

						continue;
					}
					case 64:
					{
						struct mem
						{
							v128 a[4];
						};

						// TODO: Optimize (4 16-bytes movings is bad)
						MOV_T(mem, 0, items[0].ea);
						MOV_T(mem, 1, items[1].ea);
						MOV_T(mem, 2, items[2].ea);
						MOV_T(mem, 3, items[3].ea);
						MOV_T(mem, 4, items[4].ea);
						MOV_T(mem, 5, items[5].ea);

						if (!arg_size)
						{
							return true;
						}

						continue;
					}
					case 128:
					{
						MOV_128(0, items[0].ea);
						MOV_128(1, items[1].ea);
						MOV_128(2, items[2].ea);
						MOV_128(3, items[3].ea);
						MOV_128(4, items[4].ea);
						MOV_128(5, items[5].ea);

						if (!arg_size)
						{
							return true;
						}

						continue;
					}
					case 256:
					{
						const usz ea0 = items[0].ea;
						MOV_128(0, ea0 + 0);
						MOV_128(1, ea0 + _128);
						const usz ea1 = items[1].ea;
						MOV_128(2, ea1 + 0);
						MOV_128(3, ea1 + _128);
						const usz ea2 = items[2].ea;
						MOV_128(4, ea2 + 0);
						MOV_128(5, ea2 + _128);
						const usz ea3 = items[3].ea;
						MOV_128(6, ea3 + 0);
						MOV_128(7, ea3 + _128);
						const usz ea4 = items[4].ea;
						MOV_128(8, ea4 + 0);
						MOV_128(9, ea4 + _128);
						const usz ea5 = items[5].ea;
						MOV_128(10, ea5 + 0);
						MOV_128(11, ea5 + _128);

						if (!arg_size)
						{
							return true;
						}

						continue;
					}
					case 512:
					{
						const usz ea0 = items[0].ea;
						MOV_128(0 , ea0 + _128 * 0);
						MOV_128(1 , ea0 + _128 * 1);
						MOV_128(2 , ea0 + _128 * 2);
						MOV_128(3 , ea0 + _128 * 3);
						const usz ea1 = items[1].ea;
						MOV_128(4 , ea1 + _128 * 0);
						MOV_128(5 , ea1 + _128 * 1);
						MOV_128(6 , ea1 + _128 * 2);
						MOV_128(7 , ea1 + _128 * 3);
						const usz ea2 = items[2].ea;
						MOV_128(8 , ea2 + _128 * 0);
						MOV_128(9 , ea2 + _128 * 1);
						MOV_128(10, ea2 + _128 * 2);
						MOV_128(11, ea2 + _128 * 3);
						const usz ea3 = items[3].ea;
						MOV_128(12, ea3 + _128 * 0);
						MOV_128(13, ea3 + _128 * 1);
						MOV_128(14, ea3 + _128 * 2);
						MOV_128(15, ea3 + _128 * 3);
						const usz ea4 = items[4].ea;
						MOV_128(16, ea4 + _128 * 0);
						MOV_128(17, ea4 + _128 * 1);
						MOV_128(18, ea4 + _128 * 2);
						MOV_128(19, ea4 + _128 * 3);
						const usz ea5 = items[5].ea;
						MOV_128(20, ea5 + _128 * 0);
						MOV_128(21, ea5 + _128 * 1);
						MOV_128(22, ea5 + _128 * 2);
						MOV_128(23, ea5 + _128 * 3);

						if (!arg_size)
						{
							return true;
						}

						continue;
					}
					default:
					{
						// TODO: Are more cases common enough? (in the range of less than 512 bytes because for more than that the optimization is doubtful)
						break;
					}
					}
#undef MOV_T
#undef MOV_128
					// Optimization miss, revert changes
					arg_lsa -= fetch_size * utils::align<u32>(s_size, 16);
					item_ptr -= fetch_size;
					arg_size += fetch_size * 8;
				}
			}

			// Reset to elements array head
			index = 0;
		}

		const u32 size = items[index].ts & ts_mask;
		const u32 addr = items[index].ea;

		// Try to inline the transfer
		if (addr < RAW_SPU_BASE_ADDR && size && optimization_compatible == MFC_GET_CMD)
		{
			const u8* src = vm::_ptr<u8>(addr);
			u8* dst = this->ls + arg_lsa + (addr & 0xf);
			vd1_ls_written(arg_lsa + (addr & 0xf), size); // vanillad1 (X550 R1a): the list's inlined GET

			switch (u32 _size = size)
			{
			case 1:
			{
				*reinterpret_cast<u8*>(dst) = *reinterpret_cast<const u8*>(src);
				break;
			}
			case 2:
			{
				*reinterpret_cast<u16*>(dst) = *reinterpret_cast<const u16*>(src);
				break;
			}
			case 4:
			{
				*reinterpret_cast<u32*>(dst) = *reinterpret_cast<const u32*>(src);
				break;
			}
			case 8:
			{
				*reinterpret_cast<u64*>(dst) = *reinterpret_cast<const u64*>(src);
				break;
			}
			default:
			{
				if (_size > s_rep_movsb_threshold)
				{
					__movsb(dst, src, _size);
				}
				else
				{
					// Avoid unaligned stores in mov_rdata_avx
					if (reinterpret_cast<u64>(dst) & 0x10)
					{
						*reinterpret_cast<v128*>(dst) = *reinterpret_cast<const v128*>(src);

						dst += 16;
						src += 16;
						_size -= 16;
					}

					while (_size >= 128)
					{
						mov_rdata(*reinterpret_cast<spu_rdata_t*>(dst), *reinterpret_cast<const spu_rdata_t*>(src));

						dst += 128;
						src += 128;
						_size -= 128;
					}

					while (_size)
					{
						*reinterpret_cast<v128*>(dst) = *reinterpret_cast<const v128*>(src);

						dst += 16;
						src += 16;
						_size -= 16;
					}
				}

				break;
			}
			}

			arg_lsa += utils::align<u32>(size, 16);
		}
		// Avoid inlining huge transfers because it intentionally drops range lock unlock
		else if (optimization_compatible == MFC_PUT_CMD && ((addr >> 28 == rsx::constants::local_mem_base >> 28) || (addr < RAW_SPU_BASE_ADDR && size - 1 <= 0x400 - 1 && (addr % 0x10000 + (size - 1)) < 0x10000)))
		{
			if (addr >> 28 != rsx::constants::local_mem_base >> 28)
			{
				rsx_lock.update_if_enabled(addr, size, range_lock);

				// vanillad1 (X527.16d): SP29's count of elements whose range lock will take the slow path (a writer is active)
				if (vd1_rec && vm::g_range_lock_bits[1]) [[unlikely]]
				{
					vd1_rec->slow++;
				}

				vm::range_lock(range_lock, addr & -128, utils::align<u32>(addr + size, 128) - (addr & -128));
			}
			else
			{
				range_lock->release(0);
				rsx_lock.unlock();
			}

			u8* dst = vm::_ptr<u8>(addr);
			const u8* src = this->ls + arg_lsa + (addr & 0xf);

			switch (u32 _size = size)
			{
			case 1:
			{
				*reinterpret_cast<u8*>(dst) = *reinterpret_cast<const u8*>(src);
				break;
			}
			case 2:
			{
				*reinterpret_cast<u16*>(dst) = *reinterpret_cast<const u16*>(src);
				break;
			}
			case 4:
			{
				*reinterpret_cast<u32*>(dst) = *reinterpret_cast<const u32*>(src);
				break;
			}
			case 8:
			{
				*reinterpret_cast<u64*>(dst) = *reinterpret_cast<const u64*>(src);
				break;
			}
			default:
			{
				if (_size > s_rep_movsb_threshold)
				{
					__movsb(dst, src, _size);
				}
				else
				{
					// Avoid unaligned stores in mov_rdata_avx
					if (reinterpret_cast<u64>(dst) & 0x10)
					{
						*reinterpret_cast<v128*>(dst) = *reinterpret_cast<const v128*>(src);

						dst += 16;
						src += 16;
						_size -= 16;
					}

					while (_size >= 128)
					{
						mov_rdata(*reinterpret_cast<spu_rdata_t*>(dst), *reinterpret_cast<const spu_rdata_t*>(src));

						dst += 128;
						src += 128;
						_size -= 128;
					}

					while (_size)
					{
						*reinterpret_cast<v128*>(dst) = *reinterpret_cast<const v128*>(src);

						dst += 16;
						src += 16;
						_size -= 16;
					}
				}

				break;
			}
			}

			arg_lsa += utils::align<u32>(size, 16);
		}
		else if (size)
		{
			range_lock->release(0);
			rsx_lock.unlock();

			spu_log.trace("LIST: item=0x%016x, lsa=0x%05x", std::bit_cast<be_t<u64>>(items[index]), arg_lsa | (addr & 0xf));

			transfer.eal  = addr;
			transfer.lsa  = arg_lsa | (addr & 0xf);
			transfer.size = size;

			arg_lsa += utils::align<u32>(size, 16);
			do_dma_transfer(this, transfer, ls);
		}

		arg_size -= 8;

		if (!arg_size)
		{
			// No more elements
			break;
		}

		item_ptr++;

		if (items[index].sb & 0x80) [[unlikely]]
		{
			range_lock->release(0);

			ch_stall_mask |= std::rotl<u32>(1, args.tag);

			if (!ch_stall_stat.get_count())
			{
				set_events(SPU_EVENT_SN);
			}

			ch_stall_stat.set_value(std::rotl<u32>(1, args.tag) | ch_stall_stat.get_value());

			args.tag |= 0x80; // Set stalled status
			args.eal = ::narrow<u32>(reinterpret_cast<const u8*>(item_ptr) - this->ls);
			args.lsa = arg_lsa;
			args.size = arg_size;
			return false;
		}

		index++;
	}

	range_lock->release(0);
	return true;
}

// vanillad1 (X527): ASRL / ASRS, the two shortcuts "Accurate SPU Reservations: false" takes in PUTLLC, each a live switch while
// the setting stays true (the whole setting off, live: +6.3 % at the plaza on an 8-core CPU without TSX). Accurate PUTLLC takes
// vm::writer_lock on every changing store, which parks every running PPU thread until the write is done (~5.5 % of each SPU,
// ~20 % of PPU job #0 in check_state at the plaza). Both keep the write fault trigger and the reservation lock.
//   ASRL=1: a store that changes one 16-byte chunk: range lock, the line compared with the reserved data, CMPXCHG16B of the chunk
//   ASRS=1: a store to the SPURS kernel's line (spurs_addr .. +0x80): the line compared, then copied (stock off: copied unchecked)
//   =2: the same, then the line is read again: a chunk the store did not write that no longer holds the reserved data counts as
//       a race (a write without the reservation landed in the window: what the PPU stop rules out)
// Counters every 10 s: "vanillad1: asr 10s" (per-thread sums, flushed every 256 stores).
namespace vd1_asr
{
	struct counts
	{
		u64 heavy, heavy_one, heavy_spurs, light, spurs, fail, race, lock_us, n;
	};

	static thread_local counts t_c{};
	static atomic_t<u64> s_sum[8]{};
	static atomic_t<u64> s_last_us{0};

	static void flush()
	{
		if (++t_c.n % 256)
		{
			return;
		}

		const u64 v[8]{t_c.heavy, t_c.heavy_one, t_c.heavy_spurs, t_c.light, t_c.spurs, t_c.fail, t_c.race, t_c.lock_us};
		t_c = {};

		for (usz i = 0; i < 8; i++)
		{
			if (v[i]) s_sum[i] += v[i];
		}

		const u64 now = get_system_time();
		u64 last = s_last_us.load();

		if (!last)
		{
			s_last_us.compare_and_swap(0, now);
			return;
		}

		if (now - last < 10'000'000 || !s_last_us.compare_and_swap_test(last, now))
		{
			return;
		}

		u64 r[8];

		for (usz i = 0; i < 8; i++)
		{
			r[i] = s_sum[i].exchange(0);
		}

		spu_log.warning("vanillad1: asr 10s: ASRL=%u ASRS=%u heavy %llu (one chunk %llu, SPURS line %llu), %.1f ms in the writer lock; light %llu, SPURS copies %llu, failed compares %llu, races %llu (%.1f s)",
			vd1::live(vd1::lf::ASRL), vd1::live(vd1::lf::ASRS), r[0], r[1], r[2], r[7] / 1000., r[3], r[4], r[5], r[6], (now - last) / 1e6);
	}

	// =2: the line after the write against the reserved data with the written chunk(s) taken from what was written
	static bool raced(const spu_rdata_t& line, const spu_rdata_t& reserved, const spu_rdata_t& written, usz chunk)
	{
		alignas(64) spu_rdata_t want;
		std::memcpy(want, reserved, 128);

		if (chunk < 8)
		{
			std::memcpy(want + chunk * 16, written + chunk * 16, 16);
		}
		else
		{
			std::memcpy(want, written, 128);
		}

		return std::memcmp(want, line, 128) != 0;
	}
}

// vanillad1 (X549 build 2): JQSW (SP85), the sites' scratch. A site (vd1_live.h sw_scope, sw_inner) adds its count and host
// time (ticks: the TSC when its rate is known, else us, as SPUOUT) into this thread's scratch; the scratch belongs to the run
// stretch since SPUOUT's last mark and is booked by vd1_jq::jq_mark at the stretch's end (to a class: the workload change,
// the way back) and zeroed at every mark. The outermost open site's clock pauses at a mark (a wait inside it, e.g. the
// event wait inside a channel read) and resumes when the wait ends, so a stretch only holds its own share.
constinit thread_local u32 vd1::g_sw_on = 0;

namespace vd1_swi
{
	constexpr u32 sw_none = 0xffffffffu;
	constexpr u32 sw_codes = 4; // the scratch's stop codes (the last slot is the rest)

	struct sw_state
	{
		u32 open = sw_none; // a site is open (outer): its clock runs from t0 (0 = paused at a mark)
		u64 t0;
		u64 n[vd1::sw_count], t[vd1::sw_count], b[vd1::sw_count];
		u32 code[sw_codes];
		u64 code_n[sw_codes], code_t[sw_codes];
		u64 cut_t; // the outer site's time cut off at the last mark, already in t[] (for the stop code's own time)
		const void* owner = nullptr; // the open outer site's scope object (its frame)
	};

	static thread_local sw_state t_sw{};

	static u64 tick()
	{
		return utils::get_tsc_freq() ? utils::get_tsc() : get_system_time();
	}
}

u64 vd1::sw_tick()
{
	return vd1_swi::tick();
}

bool vd1::sw_open(u32 kind, const void* self)
{
	auto& s = vd1_swi::t_sw;

	// An open site whose frame is not deeper than this one's is dead: spu_runtime::g_escape left its function without its
	// destructor (the stack grows down on x64 and arm64: a live outer frame is at a higher address than a site inside it)
	if (s.open != vd1_swi::sw_none && reinterpret_cast<uptr>(self) < reinterpret_cast<uptr>(s.owner))
	{
		return false;
	}

	s.owner = self;
	s.open = kind < sw_count ? kind : static_cast<u32>(sw_mfc_other);
	s.t0 = vd1_swi::tick();
	s.cut_t = 0;
	return true;
}

void vd1::sw_retag(u32 kind)
{
	auto& s = vd1_swi::t_sw;

	if (s.open != vd1_swi::sw_none && kind < sw_count)
	{
		s.open = kind;
	}
}

void vd1::sw_close(u32 kind, bool outer, u64 arg)
{
	auto& s = vd1_swi::t_sw;

	if (kind >= sw_count)
	{
		kind = sw_mfc_other;
	}

	u64 d = 0;

	if (outer)
	{
		if (s.t0)
		{
			d = vd1_swi::tick() - s.t0;
		}

		s.open = vd1_swi::sw_none;
		s.t0 = 0;
		s.t[kind] += d;
		d += std::exchange(s.cut_t, 0); // the stop code's whole time (also the part before a mark)
	}

	s.n[kind]++;

	if (kind == sw_stop)
	{
		const u32 code = static_cast<u32>(arg);
		u32 i = 0;

		while (i < vd1_swi::sw_codes - 1 && s.code[i] != code && s.code_n[i])
		{
			i++;
		}

		s.code[i] = i == vd1_swi::sw_codes - 1 ? 0xffffffffu : code;
		s.code_n[i]++;
		s.code_t[i] += d;
	}
	else
	{
		s.b[kind] += arg;
	}
}

void vd1::sw_inner(u32 kind, u64 t0)
{
	auto& s = vd1_swi::t_sw;

	if (kind >= sw_count)
	{
		return;
	}

	s.n[kind]++;

	if (t0)
	{
		s.t[kind] += vd1_swi::tick() - t0;
	}
}

// vanillad1 (X527.16): the game's SPU JobQueue kernel (`jobqueue_kernel_spuimage`, EBOOT 0x01475c00, 0x25b0 bytes, run at
// LS 0x4000; re/notes/X527.16/idle_loop.md, local). It reads each queue's job count with an atomic-load helper (a GETLLAR
// issued at LS 0x4e84, then an unchanged PUTLLC at 0x4ea4) and, after a successful pop, takes the job by decrementing that
// count with an atomic-decrement helper (a PUTLLC issued at LS 0x4e18) on the same line. Only pc and the line are used: the
// recompiler stores pc before an atomic MFC command but not the registers. The kernel is resident when three of its code
// words match (a job image can be loaded over LS 0x4000).
//   DLYSPU=n: each job the kernel takes is lengthened by n x 10 us of busy-wait, right after the take (before the job runs,
//   outside every lock), so the frame rate's fall per ms added says what a ms of SPU job time is worth. 0 = stock; n is
//   capped at 1000 (10 ms). The SPU is marked waiting while it waits (it touches no memory), so a suspend never waits for it.
//   10-s line "vanillad1: dlyspu 10s": jobs taken (all SPUs), the time added.
namespace vd1_jq
{
	// X529: the kernel image runs at LS 0xA00 (where SPURS loads a workload's module), not at 0x4000: the listing the
	// addresses in the comments here came from was based at 0x4000, so a real kernel pc is the listing's - 0x3600 (the
	// image's own string pointers and its `lqa 0xa00` prove the base; every job is loaded and called at LS 0x4000). The
	// compiled SPU functions are position-independent and spu.pc is the real pc, which is why the tests on 0x4e84 and
	// `pc < 0x4000` (meant as "the SPURS kernel") never saw the kernel: SPUPARK and SP10 / SP11 / SP12 only ever acted
	// on the jobs' own copies of the lock. From here on: below ls_kernel = the SPURS kernel itself, ls_kernel .. ls_job =
	// the JobQueue kernel, ls_job and above = a job.
	constexpr u32 ls_kernel = 0xa00;        // the kernel image's first byte
	constexpr u32 ls_job = 0x4000;          // where the kernel loads and calls every job
	constexpr u32 ls_load_getllar = 0x1884; // the atomic-load helper's GETLLAR (its MFC_Cmd write; the listing's 0x4e84)
	constexpr u32 ls_load_putllc = 0x18a4;  // the same helper's unchanged PUTLLC (0x4ea4)
	constexpr u32 ls_dec_putllc = 0x1818;   // the atomic-decrement helper's PUTLLC (0x4e18)
	constexpr u32 ls_image_ea = 0x2fd0;     // a kernel static: the EA of the job image now at LS 0x4000 (its size at 0x2fe0)

	static bool kernel_resident(const spu_thread& spu)
	{
		// The delay function's count 2400 (the listing's 0x4074) and the two helpers' MFC_Cmd writes
		return spu._ref<u32>(0xa74) == 0x4084b004u && spu._ref<u32>(ls_dec_putllc) == 0x21a00a8du && spu._ref<u32>(ls_load_getllar) == 0x21a00a8cu;
	}

	struct thread_state
	{
		u32 load_line; // the line of this SPU's last count read since its last job taken (0 = none)
		u64 jobs, delay_us, n;
	};

	static thread_local thread_state t_s{};
	static atomic_t<u64> s_jobs{0}, s_delay_us{0}, s_last_us{0};

	static void flush_dly()
	{
		if (++t_s.n % 64)
		{
			return;
		}

		// X527.16e: the sums only; heartbeat() prints them every 10 s, takes or not
		s_jobs += std::exchange(t_s.jobs, 0);
		s_delay_us += std::exchange(t_s.delay_us, 0);
	}

	// X527.16e: build 4baa746f printed no "dlyspu 10s" line with DLYSPU=10 held: the take detector (the decrement's PUTLLC at
	// pc 0x4e18 on the line of the last count read at 0x4e84, the kernel's code words checked) never matched, and the line
	// printed only from takes. Now a take is proved from the data instead: the kernel's context (LS 0x3e00, read by find_job
	// 0x55f8: the queue count at +0x4c, the queues' EAs at +0x50 + 4i, each queue's job count at its EA + 40) gives the
	// count words, and a take is a successful PUTLLC on such a line whose count word goes from c to c - 1 (only a take
	// lowers it; a push raises it). The context is accepted when two reads 256 GETLLARs apart agree. The old pc test stays
	// as a diagnostic, with a per-SPU table of the most frequent GETLLAR pcs at or above LS 0x4000. The 10-s line prints
	// whenever DLYSPU, SPUPARK, SP10 or SP11 is non-zero (it is driven by every GETLLAR), so a dead detector shows as 0.
	struct queue_state
	{
		u32 n, line[8], off[8];   // accepted: the count words' lines and offsets
		u32 cand_n, cand[8];      // the last read of the context, awaiting a second equal read
		u64 calls;
		u64 d[5];                 // GETLLARs seen, at pc 0x4e84, of them kernel resident, PUTLLC ok at 0x4e18, of them on the last count read's line
		u64 takes;
		u32 mutex_ea, mutex_cand; // X527.16f: the kernel mutex's EA (LS word 0x3c0c), accepted / last read
	};

	static thread_local queue_state t_q{};
	static atomic_t<u64> s_d[5]{}, s_takes{0}, s_hb_last{0};
	static atomic_t<u32> s_qn{0}, s_q0{0};

	struct pc_slot
	{
		std::atomic<u32> pc{0}, n{0};
	};

	static pc_slot s_top[8][8]{}; // per SPU index (each row written by its own thread only): the most frequent GETLLAR pcs

	static void top_add(u32 index, u32 pc)
	{
		auto& row = s_top[index % 8];
		usz low = 0;

		for (usz i = 0; i < 8; i++)
		{
			if (row[i].pc.load(std::memory_order_relaxed) == pc)
			{
				row[i].n.store(row[i].n.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
				return;
			}

			if (row[i].n.load(std::memory_order_relaxed) < row[low].n.load(std::memory_order_relaxed))
			{
				low = i;
			}
		}

		// Space-saving: the least counted slot takes the new pc
		row[low].pc.store(pc, std::memory_order_relaxed);
		row[low].n.store(row[low].n.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
	}

	static void learn_queues(const spu_thread& spu)
	{
		// X527.16f: the kernel mutex's EA, the same way (two equal reads, mapped, 8-aligned)
		if (const u32 m = spu._ref<u32>(0x3c0c); m % 8 == 0 && m >= 0x10000 && m < 0xc0000000u && vm::check_addr(m))
		{
			if (m == t_q.mutex_cand)
			{
				t_q.mutex_ea = m;
			}

			t_q.mutex_cand = m;
		}

		const u32 n = spu._ref<u32>(0x3e4c);
		u32 q[8]{};
		bool ok = n >= 1 && n <= 8;

		for (u32 i = 0; ok && i < n; i++)
		{
			q[i] = spu._ref<u32>(0x3e50 + 4 * i);
			ok = q[i] % 8 == 0 && q[i] >= 0x10000 && q[i] < 0xc0000000u && vm::check_addr(q[i] + 40);
		}

		if (!ok)
		{
			t_q.cand_n = 0;
			return;
		}

		if (n == t_q.cand_n && std::equal(q, q + n, t_q.cand))
		{
			t_q.n = n;

			for (u32 i = 0; i < n; i++)
			{
				t_q.line[i] = (q[i] + 40) & -128;
				t_q.off[i] = (q[i] + 40) & 127;
			}

			s_qn = n;
			s_q0 = q[0];
		}

		t_q.cand_n = n;
		std::copy(q, q + n, t_q.cand);
	}

	// Every hooked GETLLAR: the diagnostics, the context's refresh, the 10-s line
	static void heartbeat(const spu_thread& spu, u32 pc)
	{
		t_q.d[0]++;

		// X529: the kernel's own pcs too (0xa00 and up), so the line shows where its atomics really are
		if (pc >= ls_kernel)
		{
			top_add(spu.index, pc);
		}

		if (++t_q.calls % 256)
		{
			return;
		}

		learn_queues(spu);

		for (usz i = 0; i < 5; i++)
		{
			if (t_q.d[i]) s_d[i] += std::exchange(t_q.d[i], 0);
		}

		if (t_q.takes) s_takes += std::exchange(t_q.takes, 0);
		s_jobs += std::exchange(t_s.jobs, 0);
		s_delay_us += std::exchange(t_s.delay_us, 0);

		const u64 now = get_system_time();
		const u64 last = s_hb_last.load();

		if (!last)
		{
			s_hb_last.compare_and_swap(0, now);
			return;
		}

		if (now - last < 10'000'000 || !s_hb_last.compare_and_swap_test(last, now))
		{
			return;
		}

		u64 d[5];

		for (usz i = 0; i < 5; i++)
		{
			d[i] = s_d[i].exchange(0);
		}

		const u64 takes = s_takes.exchange(0);
		const u64 jobs = s_jobs.exchange(0);
		const u64 us = s_delay_us.exchange(0);
		const double secs = (now - last) / 1e6;

		// The most frequent GETLLAR pcs over all SPUs (counts since boot)
		std::pair<u32, u32> top[64]{};
		usz nt = 0;

		for (auto& row : s_top)
		{
			for (auto& s : row)
			{
				const u32 p = s.pc.load(std::memory_order_relaxed), c = s.n.load(std::memory_order_relaxed);

				if (!c)
				{
					continue;
				}

				usz k = 0;

				while (k < nt && top[k].first != p)
				{
					k++;
				}

				if (k == nt)
				{
					top[nt++] = {p, 0};
				}

				top[k].second += c;
			}
		}

		std::sort(top, top + nt, [](const auto& a, const auto& b) { return a.second > b.second; });
		std::string pcs;

		for (usz k = 0; k < nt && k < 8; k++)
		{
			fmt::append(pcs, " 0x%05x:%u", top[k].first, top[k].second);
		}

		spu_log.warning("vanillad1: dlyspu 10s: DLYSPU=%u SPUPARK=%u SP10=%u SP11=%u: jobs taken (data) %llu (%.0f a second), delayed %llu, added %.1f ms (%.1f us a job); queues %u (first 0x%x), mutex 0x%x; GETLLARs %llu, at 0x1884 %llu (kernel resident %llu), PUTLLC ok at 0x1818 %llu (on the count read's line %llu); top GETLLAR pcs since boot:%s (%.1f s)",
			vd1::live(vd1::lf::DLYSPU), vd1::live(vd1::lf::SPUPARK), vd1::live(vd1::lf::SP10), vd1::live(vd1::lf::SP11), takes, takes / secs, jobs, us / 1000.,
			jobs ? 1. * us / jobs : 0., s_qn.load(), s_q0.load(), t_q.mutex_ea, d[0], d[1], d[2], d[3], d[4], pcs, secs);
	}

	// A successful PUTLLC on a learned queue line whose count word dropped by exactly one: a job taken (any pc, any image)
	static bool data_take(const spu_thread& spu, u32 line, u32 lsa)
	{
		for (u32 i = 0; i < t_q.n; i++)
		{
			if (t_q.line[i] == line)
			{
				be_t<u32> before_be, after_be;
				std::memcpy(&before_be, spu.rdata + t_q.off[i], 4);
				std::memcpy(&after_be, spu.ls + (lsa & 0x3ff80) + t_q.off[i], 4);
				const u32 before = before_be, after = after_be;
				return before != 0 && after == before - 1;
			}
		}

		return false;
	}

	// SPUPARK=T (X527.16): park an SPU in the kernel's idle cycle instead of letting it go round. The kernel's job loop runs
	// with "keep polling" 0: when no queue has a job it returns to the SPURS kernel, and the workload's ready count (6 x the
	// jobs pushed and not yet completed) sends it straight back, so an SPU with nothing to do cycles: the SPURS kernel's
	// workload selection (atomics on the SPURS line), the kernel image reloaded, its init (one count-style read), a read of
	// every queue's count, the exit. Parked here: at a count read of a line this SPU already read since its last job, with
	// SPURS kernel atomics in between (pc < 0x4000: it went round once) and no other kernel or job atomic (a pop, the mutex,
	// a job), and the line still holding the bytes this SPU saw last time. The park waits until any line in that set
	// changes, or T us (capped at 5000), or the thread is asked to pause or stop, or a mailbox / signal arrives; then the
	// GETLLAR runs. The SPU only runs later and reads current memory, so the park is exact in what the SPU observes; the set
	// and the snapshots only decide when parking is worth it. A job pushed to a queue whose line is not in the set is seen at
	// the bound: counted as a late wake (a job taken after a park that ended at the bound).
	//   SP9 (SPUPARK's mode, bits): 1 = also wake on any change to the SPURS line (spurs_addr .. +0x80, by data);
	//   2 = after the first 20 us yield the host thread between checks (default: a pause spin, ~0.1 us a check);
	//   4 (X529) = sleep on the count line's reservation until a store to it wakes the SPU (the core is given back).
	//   No park while the SPU has DMA queued or interrupts enabled with events masked in.
	//   10-s line "vanillad1: spupark 10s": parks, the time parked (in SPUs), the wake reasons, the jobs taken, late wakes.
	constexpr u32 park_lines = 8;

	struct park_state
	{
		u32 n;         // lines in the set
		u32 next;      // the slot a new line takes when the set is full
		u32 spurs_mfc; // atomics of the SPURS kernel (pc below 0xa00, or on the SPURS line) so far
		u32 take_line; // the count line of this SPU's last take (X529: where SP9 bit 4 sleeps)
		bool after_bound; // the last park ended at the bound and no job was taken since
		u32 line[park_lines];
		u32 epoch[park_lines]; // spurs_mfc when the line was last read
		u8 snap[park_lines][128]; // the line's bytes when this SPU last read it
		u8 spurs_snap[128];
		u64 c[9], n_flush; // parks, us parked, woke by a set line, by the SPURS line, by state, at the bound, takes, late, skipped (DMA queued / interrupts)
	};

	static thread_local park_state t_p{};
	static atomic_t<u64> s_park[9]{};
	static atomic_t<u64> s_park_last_us{0};

	static void flush_park()
	{
		if (++t_p.n_flush % 32)
		{
			return;
		}

		for (usz i = 0; i < 9; i++)
		{
			if (t_p.c[i]) s_park[i] += std::exchange(t_p.c[i], 0);
		}

		const u64 now = get_system_time();
		const u64 last = s_park_last_us.load();

		if (!last)
		{
			s_park_last_us.compare_and_swap(0, now);
			return;
		}

		if (now - last < 10'000'000 || !s_park_last_us.compare_and_swap_test(last, now))
		{
			return;
		}

		u64 r[9];

		for (usz i = 0; i < 9; i++)
		{
			r[i] = s_park[i].exchange(0);
		}

		const double secs = (now - last) / 1e6;

		spu_log.warning("vanillad1: spupark 10s: SPUPARK=%u us SP9=%u: parks %llu (%.0f a second), parked %.1f ms (%.2f SPUs on average, %.1f us a park); woke by a count above 0 %llu, by the SPURS line %llu, by state %llu, at the bound %llu; skipped %llu; jobs taken %llu, of them after a park at the bound (late) %llu (%.1f s)",
			vd1::live(vd1::lf::SPUPARK), vd1::live(vd1::lf::SP9), r[0], r[0] / secs, r[1] / 1000., r[1] / 1e6 / secs, r[0] ? 1. * r[1] / r[0] : 0., r[2], r[3], r[4], r[5], r[8], r[6], r[7], secs);
	}

	static void park_clear()
	{
		t_p.n = 0;
		t_p.next = 0;
	}

	static bool all_counts_zero();

	static void park(spu_thread& spu)
	{
		const u64 bound = std::min<u32>(vd1::live(vd1::lf::SPUPARK), 5000);
		const u32 mode = vd1::live(vd1::lf::SP9);
		const u32 wline = t_p.take_line && vm::check_addr(t_p.take_line) ? t_p.take_line : t_p.line[0];
		const u32 spurs = spu.spurs_addr;
		const bool watch_spurs = (mode & 1) && spurs && spurs % 128 == 0 && spurs != 0u - 0x80u && vm::check_addr(spurs);

		for (u32 i = 0; i < t_p.n; i++)
		{
			if (!vm::check_addr(t_p.line[i]))
			{
				park_clear();
				return;
			}
		}

		if (watch_spurs)
		{
			std::memcpy(t_p.spurs_snap, vm::base(spurs), 128);
		}

		const bs_t<cpu_flag> s_break = cpu_flag::stop + cpu_flag::exit + cpu_flag::pause + cpu_flag::suspend + cpu_flag::again + cpu_flag::memory +
			cpu_flag::yield + cpu_flag::preempt + cpu_flag::req_exit + cpu_flag::dbg_global_pause + cpu_flag::dbg_pause + cpu_flag::dbg_step;

		const u64 t0 = get_system_time();
		u64 now = t0;
		usz why = 5; // c[] index: 2 a set line, 3 the SPURS line, 4 state, 5 the bound

		spu.state += cpu_flag::wait;

		while (true)
		{
			if (!spu.state.none_of(s_break) || spu.ch_in_mbox.get_count() || spu.ch_snr1.get_count() || spu.ch_snr2.get_count())
			{
				why = 4;
				break;
			}

			// X529: a job is there to take when a queue's count word is above 0. The lines themselves are no signal: the
			// main queue's head, tail, free list and count share one 128-byte line (queue headers of 0x30 bytes at
			// 0x1a5e500 / 30 / 60 in the 01.00 EBOOT), which changes at every pop and push by anyone.
			bool changed = false;

			for (u32 i = 0; i < t_q.n && !changed; i++)
			{
				be_t<u32> count_be;
				std::memcpy(&count_be, vm::base(t_q.line[i] + t_q.off[i]), 4);
				changed = static_cast<u32>(count_be) != 0;
			}

			if (changed)
			{
				why = 2;
				break;
			}

			if (watch_spurs && std::memcmp(t_p.spurs_snap, vm::base(spurs), 128) != 0)
			{
				why = 3;
				break;
			}

			now = get_system_time();

			if (now - t0 >= bound)
			{
				break;
			}

			if (mode & 4)
			{
				// X529 (SP9 bit 4): a real sleep instead of a spin, on the reservation of the count line this SPU last
				// took a job from. Every pop, push and count change on that line is a conditional store, and a
				// successful one wakes the line's waiters (SPU and PPU alike). No wake can be lost: the wait is refused
				// when the line has moved on since `rtime` was read, and the counts are read after `rtime`. A push seen
				// by no store on this line is seen at the bound.
				const u64 rtime = vm::reservation_acquire(wline) & -128;

				if (!all_counts_zero())
				{
					why = 2;
					break;
				}

				if (auto [wait_var, flag_val] = vm::reservation_notifier_begin_wait(wline, rtime); wait_var)
				{
					utils::bless<atomic_t<u32>>(&wait_var->raw().wait_flag)->wait(flag_val, atomic_wait_timeout{(bound - (now - t0)) * 1000});
					vm::reservation_notifier_end_wait(*wait_var);
				}
			}
			else if ((mode & 2) && now - t0 >= 20)
			{
				std::this_thread::yield();
			}
			else
			{
				utils::busy_wait(300);
			}
		}

		now = get_system_time();

		// Leaves the wait state (and pauses here if asked to); the GETLLAR then runs as if issued now
		static_cast<void>(spu.test_stopped());

		t_p.after_bound = why == 5;
		t_p.c[0]++;
		t_p.c[1] += now - t0;
		t_p.c[why]++;
		flush_park();
	}

	static bool all_counts_zero()
	{
		for (u32 i = 0; i < t_q.n; i++)
		{
			be_t<u32> count_be;
			std::memcpy(&count_be, vm::base(t_q.line[i] + t_q.off[i]), 4);

			if (static_cast<u32>(count_be) != 0)
			{
				return false;
			}
		}

		return true;
	}

	// SPUPARK at a count read. X529: the kernel's idle state is a loop inside the kernel (its job loop runs with "keep
	// polling": a count read per queue, the SPURS poll, again at once), and whether the SPURS poll issues an atomic of its
	// own is not known, so the round is recognised from the data alone: a count line this SPU already read since its last
	// changing store or take (any of those clears the set), **its count word 0 and every queue's count 0**. With work in
	// a queue the kernel also reads a count twice in a row (find a job, then the pop loop), but never a 0. The park ends
	// when a count word is above 0 (or at the bound, a state flag, a mailbox).
	static void park_at_read(spu_thread& spu, u32 line, u32 off)
	{
		const u8* mem = static_cast<const u8*>(vm::base(line));
		be_t<u32> count_be;
		std::memcpy(&count_be, mem + off, 4);
		const u32 count = count_be;
		u32 i = 0;

		while (i < t_p.n && t_p.line[i] != line)
		{
			i++;
		}

		if (i == t_p.n)
		{
			// A line not read since the last job: into the set (the oldest replaced when it is full)
			if (t_p.n < park_lines)
			{
				t_p.n++;
			}
			else
			{
				i = t_p.next;
				t_p.next = (t_p.next + 1) % park_lines;
			}

			t_p.line[i] = line;
		}
		else if (!count && all_counts_zero())
		{
			// Read before with nothing changed by this SPU since, and no job in any queue: the idle loop
			if (spu.mfc_size || (spu.interrupts_enabled && spu.ch_events.load().mask))
			{
				t_p.c[8]++;
				flush_park();
			}
			else
			{
				park(spu);
			}
		}

		// The GETLLAR that follows reads the line as it is now
		std::memcpy(t_p.snap[i], mem, 128);
		t_p.epoch[i] = t_p.spurs_mfc;
	}

	// SP10 / SP11 / SP12 (X527.16b): the kernel mutex's back-off. The kernel takes its one mutex (LS 0x40bc) after every job:
	// a CAS64 (helper 0x4f40: GETLLAR at 0x4f8c, on a failed compare an unchanged PUTLLC at 0x4fc4, else the PUTLLC of the new
	// value at 0x4ff4) first for a recursive take (owner == self), then owner 0 -> self in a loop with delay(2400) between
	// tries (2400 dead decrementer reads: 2400 pauses under DRDEC=2, ~25-85 us here, ~4.5 us on a PS3). The unlock writes
	// owner = 0 with the store-doubleword helper (PUTLLC at 0x5084). The mutex's EA is the word at LS 0x3c0c (owner
	// doubleword, count at +8). The guest loop's counter is a register (not stored at an MFC command) and the loop has no
	// call out, so its length cannot be cut from here; instead DRDEC=1 makes it ~1 us of host time (a dead read = 0, live
	// already) and the back-off is done on the host at the retry's GETLLAR:
	//   SP10=n: at a retry (the third or later try of one take, after the guest delay) wait until the owner doubleword reads 0
	//   or n us (capped at 5000) or a pause / stop / suspend flag or a mailbox / signal, then the GETLLAR runs. A try while
	//   the owner is not 0 always fails (the compare is owner == 0), so only doomed tries are skipped: the SPU only runs
	//   later (exact) and the wait is bounded. A parked waiter issues no GETLLAR / unchanged PUTLLC on the line, so it no
	//   longer bumps the line's reservation time under the holder's own atomics (the unlock). Meant with DRDEC=1: under
	//   DRDEC=2 the guest's 2400 pauses run before the hook sees the retry.
	//   SP11=1: the counters and the 10-s line without any wait (the stock back-off measured; implied by SP10).
	//   SP12 (bits): 1 = wait the full n us without watching the owner (a fixed host back-off, e.g. n = 5 for the PS3's length);
	//   2 = after the first 20 us yield the host thread between checks (default: a pause spin);
	//   4 (X529) = sleep on the mutex line's reservation until a store to it (the unlock) wakes the SPU.
	//   10-s line "vanillad1: jqmutex 10s": takes (contended), tries per take, guest back-offs and their time, host waits
	//   and their time by how they ended, the hold time.
	constexpr u32 ls_cas_getllar = 0x4f8c;     // the CAS64 helper's GETLLAR
	constexpr u32 ls_cas_putllc_miss = 0x4fc4; // its unchanged PUTLLC after a failed compare
	constexpr u32 ls_cas_putllc_set = 0x4ff4;  // its PUTLLC of the new value
	constexpr u32 ls_st64_putllc = 0x5084;     // the store-doubleword helper's PUTLLC (the unlock's owner = 0)
	constexpr u32 ls_mutex_ea = 0x3c0c;        // LS word: the mutex's EA

	struct mutex_state
	{
		u32 fails;       // failed compares in this take so far
		bool contended;  // this take ran the back-off at least once
		u64 t_fail;      // when the last failed compare's PUTLLC ran (0 = none pending)
		u64 t_take;      // when this SPU took the mutex (0 = not held)
		// takes, contended takes, tries, guest back-offs, guest us, host waits, host us, woke free, at the bound, by state, held us, releases
		u64 c[12], n;
	};

	static thread_local mutex_state t_m{};
	static atomic_t<u64> s_mutex[12]{};
	static atomic_t<u64> s_mutex_last_us{0};

	static void flush_mutex()
	{
		if (++t_m.n % 64)
		{
			return;
		}

		for (usz i = 0; i < 12; i++)
		{
			if (t_m.c[i]) s_mutex[i] += std::exchange(t_m.c[i], 0);
		}

		const u64 now = get_system_time();
		const u64 last = s_mutex_last_us.load();

		if (!last)
		{
			s_mutex_last_us.compare_and_swap(0, now);
			return;
		}

		if (now - last < 10'000'000 || !s_mutex_last_us.compare_and_swap_test(last, now))
		{
			return;
		}

		u64 r[12];

		for (usz i = 0; i < 12; i++)
		{
			r[i] = s_mutex[i].exchange(0);
		}

		const double secs = (now - last) / 1e6;

		spu_log.warning("vanillad1: jqmutex 10s: SP10=%u us SP11=%u SP12=%u DRDEC=%u: takes %llu (%.0f a second), contended %llu, tries %.2f per take; guest back-offs %llu, %.1f ms (%.1f us each); host waits %llu, %.1f ms (%.1f us each): free %llu, at the bound %llu, by state %llu; held %.1f ms (%.2f us a take, %llu releases) (%.1f s)",
			vd1::live(vd1::lf::SP10), vd1::live(vd1::lf::SP11), vd1::live(vd1::lf::SP12), vd1::live(vd1::lf::DRDEC), r[0], r[0] / secs, r[1], r[0] ? 1. * r[2] / r[0] : 0.,
			r[3], r[4] / 1000., r[3] ? 1. * r[4] / r[3] : 0., r[5], r[6] / 1000., r[5] ? 1. * r[6] / r[5] : 0., r[7], r[8], r[9], r[10] / 1000., r[11] ? 1. * r[10] / r[11] : 0., r[11], secs);
	}

	// The mutex's line and the owner doubleword's offset in it (0 = none learned). X527.16f: from the data, never the pc: the
	// descriptor word at LS 0x3c0c (kernel data below the job images, like the queue context at 0x3e00), accepted by
	// learn_queues when two reads agree and the EA is mapped and 8-aligned (build b06f3945 showed the kernel's atomics at
	// other pcs than this image's, so the pc tests never matched)
	static u32 mutex_line(const spu_thread&, u32& off)
	{
		off = t_q.mutex_ea & 0x78;
		return t_q.mutex_ea & -128;
	}

	// SP49 (X529): the job census, counting only. Who are the jobs, how long is one, and where does an SPU's time go
	// between them? All from the data, per SPU:
	//   a job starts at its take (the queue count's decrement, data_take) and ends at the kernel's first atomic on the
	//   mutex line afterwards (its completion code takes the mutex once after every job); its kind is the image the kernel
	//   holds at LS 0x4000 then (the kernel's static at ls_image_ea: the image's EA in the EBOOT);
	//   the time from that end to the next take is the kernel's (bookkeeping, back-off, the SPURS poll, find, pop), except
	//   from the moment the SPU has read more zero counts than there are queues: from then to the next take it is idle
	//   (the idle loop, or outside the workload);
	//   a mutex take by a job's own code (pc at or above ls_job) while a job is open is that job pushing work;
	//   the mutex's back-offs are split by who waited: the kernel or a job.
	// 10-s line "vanillad1: jqcensus 10s": jobs, the three shares of SPU time, the back-offs, and the kinds by count as
	// image EA:jobs:us a job:pushes a job. Nothing is changed: no wait, no store.
	constexpr u32 census_kinds = 48;

	struct census_state
	{
		u64 t_take;     // when this SPU took its open job (0 = none open)
		u64 t_close;    // when its last job ended (0 = none yet)
		u64 t_idle;     // when it was first seen idle since (0 = not idle)
		u32 zero_reads; // zero count reads since the last take
		u32 pushes;     // the open job's own mutex takes
		// jobs, job us, kernel us, idle us, idle count reads, kernel back-offs, their us, jobs' back-offs, their us,
		// takes over an open job, jobs with no image EA
		u64 c[11];
		u32 ea[census_kinds];
		u64 n[census_kinds], us[census_kinds], push[census_kinds];
		u64 n_flush;
		u64 seen;  // X549 build 2: this thread's last beat (census_fresh), us
		u32 beats; // X549 build 2: hooked GETLLARs, every 32nd beats
	};

	static thread_local census_state t_c{};
	static atomic_t<u64> s_cen[11]{};
	static atomic_t<u32> s_cen_ea[census_kinds]{};
	static atomic_t<u64> s_cen_n[census_kinds]{}, s_cen_us[census_kinds]{}, s_cen_push[census_kinds]{};
	static atomic_t<u64> s_cen_last_us{0};

	// X549.2: the census's stale idle figure. A stretch is booked when it ends (the next take, or every 4096 zero reads), so
	// one that began before a load (the threads stopped, no count read) was booked whole into the first line after it: the
	// Deck's part 3 read millions of ms there. Each booked stretch is now cut at the start of the line's window.
	static u64 census_span(u64 from, u64 to)
	{
		const u64 w = s_cen_last_us.load();
		const u64 start = std::max(from, w);
		return to > start ? to - start : 0;
	}

	// X549 build 2: the census's first line after SP49 comes back (the Deck's part 7: idle 1,554,789.8 ms, "152 SPUs", in a
	// 10.2-s line after about 300 s off). While SP49 (and SP50) are 0 nothing of the census runs, so a thread's stamps
	// (t_take, t_close, t_idle) and its unflushed counts stay as they were when it went off, and the window start
	// s_cen_last_us stays at the last line before. When it came back the threads booked their stretches from those stamps
	// cut at the stale window start (the whole off stretch: census_span's cut only works with a fresh window), and the first
	// flush printed a line over the whole off stretch; the others' bookings went into the next line. Now every thread beats
	// (census_fresh: at every 32nd hooked GETLLAR, which runs for a SPURS thread also when it is kept out, and before every
	// booking of a stamp): a thread silent for over 1 s drops its idle and kernel stamps and its unflushed counts (an open job
	// counts on from the beat); the first beat after the census was silent on every thread for over 1 s starts a new window
	// at that moment (the old one is not printed). While SP49 stays 1 neither happens as long as the SPU threads run (the
	// event waits are bounded; a kept-out SPU GETLLARs every few hundred us); only after a stop of every SPU thread over 1 s
	// (a pause, a load), whose booking X549.2 already called a fault of the old figure.
	constexpr u64 census_silent_us = 1'000'000;
	constexpr u64 census_beat_us = 50'000;
	static atomic_t<u64> s_cen_beat_us{0};

	static void census_fresh(u64 now)
	{
		if (now - t_c.seen > census_silent_us)
		{
			if (t_c.t_take)
			{
				t_c.t_take = now; // the job stays open (SP50 and SPUOUT test it), its length counts from here
			}

			t_c.t_close = 0;
			t_c.t_idle = 0;
			t_c.zero_reads = 0;

			for (u32 i = 0; i < 11; i++)
			{
				t_c.c[i] = 0;
			}

			for (u32 i = 0; i < census_kinds; i++)
			{
				t_c.n[i] = 0;
				t_c.us[i] = 0;
				t_c.push[i] = 0;
			}
		}

		if (now - t_c.seen < census_beat_us)
		{
			return;
		}

		t_c.seen = now;

		// Only the first beat after a silence everywhere gets the old stamp (an exchange)
		if (const u64 prev = s_cen_beat_us.exchange(now); now > prev && now - prev > census_silent_us)
		{
			s_cen_last_us.release(now); // first, so no flush prints the old window from here

			for (auto& v : s_cen) v.release(0);
			for (auto& v : s_cen_n) v.release(0);
			for (auto& v : s_cen_us) v.release(0);
			for (auto& v : s_cen_push) v.release(0);
		}
	}

	// SP70 = SPUOUT (X549.2, the Deck's build 1): where a SPURS thread's time goes, above all while it holds no job. The
	// Deck's census books 1.8-2.4 SPUs as "kernel between jobs" and about 1.2 hardware threads run SPU threads with no job.
	// Every SPURS thread's wall time is split two ways at once, per 10 s:
	//   by place: in a job (the census's open job with SP49=1; with SP49 off: pc at or above LS 0x4000 with the job queue
	//   kernel resident); in the engine's job queue kernel (resident at LS 0xA00, no job); in the SPURS kernel or its idle
	//   (pc below 0xA00); in another workload (pc at or above 0xA00 with another module loaded: the audio's);
	//   by host state: guest code running (and any wait not listed); the GETLLAR busy wait (mwaitx / tpause / busy_wait);
	//   the OS wait after it; the event-status busy spin; its OS wait; the SP55 idle sleep; another wait (an event wait
	//   with no LR event, or the stock 200 us sleep that leaves the host to other threads).
	// The place is read at every mark (a wait's start, a job's take and end) and holds for the guest code up to the next
	// mark; a stretch of 0.5-2 s with no mark is booked apart as a gap (the thread was stopped: a load, a pause), a longer
	// one is dropped. Also: the time outside jobs per workload id (wklCurrentId, LS 0x1DC of the SPURS kernel context);
	// the OS waits' wakes (told of a change: how late the SPU ran after the notification; timed out: whether its line
	// changed meanwhile, a missed wake); the top three GETLLAR lines of the busy wait by time.
	// Counting only: no wait, no store to guest memory. Threads of a "...CellSpursKernelGroup" only.
	// 10-s line "vanillad1: SPUOUT 10s".
	enum out_place : u32 { op_job, op_jq, op_spurs, op_other, op_count };
	enum out_host : u32 { oh_run, oh_gbusy, oh_gwait, oh_ebusy, oh_ewait, oh_sleep, oh_owait, oh_count };
	enum out_wake : u32 { ow_told, ow_told_t, ow_told_max, ow_timeout, ow_missed, ow_missed_t, ow_other, ow_count };
	constexpr const char* out_place_names[op_count]{"job", "jq kernel", "SPURS kernel", "other workload"};
	constexpr const char* out_host_names[oh_count]{"run", "getllar busy", "getllar os", "event busy", "event os", "sp55 sleep", "other wait"};
	constexpr u32 out_wids = 18;   // 0-15, 16 = 0x20 (the system service), 17 = any other value
	constexpr u32 out_lines = 8;   // per thread: the GETLLAR lines of the busy wait
	constexpr u32 out_glines = 32; // shared (the last slot collects what does not fit)

	// SP74 = JQOUT (X549 join): what the job queue kernel's run outside jobs is for. SPUOUT books it as "jq kernel run"
	// (0.6-1.7 SPUs on the Deck) and the kept-out SPUs' run in the system service (0.5-0.85 SPU) without saying how much
	// of it is needed. On SPUOUT's own marks (so SP74 counts only with SP70=1), per 10 s, over the same threads:
	//   every run stretch of the job queue kernel (the guest code from one mark to the next, the place read at its start
	//   being the kernel's) by how it ends: a job taken (the census's take with SP49=1, else the next mark is in a job),
	//   the SP55 idle sleep, a GETLLAR wait (busy or OS), an event wait (busy, OS, or the other waits), the SPURS kernel
	//   (pc below 0xA00, the same workload id), a workload change (another workload id, or another module), other;
	//   per job taken (SP49=1 only): the kernel's run from this SPU's previous job's end to this take (the dispatch);
	//   the top 8 pcs at which the kernel's stretches end, by time (slots as SPUOUT's busy lines);
	//   the kept-out SPUs (workload id 0x20, the system service, not in a job): their OS event waits by what ended them
	//   (told: the waiter variable was notified during it; changed: the line changed with no notification; timeout;
	//   other), and the run that followed each up to the next mark: work taken (the next mark is in a job, in the job
	//   queue kernel, or under another workload id) or fruitless (back to a wait under 0x20).
	// Counting only. Line "vanillad1: JQOUT 10s", printed right after SPUOUT's, from the same window.
	constexpr u32 je_job = 0, je_sleep = 1, je_getllar = 2, je_event = 3, je_spurs = 4, je_wkl = 5, je_other = 6, je_count = 7;
	constexpr const char* je_names[je_count]{"job", "sp55 sleep", "getllar", "event", "spurs kernel", "workload change", "other"};
	constexpr u32 jk_told = 0, jk_changed = 1, jk_timeout = 2, jk_other = 3, jk_count = 4;
	constexpr const char* jk_names[jk_count]{"told", "changed unnotified", "timeout", "other"};
	constexpr u32 jd_bins = 6; // the dispatch's histogram: under 25 us, 25-50, 50-100, 100-200, 200-400, 400 and more
	// The counters (per thread out_state::j, shared s_jq) by index range
	constexpr u32 jc_end_n = 0, jc_end_t = jc_end_n + je_count, jc_dsp_n = jc_end_t + je_count, jc_dsp_t = jc_dsp_n + 1;
	constexpr u32 jc_dsp_h = jc_dsp_t + 1, jc_k_n = jc_dsp_h + jd_bins, jc_k_t = jc_k_n + jk_count, jc_k_run = jc_k_t + jk_count;
	constexpr u32 jc_took_n = jc_k_run + jk_count, jc_took_t = jc_took_n + 1, jc_fruit_n = jc_took_t + 1, jc_fruit_t = jc_fruit_n + 1;
	constexpr u32 jc_count = jc_fruit_t + 1;
	constexpr u32 jq_pcs = 8;   // per thread: the pcs at which the kernel's stretches end (the last slot is the rest)
	constexpr u32 jq_gpcs = 32; // shared (the last slot collects what does not fit)

	// SP85 = JQSW (X549 build 2): what the 0.6 ms of a workload change (1.0 ms when it ends at the kept-out wait, pc 0x011a8)
	// and the 0.45 ms of the way back are made of, on the Deck. Rides JQOUT's marks (needs SP70=1 and SP74=1). Two classes of
	// run stretch, decided at the stretch's end (jq_mark): 0 = the job queue kernel's stretches JQOUT classes "workload
	// change"; 1 = the way back, the run after a kept-out SPU's OS event wait that JQOUT classes "work taken". Per class:
	// count, ms, a histogram of the stretch length, the emulator sites inside (vd1_live.h sw_kind; count, host ms, bytes),
	// the stop codes, the pcs the stretches started at (where the wait or the census mark before them was), and with SP85=2
	// on Linux the thread's own CPU time over the stretches (wall minus CPU = the host did not run the thread).
	constexpr u32 sw_classes = 2;
	constexpr u32 sw_bins = 6;   // stretch us: under 100, 100-250, 250-500, 500-1000, 1000-2000, 2000 and more
	constexpr u32 sw_tcodes = 8; // per thread and class: stop codes (the last slot is the rest)
	constexpr u32 sw_tpcs = 8;   // per thread and class: start pcs (the last slot is the rest)
	constexpr u32 sw_gcodes = 16, sw_gpcs = 32; // shared, per class (the last slot collects what does not fit)
	constexpr u32 sw_kinds = static_cast<u32>(vd1::sw_count);
	constexpr u32 sw_outer = static_cast<u32>(vd1::sw_outer_count);
	constexpr const char* sw_class_names[sw_classes]{"workload change", "way back"};
	constexpr const char* sw_names[sw_kinds]{"get", "put", "list", "getllar", "putllc ok", "putllc failed", "putlluc", "mfc other",
		"rdch", "wrch", "stop", "dispatch", "branch patch", "memcpy", "analyse", "compile", "verify failed", "cap wait", "cap 300us sleep", "cap timeout"};

	struct sw_class_state
	{
		bool dirty;
		u32 start_pc; // the pc at the current stretch's start (the mark before it)
		u64 cpu0;     // SP85=2: the thread's CPU ns at the current stretch's start (0 = none)
		u64 n[sw_classes], t[sw_classes], h[sw_classes][sw_bins], cpu_n[sw_classes], cpu[sw_classes], cpu_wall[sw_classes];
		u64 sn[sw_classes][sw_kinds], st[sw_classes][sw_kinds], sb[sw_classes][sw_kinds];
		u32 code[sw_classes][sw_tcodes];
		u64 code_n[sw_classes][sw_tcodes], code_t[sw_classes][sw_tcodes];
		u32 pc[sw_classes][sw_tpcs];
		u64 pc_n[sw_classes][sw_tpcs], pc_t[sw_classes][sw_tpcs];
	};

	static thread_local sw_class_state t_sc{};
	static atomic_t<u64> s_sw_n[sw_classes]{}, s_sw_t[sw_classes]{}, s_sw_h[sw_classes * sw_bins]{};
	static atomic_t<u64> s_sw_cpu_n[sw_classes]{}, s_sw_cpu[sw_classes]{}, s_sw_cpu_wall[sw_classes]{};
	static atomic_t<u64> s_sw_sn[sw_classes * sw_kinds]{}, s_sw_st[sw_classes * sw_kinds]{}, s_sw_sb[sw_classes * sw_kinds]{};
	static atomic_t<u64> s_sw_ckey[sw_classes * sw_gcodes]{}, s_sw_cn[sw_classes * sw_gcodes]{}, s_sw_ct[sw_classes * sw_gcodes]{};
	static atomic_t<u64> s_sw_pkey[sw_classes * sw_gpcs]{}, s_sw_pn[sw_classes * sw_gpcs]{}, s_sw_pt[sw_classes * sw_gpcs]{};

	// The thread's own CPU time, ns (Linux only; 0 elsewhere: the field prints n/a)
	static u64 sw_cpu_ns()
	{
#ifdef __linux__
		timespec ts{};

		if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0)
		{
			return static_cast<u64>(ts.tv_sec) * 1'000'000'000ull + static_cast<u64>(ts.tv_nsec);
		}
#endif
		return 0;
	}

	// SP86 = KOTELL (X549 build 2): the kept-out SPU's tell with nothing to take (vd1_kt below; the counters here)
	constexpr u32 kr_lock = 0, kr_time = 1, kr_field = 2, kr_exit = 3, kr_msg = 4, kr_signal = 5, kr_flag = 6, kr_ready = 7, kr_count = 8;
	constexpr const char* kr_names[kr_count]{"locked or moving", "same time (data only)", "another field changed", "exit if no work",
		"system service message", "workload signal", "workload flag", "a workload ready with room"};
	// counters: tested by cause (told, unnotified, unknown), let through by reason, said nothing, swallowed, delivered at the
	// deadline, a swallow ended by a later wake, and the runs after (check mode: nothing -> fruitless / taken / taken with the
	// line unchanged since the test; a wake -> taken / fruitless; a deadline delivery -> taken / fruitless), verdicts lost
	constexpr u32 kc_tested = 0, kc_told = 1, kc_unnot = 2, kc_unknown = 3, kc_reason = 4, kc_nothing = kc_reason + kr_count;
	constexpr u32 kc_swallow = kc_nothing + 1, kc_deadline = kc_swallow + 1, kc_later = kc_deadline + 1;
	constexpr u32 kc_nf = kc_later + 1, kc_nt = kc_nf + 1, kc_nt_same = kc_nt + 1, kc_wt = kc_nt_same + 1, kc_wf = kc_wt + 1;
	constexpr u32 kc_dt = kc_wf + 1, kc_df = kc_dt + 1, kc_lost = kc_df + 1;
	constexpr u32 kc_rcap = kc_lost + 1; // let through as "ready with room" while the host's cap was full (spurs_running >= max_run)
	constexpr u32 kc_count = kc_rcap + 1;

	struct kt_state
	{
		u64 c[kc_count];
		u32 pend;       // a verdict whose next run is not classed yet: 0 none, 1 nothing (SP86=2), 2 a wake, 3 a deadline delivery
		u64 pend_rtime; // the line's time at the test
		u32 pend_addr;
		alignas(16) u8 pend_line[128]; // the line at a "nothing" (SP86=2), for the first misses' examples
		u8 pend_ls[0x20];               // and LS 0x180-0x19f (wklLocContention, wklLocPendingContention)
		u8 pend_prio[0x10];             // LS 0x1a0 (priority)
		u32 pend_run;                   // LS 0x1ec (wklRunnable1 << 16 | wklRunnable2)
		u32 pend_spu;                   // LS 0x1c8 (spuNum)
	};

	static thread_local kt_state t_kt{};
	static atomic_t<u64> s_kt[kc_count]{};
	static atomic_t<u32> s_kt_flags1{0xffffffffu}, s_kt_examples{0};

	struct out_state
	{
		u8 eligible;     // 0 not known yet, 1 a SPURS thread, 2 not
		bool on;         // last is valid
		u32 place, wid, open; // the place and workload id read at the last mark; the open wait (oh_run = none)
		u64 last, t0, flushed;
		u32 window;      // the window this thread last flushed into
		u64 n[op_count][oh_count], t[op_count][oh_count];
		u64 wid_t[out_wids];
		u64 gap_n, gap_t; // gaps
		u64 w[ow_count];
		u32 l_addr[out_lines], l_pc[out_lines], l_place[out_lines];
		u64 l_t[out_lines];
		// SP74 = JQOUT
		u64 j[jc_count];
		u64 j_dsp;        // the kernel's run since this SPU's last job ended
		bool j_dsp_on;    // j_dsp is counting (a job ended, no take or gap since)
		u32 j_follow;     // a kept-out wake's kind + 1, the run after it not booked yet (0 = none)
		u32 j_pc[jq_pcs]; // pc | 1 (0 = a free slot, 0xffffffff = the rest)
		u64 j_pn[jq_pcs], j_pt[jq_pcs];
	};

	static thread_local out_state t_o{};
	constexpr u32 out_cells = static_cast<u32>(op_count) * static_cast<u32>(oh_count);
	static atomic_t<u64> s_out_n[out_cells]{}, s_out_t[out_cells]{};
	static atomic_t<u64> s_out_wid[out_wids]{}, s_out_gap[2]{}, s_out_w[ow_count]{};
	// The busy lines: a slot's key is (window generation << 32) | line, so each window ranks its own lines and a slot of an
	// older window is free to take (a flush racing the print can misplace at most its own 20 ms); the last slot is "the rest"
	static atomic_t<u64> s_out_lkey[out_glines]{};
	static atomic_t<u32> s_out_lpc[out_glines]{}, s_out_lplace[out_glines]{};
	static atomic_t<u64> s_out_lt[out_glines]{};
	static atomic_t<u32> s_out_lgen{1};
	static atomic_t<u64> s_out_last_us{0}, s_out_active_us{0};
	static atomic_t<u32> s_out_window{1}, s_out_threads{0};
	// SP74 = JQOUT: its counters, and its end pcs keyed like the busy lines (generation << 32 | pc, the same generation)
	static atomic_t<u64> s_jq[jc_count]{};
	static atomic_t<u64> s_jq_pkey[jq_gpcs]{}, s_jq_pn[jq_gpcs]{}, s_jq_pt[jq_gpcs]{};

	// Ticks: the TSC when its rate is known, else microseconds
	static u64 out_freq()
	{
		static const u64 s_freq = utils::get_tsc_freq() ? utils::get_tsc_freq() : 1'000'000;
		return s_freq;
	}

	static u64 out_now()
	{
		return utils::get_tsc_freq() ? utils::get_tsc() : get_system_time();
	}

	static bool out_eligible(const spu_thread& spu)
	{
		if (!t_o.eligible) [[unlikely]]
		{
			t_o.eligible = spu.group && spu.group->name.ends_with("CellSpursKernelGroup") ? 1 : 2;
		}

		return t_o.eligible == 1;
	}

	static u32 out_classify(const spu_thread& spu)
	{
		if (t_c.t_take && vd1::live(vd1::lf::SP49))
		{
			return op_job;
		}

		const u32 pc = spu.pc;

		if (pc < ls_kernel)
		{
			return op_spurs;
		}

		if (kernel_resident(spu))
		{
			return pc >= ls_job && !vd1::live(vd1::lf::SP49) ? op_job : op_jq;
		}

		return op_other;
	}

	static u32 out_wid(const spu_thread& spu)
	{
		const u32 id = spu._ref<u32>(0x1dc);
		return id < 16u ? id : id == 0x20u ? 16u : 17u;
	}

	static void out_book(u64 d, u32 host)
	{
		const u64 f = out_freq();

		if (host == oh_run && d > f / 2)
		{
			t_o.gap_n++;
			t_o.gap_t += d;
			return;
		}

		t_o.n[t_o.place][host]++;
		t_o.t[t_o.place][host] += d;

		if (t_o.place != op_job)
		{
			t_o.wid_t[t_o.wid] += d;
		}
	}

	static void out_flush(u64 now);

	// SP85 = JQSW: at a mark, the open outer site's clock up to now goes into the scratch of the stretch that ends, and pauses
	static void sw_cut(u64 now)
	{
		auto& s = vd1_swi::t_sw;

		if (s.open != vd1_swi::sw_none && s.t0)
		{
			const u64 c = now > s.t0 ? now - s.t0 : 0;
			s.t[s.open] += c;
			s.cut_t += c;
			s.t0 = 0;
		}
	}

	// SP85 = JQSW: a run stretch starts (a wait ended, or a census mark): the open site's clock runs again; SP85=2: CPU stamp
	static void sw_start(u64 now, u32 v)
	{
		auto& s = vd1_swi::t_sw;

		if (s.open != vd1_swi::sw_none && !s.t0)
		{
			s.t0 = now;
		}

		t_sc.cpu0 = v == 2 ? sw_cpu_ns() : 0;
	}

	// SP85 = JQSW: the stretch (d ticks) ended in class cls: the scratch is added to the class (jq_mark, before the scratch is
	// zeroed by sw_after_mark)
	static void sw_book(u32 cls, u64 d, u64 cpu_now)
	{
		const auto& s = vd1_swi::t_sw;
		auto& c = t_sc;
		c.dirty = true;
		c.n[cls]++;
		c.t[cls] += d;

		const u64 us = d / std::max<u64>(out_freq() / 1'000'000, 1);
		const u32 bin = us < 100u ? 0u : us < 250u ? 1u : us < 500u ? 2u : us < 1000u ? 3u : us < 2000u ? 4u : 5u;
		c.h[cls][bin]++;

		for (u32 k = 0; k < sw_kinds; k++)
		{
			c.sn[cls][k] += s.n[k];
			c.st[cls][k] += s.t[k];
			c.sb[cls][k] += s.b[k];
		}

		for (u32 i = 0; i < vd1_swi::sw_codes; i++)
		{
			if (!s.code_n[i])
			{
				continue;
			}

			u32 k = 0;

			while (k < sw_tcodes - 1 && c.code_n[cls][k] && c.code[cls][k] != s.code[i])
			{
				k++;
			}

			c.code[cls][k] = k == sw_tcodes - 1 ? 0xffffffffu : s.code[i];
			c.code_n[cls][k] += s.code_n[i];
			c.code_t[cls][k] += s.code_t[i];
		}

		u32 p = 0;

		while (p < sw_tpcs - 1 && c.pc_n[cls][p] && c.pc[cls][p] != c.start_pc)
		{
			p++;
		}

		c.pc[cls][p] = p == sw_tpcs - 1 ? 0xffffffffu : c.start_pc;
		c.pc_n[cls][p]++;
		c.pc_t[cls][p] += d;

		if (c.cpu0 && cpu_now >= c.cpu0)
		{
			c.cpu_n[cls]++;
			c.cpu[cls] += cpu_now - c.cpu0;
			c.cpu_wall[cls] += d;
		}
	}

	// SP85 = JQSW: after every mark with SP74=1 (out_begin, out_place): the flag follows SP85, the scratch is emptied, the next
	// stretch's start pc is noted; starts: the next stretch starts now (a census mark; at a wait's start it starts at out_end)
	static void sw_after_mark(u32 pc, u64 now, bool starts)
	{
		const bool was = vd1::g_sw_on != 0;
		const u32 v = vd1::live(vd1::lf::SP85);

		if (!was && !v)
		{
			return;
		}

		vd1::g_sw_on = v != 0;
		auto& s = vd1_swi::t_sw;

		for (u32 k = 0; k < sw_kinds; k++)
		{
			s.n[k] = 0;
			s.t[k] = 0;
			s.b[k] = 0;
		}

		for (u32 i = 0; i < vd1_swi::sw_codes; i++)
		{
			s.code[i] = 0;
			s.code_n[i] = 0;
			s.code_t[i] = 0;
		}

		t_sc.start_pc = pc;
		t_sc.cpu0 = 0;

		if (!v)
		{
			s.open = vd1_swi::sw_none; // an open site closes uncounted (its sw_close still counts; harmless)
			s.t0 = 0;
			return;
		}

		if (starts)
		{
			sw_start(now, v);
		}
	}

	// SP86 = KOTELL (X549 build 2): the run after a tested wake ended at this mark (place, wid, pc read at it): did it take work.
	// "Nothing" (SP86=2) followed by work taken is a miss of the test: the first three are printed with the line as tested.
	static void kt_follow(u32 place, u32 wid, u32 pc)
	{
		const u32 pend = std::exchange(t_kt.pend, 0);
		const bool took = place == op_job || place == op_jq || wid != 16u;

		if (pend == 2)
		{
			t_kt.c[took ? kc_wt : kc_wf]++;
			return;
		}

		if (pend == 3)
		{
			t_kt.c[took ? kc_dt : kc_df]++;
			return;
		}

		if (pend != 1)
		{
			return;
		}

		if (!took)
		{
			t_kt.c[kc_nf]++;
			return;
		}

		t_kt.c[kc_nt]++;

		// Did the line change between the test and this mark (then the work may have come after the test: not proved a miss)
		const bool same = (vm::reservation_acquire(t_kt.pend_addr).load() & -128) == t_kt.pend_rtime;
		t_kt.c[kc_nt_same] += same;

		if (s_kt_examples.fetch_add(1) >= 3)
		{
			return;
		}

		std::string line, ls, prio;

		for (u32 i = 0; i < 128; i++)
		{
			fmt::append(line, "%s%02x", i && i % 16 == 0 ? " " : "", t_kt.pend_line[i]);
		}

		for (u32 i = 0; i < 0x20; i++)
		{
			fmt::append(ls, "%s%02x", i == 0x10 ? " " : "", t_kt.pend_ls[i]);
		}

		for (u32 i = 0; i < 0x10; i++)
		{
			fmt::append(prio, "%02x", t_kt.pend_prio[i]);
		}

		spu_log.warning("vanillad1: KOTELL miss: SP86=2 said nothing at line time 0x%llx, the next run took work (place %s, wid index %u, pc 0x%05x), the line %s since the test; "
			"line +0x00..0x7f: %s; LS 0x180 loc contention, loc pending: %s; LS 0x1a0 priority: %s; LS 0x1ec runnable 0x%08x; LS 0x1c8 spuNum %u",
			t_kt.pend_rtime, out_place_names[std::min<u32>(place, op_count - 1)], wid, pc, same ? "unchanged" : "changed", line, ls, prio, t_kt.pend_run, t_kt.pend_spu);
	}

	// SP74 = JQOUT: a mark (a wait starts: host; a census mark: oh_count) ends the run stretch since the last mark, the one
	// SPUOUT books as run; place, wid, pc: read at this mark. Called before SPUOUT books it, while t_o holds its start.
	static void jq_mark(u64 now, u32 host, u32 place, u32 wid, u32 pc)
	{
		// X549 build 2: JQSW (SP85): the open site's clock up to this mark belongs to the stretch that ends here
		const bool sw = vd1::g_sw_on != 0;

		if (sw) [[unlikely]]
		{
			sw_cut(now);
		}

		// The first mark, or a gap (neither booked as run by SPUOUT): nothing, and what was pending is dropped
		if (!t_o.on || now - t_o.last > out_freq() / 2)
		{
			t_o.j_dsp_on = false;
			t_o.j_follow = 0;

			if (t_kt.pend) [[unlikely]]
			{
				t_kt.pend = 0;
				t_kt.c[kc_lost]++;
			}

			return;
		}

		const u64 d = now - t_o.last;
		const u64 cpu_now = sw && t_sc.cpu0 ? sw_cpu_ns() : 0;

		// X549 build 2: KOTELL (SP86): what the run after a tested wake did
		if (t_kt.pend) [[unlikely]]
		{
			kt_follow(place, wid, pc);
		}

		// The run after a kept-out SPU's OS wake: did it take work
		if (t_o.j_follow)
		{
			const u32 k = t_o.j_follow - 1;
			const bool took = place == op_job || place == op_jq || wid != 16u;
			t_o.j[jc_k_run + k] += d;
			t_o.j[took ? jc_took_n : jc_fruit_n]++;
			t_o.j[took ? jc_took_t : jc_fruit_t] += d;
			t_o.j_follow = 0;

			// X549 build 2: JQSW (SP85): the way back
			if (sw && took) [[unlikely]]
			{
				sw_book(1, d, cpu_now);
			}
		}

		if (t_o.place != op_jq)
		{
			return;
		}

		u32 end = je_other;

		if (place == op_job)
		{
			end = je_job;
		}
		else if (wid != t_o.wid || place == op_other)
		{
			end = je_wkl;
		}
		else if (place == op_spurs)
		{
			end = je_spurs;
		}
		else if (host == oh_sleep)
		{
			end = je_sleep;
		}
		else if (host == oh_gbusy || host == oh_gwait)
		{
			end = je_getllar;
		}
		else if (host == oh_ebusy || host == oh_ewait || host == oh_owait)
		{
			end = je_event;
		}

		t_o.j[jc_end_n + end]++;
		t_o.j[jc_end_t + end] += d;

		// X549 build 2: JQSW (SP85): the workload change
		if (sw && end == je_wkl) [[unlikely]]
		{
			sw_book(0, d, cpu_now);
		}

		// The pc it ended at
		const u32 key = pc | 1u;
		u32 i = 0;

		while (i < jq_pcs - 1 && t_o.j_pc[i] != key && t_o.j_pc[i])
		{
			i++;
		}

		t_o.j_pc[i] = i == jq_pcs - 1 ? 0xffffffffu : key;
		t_o.j_pn[i]++;
		t_o.j_pt[i] += d;

		// The dispatch: the kernel's run from the last job's end on this SPU up to this take
		if (t_o.j_dsp_on)
		{
			t_o.j_dsp += d;

			if (end == je_job)
			{
				const u64 us = t_o.j_dsp / std::max<u64>(out_freq() / 1'000'000, 1);
				const u32 bin = us < 25u ? 0u : us < 50u ? 1u : us < 100u ? 2u : us < 200u ? 3u : us < 400u ? 4u : 5u;
				t_o.j[jc_dsp_n]++;
				t_o.j[jc_dsp_t] += t_o.j_dsp;
				t_o.j[jc_dsp_h + bin]++;
				t_o.j_dsp_on = false;
			}
		}
	}

	// The guest code since the last mark is booked to the place read then; a stretch over 2 s is dropped (SP70 was off)
	static void out_book_run(u64 now)
	{
		if (t_o.on && now - t_o.last <= out_freq() * 2)
		{
			out_book(now - t_o.last, oh_run);
		}

		t_o.on = true;
	}

	static void out_begin(spu_thread& spu, u32 host)
	{
		if (!out_eligible(spu))
		{
			return;
		}

		const u64 now = out_now();
		const u32 place = out_classify(spu);
		const u32 wid = out_wid(spu);

		if (vd1::live(vd1::lf::SP74)) [[unlikely]]
		{
			jq_mark(now, host, place, wid, spu.pc); // X549 join: JQOUT (SP74), before the stretch is booked
			sw_after_mark(spu.pc, now, false);      // X549 build 2: JQSW (SP85); the next stretch starts at out_end
		}
		else if (vd1::g_sw_on) [[unlikely]]
		{
			vd1::g_sw_on = 0; // X549 build 2: JQSW needs SP74
		}

		out_book_run(now);
		t_o.place = place;
		t_o.wid = wid;
		t_o.t0 = now;
		t_o.open = host;
	}

	// The open wait ends. waiter: the reservation waiter variable it slept on (umax = none); changed: its line holds other
	// data or another time now; timeout_us: the wait's bound
	static u64 out_end(u32 waiter = umax, bool changed = false, u64 timeout_us = 0)
	{
		if (t_o.open == oh_run)
		{
			return 0;
		}

		const u64 now = out_now();
		const u64 d = now - t_o.t0;
		out_book(d, t_o.open);

		if (waiter < 1024 && utils::get_tsc_freq())
		{
			const u64 told = vm::g_vd1_notify_tsc[waiter];

			if (told >= t_o.t0 && told <= now)
			{
				t_o.w[ow_told]++;
				t_o.w[ow_told_t] += now - told;
				t_o.w[ow_told_max] = std::max(t_o.w[ow_told_max], now - told);
			}
			else if (timeout_us && d >= timeout_us * (out_freq() / 1'000'000) * 9 / 10)
			{
				t_o.w[ow_timeout]++;

				if (changed)
				{
					t_o.w[ow_missed]++;
					t_o.w[ow_missed_t] += d;
				}
			}
			else
			{
				t_o.w[ow_other]++;
			}
		}

		// X549 join: JQOUT (SP74): a kept-out SPU's OS event wait (workload id 0x20, no job) by what ended it; the run after
		// it is booked at the next mark (jq_mark)
		if (t_o.open == oh_ewait && t_o.wid == 16u && t_o.place != op_job && vd1::live(vd1::lf::SP74)) [[unlikely]]
		{
			u32 k = jk_other;

			if (waiter < 1024u && utils::get_tsc_freq())
			{
				const u64 told = vm::g_vd1_notify_tsc[waiter];

				if (told >= t_o.t0 && told <= now)
				{
					k = jk_told;
				}
				else if (changed)
				{
					k = jk_changed;
				}
				else if (timeout_us && d >= timeout_us * (out_freq() / 1'000'000) * 9 / 10)
				{
					k = jk_timeout;
				}
			}

			t_o.j[jc_k_n + k]++;
			t_o.j[jc_k_t + k] += d;
			t_o.j_follow = k + 1;
		}

		// X549 build 2: JQSW (SP85): the run stretch starts here
		if (vd1::g_sw_on) [[unlikely]]
		{
			sw_start(now, vd1::live(vd1::lf::SP85));
		}

		t_o.last = now;
		t_o.open = oh_run;
		out_flush(now);
		return d;
	}

	// The census moved this SPU into or out of a job (SP49): the guest code so far is the old place's
	// (pc: where, for JQOUT)
	static void out_place(u32 place, u32 pc)
	{
		if (!vd1::live(vd1::lf::SP70) || t_o.eligible != 1 || t_o.open != oh_run)
		{
			return;
		}

		const u64 now = out_now();
		const bool jq = vd1::live(vd1::lf::SP74) != 0;

		if (jq) [[unlikely]]
		{
			jq_mark(now, oh_count, place, t_o.wid, pc); // X549 join: JQOUT (SP74)
			sw_after_mark(pc, now, true);               // X549 build 2: JQSW (SP85); the next stretch starts now
		}
		else if (vd1::g_sw_on) [[unlikely]]
		{
			vd1::g_sw_on = 0; // X549 build 2: JQSW needs SP74
		}

		out_book_run(now);
		t_o.place = place;
		t_o.last = now;

		// X549 join: JQOUT (SP74): a job ended, the dispatch to the next take counts from here
		if (jq && place == op_jq) [[unlikely]]
		{
			t_o.j_dsp_on = true;
			t_o.j_dsp = 0;
		}
	}

	// SP86 = KOTELL (X549 build 2): the kept-out SPU's tell with nothing to take. Called by the event-status wait's loop
	// (spu_thread::get_ch_value, SPU_RdEventStat) when its reserved line's time moved, before the lost-reservation event is
	// given to the guest. Only for a SPURS kernel thread waiting on the SPURS line (raddr == spurs_addr, the instance's first
	// 128 bytes) with the event mask LR alone, under the system service (LS 0x1dc == 0x20) outside a job (pc < 0x4000), its
	// kernel context naming this instance (LS 0x1c0). The line is read consistently (unlocked time, the copy, the same time,
	// the copy equal to memory again); then "nothing" only if every one of these is false (each true one lets the wake
	// through, counted by reason):
	//   the line was locked or moved while read; the time moved but the data did not change; any byte the test does not
	//   read changed since the guest's own GETLLAR (0x40-0x72: wklMinContention, wklMaxContention, wklFlag, wklSignal1,
	//   sysSrvMessage; 0x74-0x7f: flags1, sysSrvTraceControl, nSpus, wklFlagReceiver, wklSignal2, x7A); flags1 has
	//   SF1_EXIT_IF_NO_WORK; sysSrvMessage is not 0 (any SPU); a workload signal is set (any); wklFlag.flag is 0 with a
	//   receiver below 32; a workload ready with room, by the union of both kernels' rules and the idle handler's
	//   (cellSpursSpu.cpp spursKernel1SelectWorkload / spursKernel2SelectWorkload / spursSysServiceIdleHandler), with
	//   every workload taken as runnable with a priority (LS 0x1ec / 0x1a0 are not read) and the contention lowered by
	//   this SPU's own wklLocContention (LS 0x180): SPURS1 max > used and ready + idle > used; SPURS2, each 4-bit half,
	//   max > used and ready > used.
	// The bytes 0x00-0x3f (ready counts, contention, pending contention) and 0x73 (spuIdling) are what may change for
	// "nothing". SP86=2: never swallows; a "nothing" is remembered and the next mark (jq_mark, needs SP70=1 and SP74=1)
	// says whether the guest's run after it took work (a miss). SP86=1: swallows a "nothing": the reservation is moved to the
	// line as read (rtime, rdata), so the wait goes on for the next change, and the lost-reservation event is given at the
	// latest 200 us (the SPURS line wait's bound) after the first swallowed change (deadline; the caller checks it).
	// Returns true to swallow.
	static bool kt_filter(spu_thread& spu, u32 mode, const spu_rdata_t& mem, u64& deadline)
	{
		const u32 addr = spu.raddr;

		if (!addr || addr != spu.spurs_addr || spu.pc >= ls_job || static_cast<u32>(spu._ref<u32>(0x1dc)) != 0x20u ||
			static_cast<u64>(spu._ref<u64>(0x1c0)) != addr)
		{
			if (deadline)
			{
				deadline = 0;
				t_kt.c[kc_later]++;
			}

			return false;
		}

		t_kt.c[kc_tested]++;

		// What ended the wait (SPUOUT's notify stamps, SP70=1): told since the last wait began, or not
		u32 cause = kc_unknown;

		if (vd1::live(vd1::lf::SP70) && utils::get_tsc_freq() && t_o.t0)
		{
			const auto waiter = vm::reservation_notifier(addr, spu.rtime);
			const u64 told = vm::g_vd1_notify_tsc[waiter - vm::g_resrv_waiters_count.data()];
			cause = told >= t_o.t0 ? kc_told : kc_unnot;
		}

		t_kt.c[cause]++;

		if (t_kt.pend) [[unlikely]]
		{
			t_kt.c[kc_lost]++; // the last verdict's run was not classed (no mark since, or SP74=0)
			t_kt.pend = 0;
		}

		const u64 rtime_at = vm::reservation_acquire(addr).load();

		const auto let = [&](u32 reason) -> bool
		{
			t_kt.c[kc_reason + reason]++;
			t_kt.pend = 2;

			if (deadline)
			{
				deadline = 0;
				t_kt.c[kc_later]++;
			}

			return false;
		};

		if (rtime_at & 127)
		{
			return let(kr_lock);
		}

		alignas(64) spu_rdata_t line;
		mov_rdata(line, mem);
		atomic_fence_acquire();

		if (vm::reservation_acquire(addr).load() != rtime_at)
		{
			return let(kr_lock);
		}

		if (rtime_at == spu.rtime)
		{
			return let(kr_time);
		}

		const auto nl = reinterpret_cast<const u8*>(line);
		const auto ol = reinterpret_cast<const u8*>(spu.rdata);

		if (std::memcmp(nl + 0x40, ol + 0x40, 0x33) != 0 || std::memcmp(nl + 0x74, ol + 0x74, 0x0c) != 0)
		{
			return let(kr_field);
		}

		const u32 flags1 = nl[0x74];

		if (s_kt_flags1.load() != flags1)
		{
			s_kt_flags1.release(flags1);
		}

		if (flags1 & 0x80u)
		{
			return let(kr_exit);
		}

		if (nl[0x72])
		{
			return let(kr_msg);
		}

		if (nl[0x70] | nl[0x71] | nl[0x78] | nl[0x79])
		{
			return let(kr_signal);
		}

		const u32 flag = u32{nl[0x6c]} << 24 | u32{nl[0x6d]} << 16 | u32{nl[0x6e]} << 8 | u32{nl[0x6f]};

		if (flag == 0 && nl[0x77] < 32u)
		{
			return let(kr_flag);
		}

		const u8* loc = spu._ptr<u8>(0x180);

		// A workload ready with room; also counted when the host's own cap (Max SPURS Threads: group->spurs_running at
		// max_run) was full then, where the guest's way out of idle waits in the PUTLLC at LS 0x11e4
		const auto ready = [&]() -> bool
		{
			if (spu.group && spu.group->spurs_running.load() >= spu.group->max_run)
			{
				t_kt.c[kc_rcap]++;
			}

			return let(kr_ready);
		};

		for (u32 j = 0; j < 16; j++)
		{
			const u32 rc1 = nl[j], rc2 = nl[0x10 + j], cur = nl[0x20 + j], mx = nl[0x50 + j], lc = loc[j];

			// SPURS1 (kernel 1, the idle handler): byte counts, ready clamped to 8 as the kernel does
			const u32 used1 = cur - std::min(lc, cur);

			if (mx > used1 && std::min(rc1, 8u) + std::min(rc2, 8u) > used1)
			{
				return ready();
			}

			// SPURS2 (kernel 2): wid j in the low halves, wid j + 16 in the high halves
			const u32 used_lo = (cur & 15u) - std::min(lc & 15u, cur & 15u);
			const u32 used_hi = (cur >> 4) - std::min(lc >> 4, cur >> 4);

			if (((mx & 15u) > used_lo && rc1 > used_lo) || ((mx >> 4) > used_hi && rc2 > used_hi))
			{
				return ready();
			}
		}

		// The copy must still be the line (a store that does not move the time, e.g. a plain PPU store, could tear it)
		if (!cmp_rdata(line, mem))
		{
			return let(kr_lock);
		}

		t_kt.c[kc_nothing]++;

		if (mode != 1)
		{
			// SP86=2 (and any value but 1): test only, the next run says whether it was right
			t_kt.pend = 1;
			t_kt.pend_rtime = rtime_at;
			t_kt.pend_addr = addr;
			std::memcpy(t_kt.pend_line, nl, 128);
			std::memcpy(t_kt.pend_ls, spu._ptr<u8>(0x180), 0x20);
			std::memcpy(t_kt.pend_prio, spu._ptr<u8>(0x1a0), 0x10);
			t_kt.pend_run = static_cast<u32>(spu._ref<u32>(0x1ec));
			t_kt.pend_spu = static_cast<u32>(spu._ref<u32>(0x1c8));
			return false;
		}

		// SP86=1: the guest's reservation moves to the line as read; it waits on for the next change, at most to the deadline
		spu.rtime = rtime_at;
		mov_rdata(spu.rdata, line);
		t_kt.c[kc_swallow]++;

		if (!deadline)
		{
			deadline = get_system_time() + 200;
		}

		return true;
	}

	// SP86=1: the deadline of a swallowed change passed: the event goes to the guest now
	static void kt_deadline_hit()
	{
		t_kt.c[kc_deadline]++;
		t_kt.pend = 3;
	}

	// The GETLLAR busy wait's line (after out_end)
	static void out_line(u32 addr, u32 pc, u64 d)
	{
		if (!d)
		{
			return;
		}

		u32 i = 0;

		while (i < out_lines - 1 && t_o.l_addr[i] != addr && t_o.l_addr[i])
		{
			i++;
		}

		t_o.l_addr[i] = i == out_lines - 1 ? 0xffffffffu : addr;
		t_o.l_pc[i] = pc;
		t_o.l_place[i] = t_o.place;
		t_o.l_t[i] += d;
	}

	struct out_scope
	{
		bool on;

		out_scope(spu_thread& spu, u32 host)
			: on(vd1::live(vd1::lf::SP70) != 0)
		{
			if (on) [[unlikely]]
			{
				out_begin(spu, host);
			}
		}

		~out_scope()
		{
			if (on) [[unlikely]]
			{
				out_end();
			}
		}
	};

	// X549 build 2: a shared slot for key (gen << 32 | value) among count slots, as SPUOUT's busy lines (the last slot is the rest)
	static u32 sw_slot(atomic_t<u64>* keys, u32 count, u64 key)
	{
		const u64 gen = key >> 32;
		u32 k = 0;

		for (; k < count - 1; k++)
		{
			const u64 have = keys[k].load();

			if (have == key || ((have >> 32) != gen && (keys[k].compare_and_swap_test(have, key) || keys[k].load() == key)))
			{
				break;
			}
		}

		return k;
	}

	// X549 build 2: JQSW (SP85): this thread's class totals into the shared counters (out_flush, 50 a second at most)
	static void sw_flush()
	{
		auto& c = t_sc;

		if (!c.dirty)
		{
			return;
		}

		c.dirty = false;
		const u64 gen = s_out_lgen.load();

		for (u32 cls = 0; cls < sw_classes; cls++)
		{
			if (c.n[cls]) s_sw_n[cls] += std::exchange(c.n[cls], 0);
			if (c.t[cls]) s_sw_t[cls] += std::exchange(c.t[cls], 0);
			if (c.cpu_n[cls]) s_sw_cpu_n[cls] += std::exchange(c.cpu_n[cls], 0);
			if (c.cpu[cls]) s_sw_cpu[cls] += std::exchange(c.cpu[cls], 0);
			if (c.cpu_wall[cls]) s_sw_cpu_wall[cls] += std::exchange(c.cpu_wall[cls], 0);

			for (u32 b = 0; b < sw_bins; b++)
			{
				if (c.h[cls][b]) s_sw_h[cls * sw_bins + b] += std::exchange(c.h[cls][b], 0);
			}

			for (u32 k = 0; k < sw_kinds; k++)
			{
				if (c.sn[cls][k]) s_sw_sn[cls * sw_kinds + k] += std::exchange(c.sn[cls][k], 0);
				if (c.st[cls][k]) s_sw_st[cls * sw_kinds + k] += std::exchange(c.st[cls][k], 0);
				if (c.sb[cls][k]) s_sw_sb[cls * sw_kinds + k] += std::exchange(c.sb[cls][k], 0);
			}

			for (u32 i = 0; i < sw_tcodes; i++)
			{
				if (!c.code_n[cls][i]) continue;

				const u32 k = cls * sw_gcodes + sw_slot(s_sw_ckey + cls * sw_gcodes, sw_gcodes, gen << 32 | c.code[cls][i]);
				s_sw_cn[k] += std::exchange(c.code_n[cls][i], 0);
				s_sw_ct[k] += std::exchange(c.code_t[cls][i], 0);
				c.code[cls][i] = 0;
			}

			for (u32 i = 0; i < sw_tpcs; i++)
			{
				if (!c.pc_n[cls][i]) continue;

				const u32 k = cls * sw_gpcs + sw_slot(s_sw_pkey + cls * sw_gpcs, sw_gpcs, gen << 32 | c.pc[cls][i]);
				s_sw_pn[k] += std::exchange(c.pc_n[cls][i], 0);
				s_sw_pt[k] += std::exchange(c.pc_t[cls][i], 0);
				c.pc[cls][i] = 0;
			}
		}
	}

	// X549 build 2: KOTELL (SP86): this thread's counters into the shared ones
	static void kt_flush()
	{
		for (u32 i = 0; i < kc_count; i++)
		{
			if (t_kt.c[i]) s_kt[i] += std::exchange(t_kt.c[i], 0);
		}
	}

	// X549 build 2: a new window with nothing old in it (out_flush, after 2 s with no flush)
	static void sw_clear()
	{
		for (auto& v : s_sw_n) v.release(0);
		for (auto& v : s_sw_t) v.release(0);
		for (auto& v : s_sw_h) v.release(0);
		for (auto& v : s_sw_cpu_n) v.release(0);
		for (auto& v : s_sw_cpu) v.release(0);
		for (auto& v : s_sw_cpu_wall) v.release(0);
		for (auto& v : s_sw_sn) v.release(0);
		for (auto& v : s_sw_st) v.release(0);
		for (auto& v : s_sw_sb) v.release(0);
		for (auto& v : s_sw_cn) v.release(0);
		for (auto& v : s_sw_ct) v.release(0);
		for (auto& v : s_sw_pn) v.release(0);
		for (auto& v : s_sw_pt) v.release(0);
		for (auto& v : s_kt) v.release(0);
	}

	// X549 build 2: JQSW's line (SP85, with SP70=1 and SP74=1), right after JQOUT's; its counters are emptied either way.
	// lgen: the window generation the shared slots were keyed with (SPUOUT's busy lines' generation)
	static void sw_print(u64 lgen, u32 threads, double secs)
	{
		const double ms_per = 1000. / out_freq();
		u64 n[sw_classes], t[sw_classes], h[sw_classes][sw_bins], cpu_n[sw_classes], cpu[sw_classes], cpu_wall[sw_classes];
		u64 sn[sw_classes][sw_kinds], st[sw_classes][sw_kinds], sb[sw_classes][sw_kinds];

		struct key_row
		{
			u32 slot, v;
			u64 n, t;
		};

		key_row crow[sw_classes][sw_gcodes]{};
		key_row prow[sw_classes][sw_gpcs]{};

		for (u32 cls = 0; cls < sw_classes; cls++)
		{
			n[cls] = s_sw_n[cls].exchange(0);
			t[cls] = s_sw_t[cls].exchange(0);
			cpu_n[cls] = s_sw_cpu_n[cls].exchange(0);
			cpu[cls] = s_sw_cpu[cls].exchange(0);
			cpu_wall[cls] = s_sw_cpu_wall[cls].exchange(0);

			for (u32 b = 0; b < sw_bins; b++)
			{
				h[cls][b] = s_sw_h[cls * sw_bins + b].exchange(0);
			}

			for (u32 k = 0; k < sw_kinds; k++)
			{
				sn[cls][k] = s_sw_sn[cls * sw_kinds + k].exchange(0);
				st[cls][k] = s_sw_st[cls * sw_kinds + k].exchange(0);
				sb[cls][k] = s_sw_sb[cls * sw_kinds + k].exchange(0);
			}

			for (u32 k = 0; k < sw_gcodes; k++)
			{
				const u64 key = s_sw_ckey[cls * sw_gcodes + k].load();
				const u64 cn = s_sw_cn[cls * sw_gcodes + k].exchange(0);
				const u64 ct = s_sw_ct[cls * sw_gcodes + k].exchange(0);
				const bool mine = k == sw_gcodes - 1 || (key >> 32) == lgen;
				crow[cls][k] = {k, static_cast<u32>(key), mine ? cn : u64{0}, mine ? ct : u64{0}};
			}

			for (u32 k = 0; k < sw_gpcs; k++)
			{
				const u64 key = s_sw_pkey[cls * sw_gpcs + k].load();
				const u64 pn = s_sw_pn[cls * sw_gpcs + k].exchange(0);
				const u64 pt = s_sw_pt[cls * sw_gpcs + k].exchange(0);
				const bool mine = k == sw_gpcs - 1 || (key >> 32) == lgen;
				prow[cls][k] = {k, static_cast<u32>(key), mine ? pn : u64{0}, mine ? pt : u64{0}};
			}
		}

		if (!vd1::live(vd1::lf::SP85) || !vd1::live(vd1::lf::SP74))
		{
			return;
		}

		const double us_per = 1e6 / out_freq();
		std::string body;

		for (u32 cls = 0; cls < sw_classes; cls++)
		{
			std::string hist, sites, inner, codes, pcs;

			for (u32 b = 0; b < sw_bins; b++)
			{
				fmt::append(hist, "%s%llu", b ? "/" : "", h[cls][b]);
			}

			u64 outer_t = 0;

			for (u32 k = 0; k < sw_kinds; k++)
			{
				std::string& out = k < sw_outer ? sites : inner;
				const bool bytes = k == vd1::sw_get || k == vd1::sw_put || k == vd1::sw_list || k == vd1::sw_memcpy;

				if (k < sw_outer)
				{
					outer_t += st[cls][k];
				}

				if (bytes)
				{
					fmt::append(out, "%s%s %llu:%.2f:%.1f", out.empty() ? "" : ", ", sw_names[k], sn[cls][k], st[cls][k] * ms_per, sb[cls][k] / 1024.);
				}
				else
				{
					fmt::append(out, "%s%s %llu:%.2f", out.empty() ? "" : ", ", sw_names[k], sn[cls][k], st[cls][k] * ms_per);
				}
			}

			std::sort(crow[cls], crow[cls] + sw_gcodes, [](const key_row& a, const key_row& b) { return a.t > b.t || (a.t == b.t && a.n > b.n); });
			std::sort(prow[cls], prow[cls] + sw_gpcs, [](const key_row& a, const key_row& b) { return a.t > b.t; });

			for (u32 k = 0, shown = 0; k < sw_gcodes && shown < 6; k++)
			{
				if (!crow[cls][k].n) continue;

				shown++;

				if (crow[cls][k].slot == sw_gcodes - 1 || crow[cls][k].v == 0xffffffffu)
				{
					fmt::append(codes, " the rest:%llu:%.2f", crow[cls][k].n, crow[cls][k].t * ms_per);
					continue;
				}

				fmt::append(codes, " 0x%x:%llu:%.2f", crow[cls][k].v, crow[cls][k].n, crow[cls][k].t * ms_per);
			}

			for (u32 k = 0, shown = 0; k < sw_gpcs && shown < 6; k++)
			{
				if (!prow[cls][k].n) continue;

				shown++;

				if (prow[cls][k].slot == sw_gpcs - 1 || prow[cls][k].v == 0xffffffffu)
				{
					fmt::append(pcs, " the rest:%llu:%.1f", prow[cls][k].n, prow[cls][k].t * ms_per);
					continue;
				}

				fmt::append(pcs, " 0x%05x:%llu:%.1f", prow[cls][k].v, prow[cls][k].n, prow[cls][k].t * ms_per);
			}

			const double guest = (static_cast<double>(t[cls]) - static_cast<double>(outer_t)) * ms_per;
			std::string cpus = "n/a";

			if (cpu_n[cls])
			{
				cpus = fmt::format("%llu stretches, CPU %.1f ms of %.1f ms (not running %.1f ms)", cpu_n[cls], cpu[cls] / 1e6, cpu_wall[cls] * ms_per,
					cpu_wall[cls] * ms_per - cpu[cls] / 1e6);
			}

			fmt::append(body, "%s%s: %llu stretches, %.1f ms (%.1f us each), us <100/100-250/250-500/500-1000/1000-2000/2000+: %s; "
				"sites count:ms[:KiB]: %s; sites' sum %.1f ms, guest code %.1f ms; inside them count:ms: %s; stop codes code:count:ms:%s; "
				"start pcs pc:count:ms:%s; thread CPU (SP85=2): %s",
				cls ? "; " : "", sw_class_names[cls], n[cls], t[cls] * ms_per, n[cls] ? t[cls] * us_per / n[cls] : 0., hist,
				sites, outer_t * ms_per, guest, inner, codes, pcs, cpus);
		}

		spu_log.warning("vanillad1: JQSW 10s: SP85=%u SP74=%u SP70=%u: threads %u; %s (%.1f s)",
			vd1::live(vd1::lf::SP85), vd1::live(vd1::lf::SP74), vd1::live(vd1::lf::SP70), threads, body, secs);
	}

	// X549 build 2: KOTELL's line (SP86), after JQOUT's (or SPUOUT's when SP74=0); its counters are emptied either way
	static void kt_print(double secs)
	{
		u64 c[kc_count];

		for (u32 i = 0; i < kc_count; i++)
		{
			c[i] = s_kt[i].exchange(0);
		}

		if (!vd1::live(vd1::lf::SP86))
		{
			return;
		}

		std::string reasons;

		for (u32 r = 0; r < kr_count; r++)
		{
			fmt::append(reasons, "%s%s %llu", r ? ", " : "", kr_names[r], c[kc_reason + r]);
		}

		const u32 flags1 = s_kt_flags1.load();

		spu_log.warning("vanillad1: KOTELL 10s: SP86=%u SP70=%u SP74=%u: flags1 0x%02x (32 workloads %s); tested %llu (told %llu, changed unnotified %llu, not known %llu); "
			"let through by reason: %s (ready with the host's cap full %llu); said nothing %llu: swallowed %llu, delivered at the deadline %llu, a swallow ended by a later wake %llu; "
			"the run after (SP74=1): nothing then fruitless %llu, nothing then work taken %llu (the line unchanged since the test %llu), "
			"a wake then work taken %llu, a wake then fruitless %llu, a deadline delivery then work taken %llu, then fruitless %llu; verdicts not followed %llu (%.1f s)",
			vd1::live(vd1::lf::SP86), vd1::live(vd1::lf::SP70), vd1::live(vd1::lf::SP74), flags1 & 0xffu, flags1 == 0xffffffffu ? "not seen" : (flags1 & 0x40u) ? "yes" : "no",
			c[kc_tested], c[kc_told], c[kc_unnot], c[kc_unknown], reasons, c[kc_rcap], c[kc_nothing], c[kc_swallow], c[kc_deadline], c[kc_later],
			c[kc_nf], c[kc_nt], c[kc_nt_same], c[kc_wt], c[kc_wf], c[kc_dt], c[kc_df], c[kc_lost], secs);
	}

	static void out_flush(u64 now)
	{
		const u64 f = out_freq();

		if (now - t_o.flushed < f / 50)
		{
			return;
		}

		t_o.flushed = now;

		if (const u32 w = s_out_window.load(); t_o.window != w)
		{
			t_o.window = w;
			s_out_threads++;
		}

		for (u32 p = 0; p < op_count; p++)
		{
			for (u32 h = 0; h < oh_count; h++)
			{
				if (t_o.n[p][h]) s_out_n[p * oh_count + h] += std::exchange(t_o.n[p][h], 0);
				if (t_o.t[p][h]) s_out_t[p * oh_count + h] += std::exchange(t_o.t[p][h], 0);
			}
		}

		for (u32 i = 0; i < out_wids; i++)
		{
			if (t_o.wid_t[i]) s_out_wid[i] += std::exchange(t_o.wid_t[i], 0);
		}

		if (t_o.gap_n) s_out_gap[0] += std::exchange(t_o.gap_n, 0);
		if (t_o.gap_t) s_out_gap[1] += std::exchange(t_o.gap_t, 0);

		for (u32 i = 0; i < ow_count; i++)
		{
			if (!t_o.w[i])
			{
				continue;
			}

			if (i == ow_told_max)
			{
				const u64 mine = std::exchange(t_o.w[i], 0);
				s_out_w[i].fetch_op([mine](u64& v) { v = std::max(v, mine); });
			}
			else
			{
				s_out_w[i] += std::exchange(t_o.w[i], 0);
			}
		}

		for (u32 i = 0; i < out_lines; i++)
		{
			if (!t_o.l_t[i]) continue;

			const u64 gen = s_out_lgen.load();
			const u64 key = gen << 32 | t_o.l_addr[i];
			u32 k = 0;

			for (; k < out_glines - 1; k++)
			{
				const u64 have = s_out_lkey[k].load();

				if (have == key || ((have >> 32) != gen && (s_out_lkey[k].compare_and_swap_test(have, key) || s_out_lkey[k].load() == key)))
				{
					break;
				}
			}

			s_out_lt[k] += std::exchange(t_o.l_t[i], 0);
			s_out_lpc[k].release(t_o.l_pc[i]);
			s_out_lplace[k].release(t_o.l_place[i]);
			t_o.l_addr[i] = 0;
		}

		// X549 join: JQOUT (SP74): its counters and end pcs (all zero unless SP74 was on)
		for (u32 i = 0; i < jc_count; i++)
		{
			if (t_o.j[i]) s_jq[i] += std::exchange(t_o.j[i], 0);
		}

		for (u32 i = 0; i < jq_pcs; i++)
		{
			if (!t_o.j_pn[i]) continue;

			const u64 gen = s_out_lgen.load();
			const u64 key = gen << 32 | t_o.j_pc[i];
			u32 k = 0;

			for (; k < jq_gpcs - 1; k++)
			{
				const u64 have = s_jq_pkey[k].load();

				if (have == key || ((have >> 32) != gen && (s_jq_pkey[k].compare_and_swap_test(have, key) || s_jq_pkey[k].load() == key)))
				{
					break;
				}
			}

			s_jq_pn[k] += std::exchange(t_o.j_pn[i], 0);
			s_jq_pt[k] += std::exchange(t_o.j_pt[i], 0);
			t_o.j_pc[i] = 0;
		}

		// X549 build 2: JQSW (SP85) and KOTELL (SP86): their counters (nothing unless they were on)
		sw_flush();
		kt_flush();

		const u64 now_us = get_system_time();

		// Nobody flushed for 2 s (SP70 was off, or everything stopped): a new window, nothing old in it
		if (now_us - s_out_active_us.exchange(now_us) > 2'000'000)
		{
			for (auto& v : s_out_n) v.release(0);
			for (auto& v : s_out_t) v.release(0);
			for (auto& v : s_out_wid) v.release(0);
			for (auto& v : s_out_gap) v.release(0);
			for (auto& v : s_out_w) v.release(0);
			for (auto& v : s_out_lt) v.release(0);
			for (auto& v : s_jq) v.release(0);
			for (auto& v : s_jq_pn) v.release(0);
			for (auto& v : s_jq_pt) v.release(0);
			sw_clear(); // X549 build 2: JQSW, KOTELL
			s_out_lgen++;
			s_out_threads.release(0);
			s_out_window++;
			s_out_last_us.release(now_us);
			return;
		}

		const u64 last = s_out_last_us.load();

		if (!last)
		{
			s_out_last_us.compare_and_swap(0, now_us);
			return;
		}

		if (now_us - last < 10'000'000 || !s_out_last_us.compare_and_swap_test(last, now_us))
		{
			return;
		}

		const u32 threads = s_out_threads.exchange(0);
		s_out_window++;
		const double secs = (now_us - last) / 1e6;
		const double ms_per = 1000. / f; // ticks to ms

		u64 n[op_count][oh_count], t[op_count][oh_count];
		u64 place_t[op_count]{}, all_t = 0;

		for (u32 p = 0; p < op_count; p++)
		{
			for (u32 h = 0; h < oh_count; h++)
			{
				n[p][h] = s_out_n[p * oh_count + h].exchange(0);
				t[p][h] = s_out_t[p * oh_count + h].exchange(0);
				place_t[p] += t[p][h];
			}

			all_t += place_t[p];
		}

		std::string cells;

		for (u32 p = 0; p < op_count; p++)
		{
			fmt::append(cells, "%s%s %.2f SPUs [", p ? "; " : "", out_place_names[p], place_t[p] * ms_per / 1000. / secs);

			for (u32 h = 0; h < oh_count; h++)
			{
				fmt::append(cells, "%s%s %llu:%.1f", h ? ", " : "", out_host_names[h], n[p][h], t[p][h] * ms_per);
			}

			cells += "]";
		}

		u64 host_t[oh_count]{};

		for (u32 h = 0; h < oh_count; h++)
		{
			for (u32 p = 0; p < op_count; p++)
			{
				host_t[h] += t[p][h];
			}
		}

		std::string hosts;

		for (u32 h = 0; h < oh_count; h++)
		{
			fmt::append(hosts, "%s%s %.2f", h ? ", " : "", out_host_names[h], host_t[h] * ms_per / 1000. / secs);
		}

		std::string wids;

		for (u32 i = 0; i < out_wids; i++)
		{
			if (const u64 v = s_out_wid[i].exchange(0))
			{
				fmt::append(wids, " %s:%.1f", i < 16 ? fmt::format("%u", i) : i == 16 ? std::string("sys") : std::string("x"), v * ms_per);
			}
		}

		struct line_row
		{
			u32 slot, addr, pc, place;
			u64 t;
		};

		// This window's slots (their key carries its generation); a slot of an older window only drops what reached it late.
		// Clearing the addresses here instead raced with the threads' flushes (a slot kept its time and lost its address);
		// keeping them across windows filled the slots for good (the job code spins on more than 31 lines in a session).
		const u64 lgen = s_out_lgen.fetch_add(1);
		line_row rows[out_glines]{};

		for (u32 k = 0; k < out_glines; k++)
		{
			const u64 key = s_out_lkey[k].load();
			const u64 t = s_out_lt[k].exchange(0);
			const bool mine = k == out_glines - 1 || (key >> 32) == lgen;
			rows[k] = {k, static_cast<u32>(key), s_out_lpc[k].load(), s_out_lplace[k].load(), mine ? t : 0};
		}

		std::sort(rows, rows + out_glines, [](const line_row& a, const line_row& b) { return a.t > b.t; });
		std::string lines;

		for (u32 k = 0; k < 3 && rows[k].t; k++)
		{
			if (rows[k].slot == out_glines - 1)
			{
				fmt::append(lines, " the rest:%.1f", rows[k].t * ms_per);
				continue;
			}

			fmt::append(lines, " 0x%08x:%.1f:pc 0x%05x:%s", rows[k].addr, rows[k].t * ms_per, rows[k].pc, out_place_names[std::min<u32>(rows[k].place, op_count - 1)]);
		}

		u64 w[ow_count];

		for (u32 i = 0; i < ow_count; i++)
		{
			w[i] = s_out_w[i].exchange(0);
		}

		const u64 gap_n = s_out_gap[0].exchange(0), gap_t = s_out_gap[1].exchange(0);
		const double us_per = 1e6 / f;

		spu_log.warning("vanillad1: SPUOUT 10s: SP70=%u SP49=%u: threads %u, all %.2f SPUs (job %.2f, outside jobs %.2f); by host: %s; by place and host, count:ms: %s; gaps %llu %.1f ms; "
			"OS waits' wakes: told %llu (late %.1f us a wake, worst %.1f us), timed out %llu (the line changed meanwhile %llu, %.1f ms), other %llu; "
			"outside jobs by workload id, ms:%s; top GETLLAR busy lines addr:ms:pc:place:%s (%.1f s)",
			vd1::live(vd1::lf::SP70), vd1::live(vd1::lf::SP49), threads, all_t * ms_per / 1000. / secs,
			place_t[op_job] * ms_per / 1000. / secs, (all_t - place_t[op_job]) * ms_per / 1000. / secs, hosts, cells, gap_n, gap_t * ms_per,
			w[ow_told], w[ow_told] ? w[ow_told_t] * us_per / w[ow_told] : 0., w[ow_told_max] * us_per, w[ow_timeout], w[ow_missed], w[ow_missed_t] * ms_per, w[ow_other],
			wids, lines, secs);

		// X549 join: JQOUT (SP74), the same window; its counters are emptied whether it prints or not
		u64 j[jc_count];

		for (u32 i = 0; i < jc_count; i++)
		{
			j[i] = s_jq[i].exchange(0);
		}

		struct pc_row
		{
			u32 slot, pc;
			u64 n, t;
		};

		pc_row prow[jq_gpcs]{};

		for (u32 k = 0; k < jq_gpcs; k++)
		{
			const u64 key = s_jq_pkey[k].load();
			const u64 pn = s_jq_pn[k].exchange(0);
			const u64 pt = s_jq_pt[k].exchange(0);
			const bool mine = k == jq_gpcs - 1 || (key >> 32) == lgen;
			prow[k] = {k, static_cast<u32>(key), mine ? pn : u64{0}, mine ? pt : u64{0}};
		}

		if (!vd1::live(vd1::lf::SP74))
		{
			sw_print(lgen, threads, secs); // X549 build 2: empties JQSW's counters (it prints only with SP74=1)
			kt_print(secs);                // X549 build 2: KOTELL
			return;
		}

		std::sort(prow, prow + jq_gpcs, [](const pc_row& a, const pc_row& b) { return a.t > b.t; });
		std::string pcs;

		for (u32 k = 0, shown = 0; k < jq_gpcs && shown < jq_pcs; k++)
		{
			if (!prow[k].n)
			{
				continue;
			}

			shown++;

			if (prow[k].slot == jq_gpcs - 1 || prow[k].pc == 0xffffffffu)
			{
				fmt::append(pcs, " the rest:%llu:%.1f", prow[k].n, prow[k].t * ms_per);
				continue;
			}

			fmt::append(pcs, " 0x%05x:%llu:%.1f", prow[k].pc & ~1u, prow[k].n, prow[k].t * ms_per);
		}

		std::string ends;
		u64 jq_t = 0;

		for (u32 e = 0; e < je_count; e++)
		{
			jq_t += j[jc_end_t + e];
			fmt::append(ends, "%s%s %llu:%.1f", e ? ", " : "", je_names[e], j[jc_end_n + e], j[jc_end_t + e] * ms_per);
		}

		std::string hist;

		for (u32 b = 0; b < jd_bins; b++)
		{
			fmt::append(hist, "%s%llu", b ? "/" : "", j[jc_dsp_h + b]);
		}

		std::string kept;

		for (u32 k = 0; k < jk_count; k++)
		{
			fmt::append(kept, "%s%s %llu:%.1f:%.1f", k ? ", " : "", jk_names[k], j[jc_k_n + k], j[jc_k_t + k] * ms_per, j[jc_k_run + k] * ms_per);
		}

		spu_log.warning("vanillad1: JQOUT 10s: SP74=%u SP70=%u SP49=%u: threads %u; jq kernel run %.2f SPUs (%.1f ms), by how it ends, count:ms: %s; "
			"dispatch (SP49=1) jobs %llu, %.1f ms (%.1f us a job), us <25/25-50/50-100/100-200/200-400/400+: %s; top end pcs pc:count:ms:%s; "
			"kept out (wid 0x20) OS event waits by end, count:wait ms:run after ms: %s; the runs after: work taken %llu %.1f ms, fruitless %llu %.1f ms (%.1f s)",
			vd1::live(vd1::lf::SP74), vd1::live(vd1::lf::SP70), vd1::live(vd1::lf::SP49), threads, jq_t * ms_per / 1000. / secs, jq_t * ms_per, ends,
			j[jc_dsp_n], j[jc_dsp_t] * ms_per, j[jc_dsp_n] ? j[jc_dsp_t] * us_per / j[jc_dsp_n] : 0., hist, pcs,
			kept, j[jc_took_n], j[jc_took_t] * ms_per, j[jc_fruit_n], j[jc_fruit_t] * ms_per, secs);

		sw_print(lgen, threads, secs); // X549 build 2: JQSW (SP85), the same window
		kt_print(secs);                // X549 build 2: KOTELL (SP86)
	}

	// SP50 (X529 build 2): a wait in place of a no-op re-queue. Build 1's census: three job kinds are 77 % of all job takes
	// and each run ends by pushing a copy of its own entry back onto its queue (edge_culling's function at LS 0x4900 reads
	// the current queue and entry from the kernel context, LS 0x3e90 / 0x3e94; only these three images hold such a
	// function): a job of these kinds runs about 50 times per original push. When SPU time is freed (the lock wait) they
	// just cycle faster, so part of the runs is a polling loop built from whole job cycles: pop, image, run, find nothing,
	// push, completion, 36 us of kernel a round. A run that only read shared memory and then re-queues itself is a no-op:
	// until something it read changes, the next run reads the same and decides the same. So the SPU may wait right before
	// its push (no lock is held there: the push starts with the mutex, and the job's first atomic on the mutex line is the
	// trigger), until one of the ranges it read holds other bytes, or a queue's count is above 0 (someone else pushed), or
	// a bound. The SPU only runs later: exact, as every wait here. What the wait is worth depends on how complete the
	// inputs are, so the line counts what happened after each park.
	//   SP50=1: count only (the runs of the three kinds, the no-op ones, those with every queue empty at the push);
	//   SP50=2: park there with a pause spin; 3: the same, yielding the host thread after 20 us.
	//   SP51: the bound in us (0 = 500, capped at 20000).
	//   Inputs kept per run: the lines the job's code GETLLARs and the ranges it GETs (lists element by element), up to
	//   48 ranges / 8 KiB; a run that read more, or stored anything before its push (a PUT, a list PUT, PUTLLUC, a
	//   changing PUTLLC, a signal), is not a no-op. The park is taken only with every queue's count at 0 (else there is
	//   other work and the entry must go round).
	// 10-s line "vanillad1: reqpark 10s".
	constexpr u32 rq_images[3] = {0x016edf00, 0x016acc80, 0x016a2f00}; // edge_culling, sdsm, deferred_lighting (01.00)
	constexpr u32 rq_max_reads = 48;
	constexpr u32 rq_arena_size = 8192;

	struct requeue_state
	{
		u8 kind;       // 0 = this run not looked at yet, 1..3 = rq_images index + 1, 0xff = another kind
		bool wrote;    // this run stored to shared memory before its push
		bool overflow; // it read more than is kept: its inputs are not all known
		bool pushed;   // its code has reached the mutex (the push)
		u8 last_end;   // how this SPU's last park ended: 0 none, 1 an input changed, 2 a count, 3 the bound, 4 state
		u32 n, used;
		u32 after;     // bytes it PUT after its push started (the push itself: the 0x80-byte entry and an 8-byte link)
		u32 rotate;    // SP50=4: no-op runs this SPU still goes through without a park (it looks for an entry whose input changed)
		u32 w_pc, w_cmd, w_ea; // X531: the run's first store before its push (for the harness's error line)
		u32 ea[rq_max_reads];
		u16 size[rq_max_reads];
		u16 at[rq_max_reads];
		u8 arena[rq_arena_size];
		// 0-2 runs that re-queue by kind, 3-5 of them no-op, 6 no-op with every queue empty, 7 inputs not all kept,
		// 8 ranges kept (no-op runs), 9 parks, 10 parked us, 11 ended by an input, 12 by a count, 13 at the bound,
		// 14 by state, 15 after a bound-end the next run worked, 16 after an input-end the next run was a no-op again,
		// 17 after an input-end the next run worked, 18 bytes kept (no-op runs), 19 runs that PUT more than a push
		// does after their push started (the push was then not the run's last act: the trigger is wrong for them),
		// SP50=4: 20 parks ended by a queued entry's input, 21 runs going round, 22 pushes counted as no-ops, 23 not counted
		u64 c[24], n_flush;
	};

	static thread_local requeue_state t_r{};
	static atomic_t<u64> s_rq[24]{};
	static atomic_t<u64> s_rq_last_us{0};

	// SP52 (X531): hold a polling job on the host until it has work. THIS BUILD: the check harness only (SP52=1, with
	// SP49=1 and SP50=1: it reads the census's and the classifier's state). Nothing is held, nothing is changed.
	// The three polling kinds re-queue themselves when a test on a few words of the game's memory says "no work yet"
	// (read from the jobs' code; P, Q, S = the EA at entry+0x10, W(ea) = the word at ea):
	//   edge_culling:      W(P + 4 x (W(P+0x400) & 0xff)) == 0 and W(P+0x408) == 0 and entry+0x18 == 0
	//   sdsm:              Q[4] > W(Q[0]) or W(Q[0x24c]) != 0
	//   deferred_lighting: W(S[0x48]) == 0 or W(S[0x74]) != 0
	// The harness makes the host's version of that test for every run of these kinds, twice: from the bytes the run
	// itself read (the classifier's kept ranges), and from memory at the run's first command (what a hold at the
	// kernel's take would see), and compares both with what the run then did: a no-op re-queue, a re-queue after
	// work, or an end without a push. "Hold, and the run stored or ended" by the run's own bytes is an error in the
	// test; by the memory read it is the race a hold's wake has to catch (the word turned while the run started).
	// It also counts, per parameter block: how many are live, how long one lives, how many runs and ends it has, how
	// often its watched words change and turn the test to "work", and whether an SPU store was seen doing it (else
	// the writer is a PPU or the RSX thread); and the hits of three hook sites in the kernel's find (the sites a hold
	// will use: find's entry, its found exit, its not-found exit) with the registers they see.
	// 10-s lines "vanillad1: jqhold 10s" (one a kind) and "vanillad1: jqhold sites 10s".
	constexpr u32 hold_keys = 32;
	constexpr u64 hold_stale_us = 4000; // a block not run for this long is over (its instances poll far more often)

	struct hold_run
	{
		bool have;  // the entry was read at the run's first command
		u8 direct;  // the test from memory then: 0 hold, 1 run, 2 not known
		u32 param, mode;
	};

	struct hold_counters
	{
		u64 c[3][2][3][3]; // kind, source (0 the run's bytes, 1 memory at the start), test (hold, run, not known), outcome (no-op, worked, ended)
		u64 site[6];       // find's entry, found exit, not-found exit; the found exit: after a data take, without one, registers sane
		u64 n_flush;
		bool take_pending; // a data take on this SPU not yet met by the found exit
	};

	struct hold_key
	{
		u32 kind, param; // kind 1..3, 0 = free
		u64 t_first, t_last;
		u32 runs, noops, ends;
		u32 last_vals[3];
		u8 last_test; // 2 = none yet
		std::atomic<u32> w_ea[2], w_size[2];     // the watched ranges (read by the store probe without the lock)
		std::atomic<u32> w_kind;                 // = kind, for the probe
		std::atomic<u32> w_same, w_other;        // SPU stores into them since the block's last run: by its own kind, by others
	};

	static thread_local hold_run t_hr{};
	static thread_local hold_counters t_hc{};
	static hold_key s_hk[hold_keys]{};
	static std::mutex s_hk_mutex;
	static atomic_t<u32> s_hk_live{0};
	// per kind, under the mutex: 0 blocks opened, 1 closed, 2 their life us, 3 their runs, 4 their ends, 5 most live at
	// once, 6 their no-ops, 7 runs with no slot; 8 / 9 watched words changed with / without an SPU store by another
	// kind seen, 10 / 11 the test turned from hold to run with / without one
	static u64 s_hk_sum[3][12]{};
	static atomic_t<u64> s_hk_store[3][4]{}; // SPU stores into a watched range by: the same kind, another polling kind, another job, the kernel
	static atomic_t<u64> s_hc[3][2][3][3]{};
	static atomic_t<u64> s_hsite[6]{};
	static atomic_t<u64> s_hold_last_us{0};
	static atomic_t<u32> s_hold_errors{0};

	static void hold_direct(const spu_thread& spu);
	static void hold_check(const spu_thread& spu, u32 outcome);

	// SP53 (X531 build B): the hold itself. At the kernel's take of an entry of a polling kind (find's found exit: the
	// queue's count is already lowered, the 0x80-byte entry is in the kernel's buffer) the host makes the job's own
	// no-work test on the game's memory. No work: the entry is kept in a host table, the kernel context's "share the
	// SPUs" word is set as the job's own yield would set it, and find goes on with its next try (where it goes after
	// putting a non-SPU entry back). The image is not loaded, the job does not run, and the kernel's after-job
	// bookkeeping does not run for it. At find's entry a held entry whose test now says "work" (or that is older than
	// the safety net, or whose kind was switched off) is put into the kernel's buffer and find returns "found": from
	// there on it is the stock path. The host writes nothing to the game's shared memory: to the game a held entry is
	// a job that is taking long (pending still counts it; these entries carry no counter).
	//   SP53: which kinds are held, bits: 1 edge_culling, 2 sdsm, 4 deferred_lighting (0 = none: stock).
	//   SP54: the safety net in us (0 = 20000): an entry held longer is handed over anyway and its run decides.
	//         (Build A's count: a frame's sdsm and deferred_lighting entries wait 10-16 ms for their words.)
	//   SP55: an SPU that finds no job (find's not-found exit, every queue's count 0) sleeps on the host for at most
	//         this many us (0 = no sleep: stock). It is woken when a queue's count rises (a PPU push: its stwcx on the
	//         count; an SPU push: its PUTLLC), when the RSX lands an inline word (the lighting ready word, sdsm's
	//         label), when the PPU hands the culling an item (its stwcx on the ring's producer count) and when the
	//         PPU's render-build task has cleared the abort word (its stwcx on the edge mask comes right after).
	//   SP56: after a wake by such an event the SPU spins for this many us before it sleeps again (0 = none): the
	//         word an event announces can land a moment after it.
	// With SP49=1, SP50=1, SP52=1 the harness goes on counting the runs that happen, and says what the run after a
	// hand-over did. 10-s line "vanillad1: jqhold2 10s".
	constexpr u32 held_max = 64;
	constexpr u32 ea_edge_mask = 0x0197acf8; // 01.00: the word edge_helper_wave_push ORs (lwarx / stwcx) right after the abort word is cleared

	struct held_entry
	{
		// Written under the mutex; kind, param, mode and t_held are also read without it (a first look at every find's
		// entry: what it finds is looked at again under the mutex before anything is handed over)
		std::atomic<u32> kind; // 1..3 (rq_images index + 1), 0 = free
		std::atomic<u32> param, mode;
		std::atomic<u64> t_held;
		u32 queue;
		u8 entry[0x80];
	};

	struct held_view
	{
		u32 kind, param, mode;
		u64 t_held;
	};

	// Counter indices: a kind's twelve at 12 x (kind - 1), then the common ones
	enum : u32
	{
		h2_held, h2_full, h2_turned, h2_net, h2_switch, h2_unknown, h2_held_us, h2_net_noop, h2_net_work, h2_turn_noop, h2_turn_work, h2_spare,
		h2_skipped = 36, h2_waits, h2_wait_us, h2_end_count, h2_end_held, h2_end_bound, h2_end_state,
		h2_wake_rsx, h2_wake_ppu_push, h2_wake_edge_item, h2_wake_edge_mask, h2_wake_spu_push, h2_hand_us,
		h2_count
	};

	struct hold2_state
	{
		u64 c[h2_count];
		u64 n_flush;
		u8 handed_kind; // the entry this SPU was handed and whose run is not over: its kind, 0 = none
		u8 handed_why;  // 0 its test turned, 1 the safety net, 2 its kind was switched off, 3 its test could not be made
		bool entry_ok;  // find's entry was seen on this SPU with the registers a hand-over needs: only then is anything held
	};

	static thread_local hold2_state t_h2{};
	static std::mutex s_held_mutex;
	static held_entry s_held[held_max]{};
	static u64 s_held_session = 0;          // under the mutex: the boot the table's content belongs to
	static atomic_t<u32> s_held_n{0};
	static atomic_t<u32> s_wake_gen{0}, s_wake_waiters{0};
	static atomic_t<u32> s_ppu_watch[4]{};  // the words whose PPU stwcx wakes: two queue counts, the edge ring's producer count, the edge mask
	static atomic_t<u64> s_h2[h2_count]{}, s_h2_max[3]{};
	static atomic_t<u64> s_h2_last_us{0};

	static void rq_reset()
	{
		t_r.kind = 0;
		t_r.wrote = false;
		t_r.overflow = false;
		t_r.pushed = false;
		t_r.n = 0;
		t_r.used = 0;
		t_r.after = 0;
		t_hr = {};
	}

	static void census_flush(bool force = false)
	{
		if (++t_c.n_flush % 512 && !force)
		{
			return;
		}

		for (usz i = 0; i < 11; i++)
		{
			if (t_c.c[i]) s_cen[i] += std::exchange(t_c.c[i], 0);
		}

		for (u32 i = 0; i < census_kinds; i++)
		{
			if (!t_c.n[i])
			{
				continue;
			}

			// The shared slot of this kind (the last one collects what does not fit)
			u32 k = 0;

			for (; k < census_kinds - 1; k++)
			{
				const u32 have = s_cen_ea[k].load();

				if (have == t_c.ea[i] || (!have && (s_cen_ea[k].compare_and_swap_test(0, t_c.ea[i]) || s_cen_ea[k].load() == t_c.ea[i])))
				{
					break;
				}
			}

			s_cen_n[k] += std::exchange(t_c.n[i], 0);
			s_cen_us[k] += std::exchange(t_c.us[i], 0);
			s_cen_push[k] += std::exchange(t_c.push[i], 0);
		}

		const u64 now = get_system_time();
		const u64 last = s_cen_last_us.load();

		if (!last)
		{
			s_cen_last_us.compare_and_swap(0, now);
			return;
		}

		if (now - last < 10'000'000 || !s_cen_last_us.compare_and_swap_test(last, now))
		{
			return;
		}

		u64 r[11];

		for (usz i = 0; i < 11; i++)
		{
			r[i] = s_cen[i].exchange(0);
		}

		struct kind_row
		{
			u32 ea;
			u64 n, us, push;
		};

		kind_row rows[census_kinds]{};
		usz nr = 0;

		for (u32 k = 0; k < census_kinds; k++)
		{
			const u64 n = s_cen_n[k].exchange(0);
			const u64 us = s_cen_us[k].exchange(0);
			const u64 push = s_cen_push[k].exchange(0);

			if (n)
			{
				rows[nr++] = {k == census_kinds - 1 ? 0xffffffffu : s_cen_ea[k].load(), n, us, push};
			}
		}

		std::sort(rows, rows + nr, [](const kind_row& a, const kind_row& b) { return a.n > b.n; });
		std::string kinds;

		for (usz k = 0; k < nr && k < 24; k++)
		{
			fmt::append(kinds, " 0x%08x:%llu:%.1f:%.2f", rows[k].ea, rows[k].n, 1. * rows[k].us / rows[k].n, 1. * rows[k].push / rows[k].n);
		}

		const double secs = (now - last) / 1e6;

		spu_log.warning("vanillad1: jqcensus 10s: SP49=%u: jobs %llu (%.0f a second), in jobs %.1f ms (%.1f us a job), kernel between jobs %.1f ms (%.1f us a job), idle %.1f ms (%.2f SPUs), idle count reads %llu; back-offs: kernel %llu %.1f ms, jobs %llu %.1f ms; takes over an open job %llu, no image %llu; kinds %u, image EA:jobs:us a job:pushes a job:%s (%.1f s)",
			vd1::live(vd1::lf::SP49), r[0], r[0] / secs, r[1] / 1000., r[0] ? 1. * r[1] / r[0] : 0., r[2] / 1000., r[0] ? 1. * r[2] / r[0] : 0., r[3] / 1000., r[3] / 1e6 / secs, r[4],
			r[5], r[6] / 1000., r[7], r[8] / 1000., r[9], r[10], static_cast<u32>(nr), kinds, secs);
	}

	// A job taken (data_take): the time since the last job's end is the kernel's, or idle from the moment it was seen idle
	static void census_take(u32 pc)
	{
		const u64 now = get_system_time();
		census_fresh(now); // X549 build 2: stamps from before a silence (SP49 off) are dropped first

		if (t_c.t_take)
		{
			t_c.c[9]++;
		}
		else if (t_c.t_close)
		{
			// X549.2: each stretch cut at the line's window start (census_span)
			if (t_c.t_idle)
			{
				t_c.c[2] += census_span(t_c.t_close, t_c.t_idle);
				t_c.c[3] += census_span(t_c.t_idle, now);
			}
			else
			{
				t_c.c[2] += census_span(t_c.t_close, now);
			}
		}

		out_place(op_job, pc); // X549.2 SPUOUT (SP70): from here this SPU is in a job

		t_c.t_take = now;
		t_c.t_idle = 0;
		t_c.zero_reads = 0;
		t_c.pushes = 0;
		rq_reset();
	}

	// The kernel's atomic on the mutex line with a job open: the job is over
	static void census_close(const spu_thread& spu, u32 line)
	{
		u32 off = 0;

		if (!t_c.t_take || !line || line != mutex_line(spu, off))
		{
			return;
		}

		const u64 now = get_system_time();
		census_fresh(now); // X549 build 2: an open job from before a silence counts from the beat (t_take stays non-zero)
		const u64 us = now - t_c.t_take;
		const u32 raw = spu._ref<u32>(ls_image_ea);
		const u32 ea = raw ? raw : 1; // 0 marks a free slot
		u32 i = 0;

		while (i < census_kinds - 1 && t_c.ea[i] != ea && t_c.ea[i])
		{
			i++;
		}

		t_c.ea[i] = i == census_kinds - 1 ? 0xffffffffu : ea;
		t_c.n[i]++;
		t_c.us[i] += us;
		t_c.push[i] += t_c.pushes;
		t_c.c[0]++;
		t_c.c[1] += us;
		t_c.c[10] += !raw;
		out_place(op_jq, spu.pc); // X549.2 SPUOUT (SP70): the job is over, the job queue kernel's time from here

		t_c.t_take = 0;
		t_c.t_close = now;
		t_c.t_idle = 0;
		t_c.zero_reads = 0;
		t_r.c[19] += t_r.pushed && t_r.after > 0x88;

		// X531 (SP52): a run of a polling kind that ended without a push
		if (vd1::live(vd1::lf::SP52) && t_r.kind >= 1 && t_r.kind <= 3 && !t_r.pushed)
		{
			hold_check(spu, 2);
		}

		rq_reset();
		census_flush();
	}

	// A count read: more zero counts than there are queues since the last job = the SPU is idle from here on
	static void census_count_read(u32 line, u32 off)
	{
		be_t<u32> count_be;
		std::memcpy(&count_be, vm::base(line + off), 4);

		if (static_cast<u32>(count_be) != 0 || t_c.t_take)
		{
			return;
		}

		if (++t_c.zero_reads > t_q.n)
		{
			t_c.c[4]++;

			if (!t_c.t_idle && t_c.t_close)
			{
				const u64 now = get_system_time();
				census_fresh(now); // X549 build 2: a stale t_close is dropped (then no idle stamp until the next job's end)

				if (t_c.t_close)
				{
					t_c.t_idle = now;
				}
			}

			// The line must go on printing while no job ends
			if (t_c.zero_reads % 4096 == 0)
			{
				// An idle stretch is booked as it grows, so a long one shows in the line it happens in
				const u64 now = get_system_time();
				census_fresh(now); // X549 build 2

				if (t_c.t_idle)
				{
					t_c.c[2] += census_span(t_c.t_close, t_c.t_idle); // X549.2: cut at the window start
					t_c.c[3] += census_span(t_c.t_idle, now);
					t_c.t_close = now;
					t_c.t_idle = now;
				}

				census_flush(true);
			}
		}
	}

	// SP50=4 (X529 build 3): the same park without the herd. Build 2 (SP50=3, 4 cores): +7.9 %, but 84 % of the parks end
	// "by a count" after 190 us: any push wakes every parked SPU, and most pushes are the other SPUs' own no-op re-queues;
	// and only a third of the no-op runs find the queues empty, the rest goes round unparked. So:
	//   an estimate of the no-op re-queues that sit in the queues (+ 1 when a no-op run starts its push with its inputs
	//   still as it read them, - 1 at every run of a re-queuing kind; it can only be too low, which wakes too often);
	//   the park is taken when counts - estimate is 0 (nothing but no-ops queued) and ends when it is above 0 (a push
	//   that is not a no-op re-queue), when an own input changed, at the bound, or
	//   when an input of an entry that SITS in a queue changed: every no-op run leaves its ranges (4096 bytes each at
	//   most, else its push is not counted as a no-op) in a shared table, the parked SPUs watch them all, and the one
	//   that sees a change takes it (the slot is brought up to date) and goes round without parks until it has met as
	//   many no-op runs as there were entries queued, so the entry that has work is reached.
	// A delay only, as before: exact. Its line adds the v2 counters.
	constexpr u32 rq_watch_slots = 64;
	// X529 build 4: 4096 (was 512). Build 3's count: every sdsm and deferred_lighting no-op run reads a range above 512
	// bytes, so none of their pushes was counted as a no-op (114,755 of 153,827 in 10 s) and each of them woke every
	// parked SPU: the herd stayed for two of the three kinds.
	constexpr u32 rq_watch_bytes = 4096;

	struct rq_watch_slot
	{
		atomic_t<u32> lock{0};
		u32 ea = 0;
		u32 size = 0;
		u64 stamp = 0;
		u8 snap[rq_watch_bytes]{};
	};

	static rq_watch_slot s_rq_watch[rq_watch_slots];
	static atomic_t<u32> s_rq_est{0};

	static u32 rq_counts_sum()
	{
		u32 sum = 0;

		for (u32 i = 0; i < t_q.n; i++)
		{
			be_t<u32> count_be;
			std::memcpy(&count_be, vm::base(t_q.line[i] + t_q.off[i]), 4);
			sum += std::min<u32>(count_be, 4096);
		}

		return sum;
	}

	// Entries in the queues that are not counted no-op re-queues (0 = nothing but no-ops, or nothing at all)
	static u32 rq_real_queued()
	{
		const u32 sum = rq_counts_sum();
		const u32 est = s_rq_est.load();

		if (est > sum + 16)
		{
			// The estimate drifted up (it must not): back to what is queued
			s_rq_est.compare_and_swap_test(est, sum);
			return 0;
		}

		return sum > est ? sum - est : 0;
	}

	static bool rq_inputs_same()
	{
		for (u32 i = 0; i < t_r.n; i++)
		{
			if (std::memcmp(t_r.arena + t_r.at[i], vm::base(t_r.ea[i]), t_r.size[i]) != 0)
			{
				return false;
			}
		}

		return true;
	}

	// The run's ranges into the shared watch table: all of them, or none (false) when one does not fit a slot
	static bool rq_watch_register()
	{
		for (u32 i = 0; i < t_r.n; i++)
		{
			if (t_r.size[i] > rq_watch_bytes)
			{
				return false;
			}
		}

		const u64 now = get_system_time();

		for (u32 i = 0; i < t_r.n; i++)
		{
			// This range's slot, else the one not refreshed for the longest time
			u32 pick = 0;
			u64 oldest = umax;

			for (u32 k = 0; k < rq_watch_slots; k++)
			{
				const auto& w = s_rq_watch[k];

				if (w.ea == t_r.ea[i] && w.size == t_r.size[i])
				{
					pick = k;
					break;
				}

				if (w.stamp < oldest)
				{
					oldest = w.stamp;
					pick = k;
				}
			}

			auto& w = s_rq_watch[pick];

			if (!w.lock.compare_and_swap_test(0, 1))
			{
				continue; // another SPU is at this slot right now
			}

			w.ea = t_r.ea[i];
			w.size = t_r.size[i];
			w.stamp = now;
			std::memcpy(w.snap, t_r.arena + t_r.at[i], t_r.size[i]);
			w.lock.store(0);
		}

		return true;
	}

	// An input of a no-op entry that sits in a queue no longer holds what that entry read. The SPU that sees it takes
	// the change: the slot is brought up to date, so the others sleep on
	static bool rq_watch_changed(u64 now)
	{
		for (u32 k = 0; k < rq_watch_slots; k++)
		{
			auto& w = s_rq_watch[k];

			if (!w.size || now - w.stamp > 200000)
			{
				continue; // not refreshed for 200 ms: nothing re-queues on it any more
			}

			if (!w.lock.compare_and_swap_test(0, 1))
			{
				continue;
			}

			bool changed = false;

			if (w.size && w.size <= rq_watch_bytes && vm::check_addr(w.ea, vm::page_readable, w.size))
			{
				changed = std::memcmp(w.snap, vm::base(w.ea), w.size) != 0;

				if (changed)
				{
					std::memcpy(w.snap, vm::base(w.ea), w.size);
				}
			}

			w.lock.store(0);

			if (changed)
			{
				return true;
			}
		}

		return false;
	}

	// SP50: is the running job one of the re-queuing kinds? Looked up once a run, from the image the kernel holds
	static bool rq_kind(const spu_thread& spu)
	{
		if (!t_r.kind)
		{
			const u32 ea = spu._ref<u32>(ls_image_ea);
			t_r.kind = 0xff;

			for (u32 i = 0; i < 3; i++)
			{
				if (rq_images[i] == ea)
				{
					t_r.kind = static_cast<u8>(i + 1);
				}
			}

			if (t_r.kind != 0xff)
			{
				// SP50=4: a run of a re-queuing kind took one entry out of the queues: one counted no-op less (never below 0)
				s_rq_est.fetch_op([](u32& v)
				{
					if (!v)
					{
						return false;
					}

					v--;
					return true;
				});

				// X531 (SP52): the host's test from memory, at the run's first command
				if (vd1::live(vd1::lf::SP52))
				{
					hold_direct(spu);
				}
			}
		}

		return t_r.kind != 0xff;
	}

	// SP50: a range the run is about to read, kept as it is now (if it changes before the SPU reads it, the SPU sees the
	// newer bytes and the park ends at once: the safe side)
	static void rq_read(u32 ea, u32 size)
	{
		if (!size)
		{
			return;
		}

		for (u32 i = 0; i < t_r.n; i++)
		{
			if (t_r.ea[i] == ea && t_r.size[i] == size)
			{
				return;
			}
		}

		if (t_r.n == rq_max_reads || size > rq_arena_size - t_r.used || !vm::check_addr(ea, vm::page_readable, size))
		{
			t_r.overflow = true;
			return;
		}

		std::memcpy(t_r.arena + t_r.used, vm::base(ea), size);
		t_r.ea[t_r.n] = ea;
		t_r.size[t_r.n] = static_cast<u16>(size);
		t_r.at[t_r.n] = static_cast<u16>(t_r.used);
		t_r.n++;
		t_r.used += size;
	}

	static void rq_flush()
	{
		if (++t_r.n_flush % 256)
		{
			return;
		}

		for (usz i = 0; i < 24; i++)
		{
			if (t_r.c[i]) s_rq[i] += std::exchange(t_r.c[i], 0);
		}

		const u64 now = get_system_time();
		const u64 last = s_rq_last_us.load();

		if (!last)
		{
			s_rq_last_us.compare_and_swap(0, now);
			return;
		}

		if (now - last < 10'000'000 || !s_rq_last_us.compare_and_swap_test(last, now))
		{
			return;
		}

		u64 r[24];

		for (usz i = 0; i < 24; i++)
		{
			r[i] = s_rq[i].exchange(0);
		}

		const double secs = (now - last) / 1e6;
		const u64 noop = r[3] + r[4] + r[5];

		spu_log.warning("vanillad1: reqpark 10s: SP50=%u SP51=%u: runs that re-queue: edge_culling %llu, sdsm %llu, deferred_lighting %llu; of them no-op %llu / %llu / %llu; no-op with every queue empty %llu; inputs not all kept %llu; a no-op run read %.1f ranges, %.0f bytes; parks %llu (%.0f a second), parked %.1f ms (%.2f SPUs, %.1f us a park), ended by a changed input %llu, by a count %llu, at the bound %llu, by state %llu; after a bound-end the next run worked %llu; after an input-end the next run worked %llu, was a no-op again %llu; runs that PUT more than a push after their push started %llu; v2: pushes counted as no-ops %llu, not counted %llu, parks ended by a queued entry's input %llu, runs going round %llu, the estimate now %u (%.1f s)",
			vd1::live(vd1::lf::SP50), vd1::live(vd1::lf::SP51), r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], noop ? 1. * r[8] / noop : 0., noop ? 1. * r[18] / noop : 0.,
			r[9], r[9] / secs, r[10] / 1000., r[10] / 1e6 / secs, r[9] ? 1. * r[10] / r[9] : 0., r[11], r[12], r[13], r[14], r[15], r[17], r[16], r[19], r[22], r[23], r[20], r[21], s_rq_est.load(), secs);
	}

	// SP50=2 / 3: the wait before a no-op run's push; SP50=4 (v2): ended by a push that is no counted no-op, and by an
	// input of an entry that sits in a queue
	static void rq_park(spu_thread& spu, bool v2 = false)
	{
		const u32 mode = vd1::live(vd1::lf::SP50);
		const u32 want = vd1::live(vd1::lf::SP51);
		const u64 bound = std::min<u32>(want ? want : 500, 20000);

		const bs_t<cpu_flag> s_break = cpu_flag::stop + cpu_flag::exit + cpu_flag::pause + cpu_flag::suspend + cpu_flag::again + cpu_flag::memory +
			cpu_flag::yield + cpu_flag::preempt + cpu_flag::req_exit + cpu_flag::dbg_global_pause + cpu_flag::dbg_pause + cpu_flag::dbg_step;

		const u64 t0 = get_system_time();
		u64 now = t0;
		usz why = 13; // c[] index: 11 an input, 12 a count, 13 the bound, 14 state

		spu.state += cpu_flag::wait;

		while (true)
		{
			if (!spu.state.none_of(s_break) || spu.ch_in_mbox.get_count() || spu.ch_snr1.get_count() || spu.ch_snr2.get_count())
			{
				why = 14;
				break;
			}

			bool changed = false;

			for (u32 i = 0; i < t_r.n && !changed; i++)
			{
				changed = std::memcmp(t_r.arena + t_r.at[i], vm::base(t_r.ea[i]), t_r.size[i]) != 0;
			}

			if (changed)
			{
				why = 11;
				break;
			}

			if (v2 ? rq_real_queued() != 0 : !all_counts_zero())
			{
				why = 12;
				break;
			}

			now = get_system_time();

			if (v2 && rq_watch_changed(now))
			{
				// Go round until the entry that has work is met: as many no-op runs as there are entries, and two more
				t_r.rotate = rq_counts_sum() + 2;
				why = 20;
				break;
			}

			if (now - t0 >= bound)
			{
				break;
			}

			if (mode >= 3 && now - t0 >= 20)
			{
				std::this_thread::yield();
			}
			else
			{
				utils::busy_wait(300);
			}
		}

		now = get_system_time();

		// Leaves the wait state (and pauses here if asked to); the push then runs as if started now
		static_cast<void>(spu.test_stopped());

		t_r.c[9]++;
		t_r.c[10] += now - t0;
		t_r.c[why]++;
		t_r.last_end = static_cast<u8>(why - 10);
	}

	// SP52 (X531): a word the run itself read (from the classifier's kept ranges)
	static bool hold_cap(u32 ea, u32& out)
	{
		for (u32 i = 0; i < t_r.n; i++)
		{
			if (ea >= t_r.ea[i] && ea - t_r.ea[i] + 4 <= t_r.size[i])
			{
				be_t<u32> v;
				std::memcpy(&v, t_r.arena + t_r.at[i] + (ea - t_r.ea[i]), 4);
				out = v;
				return true;
			}
		}

		return false;
	}

	// The same word from the game's memory now
	static bool hold_mem(u32 ea, u32& out)
	{
		if (ea < 0x10000 || !vm::check_addr(ea, vm::page_readable, 4))
		{
			return false;
		}

		be_t<u32> v;
		std::memcpy(&v, vm::base(ea), 4);
		out = v;
		return true;
	}

	// The host's no-work test for kind k (0 edge_culling, 1 sdsm, 2 deferred_lighting): 0 hold, 1 run, 2 not known.
	// vals = the words it used, watch = the ranges {ea, size} whose change can turn it.
	template <typename F>
	static u32 hold_test(u32 k, u32 param, u32 mode, F&& word, u32* vals, u32 (*watch)[2])
	{
		if (k == 0)
		{
			// A ring of 256 item pointers at P, the claim index's byte in the word at P+0x400, "the producer is done" at P+0x408
			u32 index = 0, item = 0, done = 0;

			if (!word(param + 0x400, index))
			{
				return 2;
			}

			index &= 0xff;

			if (!word(param + 4 * index, item))
			{
				return 2;
			}

			watch[0][0] = param;
			watch[0][1] = 0x40c;
			vals[0] = index;
			vals[1] = item;

			if (item)
			{
				return 1;
			}

			if (!word(param + 0x408, done))
			{
				return 2;
			}

			vals[2] = done;
			return done == 0 && mode == 0 ? 0 : 1;
		}

		if (k == 1)
		{
			// Q[0] = the RSX label's EA, Q[4] = the sequence number it must reach, Q[0x24c] = the EA of a word that must be 0
			u32 label_ea = 0, seq = 0, busy_ea = 0, label = 0, busy = 0;

			if (!word(param, label_ea) || !word(param + 4, seq) || !word(param + 0x24c, busy_ea) || !word(label_ea, label) || !word(busy_ea, busy))
			{
				return 2;
			}

			watch[0][0] = label_ea;
			watch[0][1] = 4;
			watch[1][0] = busy_ea;
			watch[1][1] = 4;
			vals[0] = label;
			vals[1] = busy;
			vals[2] = seq;
			return seq > label || busy != 0 ? 0 : 1;
		}

		// S[0x48] = the ready word's EA, S[0x74] = the EA of a word that must be 0
		u32 ready_ea = 0, w74_ea = 0, ready = 0, w74 = 0;

		if (!word(param + 0x48, ready_ea) || !word(param + 0x74, w74_ea) || !word(ready_ea, ready) || !word(w74_ea, w74))
		{
			return 2;
		}

		watch[0][0] = ready_ea;
		watch[0][1] = 4;
		watch[1][0] = w74_ea;
		watch[1][1] = 4;
		vals[0] = ready;
		vals[1] = w74;
		return ready == 0 || w74 != 0 ? 0 : 1;
	}

	// The run's first command: its entry (the kernel context's +0x94 is zeroed before the job's end is seen, so the
	// entry's words are kept from here) and the test from memory
	static void hold_direct(const spu_thread& spu)
	{
		const u32 e = spu._ref<u32>(0x3e94);

		if (!e || e > 0x3ff70 || e % 16)
		{
			return;
		}

		t_hr.have = true;
		t_hr.param = spu._ref<u32>(e + 0x10);
		t_hr.mode = spu._ref<u32>(e + 0x18);

		u32 vals[3]{}, watch[2][2]{};
		t_hr.direct = static_cast<u8>(hold_test(t_r.kind - 1, t_hr.param, t_hr.mode, hold_mem, vals, watch));
	}

	static void hold_flush()
	{
		if (++t_hc.n_flush % 256)
		{
			return;
		}

		for (u32 k = 0; k < 3; k++)
		{
			for (u32 s = 0; s < 2; s++)
			{
				for (u32 p = 0; p < 3; p++)
				{
					for (u32 o = 0; o < 3; o++)
					{
						if (t_hc.c[k][s][p][o]) s_hc[k][s][p][o] += std::exchange(t_hc.c[k][s][p][o], 0);
					}
				}
			}
		}

		for (u32 i = 0; i < 6; i++)
		{
			if (t_hc.site[i]) s_hsite[i] += std::exchange(t_hc.site[i], 0);
		}

		const u64 now = get_system_time();
		const u64 last = s_hold_last_us.load();

		if (!last)
		{
			s_hold_last_us.compare_and_swap(0, now);
			return;
		}

		if (now - last < 10'000'000 || !s_hold_last_us.compare_and_swap_test(last, now))
		{
			return;
		}

		const double secs = (now - last) / 1e6;
		static constexpr const char* names[3] = {"edge_culling", "sdsm", "deferred_lighting"};

		for (u32 k = 0; k < 3; k++)
		{
			u64 c[2][3][3], sum[12], st[4];

			for (u32 s = 0; s < 2; s++)
			{
				for (u32 p = 0; p < 3; p++)
				{
					for (u32 o = 0; o < 3; o++)
					{
						c[s][p][o] = s_hc[k][s][p][o].exchange(0);
					}
				}
			}

			{
				std::lock_guard lock(s_hk_mutex);

				for (u32 i = 0; i < 12; i++)
				{
					sum[i] = std::exchange(s_hk_sum[k][i], 0);
				}
			}

			for (u32 i = 0; i < 4; i++)
			{
				st[i] = s_hk_store[k][i].exchange(0);
			}

			const double closed = sum[1] ? 1. * sum[1] : 1.;

			spu_log.warning("vanillad1: jqhold 10s: SP52=%u %s: by the run's bytes: hold>no-op %llu, hold>worked %llu, hold>ended %llu, run>no-op %llu, run>worked %llu, run>ended %llu, not known %llu; by memory at the start: hold>no-op %llu, hold>worked %llu, hold>ended %llu, run>no-op %llu, run>worked %llu, run>ended %llu, not known %llu; blocks opened %llu, closed %llu (life %.0f us, runs %.1f, no-ops %.1f, ends %.1f a block), most live %llu, runs with no slot %llu; watched words changed %llu with another job's SPU store seen, %llu without; the test turned to work %llu with one, %llu without; SPU stores into the watched words: its own kind %llu, another polling kind %llu, another job %llu, the kernel %llu (%.1f s)",
				vd1::live(vd1::lf::SP52), names[k],
				c[0][0][0], c[0][0][1], c[0][0][2], c[0][1][0], c[0][1][1], c[0][1][2], c[0][2][0] + c[0][2][1] + c[0][2][2],
				c[1][0][0], c[1][0][1], c[1][0][2], c[1][1][0], c[1][1][1], c[1][1][2], c[1][2][0] + c[1][2][1] + c[1][2][2],
				sum[0], sum[1], sum[2] / closed, sum[3] / closed, sum[6] / closed, sum[4] / closed, sum[5], sum[7],
				sum[8], sum[9], sum[10], sum[11], st[0], st[1], st[2], st[3], secs);
		}

		u64 site[6];

		for (u32 i = 0; i < 6; i++)
		{
			site[i] = s_hsite[i].exchange(0);
		}

		spu_log.warning("vanillad1: jqhold sites 10s: find's entry %llu, found exit %llu (after a data take %llu, without one %llu, registers sane %llu), not-found exit %llu (%.1f s)",
			site[0], site[1], site[3], site[4], site[5], site[2], secs);
	}

	// A run of a polling kind is over (outcome 0 a no-op re-queue, 1 a re-queue after it stored, 2 an end without a push)
	static void hold_check(const spu_thread&, u32 outcome)
	{
		const u32 k = t_r.kind - 1;

		if (k > 2 || outcome > 2)
		{
			return;
		}

		// SP53: what the run after a hand-over did. After the safety net a run that worked or ended is a missed wake
		// (must be 0); after a turned test a no-op run is a wasted hand-over (another instance was first).
		if (t_h2.handed_kind == k + 1)
		{
			if (t_h2.handed_why == 1)
			{
				t_h2.c[12 * k + (outcome == 0 ? h2_net_noop : h2_net_work)]++;
			}
			else if (t_h2.handed_why == 0)
			{
				t_h2.c[12 * k + (outcome == 0 ? h2_turn_noop : h2_turn_work)]++;
			}
		}

		t_h2.handed_kind = 0;

		u32 vals[3]{}, watch[2][2]{};
		const u32 by_bytes = t_hr.have && !t_r.overflow ? hold_test(k, t_hr.param, t_hr.mode, hold_cap, vals, watch) : 2;
		const u32 by_mem = t_hr.have ? t_hr.direct : 2;

		t_hc.c[k][0][by_bytes][outcome]++;
		t_hc.c[k][1][by_mem][outcome]++;

		if (by_bytes == 0 && outcome != 0 && s_hold_errors++ < 16)
		{
			std::string ranges;

			for (u32 i = 0; i < t_r.n && i < 8; i++)
			{
				fmt::append(ranges, " 0x%x:%u", t_r.ea[i], t_r.size[i]);
			}

			spu_log.error("vanillad1: jqhold check: kind %u: the test said hold and the run %s: block 0x%x, mode %u, words 0x%x 0x%x 0x%x, by memory at its start %u, ranges kept %u:%s; its first store: pc 0x%x cmd 0x%x ea 0x%x",
				k, outcome == 1 ? "stored before its push" : "ended without a push", t_hr.param, t_hr.mode, vals[0], vals[1], vals[2], by_mem, t_r.n, ranges, t_r.w_pc, t_r.w_cmd, t_r.w_ea);
		}

		if (t_hr.have)
		{
			std::lock_guard lock(s_hk_mutex);

			const u64 now = get_system_time();
			auto& sum = s_hk_sum[k];
			hold_key* key = nullptr;
			hold_key* spare = nullptr;
			u32 live = 0, live_kind = 0;

			for (auto& s : s_hk)
			{
				if (s.kind && now - s.t_last > hold_stale_us)
				{
					// Not run for a while: the block is over
					auto& old = s_hk_sum[s.kind - 1];
					old[1]++;
					old[2] += s.t_last - s.t_first;
					old[3] += s.runs;
					old[4] += s.ends;
					old[6] += s.noops;
					s.w_kind = 0;
					s.w_size[0] = 0;
					s.w_size[1] = 0;
					s.kind = 0;
				}

				if (!s.kind)
				{
					if (!spare) spare = &s;
					continue;
				}

				live++;
				live_kind += s.kind == k + 1;

				if (s.kind == k + 1 && s.param == t_hr.param)
				{
					key = &s;
				}
			}

			if (!key && spare)
			{
				key = spare;
				key->kind = k + 1;
				key->param = t_hr.param;
				key->t_first = now;
				key->runs = 0;
				key->noops = 0;
				key->ends = 0;
				key->last_test = 2;
				key->w_same = 0;
				key->w_other = 0;
				sum[0]++;
				live++;
				live_kind++;
			}

			s_hk_live = live;
			sum[5] = std::max<u64>(sum[5], live_kind);

			if (!key)
			{
				sum[7]++;
			}
			else
			{
				key->runs++;
				key->noops += outcome == 0;
				key->ends += outcome == 2;
				key->t_last = now;

				if (by_bytes != 2)
				{
					key->w_same = 0;
					const bool other = key->w_other.exchange(0) != 0;

					if (key->last_test != 2)
					{
						if (std::memcmp(key->last_vals, vals, sizeof(vals)) != 0) sum[other ? 8 : 9]++;
						if (key->last_test == 0 && by_bytes == 1) sum[other ? 10 : 11]++;
					}

					std::memcpy(key->last_vals, vals, sizeof(vals));
					key->last_test = static_cast<u8>(by_bytes);
					key->w_ea[0] = watch[0][0];
					key->w_size[0] = watch[0][1];
					key->w_ea[1] = watch[1][0];
					key->w_size[1] = watch[1][1];
					key->w_kind = k + 1;
				}
			}
		}

		hold_flush();
	}

	// An SPU store that touches a live block's watched words (the table is read without the lock: a diagnostic)
	static void hold_store_hit(const spu_thread& spu, hold_key& s, u32 kind)
	{
		const u32 img = spu.pc >= ls_job ? static_cast<u32>(spu._ref<u32>(ls_image_ea)) : 0;
		u32 cls = 3;

		if (img)
		{
			cls = img == rq_images[kind - 1] ? 0 : (img == rq_images[0] || img == rq_images[1] || img == rq_images[2]) ? 1 : 2;
		}

		s_hk_store[kind - 1][cls]++;
		(cls == 0 ? s.w_same : s.w_other)++;
	}

	static void hold_store(const spu_thread& spu, u32 ea, u32 size)
	{
		if (!size)
		{
			return;
		}

		for (auto& s : s_hk)
		{
			const u32 kind = s.w_kind.load(std::memory_order_relaxed);

			if (kind < 1 || kind > 3)
			{
				continue;
			}

			for (u32 i = 0; i < 2; i++)
			{
				const u32 wsz = s.w_size[i].load(std::memory_order_relaxed), wea = s.w_ea[i].load(std::memory_order_relaxed);

				if (wsz && ea < wea + wsz && wea < ea + size)
				{
					hold_store_hit(spu, s, kind);
					break;
				}
			}
		}
	}

	// A conditional store that succeeded: only the watched bytes it really changed count
	static void hold_store_line(const spu_thread& spu, u32 line, u32 lsa)
	{
		const u8* after = spu.ls + (lsa & 0x3ff80);
		const u8* before = reinterpret_cast<const u8*>(spu.rdata);

		for (auto& s : s_hk)
		{
			const u32 kind = s.w_kind.load(std::memory_order_relaxed);

			if (kind < 1 || kind > 3)
			{
				continue;
			}

			for (u32 i = 0; i < 2; i++)
			{
				const u32 wsz = s.w_size[i].load(std::memory_order_relaxed), wea = s.w_ea[i].load(std::memory_order_relaxed);
				const u32 lo = std::max(wea, line), hi = std::min(wea + wsz, line + 128);

				if (wsz && lo < hi && std::memcmp(after + (lo - line), before + (lo - line), hi - lo) != 0)
				{
					hold_store_hit(spu, s, kind);
					break;
				}
			}
		}
	}

	// SP52: the store commands of any job's or the kernel's code (called before the command runs)
	static void hold_probe(spu_thread& spu)
	{
		if (!s_hk_live)
		{
			return;
		}

		struct list_element
		{
			u8 sb;
			u8 pad;
			be_t<u16> ts;
			be_t<u32> ea;
		};

		const auto& cmd = spu.ch_mfc_cmd;
		const u32 c = cmd.cmd & ~0x1b; // without the barrier / fence, start and reverse bits

		if (c == MFC_PUT_CMD)
		{
			hold_store(spu, cmd.eal, cmd.size);
		}
		else if (c == (MFC_PUT_CMD | MFC_LIST_MASK))
		{
			const auto item = spu._ptr<const list_element>(cmd.eal & 0x3fff8);

			for (u32 i = 0; i < cmd.size / 8; i++)
			{
				hold_store(spu, item[i].ea, item[i].ts & 0x7fff);
			}
		}
		else if (cmd.cmd == MFC_PUTLLUC_CMD || cmd.cmd == MFC_PUTQLLUC_CMD)
		{
			hold_store(spu, cmd.eal & -128, 128);
		}
	}

	// SP52 (X531): the three sites in the kernel's find that a hold will use. This build only counts them and looks at
	// the registers (SPULLVMRecompiler.cpp emits the call where the program's words are find's; pc and the registers are
	// in the context then). 1 = find's entry, 2 = its found exit (after the count's decrement: r83 = the entry buffer,
	// r82 -> the queue's EA in the kernel context), 3 = its not-found exit.
	static void site_count(spu_thread& spu, u32 which)
	{
		t_hc.site[which - 1]++;

		if (which == 2)
		{
			t_hc.site[std::exchange(t_hc.take_pending, false) ? 3 : 4]++;

			const u32 l = spu.gpr[83]._u32[3], qp = spu.gpr[82]._u32[3];
			bool sane = l >= 0x3000 && l <= 0x3ff70 && l % 16 == 0 && qp >= 0x3e50 && qp < 0x3e70 && qp % 4 == 0;

			if (sane)
			{
				const u32 type = spu._ref<u32>(l + 8), q = spu._ref<u32>(qp);
				sane = (type == 1 || type == 3) && q % 8 == 0 && q >= 0x10000 && vm::check_addr(q + 40);
			}

			t_hc.site[5] += sane;
		}
	}

	// SP53 / SP55 (X531 build B). Under the mutex: the table belongs to this boot (a stop and a new boot in one process
	// must not meet the last boot's entries)
	static void held_session()
	{
		const u64 id = static_cast<u64>(Emu.GetEmulationIdentifier());

		if (s_held_session != id)
		{
			for (auto& e : s_held)
			{
				e.kind = 0;
			}

			s_held_n = 0;
			s_held_session = id;
		}
	}

	// An entry's kind from its module descriptor (entry+0): the image EA at descriptor+0x68 is one of the three
	static u32 held_kind(u32 desc)
	{
		static atomic_t<u32> s_desc[3]{};

		if (desc < 0x10000)
		{
			return 0;
		}

		for (u32 k = 0; k < 3; k++)
		{
			if (s_desc[k] == desc)
			{
				return k + 1;
			}
		}

		u32 image = 0;

		if (!hold_mem(desc + 0x68, image))
		{
			return 0;
		}

		for (u32 k = 0; k < 3; k++)
		{
			if (image == rq_images[k])
			{
				s_desc[k] = desc;
				return k + 1;
			}
		}

		return 0;
	}

	// Why a held entry may go now: 0 its test says work, 1 the safety net, 2 its kind is switched off, 3 its test
	// could not be made; 4 = it stays
	static u32 held_why(const held_view& e, u32 mask, u64 net, u64 now)
	{
		if (e.kind < 1 || e.kind > 3)
		{
			return 4;
		}

		if (!(mask & (1u << (e.kind - 1))))
		{
			return 2;
		}

		u32 vals[3]{}, watch[2][2]{};
		const u32 test = hold_test(e.kind - 1, e.param, e.mode, hold_mem, vals, watch);

		if (test == 1)
		{
			return 0;
		}

		if (test == 2)
		{
			return 3;
		}

		return now > e.t_held && now - e.t_held > net ? 1 : 4;
	}

	static u64 held_net()
	{
		const u32 set = vd1::live(vd1::lf::SP54);
		return set ? std::min<u32>(set, 1000000) : 20000;
	}

	static held_view held_look(const held_entry& e)
	{
		return {e.kind.load(std::memory_order_relaxed), e.param.load(std::memory_order_relaxed), e.mode.load(std::memory_order_relaxed), e.t_held.load(std::memory_order_relaxed)};
	}

	// Without the mutex: the oldest held entry that may go now (its index), or -1
	static s32 held_first(u32 mask, u64 net, u64 now)
	{
		s32 best = -1;
		u64 best_t = ~u64{0};

		for (u32 i = 0; i < held_max; i++)
		{
			const held_view v = held_look(s_held[i]);

			if (v.kind && v.t_held < best_t && held_why(v, mask, net, now) != 4)
			{
				best = static_cast<s32>(i);
				best_t = v.t_held;
			}
		}

		return best;
	}

	// Any wake source: the sleepers look again
	static void wake(u32 source)
	{
		s_h2[h2_wake_rsx + source]++;
		s_wake_gen++;

		if (s_wake_waiters)
		{
			s_wake_gen.notify_all();
		}
	}

	// An SPU's conditional store that raised a queue's count (a push by a job or by the kernel)
	static void wake_on_putllc(const spu_thread& spu, u32 line, u32 lsa)
	{
		for (u32 i = 0; i < 2; i++)
		{
			const u32 w = s_ppu_watch[i];

			if (w && (w & -128) == line)
			{
				be_t<u32> before, after;
				std::memcpy(&before, reinterpret_cast<const u8*>(spu.rdata) + (w & 127), 4);
				std::memcpy(&after, spu.ls + (lsa & 0x3ff80) + (w & 127), 4);

				if (static_cast<u32>(after) > static_cast<u32>(before))
				{
					wake(4);
				}
			}
		}
	}

	static void hold2_flush()
	{
		if (++t_h2.n_flush % 1024)
		{
			return;
		}

		for (u32 i = 0; i < h2_count; i++)
		{
			if (t_h2.c[i]) s_h2[i] += std::exchange(t_h2.c[i], 0);
		}

		const u64 now = get_system_time();
		const u64 last = s_h2_last_us.load();

		if (!last)
		{
			s_h2_last_us.compare_and_swap(0, now);
			return;
		}

		if (now - last < 10'000'000 || !s_h2_last_us.compare_and_swap_test(last, now))
		{
			return;
		}

		u64 r[h2_count];

		for (u32 i = 0; i < h2_count; i++)
		{
			r[i] = s_h2[i].exchange(0);
		}

		const double secs = (now - last) / 1e6;
		static constexpr const char* names[3] = {"edge_culling", "sdsm", "deferred_lighting"};
		std::string kinds;

		for (u32 k = 0; k < 3; k++)
		{
			const u64* p = r + 12 * k;
			const u64 handed = p[h2_turned] + p[h2_net] + p[h2_switch] + p[h2_unknown];

			fmt::append(kinds, " %s: held %llu (table full %llu), handed over: its test turned %llu, the safety net %llu, switched off %llu, test not made %llu; held %.0f us on average, %llu at most; after the net the run: no-op again %llu, WORKED OR ENDED %llu; after a turn: no-op %llu, worked or ended %llu;",
				names[k], p[h2_held], p[h2_full], p[h2_turned], p[h2_net], p[h2_switch], p[h2_unknown], handed ? 1. * p[h2_held_us] / handed : 0., s_h2_max[k].exchange(0),
				p[h2_net_noop], p[h2_net_work], p[h2_turn_noop], p[h2_turn_work]);
		}

		spu_log.warning("vanillad1: jqhold2 10s: SP53=%u SP54=%u SP55=%u SP56=%u:%s held now %u; a ready entry left (its queue not this SPU's) %llu; find's entry with held entries %.1f ms; idle waits %llu, %.1f ms (%.2f SPUs, %.0f us a wait), ended by a count %llu, a held entry %llu, the bound %llu, state %llu; wakes: RSX %llu, PPU push %llu, edge item %llu, edge mask %llu, SPU push %llu (%.1f s)",
			vd1::live(vd1::lf::SP53), vd1::live(vd1::lf::SP54), vd1::live(vd1::lf::SP55), vd1::live(vd1::lf::SP56), kinds, s_held_n.load(), r[h2_skipped], r[h2_hand_us] / 1000.,
			r[h2_waits], r[h2_wait_us] / 1000., r[h2_wait_us] / 1e6 / secs, r[h2_waits] ? 1. * r[h2_wait_us] / r[h2_waits] : 0., r[h2_end_count], r[h2_end_held], r[h2_end_bound], r[h2_end_state],
			r[h2_wake_rsx], r[h2_wake_ppu_push], r[h2_wake_edge_item], r[h2_wake_edge_mask], r[h2_wake_spu_push], secs);
	}

	// Find's found exit: hold the entry when its kind is held and its test says "no work yet". True = the pc was moved.
	static bool hold_take(spu_thread& spu)
	{
		const u32 mask = vd1::live(vd1::lf::SP53);

		// Nothing is held by an SPU on which the hand-over's place was never seen in order (what is held must come back)
		if (!mask || !t_h2.entry_ok)
		{
			return false;
		}

		const u32 l = spu.gpr[83]._u32[3], qp = spu.gpr[82]._u32[3];

		if (l < 0x3000 || l > 0x3ff70 || l % 16 || qp < 0x3e50 || qp >= 0x3e70 || qp % 4)
		{
			return false;
		}

		const u32 type = spu._ref<u32>(l + 8);

		if (type != 1 && type != 3)
		{
			return false;
		}

		const u32 kind = held_kind(spu._ref<u32>(l));

		if (!kind || !(mask & (1u << (kind - 1))))
		{
			return false;
		}

		const u32 param = spu._ref<u32>(l + 0x10), mode = spu._ref<u32>(l + 0x18);
		u32 vals[3]{}, watch[2][2]{};

		if (hold_test(kind - 1, param, mode, hold_mem, vals, watch) != 0)
		{
			return false;
		}

		{
			std::lock_guard lock(s_held_mutex);
			held_session();
			held_entry* slot = nullptr;

			for (auto& e : s_held)
			{
				if (!e.kind)
				{
					slot = &e;
					break;
				}
			}

			if (!slot)
			{
				t_h2.c[12 * (kind - 1) + h2_full]++;
				return false;
			}

			slot->queue = spu._ref<u32>(qp);
			slot->param = param;
			slot->mode = mode;
			slot->t_held = get_system_time();
			std::memcpy(slot->entry, spu._ptr<u8>(l), 0x80);
			slot->kind = kind; // last: the looks without the mutex go by it
			s_held_n++;
		}

		if (kind == 1 && s_ppu_watch[2] != param + 0x404)
		{
			// The culling ring's producer count: the PPU's stwcx there says an item is coming
			s_ppu_watch[2] = param + 0x404;
		}

		// What the job's own yield leaves in the kernel context ("share the SPUs")
		spu.vd1_ls_written(0x3e14, 4); // vanillad1 (X550 R1a)
		spu._ref<u32>(0x3e14) = 1;

		// The census (SP49) opened a job at the count's decrement: none runs
		t_c.t_take = 0;
		rq_reset();

		t_h2.c[12 * (kind - 1) + h2_held]++;

		// Go on in find where it goes after putting a non-SPU entry back (listing 0x5664, the found exit is 0x572c):
		// the next try on the same queue, its try count started again (an entry held is no failed try)
		spu.gpr[84] = v128::from32p(0);
		spu.pc = (spu.pc - 0xc8) & 0x3fffc;
		return true;
	}

	// Find's entry: hand over a held entry that may go. True = find "found" it and the pc is at its return address.
	static bool hold_hand(spu_thread& spu)
	{
		const u32 l = spu.gpr[4]._u32[3];

		if (spu.gpr[3]._u32[3] != 0x3e00 || l < 0x3000 || l > 0x3ff70 || l % 16)
		{
			return false;
		}

		t_h2.entry_ok = true;

		if (!s_held_n)
		{
			return false;
		}

		const u32 mask = vd1::live(vd1::lf::SP53);
		const u64 net = held_net();
		const u32 nq = std::min<u32>(spu._ref<u32>(0x3e4c), 8);
		const u64 t0 = get_system_time();
		u32 kind = 0, why = 0;
		u64 held_us = 0;

		// A first look without the mutex (this place is passed tens of thousands of times a second by SPUs that find
		// nothing): only an entry that may go is then looked at again under it
		if (const s32 first = held_first(mask, net, t0); first >= 0)
		{
			std::lock_guard lock(s_held_mutex);
			held_session();
			held_entry* best = &s_held[first];
			const u32 best_why = held_why(held_look(*best), mask, net, t0);

			if (best_why != 4)
			{
				// Only an SPU whose kernel lists the entry's queue takes it
				bool listed = false;

				for (u32 i = 0; i < nq; i++)
				{
					listed |= spu._ref<u32>(0x3e50 + 4 * i) == best->queue;
				}

				if (!listed)
				{
					t_h2.c[h2_skipped]++;
				}
				else
				{
					const u64 since = best->t_held;
					spu.vd1_ls_written(l, 0x80); // vanillad1 (X550 R1a)
					spu.vd1_ls_written(0x3e90, 4);
					std::memcpy(spu._ptr<u8>(l), best->entry, 0x80);
					spu._ref<u32>(0x3e90) = best->queue;
					kind = best->kind;
					why = best_why;
					held_us = t0 > since ? t0 - since : 0;
					best->kind = 0;
					s_held_n--;
				}
			}
		}

		t_h2.c[h2_hand_us] += get_system_time() - t0;

		if (!kind)
		{
			return false;
		}

		const u32 k = kind - 1;
		t_h2.c[12 * k + h2_turned + why]++;
		t_h2.c[12 * k + h2_held_us] += held_us;
		s_h2_max[k].fetch_op([&](u64& v)
		{
			if (v >= held_us)
			{
				return false;
			}

			v = held_us;
			return true;
		});

		t_h2.handed_kind = static_cast<u8>(kind);
		t_h2.handed_why = static_cast<u8>(why);

		// The census and the classifier see a job from here (there is no count decrement for it)
		if (vd1::live(vd1::lf::SP49) | vd1::live(vd1::lf::SP50))
		{
			census_take(spu.pc);
		}

		// find returns 1 (in all four words, as its `il r4, 1` / `ori r3, r4, 0`) to its caller
		for (u32 i = 0; i < 4; i++)
		{
			spu.gpr[3]._u32[i] = 1;
		}

		spu.pc = spu.gpr[0]._u32[3] & 0x3fffc;
		return true;
	}

	// Find's not-found exit: with every queue's count at 0 the SPU sleeps on the host until a count is above 0, a held
	// entry may go, an event says so, or SP55 us
	static void hold_idle(spu_thread& spu)
	{
		const u32 bound_set = vd1::live(vd1::lf::SP55);

		if (!bound_set || spu.mfc_size || (spu.interrupts_enabled && spu.ch_events.load().mask))
		{
			return;
		}

		const u32 nq = spu._ref<u32>(0x3e4c);
		u32 count_ea[8]{};

		if (nq < 1 || nq > 8)
		{
			return;
		}

		for (u32 i = 0; i < nq; i++)
		{
			const u32 q = spu._ref<u32>(0x3e50 + 4 * i);

			if (q % 8 || q < 0x10000 || !vm::check_addr(q + 40, vm::page_readable, 4))
			{
				return;
			}

			count_ea[i] = q + 40;
		}

		const auto counts_zero = [&]()
		{
			for (u32 i = 0; i < nq; i++)
			{
				be_t<u32> count;
				std::memcpy(&count, vm::base(count_ea[i]), 4);

				if (static_cast<u32>(count) != 0)
				{
					return false;
				}
			}

			return true;
		};

		if (!counts_zero())
		{
			return;
		}

		// The words whose PPU stwcx wakes: the queues' counts (a push) and the edge mask (the abort word was cleared)
		for (u32 i = 0; i < nq && i < 2; i++)
		{
			if (s_ppu_watch[i] != count_ea[i]) s_ppu_watch[i] = count_ea[i];
		}

		if (s_ppu_watch[3] != ea_edge_mask) s_ppu_watch[3] = ea_edge_mask;

		const auto held_ready = [&](u64 now)
		{
			if (!s_held_n)
			{
				return false;
			}

			return held_first(vd1::live(vd1::lf::SP53), held_net(), now) >= 0;
		};

		const u64 bound = std::min<u32>(bound_set, 20000);
		const u64 spin = std::min<u32>(vd1::live(vd1::lf::SP56), 1000);

		const bs_t<cpu_flag> s_break = cpu_flag::stop + cpu_flag::exit + cpu_flag::pause + cpu_flag::suspend + cpu_flag::again + cpu_flag::memory +
			cpu_flag::yield + cpu_flag::preempt + cpu_flag::req_exit + cpu_flag::dbg_global_pause + cpu_flag::dbg_pause + cpu_flag::dbg_step;

		const u64 t0 = get_system_time();
		u64 now = t0, t_event = 0;
		u32 why = h2_end_bound;

		// The census (SP49): this SPU is idle from here, not in the kernel
		if (!t_c.t_idle && t_c.t_close && !t_c.t_take)
		{
			t_c.t_idle = t0;
		}

		out_scope vd1_os(spu, oh_sleep); // X549.2 SPUOUT (SP70): the SP55 idle sleep

		spu.state += cpu_flag::wait;
		s_wake_waiters++;

		while (true)
		{
			if (!spu.state.none_of(s_break) || spu.ch_in_mbox.get_count() || spu.ch_snr1.get_count() || spu.ch_snr2.get_count())
			{
				why = h2_end_state;
				break;
			}

			// The generation is read before the conditions: an event between the checks and the wait is not lost
			const u32 gen = s_wake_gen.load();

			if (!counts_zero())
			{
				why = h2_end_count;
				break;
			}

			now = get_system_time();

			if (held_ready(now))
			{
				why = h2_end_held;
				break;
			}

			if (now - t0 >= bound)
			{
				break;
			}

			if (t_event && now - t_event < spin)
			{
				// Right after an event: the word it announces may land a moment later
				utils::busy_wait(300);
				continue;
			}

			s_wake_gen.wait(gen, atomic_wait_timeout{(bound - (now - t0)) * 1000});

			if (s_wake_gen.load() != gen)
			{
				t_event = get_system_time();
			}
		}

		s_wake_waiters--;
		now = get_system_time();

		// Leaves the wait state (and pauses here if asked to); find then returns "nothing found" as it was about to
		static_cast<void>(spu.test_stopped());

		t_h2.c[h2_waits]++;
		t_h2.c[h2_wait_us] += now - t0;
		t_h2.c[why]++;
	}

	// The three places in find. True = the pc was moved: the caller leaves through the dispatcher.
	static bool site(spu_thread& spu, u32 which)
	{
		if (which < 1 || which > 3)
		{
			return false;
		}

		if (vd1::live(vd1::lf::SP52))
		{
			site_count(spu, which);
		}

		if (!(vd1::live(vd1::lf::SP53) | vd1::live(vd1::lf::SP55)) && !s_held_n)
		{
			return false;
		}

		bool moved = false;

		if (which == 1)
		{
			moved = hold_hand(spu);
		}
		else if (which == 2)
		{
			moved = hold_take(spu);
		}
		else
		{
			hold_idle(spu);
		}

		hold2_flush();
		return moved;
	}

	// SP50: the job's code reaches the mutex for the first time in this run = its push starts here
	static void rq_trigger(spu_thread& spu)
	{
		t_r.pushed = true;

		const u32 k = t_r.kind - 1;
		const bool noop = !t_r.wrote && !t_r.overflow && t_r.n != 0;

		// X531 (SP52): the host's test against what this run did
		if (vd1::live(vd1::lf::SP52))
		{
			hold_check(spu, t_r.wrote ? 1 : 0);
		}

		t_r.c[k]++;
		t_r.c[7] += t_r.overflow;

		// What the last park's end was worth, seen at this SPU's next run that re-queues
		if (t_r.last_end == 3 && t_r.wrote)
		{
			t_r.c[15]++;
		}
		else if (t_r.last_end == 1)
		{
			t_r.c[noop ? 16 : 17]++;
		}

		t_r.last_end = 0;

		if (noop)
		{
			t_r.c[3 + k]++;
			t_r.c[8] += t_r.n;
			t_r.c[18] += t_r.used;

			const bool can_park = !spu.mfc_size && !(spu.interrupts_enabled && spu.ch_events.load().mask);

			if (vd1::live(vd1::lf::SP50) >= 4)
			{
				if (t_r.rotate)
				{
					// Going round after a queued entry's input changed: no park until that entry is met
					t_r.rotate--;
					t_r.c[21]++;
				}
				else if (rq_real_queued() == 0)
				{
					t_r.c[6]++;

					if (can_park)
					{
						rq_park(spu, true);
					}
				}

				// For the others this push is a no-op re-queue, unless its inputs are no longer what the run read (then it
				// has work: not counted, so the count rises above the estimate and the parked SPUs wake)
				if (rq_inputs_same() && rq_watch_register())
				{
					s_rq_est++;
					t_r.c[22]++;
				}
				else
				{
					t_r.c[23]++;
				}
			}
			else if (all_counts_zero())
			{
				t_r.c[6]++;

				if (vd1::live(vd1::lf::SP50) >= 2 && can_park)
				{
					rq_park(spu);
				}
			}
		}
		else
		{
			// A run that worked: it is what a going-round SPU was looking for
			t_r.rotate = 0;
		}

		rq_flush();
	}

	// SP50: every MFC command of the running job's own code before its push (called before the command runs). GETLLAR
	// comes through on_getllar and a PUTLLC counts by its result (on_putllc_ok)
	static void on_mfc(spu_thread& spu)
	{
		// X531 (SP52): who stores into the polling blocks' watched words (any job, the kernel too)
		if (vd1::live(vd1::lf::SP52))
		{
			hold_probe(spu);
		}

		if (spu.pc < ls_job || !t_c.t_take || !rq_kind(spu))
		{
			return;
		}

		if (t_r.pushed)
		{
			// After the push started: only how much the run still PUTs (a push alone: 0x88 bytes)
			const u32 c = spu.ch_mfc_cmd.cmd & ~0x13; // without the barrier / fence and reverse bits

			if (c == MFC_PUT_CMD)
			{
				t_r.after += spu.ch_mfc_cmd.size;
			}
			else if (c == (MFC_PUT_CMD | MFC_LIST_MASK))
			{
				t_r.after += 0x1000; // a list PUT is never part of a push
			}

			return;
		}

		struct list_element
		{
			u8 sb;
			u8 pad;
			be_t<u16> ts;
			be_t<u32> ea;
		};

		const auto& cmd = spu.ch_mfc_cmd;

		switch (cmd.cmd)
		{
		case MFC_GET_CMD:
		case MFC_GETB_CMD:
		case MFC_GETF_CMD:
		{
			rq_read(cmd.eal, cmd.size);
			break;
		}
		case MFC_GETL_CMD:
		case MFC_GETLB_CMD:
		case MFC_GETLF_CMD:
		{
			const auto item = spu._ptr<const list_element>(cmd.eal & 0x3fff8);

			for (u32 i = 0; i < cmd.size / 8 && !t_r.overflow; i++)
			{
				rq_read(item[i].ea, item[i].ts & 0x7fff);
			}

			break;
		}
		case MFC_GETLLAR_CMD:
		case MFC_PUTLLC_CMD:
		case MFC_SDCRT_CMD:
		case MFC_SDCRTST_CMD:
		{
			break;
		}
		default:
		{
			// A PUT, a list PUT, PUTLLUC, PUTQLLUC, a signal, SDCRZ: the run changes shared memory
			if (!t_r.wrote)
			{
				t_r.w_pc = spu.pc;
				t_r.w_cmd = cmd.cmd;
				t_r.w_ea = cmd.eal;
			}

			t_r.wrote = true;
			break;
		}
		}
	}

	static void mutex_wait(spu_thread& spu, u32 line, u32 off)
	{
		const u64 bound = std::min<u32>(vd1::live(vd1::lf::SP10), 5000);
		const u32 mode = vd1::live(vd1::lf::SP12);
		const volatile u64* owner = static_cast<const volatile u64*>(vm::base(line + off));

		const bs_t<cpu_flag> s_break = cpu_flag::stop + cpu_flag::exit + cpu_flag::pause + cpu_flag::suspend + cpu_flag::again + cpu_flag::memory +
			cpu_flag::yield + cpu_flag::preempt + cpu_flag::req_exit + cpu_flag::dbg_global_pause + cpu_flag::dbg_pause + cpu_flag::dbg_step;

		const u64 t0 = get_system_time();
		u64 now = t0;
		usz why = 8; // c[] index: 7 free, 8 the bound, 9 state

		spu.state += cpu_flag::wait;

		while (true)
		{
			if (!spu.state.none_of(s_break) || spu.ch_in_mbox.get_count() || spu.ch_snr1.get_count() || spu.ch_snr2.get_count())
			{
				why = 9;
				break;
			}

			if (!(mode & 1) && *owner == 0)
			{
				why = 7;
				break;
			}

			now = get_system_time();

			if (now - t0 >= bound)
			{
				break;
			}

			if (mode & 4)
			{
				// X529 (SP12 bit 4): a real sleep on the mutex line's reservation: the unlock is a store to this line and
				// wakes its waiters. The owner is read after `rtime`, and the wait is refused when the line has moved on.
				const u64 rtime = vm::reservation_acquire(line) & -128;

				if (!(mode & 1) && *owner == 0)
				{
					why = 7;
					break;
				}

				if (auto [wait_var, flag_val] = vm::reservation_notifier_begin_wait(line, rtime); wait_var)
				{
					utils::bless<atomic_t<u32>>(&wait_var->raw().wait_flag)->wait(flag_val, atomic_wait_timeout{(bound - (now - t0)) * 1000});
					vm::reservation_notifier_end_wait(*wait_var);
				}
			}
			else if ((mode & 2) && now - t0 >= 20)
			{
				std::this_thread::yield();
			}
			else
			{
				utils::busy_wait(300);
			}
		}

		now = get_system_time();

		// Leaves the wait state (and pauses here if asked to); the GETLLAR then runs as if issued now
		static_cast<void>(spu.test_stopped());

		t_m.c[5]++;
		t_m.c[6] += now - t0;
		t_m.c[why]++;
	}

	// Any GETLLAR on the learned mutex line: a try (X527.16f: from the data, any pc)
	static void mutex_on_getllar(spu_thread& spu, u32 line)
	{
		u32 off = 0;

		if (!line || line != mutex_line(spu, off))
		{
			return;
		}

		t_m.c[2]++;

		// Two failed compares since this SPU's last take (the recursive try, then a real one): the guest's delay just ran.
		// Never while this SPU holds it (t_take): the owner would not reach 0 before the bound.
		if (t_m.fails >= 2 && t_m.t_fail && !t_m.t_take)
		{
			const u64 backoff_us = get_system_time() - t_m.t_fail;
			t_m.c[3]++;
			t_m.c[4] += backoff_us;
			t_m.contended = true;

			// X529 (SP49's line): who waited, the kernel after a job or a job's own copy of the lock
			const usz who = spu.pc < ls_job ? 5 : 7;
			t_c.c[who]++;
			t_c.c[who + 1] += backoff_us;

			if (vd1::live(vd1::lf::SP10) && !(spu.interrupts_enabled && spu.ch_events.load().mask) && !spu.mfc_size)
			{
				mutex_wait(spu, line, off);
			}
		}

		t_m.t_fail = 0;
		flush_mutex();
	}

	// Any PUTLLC (either result) on the learned mutex line, told apart by its data (X527.16f): an unchanged write-back is a
	// failed compare; a successful store that takes the owner doubleword from 0 to non-0 is a take, from non-0 to 0 a release
	static void mutex_on_putllc(spu_thread& spu, u32 line, bool ok, u32 lsa)
	{
		u32 off = 0;

		if (!line || line != mutex_line(spu, off))
		{
			return;
		}

		const u8* const written = spu.ls + (lsa & 0x3ff80);

		if (std::memcmp(written, spu.rdata, 128) == 0)
		{
			t_m.fails++;
			t_m.t_fail = get_system_time();
		}
		else if (ok)
		{
			u64 before = 0, after = 0;
			std::memcpy(&before, spu.rdata + off, 8);
			std::memcpy(&after, written + off, 8);

			if (!before && after)
			{
				t_m.c[0]++;
				t_m.c[1] += t_m.contended;
				t_m.fails = 0;
				t_m.contended = false;
				t_m.t_take = get_system_time();

				// X529 (SP49): a take by a job's own code while a job is open = that job pushing work
				if (t_c.t_take && spu.pc >= ls_job)
				{
					t_c.pushes++;
				}
			}
			else if (before && !after && t_m.t_take)
			{
				t_m.c[10] += get_system_time() - t_m.t_take;
				t_m.c[11]++;
				t_m.t_take = 0;
			}
		}

		flush_mutex();
	}

	// GETLLAR (DLYSPU, SPUPARK, SP10 or SP11 on): remember the line of a count read (a job take decrements the same line);
	// SPUPARK; the mutex's tries
	static void on_getllar(spu_thread& spu, u32 line)
	{
		const u32 pc = spu.pc;

		// X527.16e: the diagnostics and the 10-s line (every hooked GETLLAR)
		heartbeat(spu, pc);

		// X549 build 2: the census's beat (every 32nd hooked GETLLAR with the census on, before the SPURS kernel's return
		// below, so a kept-out SPU beats too)
		if ((vd1::live(vd1::lf::SP49) | vd1::live(vd1::lf::SP50)) && !(++t_c.beats & 31u))
		{
			census_fresh(get_system_time());
		}

		if (pc == ls_load_getllar)
		{
			t_q.d[1]++;
			t_q.d[2] += kernel_resident(spu);
		}

		// X527.16f: everything below from the data (lines learned from the kernel's context), not from pcs.
		// X529: the SPURS kernel itself is below LS 0xA00 (the test was `pc < 0x4000`, which also threw away every atomic
		// of the JobQueue kernel: its count reads and its mutex tries never reached the code below)
		if (pc < ls_kernel || line == spu.spurs_addr)
		{
			// The SPURS kernel (its poll between two rounds of the idle loop, its workload selection)
			t_p.spurs_mfc++;
			return;
		}

		const bool requeue = vd1::live(vd1::lf::SP50) != 0;
		const bool census = requeue || vd1::live(vd1::lf::SP49) != 0;

		// X529 (SP50): a re-queuing job's own code, before its push: its first atomic on the mutex line is the push (the
		// park, if the run was a no-op, is taken here, before the line is read); any other line is one of its inputs
		if (requeue && pc >= ls_job && t_c.t_take && !t_r.pushed && rq_kind(spu))
		{
			u32 moff = 0;

			if (line == mutex_line(spu, moff))
			{
				rq_trigger(spu);
			}
			else
			{
				rq_read(line, 128);
			}
		}

		// X529 (SP49): the kernel's first atomic on the mutex line after a job = that job is over (the completion code)
		if (census && pc < ls_job)
		{
			census_close(spu, line);
		}

		// The mutex's tries (SP10 / SP11; counted under SP49 too)
		if (vd1::live(vd1::lf::SP10) | vd1::live(vd1::lf::SP11) | vd1::live(vd1::lf::SP49))
		{
			mutex_on_getllar(spu, line);
		}

		// A count read: a GETLLAR on a learned queue line (the pop's CAS and the take's decrement too, when they share
		// the count's line: they come with a count above 0, so park_at_read never parks on them). Other GETLLARs leave the
		// set alone: what ends the idle loop is a changing store (on_putllc_ok) or a take.
		bool queue = false;
		u32 off = 0;

		for (u32 i = 0; i < t_q.n && !queue; i++)
		{
			queue = t_q.line[i] == line;
			off = t_q.off[i];
		}

		if (!queue)
		{
			return;
		}

		t_s.load_line = line;

		// Only the kernel reads a count to look for work (pc below ls_job). A job's atomics on a queue's line are its
		// pushes: parking one of those would hold back the very job the idle SPUs wait for.
		if (pc >= ls_job)
		{
			return;
		}

		if (census)
		{
			census_count_read(line, off);
		}

		if (vd1::live(vd1::lf::SPUPARK))
		{
			park_at_read(spu, line, off);
		}
	}

	// A PUTLLC that succeeded: a job take when a learned queue's count word dropped by one (X527.16e; the old pc test,
	// the decrement at 0x4e18 on the last count read's line, is only counted)
	static void on_putllc_ok(spu_thread& spu, u32 line, u32 lsa)
	{
		if (spu.pc == ls_dec_putllc)
		{
			t_q.d[3]++;
			t_q.d[4] += t_s.load_line && line == t_s.load_line;
		}

		// X527.16f: SPUPARK's idle cycle ends at a changing store outside the SPURS kernel (a pop, the mutex, the bookkeeping,
		// a job's atomics); unchanged write-backs (the count reads, failed compares) leave it
		// X529 (SP50): a conditional store that changed the line, by the job's own code before its push: not a no-op run
		if (vd1::live(vd1::lf::SP50) && spu.pc >= ls_job && t_c.t_take && !t_r.pushed && std::memcmp(spu.ls + (lsa & 0x3ff80), spu.rdata, 128) != 0)
		{
			if (!t_r.wrote)
			{
				t_r.w_pc = spu.pc;
				t_r.w_cmd = MFC_PUTLLC_CMD;
				t_r.w_ea = line;
			}

			t_r.wrote = true;
		}

		// X529: `spu.pc >= 0x4000` here left out the kernel's own stores (it runs at 0xa00)
		if (vd1::live(vd1::lf::SPUPARK) && spu.pc >= ls_kernel && line != spu.spurs_addr && std::memcmp(spu.ls + (lsa & 0x3ff80), spu.rdata, 128) != 0)
		{
			park_clear();
		}

		// X531 (SP52): a conditional store that changed a polling block's watched words
		if (vd1::live(vd1::lf::SP52) && s_hk_live)
		{
			hold_store_line(spu, line, lsa);
		}

		if (!data_take(spu, line, lsa))
		{
			return;
		}

		t_s.load_line = 0;
		t_q.takes++;
		t_p.take_line = line;
		t_hc.take_pending = true; // X531: find's found exit comes next on this SPU

		if (vd1::live(vd1::lf::SP49) | vd1::live(vd1::lf::SP50))
		{
			census_take(spu.pc);
		}

		// SPUPARK: a job taken ends the idle cycle (the set starts again); after a park that ended at the bound it is late
		if (vd1::live(vd1::lf::SPUPARK))
		{
			park_clear();
			t_p.c[6]++;
			t_p.c[7] += t_p.after_bound;
			t_p.after_bound = false;
			flush_park();
		}

		if (const u32 n = vd1::live(vd1::lf::DLYSPU))
		{
			t_s.jobs++;
			const u64 want = std::min<u32>(n, 1000) * u64{10};
			const u64 t0 = get_system_time();
			u64 now = t0;

			spu.state += cpu_flag::wait;

			while (now - t0 < want && !spu.is_stopped())
			{
				utils::busy_wait(300);
				now = get_system_time();
			}

			t_s.delay_us += now - t0;
			flush_dly();
		}
	}
}

// vanillad1 (X531): called by the LLVM recompiler's code at three places in the JobQueue kernel's find (SP52 counts,
// SP53 holds, SP55 sleeps). True = the pc was moved: leave through the dispatcher.
bool vd1_jq_site(spu_thread& spu, u32 which)
{
	return vd1_jq::site(spu, which);
}

// vanillad1 (X531, SP55): the RSX thread has landed an inline word in main memory (the lighting ready word, sdsm's label)
void vd1_jq_wake()
{
	vd1_jq::wake(0);
}

// vanillad1 (X531, SP55): a PPU stwcx that succeeded, on one of the watched words (a push to a job queue, an item for
// the culling ring, the edge mask right after the abort word was cleared)
void vd1_jq_ppu_store(u32 addr)
{
	for (u32 i = 0; i < 4; i++)
	{
		if (vd1_jq::s_ppu_watch[i] == addr)
		{
			vd1_jq::wake(i < 2 ? 1 : i);
			return;
		}
	}
}

bool spu_thread::do_putllc(const spu_mfc_cmd& args)
{
	perf_meter<"PUTLLC-"_u64> perf0;
	perf_meter<"PUTLLC+"_u64> perf1 = perf0;

	// Store conditionally
	const u32 addr = args.eal & -128;

	if ([&]()
	{
		perf_meter<"PUTLLC."_u64> perf2 = perf0;

		if (raddr != addr)
		{
			return false;
		}

		const auto& to_write = _ref<spu_rdata_t>(args.lsa & 0x3ff80);
		auto& res = vm::reservation_acquire(addr);

		// TODO: Limit scope!!
		rsx::reservation_lock rsx_lock(addr, 128);

		if (rtime != res)
		{
			if (!g_cfg.core.spu_accurate_reservations && cmp_rdata(to_write, rdata))
			{
				raddr = 0;
				return true;
			}

			return false;
		}

		if (cmp_rdata(to_write, rdata))
		{
			if (!g_cfg.core.spu_accurate_reservations)
			{
				raddr = 0;
				return true;
			}

			// vanillad1: X301 p24: PUTU (live): an unchanged writeback whose line still holds the data (read twice around the
			// reservation time) succeeds without bumping the time: nothing is written, so no update is lost, and the other
			// SPUs keep their reservations on a line that did not change (the JobQueue lock's failed tries bump it every time,
			// a cache-line ping-pong among the six SPUs: re/notes/perf_2026-11-01/code_spu_report.md F1)
			if (vd1::live(vd1::lf::PUTU))
			{
				if (cmp_rdata(rdata, vm::_ref<spu_rdata_t>(addr)) && res == rtime && cmp_rdata(rdata, vm::_ref<spu_rdata_t>(addr)))
				{
					raddr = 0;
					return true;
				}

				return false;
			}

			// Writeback of unchanged data. Only check memory change
			// For the comparison, load twice for atomicity
			if (cmp_rdata(rdata, vm::_ref<spu_rdata_t>(addr)) && res == rtime && cmp_rdata(rdata, vm::_ref<spu_rdata_t>(addr)) && res.compare_and_swap_test(rtime, rtime + 128))
			{
				raddr = 0; // Disable notification
				return true;
			}

			return false;
		}

		static const auto cast_as = [](void* ptr, usz pos){ return reinterpret_cast<u128*>(ptr) + pos; };
		static const auto cast_as_const = [](const void* ptr, usz pos){ return reinterpret_cast<const u128*>(ptr) + pos; };

		const usz diff16_pos = scan16_rdata(to_write, rdata);

		auto [_oldd, _ok] = res.fetch_op([&](u64& r)
		{
			if ((r & -128) != rtime || (r & 127))
			{
				return false;
			}

			r += vm::rsrv_unique_lock;
			return true;
		});

		if (!_ok)
		{
			// Already locked or updated: give up
			return false;
		}

		// vanillad1 (X527): ASRL / ASRS (see vd1_asr above)
		const bool vd1_spurs_line = addr - spurs_addr <= 0x80;
		const u32 vd1_asrl = diff16_pos != umax ? vd1::live(vd1::lf::ASRL) : 0;
		const u32 vd1_asrs = vd1_spurs_line ? vd1::live(vd1::lf::ASRS) : 0;

		if (!g_cfg.core.spu_accurate_reservations)
		{
			if (addr - spurs_addr <= 0x80)
			{
				mov_rdata(*vm::_ptr<spu_rdata_t>(addr), to_write);
				res += 64;
				return true;
			}
		}
		else
		{
			utils::trigger_write_page_fault(vm::base(addr));

			if (vd1_asrs) [[unlikely]]
			{
				// ASRS: the reservation lock is held (res was rtime, nothing with a reservation can write the line)
				auto& line = *vm::_ptr<spu_rdata_t>(addr);

				if (!cmp_rdata(rdata, line))
				{
					vd1_asr::t_c.fail++;
					res -= 64;
					vd1_asr::flush();
					return false;
				}

				mov_rdata(line, to_write);

				if (vd1_asrs == 2 && vd1_asr::raced(line, rdata, to_write, umax))
				{
					vd1_asr::t_c.race++;
				}

				vd1_asr::t_c.spurs++;
				res += 64;
				vd1_asr::flush();
				return true;
			}
		}

		auto& super_data = *vm::get_super_ptr<spu_rdata_t>(addr);
		const bool success = [&]()
		{
			if ((!g_cfg.core.spu_accurate_reservations || vd1_asrl) && diff16_pos != umax)
			{
				vm::range_lock<128>(range_lock, addr, 128);
				const bool ok = cmp_rdata(rdata, super_data) && atomic_storage<u128>::compare_exchange(*cast_as(super_data, diff16_pos), *cast_as(rdata, diff16_pos), *cast_as_const(to_write, diff16_pos));

				if (vd1_asrl) [[unlikely]]
				{
					if (vd1_asrl == 2 && ok && vd1_asr::raced(super_data, rdata, to_write, diff16_pos))
					{
						vd1_asr::t_c.race++;
					}

					(ok ? vd1_asr::t_c.light : vd1_asr::t_c.fail)++;
				}

				range_lock->release(0);

				if (vd1_asrl) [[unlikely]]
				{
					vd1_asr::flush();
				}

				return ok;
			}

			// vanillad1 (X527): the heavy path's count and its lock wait
			vd1_asr::t_c.heavy++;
			vd1_asr::t_c.heavy_one += diff16_pos != umax;
			vd1_asr::t_c.heavy_spurs += vd1_spurs_line;
			vd1_asr::flush(); // before the lock: a 10-s line is never printed with the PPU threads parked
			const u64 vd1_t0 = get_system_time();

			// Full lock (heavyweight)
			// TODO: vm::check_addr
			vm::writer_lock lock(addr, range_lock);

			vd1_asr::t_c.lock_us += get_system_time() - vd1_t0;

			if (cmp_rdata(rdata, super_data))
			{
				if (diff16_pos != umax)
				{
					// Do it with CMPXCHG16B if possible, this allows to improve accuracy whenever "RSX Accurate Reservations" is off 
					if (atomic_storage<u128>::compare_exchange(*cast_as(super_data, diff16_pos), *cast_as(rdata, diff16_pos), *cast_as_const(to_write, diff16_pos)))
					{
						return true;
					}
				}
				else
				{
					mov_rdata(super_data, to_write);
					return true;
				}
			}

			return false;
		}();

		res += success ? 64 : 0 - 64;
		return success;
	}())
	{
		if (raddr)
		{
			if (raddr != spurs_addr || pc != 0x11e4)
			{
				vm::reservation_notifier_notify(addr, rtime);
			}
			else
			{
				const u32 thread_bit_mask = (1u << index);
				constexpr usz SPU_IDLE = 0x73;

				const bool switched_from_running_to_idle = (static_cast<u8>(rdata[SPU_IDLE]) & thread_bit_mask) == 0 && (_ref<u8>(0x100 + SPU_IDLE) & thread_bit_mask) != 0;

				if (switched_from_running_to_idle)
				{
					vm::reservation_notifier_notify(addr, rtime);
				}
			}

			raddr = 0;
		}

		perf0.reset();
		return true;
	}
	else
	{
		if (raddr)
		{
			// Last check for event before we clear the reservation
			if (~ch_events.load().events & SPU_EVENT_LR)
			{
				if (raddr == addr)
				{
					set_events(SPU_EVENT_LR);
				}
				else
				{
					get_events(SPU_EVENT_LR);
				}
			}
		}

		if (!vm::check_addr(addr, vm::page_writable))
		{
			utils::trigger_write_page_fault(vm::base(addr));
		}

		raddr = 0;
		perf1.reset();
		return false;
	}
}

void do_cell_atomic_128_store(u32 addr, const void* to_write)
{
	perf_meter<"STORE128"_u64> perf0;

	const auto cpu = get_current_cpu_thread();
	rsx::reservation_lock rsx_lock(addr, 128);

	u64 shared_mem = vm::g_shmem[addr >> 16];

	if (!shared_mem)
	{
		shared_mem = addr;
	}

	{
		auto& sdata = *vm::get_super_ptr<spu_rdata_t>(addr);
		auto& res = *utils::bless<atomic_t<u128>>(vm::g_reservations + (addr & 0xff80) / 2);

		if (std::memcmp(static_cast<const u8*>(to_write), &sdata, 16) == 0 && std::memcmp(static_cast<const u8*>(to_write) + 64, &sdata[64], 16) == 0)
		{
			const auto& write_data = *static_cast<const spu_rdata_t*>(to_write);
			const u64 at_read_time = vm::reservation_acquire(addr);

			if (!(at_read_time & 127))
			{
				if (cmp_rdata(sdata, write_data) && at_read_time ==  vm::reservation_acquire(addr) && cmp_rdata(sdata, write_data))
				{
					// Write of the same data (verified atomically)
					vm::try_reservation_update(addr);
					return;
				}
			}
		}

		for (u64 j = 0;; j++)
		{
			auto [_oldd, _ok] = res.fetch_op([&](u128& r)
			{
				if (r & 127)
				{
					return false;
				}

				r &= static_cast<u64>(r);
				r |= u128{shared_mem} << 64;
				r |= u128{vm::rsrv_unique_lock | vm::rsrv_putunc_flag};
				return true;
			});

			if (_ok)
			{
				break;
			}

			if (static_cast<u64>(_oldd) & vm::rsrv_putunc_flag && static_cast<u64>(_oldd >> 64) == shared_mem)
			{
				// Abandon store
				for (u64 k = 0;; k++)
				{
					if (res ^ _oldd)
					{
						break;
					}

					if (auto cpu = get_current_cpu_thread(); cpu && cpu->state)
					{
						cpu->check_state();
					}
					else if (k < 15)
					{
						busy_wait(500);
					}
					else
					{
						std::this_thread::yield();
					}
				}

				return static_cast<void>(cpu->test_stopped());
			}

			if (auto cpu = get_current_cpu_thread(); cpu && cpu->state)
			{
				cpu->check_state();
			}
			else if (j < 15)
			{
				busy_wait(500);
			}
			else
			{
				std::this_thread::yield();
			}
		}

		u64 result = 1;

		if (!g_cfg.core.spu_accurate_reservations)
		{
			mov_rdata(sdata, *static_cast<const spu_rdata_t*>(to_write));
			vm::reservation_acquire(addr) += 32;
		}
		else if (cpu->state & cpu_flag::pause)
		{
			result = 0;
		}
		else
		{
			// Provoke page fault
			utils::trigger_write_page_fault(vm::base(addr));

			// Hard lock
			auto spu = cpu ? cpu->try_get<spu_thread>() : nullptr;

			if (!spu && cpu)
			{
				// For vm::writer_lock
				cpu->state += cpu_flag::wait;
			}

			vm::writer_lock lock(addr, spu ? spu->range_lock : nullptr);
			mov_rdata(sdata, *static_cast<const spu_rdata_t*>(to_write));
			vm::reservation_acquire(addr) += 32;
		}

		if (result == 0)
		{
			cpu_thread::suspend_all<+2>(cpu, {}, [&]
			{
				mov_rdata(sdata, *static_cast<const spu_rdata_t*>(to_write));
			});

			vm::reservation_acquire(addr) += 32;
			result = utils::get_tsc() - perf0.get();
		}

		if (result > 20000 && g_cfg.core.perf_report) [[unlikely]]
		{
			perf_log.warning("STORE128: took too long: %.3fus (%u c) (addr=0x%x)", result / (utils::get_tsc_freq() / 1000'000.), result, addr);
		}

		static_cast<void>(cpu->test_stopped());
	}
}

void spu_thread::do_putlluc(const spu_mfc_cmd& args)
{
	perf_meter<"PUTLLUC"_u64> perf0;

	const u32 addr = args.eal & -128;

	if (raddr && addr == raddr && g_cfg.core.spu_accurate_reservations)
	{
		// Try to process PUTLLUC using PUTLLC when a reservation is active:
		// If it fails the reservation is cleared, LR event is set and we fallback to the main implementation
		// All of this is done atomically in PUTLLC
		if (!(ch_events.load().events & SPU_EVENT_LR) && do_putllc(args))
		{
			// Success, return as our job was done here
			return;
		}

		// Failure, fallback to the main implementation
		raddr = 0;
	}

	do_cell_atomic_128_store(addr, _ptr<spu_rdata_t>(args.lsa & 0x3ff80));

	// Cover all waiters (TODO: Get reservation time atomically)
	const u64 rtime = vm::reservation_acquire(addr);
	vm::reservation_notifier_notify(addr, rtime - 128);
	vm::reservation_notifier_notify(addr, rtime - 256);
}

bool spu_thread::do_mfc(bool can_escape, bool must_finish)
{
	u32 removed = 0;
	u32 barrier = 0;
	u32 fence = 0;
	u16 exec_mask = 0;
	bool pending = false;

	auto process_command = [&](spu_mfc_cmd& args)
	{
		// Select tag bit in the tag mask or the stall mask
		const u32 mask = std::rotl<u32>(1, args.tag);

		if ((args.cmd & ~0xc) == MFC_BARRIER_CMD)
		{
			if (&args - mfc_queue <= removed)
			{
				// Remove barrier-class command if it's the first in the queue
				atomic_fence_seq_cst();
				removed++;
				return true;
			}

			// Block all tags
			barrier |= -1;
			fence |= mask;
			return false;
		}

		if (barrier & mask)
		{
			fence |= mask;
			return false;
		}

		if (args.cmd & (MFC_BARRIER_MASK | MFC_FENCE_MASK) && fence & mask)
		{
			if (args.cmd & MFC_BARRIER_MASK)
			{
				barrier |= mask;
			}

			return false;
		}

		// If command is not enabled in execution mask, execute it later
		if (!(exec_mask & (1u << (&args - mfc_queue))))
		{
			if (args.cmd & MFC_BARRIER_MASK)
			{
				barrier |= mask;
			}

			// Fence is set for any command
			fence |= mask;
			pending = true;
			return false;
		}

		if (args.cmd & MFC_LIST_MASK)
		{
			if (!(args.tag & 0x80))
			{
				if (do_list_transfer(args))
				{
					removed++;
					return true;
				}
			}

			if (args.cmd & MFC_BARRIER_MASK)
			{
				barrier |= mask;
			}

			fence |= mask;
			return false;
		}

		if (args.cmd == MFC_PUTQLLUC_CMD)
		{
			if (fence & mask)
			{
				return false;
			}

			do_putlluc(args);
		}
		else if (args.size)
		{
			do_dma_transfer(this, args, ls);
		}

		removed++;
		return true;
	};

	auto get_exec_mask = [&size = mfc_size]
	{
		// Get commands' execution mask
		// Mask bits are always set when mfc_transfers_shuffling is 0
		return static_cast<u16>((0 - (1u << std::min<u32>(g_cfg.core.mfc_transfers_shuffling, size))) | utils::get_tsc());
	};

	// Process enqueued commands
	while (true)
	{
		removed = 0;
		barrier = 0;
		fence = 0;

		// Shuffle commands execution (if enabled), explicit barriers are obeyed
		pending = false;
		exec_mask = get_exec_mask();

		static_cast<void>(std::remove_if(mfc_queue + 0, mfc_queue + mfc_size, process_command));

		mfc_size -= removed;
		mfc_barrier = barrier;
		mfc_fence = fence;

		if (removed && ch_tag_upd)
		{
			const u32 completed = get_mfc_completed();

			if (completed && ch_tag_upd == MFC_TAG_UPDATE_ANY)
			{
				ch_tag_stat.set_value(completed);
				ch_tag_upd = MFC_TAG_UPDATE_IMMEDIATE;
			}
			else if (completed == ch_tag_mask && ch_tag_upd == MFC_TAG_UPDATE_ALL)
			{
				ch_tag_stat.set_value(completed);
				ch_tag_upd = MFC_TAG_UPDATE_IMMEDIATE;
			}
		}

		if (can_escape && check_mfc_interrupts(pc + 4))
		{
			spu_runtime::g_escape(this);
		}

		if (!pending)
		{
			break;
		}

		if (!must_finish && g_cfg.core.mfc_shuffling_in_steps)
		{
			// Exit early, not all pending commands have to be executed at a single iteration
			// Update last timestamp so the next MFC timeout check will use the current time
			mfc_last_timestamp = get_system_time();
			return true;
		}
	}

	return false;
}

bool spu_thread::check_mfc_interrupts(u32 next_pc)
{
	if (ch_events.load().count && std::exchange(interrupts_enabled, false))
	{
		srr0 = next_pc;

		// Test for BR/BRA instructions (they are equivalent at zero pc)
		const u32 br = _ref<u32>(0);
		pc = (br & 0xfd80007f) == 0x30000000 ? (br >> 5) & 0x3fffc : 0;
		return true;
	}

	return false;
}

bool spu_thread::is_exec_code(u32 addr, std::span<const u8> ls_ptr, u32 base_addr, bool avoid_dead_code, bool is_range_limited)
{
	bool had_conditional = false;

	for (u32 i = 0; i < 40; i++)
	{
		if (addr & ~0x3FFFC)
		{
			return is_range_limited;
		}

		if (addr < base_addr || addr >= base_addr + ls_ptr.size())
		{
			return is_range_limited;
		}

		const u32 addr0 = spu_branch_target(addr);
		const spu_opcode_t op{read_from_ptr<be_t<u32>>(ls_ptr, addr0 - base_addr)};
		const auto type = g_spu_itype.decode(op.opcode);

		if (type == spu_itype::UNK || !op.opcode)
		{
			return false;
		}

		if (type == spu_itype::STOP)
		{
			if (op.rb)
			{
				return false;
			}

			if (avoid_dead_code)
			{
				switch (op.opcode)
				{
				case SYS_SPU_THREAD_STOP_YIELD:
				case SYS_SPU_THREAD_STOP_GROUP_EXIT:
				case SYS_SPU_THREAD_STOP_THREAD_EXIT:
				case SYS_SPU_THREAD_STOP_RECEIVE_EVENT:
				case SYS_SPU_THREAD_STOP_TRY_RECEIVE_EVENT:
				case SYS_SPU_THREAD_STOP_SWITCH_SYSTEM_MODULE:
				{
					break;
				}
				default:
				{
					return false;
				}
				}
			}
		}

		if (type == spu_itype::STOPD && !had_conditional)
		{
			return !avoid_dead_code;
		}

		if (i != 0 && type == spu_itype::STOPD)
		{
			return true;
		}
		if (type & spu_itype::branch)
		{
			if (type == spu_itype::BR && op.rt && op.rt != 127u)
			{
				return false;
			}

			auto results = op_branch_targets(addr, op);

			if (results[0] == umax)
			{
				switch (type)
				{
				case spu_itype::BIZ:
				case spu_itype::BINZ:
				case spu_itype::BIHZ:
				case spu_itype::BIHNZ:
				{
					results[0] = addr + 4;
					break;
				}
				default:
				{
					break;
				}
				}

				if (results[0] == umax)
				{
					break;
				}
			}
			else
			{
				switch (type)
				{
				case spu_itype::BR:
				case spu_itype::BRNZ:
				case spu_itype::BRZ:
				case spu_itype::BRHNZ:
				case spu_itype::BRHZ:
				case spu_itype::BRSL:
				{
					const s32 rel = bf_t<s32, 0, 18>::extract(static_cast<s32>(u32{op.i16} << 2));

					if (rel == 0 && !had_conditional && avoid_dead_code)
					{
						// Infinite loop 100%, detect that as invalid code
						return false;
					}

					// Detect "invalid" relative branches
					// Branch offsets that, although are the only way to get X code address using relative address
					// Rely on overflow/underflow of SPU memory bounds
					// Thus they would behave differently if SPU LS memory size was to increase (evolving the CELL architecture was the original plan)
					// Making them highly unlikely to be valid code

					if (rel < 0)
					{
						if (addr < 0u - rel)
						{
							return is_range_limited;
						}
					}
					else if (SPU_LS_SIZE - addr <= rel + 0u)
					{
						return is_range_limited;
					}

					if (type == spu_itype::BRSL && op.rt == 0)
					{
						// Insert a virtual return-to-next, because it is usually a call
						results[1] = addr + 4;
						std::swap(results[1], results[0]);
					}

					break;
				}
				default:
				{
					break;
				}
				}
			}

			for (usz res_i = 1; res_i < results.size(); res_i++)
			{
				const u32 route_pc = results[res_i];

				if (route_pc >= SPU_LS_SIZE)
				{
					continue;
				}

				if (route_pc < base_addr || route_pc >= base_addr + ls_ptr.size())
				{
					return is_range_limited;
				}

				// Test the validity of a single instruction of the optional target
				// This function can't be too slow and is unlikely to improve results by a great deal
				const u32 op0 = read_from_ptr<be_t<u32>>(ls_ptr, route_pc - base_addr);
				const spu_itype::type type0 = g_spu_itype.decode(op0);

				if (type0 == spu_itype::UNK || !op0)
				{
					return false;
				}

				had_conditional = true;
			}

			addr = spu_branch_target(results[0]);
			continue;
		}

		addr += 4;
	}

	return true;
}

u32 spu_thread::get_mfc_completed() const
{
	return ch_tag_mask & ~mfc_fence;
}

u32 evaluate_spin_optimization(std::span<u8> stats, u64 evaluate_time, const cfg::uint<0, 100>& wait_percent, bool inclined_for_responsiveness = false)
{
	ensure(stats.size() >= 2 && stats.size() <= 16);

	const u32 percent = wait_percent;

	// Predict whether or not to use operating system sleep based on history

	std::array<u8, 16> old_stats{};
	std::copy_n(stats.data(), stats.size(), old_stats.data());

	// Rotate history (prepare newest entry)
	stats[0] = 0;
	std::copy_n(old_stats.data(), stats.size() - 1, stats.data() + 1);

	u32 total_wait = 0;
	u32 zero_count = 0; // Try to ignore major inconsistencies
	u32 consecutive_zero = 0;
	u32 consecutive_zero_or_one = 0;
	u32 consecutive_zero_or_one_tally = 0;

	usz index = umax;

	for (u8 val : old_stats)
	{
		index++;

		if (index == stats.size())
		{
			break;
		}

		total_wait += val;

		if (val == 0)
		{
			if (consecutive_zero == index)
			{
				consecutive_zero++;
				consecutive_zero_or_one++;
				//consecutive_zero_or_one_tally += 0;
			}

			++zero_count;
		}

		if (val == 1)
		{
			if (consecutive_zero_or_one == index)
			{
				consecutive_zero_or_one++;
				consecutive_zero_or_one_tally++;
			}
		}
	}

	if (inclined_for_responsiveness)
	{
		total_wait /= 2;
	}

	// Add to chance if previous wait was long enough
	u32 add_count = 0;

	if (stats.size() == 4)
	{
		add_count = zero_count == 3 && total_wait >= 9 ? (total_wait - 8) * 40
			: zero_count == 2 && total_wait >= 8 ? (total_wait - 7) * 40 
			: zero_count == 1 && total_wait >= 7 ? (total_wait - 6) * 40
			: zero_count == 0 && total_wait >= 4 ? (total_wait - 3) * 40
			: 0;
	}
	else
	{
		add_count = zero_count >= 12 && total_wait >= 80 ? (total_wait - 80) * 30
			: zero_count >= 7 && total_wait >= 30 ? (total_wait - 30) * 10 
			: zero_count >= 4 && total_wait >= 20 ? (total_wait - 20) * 10
			: zero_count >= 0 && total_wait >= 10 ? (total_wait - 10) * 10
			: 0;
	}

	if (stats.size() == 16 && (consecutive_zero >= 2 || (consecutive_zero_or_one >= 3 && consecutive_zero_or_one_tally < consecutive_zero_or_one * 2 / 3)))
	{
		// Thread is back to action after some sleep
		add_count = 0;
	}

	if (stats.size() == 16 && inclined_for_responsiveness && std::count(old_stats.data(), old_stats.data() + 3, 0) >= 2)
	{
		add_count = 0;
	}

	// Evalute its value (shift-right to ensure its randomness with different CPUs)
	const u32 busy_waiting_switch = ((evaluate_time >> 8) % 100 + add_count < percent) ? 1 : 0;

	thread_local usz g_system_wait = 0, g_busy_wait = 0;

	if (busy_waiting_switch)
	{
		g_busy_wait++;
	}
	else
	{
		g_system_wait++;
	}

	if ((g_system_wait + g_busy_wait) && (g_system_wait + g_busy_wait) % 200 == 0)
	{
		spu_log.trace("SPU wait: count=%d. switch=%d, spin=%d, busy=%d, system=%d, {%d, %d, %d, %d}", total_wait, busy_waiting_switch, !"TODO: Spin", +g_busy_wait, +g_system_wait, old_stats[0], old_stats[1], old_stats[2], old_stats[3]);
	}

	if ((g_system_wait + g_busy_wait) % 5000 == 0)
	{
		g_system_wait = 0;
		g_busy_wait = 0;
	}

	return busy_waiting_switch;
}

// vanillad1: X527.15 SP38 (live, counters only): what "SPU Verification" costs and how often it finds code changed. The recompiled
// code checksums a function's LS words at every entry through the dispatcher (SPULLVMRecompiler.cpp, main_func: about one
// iteration a 64 bytes, added to spu_thread::block_counter on a pass; block_failure++ when the words differ and the dispatcher
// looks up other code). Per SPU thread, every 1,024 MFC commands, the two counters' growth and the GETs into LS are added to
// these; one "vanillad1: spu code check 10s" line every 10 s while on.
namespace vd1_spuchk
{
	atomic_t<u64> s_iter{0}, s_fail{0}, s_gets{0}, s_get_bytes{0}, s_lists{0}, s_getllar{0}, s_cmds{0};
	atomic_t<u64> s_last_ms{0};

	void tick(spu_thread& spu)
	{
		thread_local u64 t_counter = umax, t_failure = 0;
		thread_local u64 t_gets = 0, t_get_bytes = 0, t_lists = 0, t_getllar = 0;
		thread_local u32 t_calls = 0;

		switch (spu.ch_mfc_cmd.cmd)
		{
		case MFC_GET_CMD:
		case MFC_GETB_CMD:
		case MFC_GETF_CMD: t_gets++; t_get_bytes += spu.ch_mfc_cmd.size; break;
		case MFC_GETL_CMD:
		case MFC_GETLB_CMD:
		case MFC_GETLF_CMD: t_lists++; break;
		case MFC_GETLLAR_CMD: t_getllar++; break;
		default: break;
		}

		if (++t_calls & 1023)
		{
			return;
		}

		if (t_counter != umax)
		{
			s_iter += spu.block_counter - t_counter;
			s_fail += spu.block_failure - t_failure;
		}
		t_counter = spu.block_counter;
		t_failure = spu.block_failure;
		s_gets += std::exchange(t_gets, 0);
		s_get_bytes += std::exchange(t_get_bytes, 0);
		s_lists += std::exchange(t_lists, 0);
		s_getllar += std::exchange(t_getllar, 0);
		s_cmds += 1024;

		const u64 now = get_system_time() / 1000;
		const u64 last = s_last_ms.load();
		if (!last)
		{
			s_last_ms.compare_and_swap(0, now);
			return;
		}

		if (now - last >= 10'000 && s_last_ms.compare_and_swap_test(last, now))
		{
			const u64 iter = s_iter.exchange(0), fail = s_fail.exchange(0);
			spu_log.notice("vanillad1: spu code check 10s: SP38=%u checksum iterations %llu (~%.1f MiB of LS words checked), code changed at entry %llu; "
				"MFC commands %llu: GETs %llu (%.1f MiB into LS), list GETs %llu, GETLLAR %llu", vd1::live(vd1::lf::SP38), iter, iter * 64 / 1048576.,
				fail, s_cmds.exchange(0), s_gets.exchange(0), s_get_bytes.exchange(0) / 1048576., s_lists.exchange(0), s_getllar.exchange(0));
		}
	}
}

bool spu_thread::process_mfc_cmd()
{
	// vanillad1 (X549 build 2): JQSW (SP85): an MFC command's host time and bytes (one thread-local load when off)
	vd1::sw_scope vd1_sw_s(vd1::sw_mfc_other);

	if (vd1_sw_s.on) [[unlikely]]
	{
		const u32 c = ch_mfc_cmd.cmd;
		const u32 base = c & ~(MFC_BARRIER_MASK | MFC_FENCE_MASK | MFC_RESULT_MASK);

		switch (c)
		{
		case MFC_GETLLAR_CMD: vd1_sw_s.retag(vd1::sw_getllar); break;
		case MFC_PUTLLC_CMD: vd1_sw_s.retag(vd1::sw_putllc_ok); break;
		case MFC_PUTLLUC_CMD:
		case MFC_PUTQLLUC_CMD: vd1_sw_s.retag(vd1::sw_putlluc); break;
		default:
		{
			if (c & MFC_LIST_MASK)
			{
				vd1_sw_s.retag(vd1::sw_list);
				vd1_sw_s.arg = ch_mfc_cmd.size;
			}
			else if (base == MFC_GET_CMD)
			{
				vd1_sw_s.retag(vd1::sw_get);
				vd1_sw_s.arg = ch_mfc_cmd.size;
			}
			else if (base == MFC_PUT_CMD || base == MFC_PUTR_CMD)
			{
				vd1_sw_s.retag(vd1::sw_put);
				vd1_sw_s.arg = ch_mfc_cmd.size;
			}

			break;
		}
		}
	}

	if (vd1::live(vd1::lf::SP38)) [[unlikely]] // vanillad1: X527.15 SP38: counters
	{
		vd1_spuchk::tick(*this);
	}

	if (vd1::live(vd1::lf::SP50)) [[unlikely]] // vanillad1: X529 SP50: what a re-queuing job's run reads and stores
	{
		vd1_jq::on_mfc(*this);
	}

	// Stall infinitely if MFC queue is full
	while (mfc_size >= 16) [[unlikely]]
	{
		// Reset MFC timestamp in the case of full queue
		mfc_last_timestamp = 0;

		if (test_stopped())
		{
			return false;
		}

		// Process MFC commands
		do_mfc();

		if (mfc_size < 16)
		{
			break;
		}

		auto old = state.add_fetch(cpu_flag::wait);

		if (is_stopped(old))
		{
			return false;
		}

		thread_ctrl::wait_on(state, old);
	}

	spu::scheduler::concurrent_execution_watchdog watchdog(*this);
	spu_log.trace("DMAC: (%s)", ch_mfc_cmd);

	switch (ch_mfc_cmd.cmd)
	{
	case MFC_SDCRT_CMD:
	case MFC_SDCRTST_CMD:
		return true;
	case MFC_GETLLAR_CMD:
	{
		perf_meter<"GETLLAR"_u64> perf0;

		const u32 addr = ch_mfc_cmd.eal & -128;
		const auto& data = vm::_ref<spu_rdata_t>(addr);

		// vanillad1 (X527.16): the JobQueue kernel's count reads (DLYSPU) and its idle cycle's park (SPUPARK)
		if (vd1::live(vd1::lf::DLYSPU) | vd1::live(vd1::lf::SPUPARK) | vd1::live(vd1::lf::SP10) | vd1::live(vd1::lf::SP11) | vd1::live(vd1::lf::SP49) | vd1::live(vd1::lf::SP50)) [[unlikely]]
		{
			vd1_jq::on_getllar(*this, addr);
		}

		if (addr == last_faddr)
		{
			// TODO: make this configurable and possible to disable
			spu_log.trace(u8"GETLLAR after fail: addr=0x%x, time=%u c", last_faddr, (perf0.get() - last_ftsc));
		}

		if (addr == last_faddr && perf0.get() - last_ftsc < 1000 && (vm::reservation_acquire(addr) & -128) == last_ftime)
		{
			rtime = last_ftime;
			raddr = last_faddr;
			last_ftime = 0;
			vd1_ls_written(ch_mfc_cmd.lsa & 0x3ff80, 128); /* vanillad1 (X550 R1a) */ mov_rdata(_ref<spu_rdata_t>(ch_mfc_cmd.lsa & 0x3ff80), rdata);

			ch_atomic_stat.set_value(MFC_GETLLAR_SUCCESS);
			return true;
		}
		else
		{
			// Silent failure
			last_faddr = 0;
		}

		if (raddr)
		{
			if (raddr != addr)
			{
				// Last check for event before we replace the reservation with a new one
				if (~ch_events.load().events & SPU_EVENT_LR && reservation_check(raddr, rdata, addr))
				{
					set_events(SPU_EVENT_LR);
				}
			}
			else
			{
				// Check if we can reuse our existing reservation
				auto& res = vm::reservation_acquire(addr);
				const u64 this_time = res;

				if (this_time % 128 == 0 && cmp_rdata(rdata, data))
				{
					vd1_ls_written(ch_mfc_cmd.lsa & 0x3ff80, 128); /* vanillad1 (X550 R1a) */ mov_rdata(_ref<spu_rdata_t>(ch_mfc_cmd.lsa & 0x3ff80), rdata);
					ch_atomic_stat.set_value(MFC_GETLLAR_SUCCESS);

					// Need to check twice for it to be accurate, the code is before and not after this check for:
					// 1. Reduce time between reservation accesses so TSX panelty would be lowered
					// 2. Increase the chance of change detection: if GETLLAR has been called again new data is probably wanted
					if (this_time == res && cmp_rdata(rdata, data))
					{
						if (this_time != rtime)
						{
							// Reservation was lost but the data itself remains unchanged so try to ignore it
							set_events(SPU_EVENT_LR);
							rtime = this_time;
						}

						if ([&]() -> bool
						{
							// Validation that it is indeed GETLLAR spinning (large time window is intentional)
							if (last_getllar_addr != addr || last_getllar_gpr1 != gpr[1]._u32[3] || perf0.get() - last_gtsc >= 5'000 || (interrupts_enabled && ch_events.load().mask))
							{
								// Seemingly not
								getllar_busy_waiting_switch = umax;
								getllar_spin_count = 0;
								return true;
							}

							if (last_getllar != pc || last_getllar_lsa != ch_mfc_cmd.lsa)
							{
								getllar_busy_waiting_switch = umax;
								getllar_spin_count = 0;
								return true;
							}

							// Check if LSA points to an OUT buffer on the stack from a caller - unlikely to be a loop
							if (last_getllar_lsa >= SPU_LS_SIZE - 0x10000 && last_getllar_lsa > last_getllar_gpr1)
							{
								auto cs = dump_callstack_list();

								if (!cs.empty() && last_getllar_lsa > cs[0].second)
								{
									getllar_busy_waiting_switch = umax;
									getllar_spin_count = 0;
									return true;
								}
							}

							getllar_spin_count = std::min<u32>(getllar_spin_count + 1, u16{umax});

							if (getllar_busy_waiting_switch == umax && getllar_spin_count == 4)
							{
								// Hidden value to force busy waiting (100 to 1 are dynamically adjusted, 0 is not)
								if (!g_cfg.core.spu_getllar_spin_optimization_disabled)
								{
									getllar_evaluate_time = perf0.get();
									auto& history = getllar_wait_time[(addr % SPU_LS_SIZE) / 128];

									getllar_busy_waiting_switch =
										evaluate_spin_optimization({ history.data(), history.size() }, getllar_evaluate_time, g_cfg.core.spu_getllar_busy_waiting_percentage);
								}
								else
								{
									getllar_busy_waiting_switch = 1;
								}
							}
							// Don't be stubborn, force operating sleep if too much time has passed
							else if (getllar_busy_waiting_switch == 1 && perf0.get() > getllar_evaluate_time && perf0.get() - getllar_evaluate_time >= 400'000)
							{
								// Hidden value to force busy waiting
								if (!g_cfg.core.spu_getllar_spin_optimization_disabled)
								{
									spu_log.trace("SPU wait for 0x%x", addr);
									getllar_wait_time[(addr % SPU_LS_SIZE) / 128].front() = 1;
									getllar_busy_waiting_switch = 0;
								}
							}

							// Either 1 or umax
							return getllar_busy_waiting_switch != 0;
						}())
						{
							if (g_cfg.core.mfc_debug)
							{
								auto& dump = mfc_history[mfc_dump_idx++ % spu_thread::max_mfc_dump_idx];
								dump.cmd = ch_mfc_cmd;
								dump.cmd.eah = pc;
								dump.block_hash = block_hash;
								std::memcpy(dump.data, rdata, 128);
							}

							last_getllar = pc;
							last_getllar_gpr1 = gpr[1]._u32[3];
							last_getllar_lsa = ch_mfc_cmd.lsa;

							if (getllar_busy_waiting_switch == 1)
							{
								getllar_wait_time[(addr % SPU_LS_SIZE) / 128].front() = 0;

								// vanillad1 (X549.2, SPUOUT = SP70): the GETLLAR busy wait, by place and line
								const bool vd1_out = vd1::live(vd1::lf::SP70) != 0;

								if (vd1_out) [[unlikely]]
								{
									vd1_jq::out_begin(*this, vd1_jq::oh_gbusy);
								}

#if defined(ARCH_X64)
								if (utils::has_um_wait())
								{
									if (utils::has_waitpkg())
									{
										__tpause(std::min<u32>(getllar_spin_count, 10) * 500, 0x1);
									}
									else
									{
										struct check_wait_t
										{
											static FORCE_INLINE bool needs_wait(u64 rtime, const atomic_t<u64>& mem_rtime) noexcept
											{
												return rtime == mem_rtime;
											}
										};

										// Provide the first X64 cache line of the reservation to be tracked
										__mwaitx<check_wait_t>(std::min<u32>(getllar_spin_count, 17) * 500, 0xf0, std::addressof(data), +rtime, vm::reservation_acquire(addr));
									}
								}
								else
#endif
								{
									busy_wait(300);
								}

								if (vd1_out) [[unlikely]]
								{
									vd1_jq::out_line(addr, pc, vd1_jq::out_end());
								}

								if (getllar_spin_count == 3)
								{
									// Check other reservations in other threads
									lv2_obj::notify_all();
								}

								// Reset perf
								perf0.restart();
							}

							last_gtsc = perf0.get();
							return true;
						}

						// Spinning, might as well yield cpu resources
						state += cpu_flag::wait;

						usz cache_line_waiter_index = umax;

						// vanillad1 (X549.2, SPUOUT = SP70): the OS wait after the GETLLAR spin, and how late its wake was
						const bool vd1_out = vd1::live(vd1::lf::SP70) != 0;
						u32 vd1_wi = umax;

						if (vd1_out) [[unlikely]]
						{
							vd1_jq::out_begin(*this, vd1_jq::oh_gwait);
						}

						if (auto [wait_var, flag_val] = vm::reservation_notifier_begin_wait(addr, rtime); wait_var)
						{
							vd1_wi = static_cast<u32>(wait_var - vm::g_resrv_waiters_count.data());
							cache_line_waiter_index = register_cache_line_waiter(addr);
							utils::bless<atomic_t<u32>>(&wait_var->raw().wait_flag)->wait(flag_val, atomic_wait_timeout{100'000});
							vm::reservation_notifier_end_wait(*wait_var);
						}

						if (vd1_out) [[unlikely]]
						{
							vd1_jq::out_end(vd1_wi, (res.load() & -128) != rtime || !cmp_rdata(rdata, data), 100);
						}

						deregister_cache_line_waiter(cache_line_waiter_index);

						static_cast<void>(test_stopped());

						// Quick check if there were reservation changes
						const u64 new_time = res;

						if (new_time % 128 == 0 && cmp_rdata(rdata, data) && res == new_time && cmp_rdata(rdata, data))
						{
							if (g_cfg.core.mfc_debug)
							{
								auto& dump = mfc_history[mfc_dump_idx++ % spu_thread::max_mfc_dump_idx];
								dump.cmd = ch_mfc_cmd;
								dump.cmd.eah = pc;
								dump.block_hash = block_hash;
								std::memcpy(dump.data, rdata, 128);
							}

							if (new_time != rtime)
							{
								// Reservation was lost but the data itself remains unchanged so try to ignore it
								set_events(SPU_EVENT_LR);
								rtime = new_time;
							}

							u8& val = getllar_wait_time[(addr % SPU_LS_SIZE) / 128].front();
							val = static_cast<u8>(std::min<u32>(val + 1, u8{umax}));

							// Reset perf
							perf0.restart();
							last_gtsc = perf0.get();
							return true;
						}

						static atomic_t<u32> g_changed, g_unchanged;

						if (new_time == this_time && res == this_time)
						{
							spu_log.trace("RTIME unchanged on address 0x%x", addr);

							g_unchanged++;

							// Notify threads manually, memory data has likely changed and broke the reservation for others
							if (vm::reservation_notifier_count(addr, new_time) && res == new_time)
							{
								vm::reservation_notifier_notify(addr, new_time);
							}
						}
						else
						{
							g_changed++;
						}

						if ((g_changed + g_unchanged) % 200 == 0)
						{
							spu_log.trace("SPU GETLLAR wait on RTIME stats: unchanged=%d, changed=%d", +g_unchanged, +g_changed);
						}
					}
				}

				if (this_time == rtime)
				{
					// Notify threads manually, memory data has likely changed and broke the reservation for others
					if (vm::reservation_notifier_count(addr, this_time) && res == this_time)
					{
						vm::reservation_notifier_notify(addr, this_time);
					}
				}

				// We can't, LR needs to be set now
				set_events(SPU_EVENT_LR);
				static_cast<void>(test_stopped());

				// Reset perf
				perf0.restart();
			}

			last_getllar = pc;
			last_gtsc = perf0.get();
		}

		last_getllar_addr = addr;
		getllar_spin_count = 0;
		getllar_busy_waiting_switch = umax;

		u64 ntime = 0;
		rsx::reservation_lock rsx_lock(addr, 128);

		for (u64 i = 0; i != umax; [&]()
		{
			if (state & cpu_flag::pause)
			{
				auto& sdata = *vm::get_super_ptr<spu_rdata_t>(addr);

				const bool ok = cpu_thread::if_suspended<0>(this, {&ntime}, [&]
				{
					// Guaranteed success
					ntime = vm::reservation_acquire(addr);
					mov_rdata_nt(rdata, sdata);
				});

				// Exit loop
				if (ok && (ntime & 127) == 0)
				{
					atomic_fence_seq_cst();
					i = -1;
					return;
				}
			}

			if (i < 24) [[likely]]
			{
				i++;
				busy_wait(300);
			}
			else
			{
				state += cpu_flag::wait + cpu_flag::temp;
				std::this_thread::yield();
				static_cast<void>(check_state());
			}
		}())
		{
			ntime = vm::reservation_acquire(addr);

			if (ntime & 127)
			{
				// There's an on-going reservation store, wait
				continue;
			}

			mov_rdata(rdata, data);

			if (u64 time0 = vm::reservation_acquire(addr); ntime != time0)
			{
				// Reservation data has been modified recently
				if (time0 & vm::rsrv_unique_lock) i += 12;
				continue;
			}

			if (!cmp_rdata(rdata, data))
			{
				i += 2;
				continue;
			}

			if (i >= 15 && g_cfg.core.perf_report) [[unlikely]]
			{
				perf_log.warning("GETLLAR: took too long: %u", i);
			}

			break;
		}

		raddr = addr;
		rtime = ntime;
		vd1_ls_written(ch_mfc_cmd.lsa & 0x3ff80, 128); /* vanillad1 (X550 R1a) */ mov_rdata(_ref<spu_rdata_t>(ch_mfc_cmd.lsa & 0x3ff80), rdata);

		ch_atomic_stat.set_value(MFC_GETLLAR_SUCCESS);

		if (g_cfg.core.mfc_debug)
		{
			auto& dump = mfc_history[mfc_dump_idx++ % spu_thread::max_mfc_dump_idx];
			dump.cmd = ch_mfc_cmd;
			dump.cmd.eah = pc;
			dump.block_hash = block_hash;
			std::memcpy(dump.data, rdata, 128);
		}

		return true;
	}

	case MFC_PUTLLC_CMD:
	{
		// Avoid logging useless commands if there is no reservation
		const bool dump = g_cfg.core.mfc_debug && raddr;

		const bool is_spurs_task_wait = pc == 0x11e4 && spurs_addr != 0u - 0x80u;

		if (!is_spurs_task_wait || spurs_addr != raddr || spurs_waited)
		{
			//
		}
		else if ((_ref<u8>(0x100 + 0x73) & (1u << index)) == 0 && (static_cast<u8>(rdata[0x73]) & (1u << index)) != 0)
		{
			// vanillad1 (X549 build 2): JQSW (SP85): the cap's wait (Max SPURS Threads), not marked by SPUOUT
			const u64 vd1_cw0 = vd1_sw_s.on ? vd1::sw_tick() : 0;
			const auto vd1_cw_end = [&](u32 kind) { if (vd1_cw0) [[unlikely]] vd1::sw_inner(kind, vd1_cw0); };

			// Wait for other threads to complete their tasks (temporarily)
			u32 max_run = group->max_run;

			auto [prev_running, ok] = spurs_entered_wait ? std::make_pair(+group->spurs_running, false) :
				group->spurs_running.fetch_op([max_run, num = group->max_num](u32& x)
			{
				if (x >= max_run && max_run < num)
				{
					x--;
					return true;
				}

				return false;
			});

			if (ok || spurs_entered_wait)
			{
				lv2_obj::prepare_for_sleep(*this);

				if (ok)
				{
					if (prev_running == max_run)
					{
						group->spurs_running.notify_one();

						if (group->spurs_running == max_run - 1)
						{
							// Try to let another thread slip in and take over execution
							const u64 vd1_s0 = vd1_cw0 ? vd1::sw_tick() : 0; // vanillad1 (X549 build 2): JQSW
							thread_ctrl::wait_for(300);
							if (vd1_s0) [[unlikely]] vd1::sw_inner(vd1::sw_cap300, vd1_s0);

							// Update value
							prev_running = group->spurs_running + 1;
						}
					}

					// Restore state
					prev_running--;
				}

				const u64 before = get_system_time();
				u64 current = before;

				spurs_waited = true;
				spurs_entered_wait = true;

				// Wait the duration of one and a half tasks
				const u64 spurs_wait_time = std::clamp<u64>(spurs_average_task_duration / spurs_task_count_to_calculate * 3 / 2, 10'000, 100'000);
				spurs_wait_duration_last = spurs_wait_time;

				if (spurs_last_task_timestamp)
				{
					const u64 avg_entry = spurs_average_task_duration / spurs_task_count_to_calculate;
					spurs_average_task_duration -= avg_entry;
					spurs_average_task_duration += std::min<u64>(45'000, current - spurs_last_task_timestamp);
					spu_log.trace("duration: %d, avg=%d", current - spurs_last_task_timestamp, spurs_average_task_duration / spurs_task_count_to_calculate);
					spurs_last_task_timestamp = 0;
				}

				while (true)
				{
					if (is_stopped() || current - before >= spurs_wait_time)
					{
						// Timed-out
						group->spurs_running++;
						if (vd1_cw0) [[unlikely]] vd1::sw_inner(vd1::sw_capto, 0); // vanillad1 (X549 build 2): JQSW
						break;
					}

					if (prev_running >= max_run)
					{
						thread_ctrl::wait_on(group->spurs_running, prev_running, spurs_wait_time - (current - before));
					}

					max_run = group->max_run;

					prev_running = group->spurs_running.fetch_op([max_run](u32& x)
					{
						if (x < max_run)
						{
							x++;
							return true;
						}

						return false;
					}).first;

					if (prev_running < max_run)
					{
						break;
					}

					current = get_system_time();
				}

				state += cpu_flag::temp;
				static_cast<void>(test_stopped());
			}

			vd1_cw_end(vd1::sw_capwait); // vanillad1 (X549 build 2): JQSW, the whole cap check (waited or not)
		}

		if (do_putllc(ch_mfc_cmd))
		{
			ch_atomic_stat.set_value(MFC_PUTLLC_SUCCESS);

			if (is_spurs_task_wait)
			{
				const bool is_idle = (_ref<u8>(0x100 + 0x73) & (1u << index)) != 0;
				const bool was_idle = (static_cast<u8>(rdata[0x73]) & (1u << index)) != 0;

				if (!was_idle && is_idle)
				{
					const u32 prev_running = group->spurs_running.fetch_op([](u32& x)
					{
						if (x)
						{
							x--;
							return true;
						}

						return false;
					}).first;

					if (prev_running)
					{
						spurs_entered_wait = true;
					}

					if (prev_running == group->max_run && prev_running < group->max_num)
					{
						group->spurs_running.notify_one();
					}
				}
				else if (was_idle && !is_idle)
				{
					// Cleanup
					const u64 current = get_system_time();

					if (spurs_last_task_timestamp)
					{
						const u64 avg_entry = spurs_average_task_duration / spurs_task_count_to_calculate;
						spurs_average_task_duration -= avg_entry;
						spurs_average_task_duration += std::min<u64>(45'000, current - spurs_last_task_timestamp);
						spu_log.trace("duration: %d, avg=%d", current - spurs_last_task_timestamp, spurs_average_task_duration / spurs_task_count_to_calculate);
						spurs_last_task_timestamp = 0;
					}

					spurs_last_task_timestamp = current;
					spurs_waited = false;
					spurs_entered_wait = false;
				}
			}

			// vanillad1 (X527.16): a job the JobQueue kernel takes (DLYSPU, SPUPARK); the test_stopped below ends the wait state
			if (vd1::live(vd1::lf::DLYSPU) | vd1::live(vd1::lf::SPUPARK) | vd1::live(vd1::lf::SP49) | vd1::live(vd1::lf::SP50)) [[unlikely]]
			{
				vd1_jq::on_putllc_ok(*this, ch_mfc_cmd.eal & -128, ch_mfc_cmd.lsa);
			}

			// vanillad1 (X531, SP55): a push that raised a queue's count wakes the SPUs asleep at find's not-found exit
			if (vd1::live(vd1::lf::SP55)) [[unlikely]]
			{
				vd1_jq::wake_on_putllc(*this, ch_mfc_cmd.eal & -128, ch_mfc_cmd.lsa);
			}
		}
		else
		{
			ch_atomic_stat.set_value(MFC_PUTLLC_FAILURE);

			if (vd1_sw_s.on) [[unlikely]]
			{
				vd1_sw_s.retag(vd1::sw_putllc_fail); // vanillad1 (X549 build 2): JQSW
			}
		}

		// vanillad1 (X527.16b): the JobQueue kernel mutex's tries and releases (SP10, SP11), either result
		if (vd1::live(vd1::lf::SP10) | vd1::live(vd1::lf::SP11) | vd1::live(vd1::lf::SP49)) [[unlikely]]
		{
			vd1_jq::mutex_on_putllc(*this, ch_mfc_cmd.eal & -128, ch_atomic_stat.get_value() == MFC_PUTLLC_SUCCESS, ch_mfc_cmd.lsa);
		}

		if (dump)
		{
			auto& dump = mfc_history[mfc_dump_idx++ % max_mfc_dump_idx];
			dump.cmd = ch_mfc_cmd;
			dump.cmd.eah = pc;
			dump.cmd.tag = static_cast<u32>(ch_atomic_stat.get_value()); // Use tag as atomic status
			dump.block_hash = block_hash;
			std::memcpy(dump.data, _ptr<u8>(ch_mfc_cmd.lsa & 0x3ff80), 128);
		}

		static_cast<void>(test_stopped());
		return true;
	}
	case MFC_PUTLLUC_CMD:
	{
		if (g_cfg.core.mfc_debug)
		{
			auto& dump = mfc_history[mfc_dump_idx++ % max_mfc_dump_idx];
			dump.cmd = ch_mfc_cmd;
			dump.cmd.eah = pc;
			dump.block_hash = block_hash;
			std::memcpy(dump.data, _ptr<u8>(ch_mfc_cmd.lsa & 0x3ff80), 128);
		}

		do_putlluc(ch_mfc_cmd);
		ch_atomic_stat.set_value(MFC_PUTLLUC_SUCCESS);
		static_cast<void>(test_stopped());
		return true;
	}
	case MFC_PUTQLLUC_CMD:
	{
		if (g_cfg.core.mfc_debug)
		{
			auto& dump = mfc_history[mfc_dump_idx++ % max_mfc_dump_idx];
			dump.cmd = ch_mfc_cmd;
			dump.cmd.eah = pc;
			dump.block_hash = block_hash;
			std::memcpy(dump.data, _ptr<u8>(ch_mfc_cmd.lsa & 0x3ff80), 128);
		}

		const u32 mask = std::rotl<u32>(1, ch_mfc_cmd.tag);

		if ((mfc_barrier | mfc_fence) & mask) [[unlikely]]
		{
			mfc_queue[mfc_size++] = ch_mfc_cmd;
			mfc_fence |= mask;
		}
		else
		{
			do_putlluc(ch_mfc_cmd);
		}

		return true;
	}
	case MFC_SNDSIG_CMD:
	case MFC_SNDSIGB_CMD:
	case MFC_SNDSIGF_CMD:
	{
		if (ch_mfc_cmd.size != 4)
		{
			break;
		}

		[[fallthrough]];
	}
	case MFC_PUT_CMD:
	case MFC_PUTB_CMD:
	case MFC_PUTF_CMD:
	case MFC_PUTR_CMD:
	case MFC_PUTRB_CMD:
	case MFC_PUTRF_CMD:
	case MFC_GET_CMD:
	case MFC_GETB_CMD:
	case MFC_GETF_CMD:
	case MFC_SDCRZ_CMD:
	{
		if (ch_mfc_cmd.size <= 0x4000) [[likely]]
		{
			if (do_dma_check(ch_mfc_cmd)) [[likely]]
			{
				if (!g_cfg.core.mfc_transfers_shuffling)
				{
					if (ch_mfc_cmd.size)
					{
						do_dma_transfer(this, ch_mfc_cmd, ls);
					}

					return true;
				}

				if (!state.test_and_set(cpu_flag::pending))
					mfc_last_timestamp = get_system_time();
			}

			mfc_queue[mfc_size++] = ch_mfc_cmd;
			mfc_fence |= std::rotl<u32>(1, ch_mfc_cmd.tag);

			if (ch_mfc_cmd.cmd & MFC_BARRIER_MASK)
			{
				mfc_barrier |= std::rotl<u32>(1, ch_mfc_cmd.tag);
			}

			return true;
		}

		break;
	}
	case MFC_PUTL_CMD:
	case MFC_PUTLB_CMD:
	case MFC_PUTLF_CMD:
	case MFC_PUTRL_CMD:
	case MFC_PUTRLB_CMD:
	case MFC_PUTRLF_CMD:
	case MFC_GETL_CMD:
	case MFC_GETLB_CMD:
	case MFC_GETLF_CMD:
	{
		if (ch_mfc_cmd.size <= 0x4000) [[likely]]
		{
			auto& cmd = mfc_queue[mfc_size];
			cmd = ch_mfc_cmd;

			//if (g_cfg.core.mfc_debug)
			//{
			//  TODO: This needs a disambiguator with list elements dumping
			//	auto& dump = mfc_history[mfc_dump_idx++ % max_mfc_dump_idx];
			//	dump.cmd = ch_mfc_cmd;
			//	dump.cmd.eah = pc;
			//	std::memcpy(dump.data, _ptr<u8>(ch_mfc_cmd.eah & 0x3fff0), std::min<u32>(ch_mfc_cmd.size, 128));
			//}

			if (do_dma_check(cmd)) [[likely]]
			{
				if (!g_cfg.core.mfc_transfers_shuffling)
				{
					if (!cmd.size || do_list_transfer(cmd)) [[likely]]
					{
						return true;
					}
				}
				else
				{
					if (!state.test_and_set(cpu_flag::pending))
						mfc_last_timestamp = get_system_time();
				}
			}

			mfc_size++;
			mfc_fence |= std::rotl<u32>(1, cmd.tag);

			if (cmd.cmd & MFC_BARRIER_MASK)
			{
				mfc_barrier |= std::rotl<u32>(1, cmd.tag);
			}

			if (check_mfc_interrupts(pc + 4))
			{
				do_mfc(false);
				spu_runtime::g_escape(this);
			}

			return true;
		}

		break;
	}
	case MFC_BARRIER_CMD:
	case MFC_EIEIO_CMD:
	case MFC_SYNC_CMD:
	{
		if (mfc_size == 0)
		{
			atomic_fence_seq_cst();
		}
		else
		{
			mfc_queue[mfc_size++] = ch_mfc_cmd;
			mfc_barrier |= -1;
			mfc_fence |= std::rotl<u32>(1, ch_mfc_cmd.tag);
		}

		return true;
	}
	default:
	{
		break;
	}
	}

	fmt::throw_exception("Unknown command (cmd=%s, lsa=0x%x, ea=0x%llx, tag=0x%x, size=0x%x)",
		ch_mfc_cmd.cmd, ch_mfc_cmd.lsa, ch_mfc_cmd.eal, ch_mfc_cmd.tag, ch_mfc_cmd.size);
}

bool spu_thread::reservation_check(u32 addr, const decltype(rdata)& data, u32 current_eal) const
{
	if (!addr)
	{
		// No reservation to be lost in the first place
		return false;
	}

	if ((vm::reservation_acquire(addr) & -128) != rtime)
	{
		return true;
	}

	if ((addr >> 28) < 2 || (addr >> 28) == 0xd)
	{
		// Always-allocated memory does not need strict checking (vm::main or vm::stack)
		return !cmp_rdata(data, *vm::get_super_ptr<decltype(rdata)>(addr));
	}

	if ((addr >> 20) == (current_eal >> 20))
	{
		if (vm::check_addr(addr, vm::page_1m_size))
		{
			// Same random-access-memory page as the current MFC command, assume allocated
			return !cmp_rdata(data, vm::_ref<decltype(rdata)>(addr));
		}

		if ((addr >> 16) == (current_eal >> 16) && vm::check_addr(addr, vm::page_64k_size))
		{
			// Same random-access-memory page as the current MFC command, assume allocated
			return !cmp_rdata(data, vm::_ref<decltype(rdata)>(addr));
		}
	}

	// Ensure data is allocated (HACK: would raise LR event if not)
	// Set range_lock first optimistically
	range_lock->store(u64{128} << 32 | addr | vm::range_readable);

	u64 lock_val = *std::prev(std::end(vm::g_range_lock_set));
	u64 old_lock = 0;

	while (lock_val != old_lock)
	{
		// Since we want to read data, let's check readability first
		if (!(lock_val & vm::range_readable))
		{
			// Only one abnormal operation is "unreadable"
			if ((lock_val >> vm::range_pos) == (vm::range_locked >> vm::range_pos))
			{
				// All page flags are untouched and can be read safely
				if (!vm::check_addr(addr))
				{
					// Assume our memory is being (de)allocated
					range_lock->release(0);
					break;
				}

				// g_shmem values are unchanged too
				const u64 is_shmem = vm::g_shmem[addr >> 16];

				const u64 test_addr = is_shmem ? (is_shmem | static_cast<u16>(addr)) / 128 : u64{addr} / 128;
				const u64 lock_addr = lock_val / 128;

				if (test_addr == lock_addr)
				{
					// Our reservation is locked
					range_lock->release(0);
					break;
				}

				break;
			}
		}

		// Fallback to normal range check
		const u64 lock_addr = static_cast<u32>(lock_val);
		const u32 lock_size = static_cast<u32>(lock_val << 3 >> 35);

		if (lock_addr + lock_size <= addr || lock_addr >= addr + 128)
		{
			// We are outside locked range, so page flags are unaffected
			if (!vm::check_addr(addr))
			{
				range_lock->release(0);
				break;
			}
		}
		else if (!(lock_val & vm::range_readable))
		{
			range_lock->release(0);
			break;
		}

		old_lock = std::exchange(lock_val, *std::prev(std::end(vm::g_range_lock_set)));
	}

	if (!range_lock->load()) [[unlikely]]
	{
		return true;
	}

	const bool res = cmp_rdata(data, vm::_ref<decltype(rdata)>(addr));

	range_lock->release(0);
	return !res;
}

bool spu_thread::reservation_check(u32 addr, u32 hash, atomic_t<u64, 128>* range_lock)
{
	if ((addr >> 28) < 2 || (addr >> 28) == 0xd)
	{
		// Always-allocated memory does not need strict checking (vm::main or vm::stack)
		return compute_rdata_hash32(*vm::get_super_ptr<decltype(rdata)>(addr)) != hash;
	}

	// Ensure data is allocated (HACK: would raise LR event if not)
	// Set range_lock first optimistically
	range_lock->store(u64{128} << 32 | addr | vm::range_readable);

	u64 lock_val = *std::prev(std::end(vm::g_range_lock_set));
	u64 old_lock = 0;

	while (lock_val != old_lock)
	{
		// Since we want to read data, let's check readability first
		if (!(lock_val & vm::range_readable))
		{
			// Only one abnormal operation is "unreadable"
			if ((lock_val >> vm::range_pos) == (vm::range_locked >> vm::range_pos))
			{
				// All page flags are untouched and can be read safely
				if (!vm::check_addr(addr))
				{
					// Assume our memory is being (de)allocated
					range_lock->release(0);
					break;
				}

				// g_shmem values are unchanged too
				const u64 is_shmem = vm::g_shmem[addr >> 16];

				const u64 test_addr = is_shmem ? (is_shmem | static_cast<u16>(addr)) / 128 : u64{addr} / 128;
				const u64 lock_addr = lock_val / 128;

				if (test_addr == lock_addr)
				{
					// Our reservation is locked
					range_lock->release(0);
					break;
				}

				break;
			}
		}

		// Fallback to normal range check
		const u64 lock_addr = static_cast<u32>(lock_val);
		const u32 lock_size = static_cast<u32>(lock_val << 3 >> 35);

		if (lock_addr + lock_size <= addr || lock_addr >= addr + 128)
		{
			// We are outside locked range, so page flags are unaffected
			if (!vm::check_addr(addr))
			{
				range_lock->release(0);
				break;
			}
		}
		else if (!(lock_val & vm::range_readable))
		{
			range_lock->release(0);
			break;
		}

		old_lock = std::exchange(lock_val, *std::prev(std::end(vm::g_range_lock_set)));
	}

	if (!range_lock->load()) [[unlikely]]
	{
		return true;
	}

	const bool res = compute_rdata_hash32(*vm::get_super_ptr<decltype(rdata)>(addr)) == hash;

	range_lock->release(0);
	return !res;
}

usz spu_thread::register_cache_line_waiter(u32 addr)
{
	const u64 value = u64{compute_rdata_hash32(rdata)} << 32 | addr;

	for (usz attempts = 0; attempts < 2; attempts++)
	{
		// First, scan for a matching address waiter
		// Remembering a potentially empty spot
		usz empty_it = umax;

		for (usz i = 0; i < std::size(g_spu_waiters_by_value); i++)
		{
			auto [old, ok] = g_spu_waiters_by_value[i].fetch_op([&](u64& x)
			{
				if (x == 0)
				{
					empty_it = i;
					return false;
				}

				if ((x & -128) == value)
				{
					x++;
					return true;
				}

				return false;
			});

			if (ok)
			{
				return i;
			}
		}

		if (empty_it == umax)
		{
			continue;
		}

		// If we did not find existing an waiter, try to occupy an empty spot
		if (g_spu_waiters_by_value[empty_it].compare_and_swap_test(0, value + 1))
		{
			return empty_it;
		}
	}

	return umax;
}


void spu_thread::deregister_cache_line_waiter(usz index)
{
	if (index == umax)
	{
		return;
	}

	ensure(index < std::size(g_spu_waiters_by_value));

	g_spu_waiters_by_value[index].atomic_op([](u64& x)
	{
		x--;

		if ((x & 127) == 0)
		{
			x = 0;
		}
	});
}

std::pair<u32, u32> spu_thread::read_dec() const
{
	const u64 res = ch_dec_value - (is_dec_frozen ? 0 : (get_timebased_time() - ch_dec_start_timestamp));
	return {static_cast<u32>(res), static_cast<u32>(res >> 32)};
}

spu_thread::ch_events_t spu_thread::get_events(u64 mask_hint, bool waiting, bool reading)
{
	if (auto mask1 = ch_events.load().mask; mask1 & ~SPU_EVENT_IMPLEMENTED)
	{
		fmt::throw_exception("SPU Events not implemented (mask=0x%x)", mask1);
	}

retry:
	u32 collect = 0;

	// Check reservation status and set SPU_EVENT_LR if lost
	if (mask_hint & SPU_EVENT_LR)
	{
		if (reservation_check(raddr, rdata))
		{
			collect |= SPU_EVENT_LR;
			raddr = 0;
		}
	}

	// SPU Decrementer Event on underflow (use the upper 32-bits to determine it)
	if (mask_hint & SPU_EVENT_TM)
	{
		if (const u64 res = read_dec().second)
		{
			// Set next event to the next time the decrementer underflows
			ch_dec_start_timestamp -= res << 32;
			collect |= SPU_EVENT_TM;
		}
	}

	if (collect)
	{
		set_events(collect);
	}

	auto [res, ok] = ch_events.fetch_op([&](ch_events_t& events)
	{
		if (!reading)
			return false;
		if (waiting)
			events.waiting = !events.count;

		events.count = false;
		return true;
	});

	if (reading && res.locks && mask_hint & (SPU_EVENT_S1 | SPU_EVENT_S2))
	{
		busy_wait(100);
		goto retry;
	}

	return res;
}

void spu_thread::set_events(u32 bits)
{
	if (ch_events.atomic_op([&](ch_events_t& events)
	{
		events.events |= bits;

		// If one masked event was fired, set the channel count (even if the event bit was already 1)
		if (events.mask & bits)
		{
			events.count = true;
			return !!events.waiting && (bits & (SPU_EVENT_S1 | SPU_EVENT_S2));
		}

		return false;
	}))
	{
		notify();
	}
}

void spu_thread::set_interrupt_status(bool enable)
{
	if (enable)
	{
		// Detect enabling interrupts with events masked
		if (auto mask = ch_events.load().mask; mask & SPU_EVENT_INTR_BUSY_CHECK)
		{
			if (g_cfg.core.spu_decoder != spu_decoder_type::_static && g_cfg.core.spu_decoder != spu_decoder_type::dynamic)
			{
				fmt::throw_exception("SPU Interrupts not implemented (mask=0x%x): Use [%s] SPU decoder", mask, spu_decoder_type::dynamic);
			}

			spu_log.trace("SPU Interrupts (mask=0x%x) are using CPU busy checking mode", mask);

			// Process interrupts in cpu_work()
			if (state.none_of(cpu_flag::pending))
			{
				state += cpu_flag::pending;
			}
		}
	}

	interrupts_enabled = enable;
}

u32 spu_thread::get_ch_count(u32 ch)
{
	if (ch < 128) spu_log.trace("get_ch_count(ch=%s)", spu_ch_name[ch]);

	switch (ch)
	{
	case SPU_WrOutMbox:       return ch_out_mbox.get_count() ^ 1;
	case SPU_WrOutIntrMbox:   return ch_out_intr_mbox.get_count() ^ 1;
	case SPU_RdInMbox:        return ch_in_mbox.get_count();
	case MFC_RdTagStat:       return ch_tag_stat.get_count();
	case MFC_RdListStallStat: return ch_stall_stat.get_count();
	case MFC_WrTagUpdate:     return 1;
	case SPU_RdSigNotify1:    return ch_snr1.get_count();
	case SPU_RdSigNotify2:    return ch_snr2.get_count();
	case MFC_RdAtomicStat:    return ch_atomic_stat.get_count();
	case SPU_RdEventStat:     return static_cast<u32>(get_events().count);
	case MFC_Cmd:             return 16 - mfc_size;

	// Channels with a constant count of 1:
	case SPU_WrEventMask:
	case SPU_WrEventAck:
	case SPU_WrDec:
	case SPU_RdDec:
	case SPU_RdEventMask:
	case SPU_RdMachStat:
	case SPU_WrSRR0:
	case SPU_RdSRR0:
	case SPU_Set_Bkmk_Tag:
	case SPU_PM_Start_Ev:
	case SPU_PM_Stop_Ev:
	case MFC_RdTagMask:
	case MFC_LSA:
	case MFC_EAH:
	case MFC_EAL:
	case MFC_Size:
	case MFC_TagID:
	case MFC_WrTagMask:
	case MFC_WrListStallAck:
		return 1;
	default: break;
	}

	ensure(ch < 128u);
	spu_log.error("Unknown/illegal channel in RCHCNT (ch=%s)", spu_ch_name[ch]);
	return 0; // Default count
}

s64 spu_thread::get_ch_value(u32 ch)
{
	if (ch < 128) spu_log.trace("get_ch_value(ch=%s)", spu_ch_name[ch]);

	vd1::sw_scope vd1_sw_s(vd1::sw_rdch); // vanillad1 (X549 build 2): JQSW (SP85), a channel read's host time

	auto read_channel = [&](spu_channel& channel) -> s64
	{
		if (channel.get_count() == 0)
		{
			state += cpu_flag::wait + cpu_flag::temp;
		}

		if (state & cpu_flag::pending)
		{
			do_mfc();
		}

		// Reset GETLLAR metadata
		last_getllar_addr = umax;

		const s64 out = channel.pop_wait(*this);

		if (state & cpu_flag::wait)
		{
			wakeup_delay();
		}

		static_cast<void>(test_stopped());
		return out;
	};

	switch (ch)
	{
	case SPU_RdSRR0:
	{
		return srr0;
	}
	case SPU_RdInMbox:
	{
		if (ch_in_mbox.get_count() == 0)
		{
			state += cpu_flag::wait;
		}

		while (true)
		{
			if (state & cpu_flag::pending)
			{
				do_mfc();
			}

			const auto [old_count, out] = ch_in_mbox.pop_wait(*this);

			if (old_count)
			{
				if (old_count == 4 /* SPU_IN_MBOX_THRESHOLD */) // TODO: check this
				{
					int_ctrl[2].set(SPU_INT2_STAT_SPU_MAILBOX_THRESHOLD_INT);
				}

				check_state();
				return out;
			}

			auto old = +state;

			if (is_stopped(old))
			{
				return -1;
			}

			thread_ctrl::wait_on(state, old);
		}

		fmt::throw_exception("Unreachable"); // Fix unannotated fallthrough warning
	}

	case MFC_RdTagStat:
	{
		if (state & cpu_flag::pending)
		{
			do_mfc();
		}

		if (u32 out; ch_tag_stat.try_read(out))
		{
			ch_tag_stat.set_value(0, false);
			return out;
		}

		return read_channel(ch_tag_stat);
	}

	case MFC_RdTagMask:
	{
		return ch_tag_mask;
	}

	case SPU_RdSigNotify1:
	{
		return read_channel(ch_snr1);
	}

	case SPU_RdSigNotify2:
	{
		return read_channel(ch_snr2);
	}

	case MFC_RdAtomicStat:
	{
		if (u32 out; ch_atomic_stat.try_read(out))
		{
			ch_atomic_stat.set_value(0, false);
			return out;
		}

		// Will stall infinitely
		return read_channel(ch_atomic_stat);
	}

	case MFC_RdListStallStat:
	{
		if (u32 out; ch_stall_stat.try_read(out))
		{
			ch_stall_stat.set_value(0, false);
			return out;
		}

		// Will stall infinitely
		return read_channel(ch_stall_stat);
	}

	case SPU_RdDec:
	{
		u32 out = read_dec().first;

		//Polling: We might as well hint to the scheduler to slot in another thread since this one is counting down
		if (g_cfg.core.spu_loop_detection && out > spu::scheduler::native_jiffy_duration_us)
		{
			state += cpu_flag::wait;
			std::this_thread::yield();
		}

		return out;
	}

	case SPU_RdEventMask:
	{
		return ch_events.load().mask;
	}

	case SPU_RdEventStat:
	{
		const u32 mask1 = ch_events.load().mask;

		auto events = get_events(mask1, false, true);

		if (events.count)
		{
			return events.events & mask1;
		}

		spu_function_logger logger(*this, "MFC Events read");

		lv2_obj::prepare_for_sleep(*this);

		using resrv_ptr = std::add_pointer_t<const decltype(rdata)>;

		resrv_mem = vm::get_super_ptr<decltype(rdata)>(raddr);
		std::shared_ptr<utils::shm> rdata_shm;

		const u32 old_raddr = raddr;

		// Does not need to safe-access reservation if LR is the only event masked
		// Because it's either an access violation or a live-lock if an invalid memory is passed
		if (raddr && mask1 > SPU_EVENT_LR)
		{
			auto area = vm::get(vm::any, raddr);

			if (area && (area->flags & vm::preallocated))
			{
				if (!vm::check_addr(raddr))
				{
					resrv_mem = nullptr;
				}
			}
			else if (area)
			{
				// Ensure possession over reservation memory so it won't be de-allocated
				auto [base_addr, shm_] = area->peek(raddr);

				if (shm_)
				{
					const u32 data_offs = raddr - base_addr;
					rdata_shm = std::move(shm_);
					resrv_mem = reinterpret_cast<resrv_ptr>(rdata_shm->get() + data_offs);
				}
			}

			if (!resrv_mem)
			{
				spu_log.error("A dangling reservation address has been found while reading SPU_RdEventStat channel. (addr=0x%x, events_mask=0x%x)", raddr, mask1);
				raddr = 0;
				set_events(SPU_EVENT_LR);
			}
		}

		const usz seed = (utils::get_tsc() >> 8) % 100;

		// vanillad1 (X549 build 2): KOTELL (SP86=1): when a swallowed change must reach the guest at the latest (0 = none)
		u64 vd1_kt_deadline = 0;

		usz cache_line_waiter_index = umax;

		auto check_cache_line_waiter = [&]()
		{
			if (cache_line_waiter_index == umax)
			{
				return true;
			}

			if ((g_spu_waiters_by_value[cache_line_waiter_index] & -128) == 0)
			{
				deregister_cache_line_waiter(cache_line_waiter_index);
				cache_line_waiter_index = umax;
				return false;
			}

			return true;
		};

		static atomic_t<u8> s_is_reservation_data_checking_thread = false;
		bool is_reservation_data_checking_thread = false;

		const bool is_LR_wait = raddr && mask1 & SPU_EVENT_LR;

		auto& history = eventstat_wait_time[(raddr % SPU_LS_SIZE) / 128];

		if (is_LR_wait)
		{
			const u32 spu_group_restart = group ? +group->stop_count : 0;

			// Check if waiting session changed
			if (eventstat_raddr != raddr || eventstat_block_counter != block_counter || last_getllar != eventstat_getllar || eventstat_spu_group_restart != spu_group_restart)
			{
				eventstat_raddr = raddr;
				eventstat_block_counter = block_counter;
				eventstat_getllar = last_getllar;
				eventstat_spu_group_restart = spu_group_restart;
				eventstat_spin_count = 0;
				eventstat_evaluate_time = get_system_time();
				eventstat_busy_waiting_switch = umax;
			}
			else
			{
				u8& val = history.front();
				val = static_cast<u8>(std::min<u32>(val + 1, u8{umax}));
			}

			if (!s_is_reservation_data_checking_thread && utils::get_thread_count() >= 12)// && std::find(raddr_busy_wait_addr.begin(), raddr_busy_wait_addr.end(), raddr) != raddr_busy_wait_addr.end())
			{
				if (s_is_reservation_data_checking_thread.compare_and_swap_test(0, 1))
				{
					eventstat_busy_waiting_switch = 1;
					is_reservation_data_checking_thread = true;
					eventstat_raddr = 1;
					eventstat_spin_count = 0;
				}
			}

			lv2_obj::notify_all();
		}
		else
		{
			eventstat_busy_waiting_switch = 0;
			eventstat_raddr = 0;
			eventstat_block_counter = 0;
		}

		if (eventstat_busy_waiting_switch == umax)
		{
			bool value = false;

			if (is_LR_wait && g_cfg.core.spu_reservation_busy_waiting_enabled)
			{
				// Make single-threaded groups inclined for busy-waiting
				value = evaluate_spin_optimization({ history.data(), history.size() }, eventstat_evaluate_time, g_cfg.core.spu_reservation_busy_waiting_percentage, group && group->max_num == 1) != 0;
			}

			eventstat_busy_waiting_switch = value ? 1 : 0;
		}

		// vanillad1 (X549.2, SPUOUT = SP70): did the reserved line change while this SPU slept (a wake late or missed)
		const auto vd1_changed = [&](u32 a) -> bool
		{
			return !a || !resrv_mem || (vm::reservation_acquire(a).load() & -128) != rtime || !cmp_rdata(rdata, *resrv_mem);
		};

		for (bool is_first = true; !events.count; events = get_events(mask1 & ~SPU_EVENT_LR, true, true), is_first = false)
		{
			const auto old = +state;

			if (is_stopped(old))
			{
				if (is_reservation_data_checking_thread)
				{
					s_is_reservation_data_checking_thread = 0;

					// Check again other reservations in other threads
					lv2_obj::notify_all();
				}

				deregister_cache_line_waiter(cache_line_waiter_index);
				return -1;
			}

			// Optimized check
			if (is_LR_wait)
			{
				if (cache_line_waiter_index == umax)
				{
					cache_line_waiter_index = register_cache_line_waiter(raddr);
				}

				bool set_lr = false;

				// vanillad1 (X549 build 2): KOTELL (SP86=1): a swallowed change's deadline passed (the line's wait bound, 200 us)
				if (vd1_kt_deadline) [[unlikely]]
				{
					if (get_system_time() >= vd1_kt_deadline)
					{
						vd1_kt_deadline = 0;
						vd1_jq::kt_deadline_hit();
						set_lr = true;
					}
				}

				if (set_lr)
				{
					// The deadline: the event goes to the guest (below)
				}
				else if (!vm::check_addr(raddr) || rtime != vm::reservation_acquire(raddr))
				{
					set_lr = true;

					// vanillad1 (X549 build 2): KOTELL (SP86): the kept-out SPU's tell with nothing to take (vd1_jq::kt_filter); one
					// load of the live switch when off, only when the line's time moved
					if (const u32 vd1_kt = vd1::live(vd1::lf::SP86)) [[unlikely]]
					{
						if (mask1 == SPU_EVENT_LR && !g_cfg.core.spu_accurate_reservations && vm::check_addr(raddr) && vd1_jq::kt_filter(*this, vd1_kt, *resrv_mem, vd1_kt_deadline))
						{
							// The reservation now holds the line as read: the waiter slot was registered with the old data's hash
							deregister_cache_line_waiter(cache_line_waiter_index);
							cache_line_waiter_index = register_cache_line_waiter(raddr);
							continue;
						}
					}
				}
				else if (!cmp_rdata(rdata, *resrv_mem))
				{
					if (vm::reservation_acquire(raddr) == rtime)
					{
						// Confirm change in data only, register address for busy waiting
						if (std::find(raddr_busy_wait_addr.begin(), raddr_busy_wait_addr.end(), raddr) == raddr_busy_wait_addr.end())
						{
							std::rotate(raddr_busy_wait_addr.rbegin(), raddr_busy_wait_addr.rbegin() + 1, raddr_busy_wait_addr.rend());
							raddr_busy_wait_addr[0] = raddr;
						}

						vm::reservation_update(raddr);
					}

					// Notify threads manually, memory data has likely changed and broke the reservation for others
					if (vm::reservation_notifier_count(raddr, rtime) && vm::reservation_acquire(raddr) == rtime)
					{
						vm::reservation_notifier_notify(raddr, rtime);
					}

					set_lr = true;
					spu_log.trace("SPU Reservation Wait: Did not encounter notification (raddr=0x%x)", raddr);
				}

				if (set_lr)
				{
					raddr = 0;
					set_events(SPU_EVENT_LR);
					continue;
				}

				if (!is_first && eventstat_busy_waiting_switch != 1)
				{
					u8& val = history.front();
					val = static_cast<u8>(std::min<u32>(val + 1, u8{umax}));
				}
			}

			if (eventstat_busy_waiting_switch == 1)
			{
				// Don't be stubborn, force operating sleep if too much time has passed
				const u64 time_since = get_system_time() - eventstat_evaluate_time;

				if (!is_reservation_data_checking_thread && time_since >= (utils::get_thread_count() >= 9 ? 50'000 : 3000))
				{
					spu_log.trace("SPU RdEventStat wait for 0x%x failed", raddr);
					history.front() = 2;
					eventstat_busy_waiting_switch = 0;
					continue;
				}

				vd1_jq::out_scope vd1_os(*this, vd1_jq::oh_ebusy); // vanillad1 (X549.2, SPUOUT = SP70): the event-status busy spin

#if defined(ARCH_X64)
				if (utils::has_um_wait())
				{
					if (utils::has_waitpkg())
					{
						__tpause(static_cast<u32>(std::min<u64>(eventstat_spin_count, 10) * 500), 0x1);
					}
					else
					{
						struct check_wait_t
						{
							static FORCE_INLINE bool needs_wait(u64 rtime, const atomic_t<u64>& mem_rtime) noexcept
							{
								return rtime == mem_rtime;
							}
						};

						// Provide the first X64 cache line of the reservation to be tracked
						__mwaitx<check_wait_t>(static_cast<u32>(std::min<u64>(eventstat_spin_count, 17) * 500), 0xf0, std::addressof(*resrv_mem), +rtime, vm::reservation_acquire(raddr));
					}
				}
				else
#endif
				{
					busy_wait(300);
				}

				// Check other reservations in other threads
				lv2_obj::notify_all();

				eventstat_spin_count++;
				continue;
			}

			if (raddr && (mask1 & ~SPU_EVENT_TM) == SPU_EVENT_LR)
			{
				if (u32 max_threads = std::min<u32>(g_cfg.core.max_spurs_threads, group ? group->max_num : u32{umax}); group && group->max_run != max_threads)
				{
					constexpr std::string_view spurs_suffix = "CellSpursKernelGroup"sv;

					if (group->name.ends_with(spurs_suffix) && !group->name.substr(0, group->name.size() - spurs_suffix.size()).ends_with("_libsail"))
					{
						// Hack: don't run more SPURS threads than specified.
						if (u32 old = atomic_storage<u32>::exchange(group->max_run, max_threads); old > max_threads)
						{
							spu_log.success("HACK: '%s' (0x%x) limited to %u threads.", group->name, group->id, max_threads);
						}
						else if (u32 running = group->spurs_running; old < max_threads && running >= old && running < max_threads)
						{
							group->spurs_running.notify_all();
						}
					}
				}

				if (true)
				{
					if (u32 work_count = g_spu_work_count)
					{
						const u32 true_free = utils::sub_saturate<u32>(utils::get_thread_count(), 10);

						if (work_count > true_free)
						{
							// SPU thread count estimation
							const u32 thread_count = (group ? g_raw_spu_ctr + group->max_num : g_raw_spu_ctr + 3);

							if (thread_count && seed % thread_count < work_count - true_free)
							{
								// Make the SPU wait longer for other threads to do the work
								vd1_jq::out_scope vd1_os(*this, vd1_jq::oh_owait); // vanillad1 (X549.2, SPUOUT = SP70)
								thread_ctrl::wait_for(200);
								continue;
							}
						}
					}

					// Check other reservations in other threads
					lv2_obj::notify_all();

					if (raddr - spurs_addr <= 0x80 && !g_cfg.core.spu_accurate_reservations && mask1 == SPU_EVENT_LR)
					{
						// Wait with extended timeout, in this situation we have notifications for nearly all writes making it possible
						// Abort notifications are handled specially for performance reasons
						if (auto [wait_var, flag_val] = vm::reservation_notifier_begin_wait(raddr, rtime); wait_var)
						{
							if (!cmp_rdata(rdata, *resrv_mem))
							{
								raddr = 0;
								set_events(SPU_EVENT_LR);
							}
							else if (check_cache_line_waiter())
							{
								// vanillad1 (X549.2, SPUOUT = SP70): the event-status OS wait on the SPURS line, and its wake
								const u32 vd1_a = raddr;
								const bool vd1_out = vd1::live(vd1::lf::SP70) != 0;
								if (vd1_out) [[unlikely]] vd1_jq::out_begin(*this, vd1_jq::oh_ewait);
								// vanillad1 (X549 build 2): KOTELL (SP86=1): no longer than a swallowed change's deadline (200 us as before otherwise)
								const u64 vd1_wait_ns = vd1_kt_deadline ? std::clamp<u64>((vd1_kt_deadline - std::min(vd1_kt_deadline, get_system_time())) * 1000, 1000, 200'000) : u64{200'000};
								utils::bless<atomic_t<u32>>(&wait_var->raw().wait_flag)->wait(flag_val, atomic_wait_timeout{vd1_wait_ns});
								if (vd1_out) [[unlikely]] vd1_jq::out_end(static_cast<u32>(wait_var - vm::g_resrv_waiters_count.data()), vd1_changed(vd1_a), 200);
							}

							vm::reservation_notifier_end_wait(*wait_var);
						}

						continue;
					}

					const u32 _raddr = this->raddr;
#ifdef __linux__
					if (auto [wait_var, flag_val] = vm::reservation_notifier_begin_wait(_raddr, rtime); wait_var)
					{
						if (!cmp_rdata(rdata, *resrv_mem))
						{
							raddr = 0;
							set_events(SPU_EVENT_LR);
						}
						else if (check_cache_line_waiter())
						{
							// vanillad1 (X549.2, SPUOUT = SP70): the event-status OS wait (Linux), and its wake
							const bool vd1_out = vd1::live(vd1::lf::SP70) != 0;
							if (vd1_out) [[unlikely]] vd1_jq::out_begin(*this, vd1_jq::oh_ewait);
							utils::bless<atomic_t<u32>>(&wait_var->raw().wait_flag)->wait(flag_val, atomic_wait_timeout{50'000});
							if (vd1_out) [[unlikely]] vd1_jq::out_end(static_cast<u32>(wait_var - vm::g_resrv_waiters_count.data()), vd1_changed(_raddr), 50);
						}

						vm::reservation_notifier_end_wait(*wait_var);
					}
#else
					static thread_local bool s_tls_try_notify = false;
					s_tls_try_notify = false;

					const auto wait_cb = mask1 != SPU_EVENT_LR ? nullptr : +[](u64 attempts) -> bool
					{
						const auto _this = static_cast<spu_thread*>(cpu_thread::get_current());
						AUDIT(_this->get_class() == thread_class::spu);

						const auto old = +_this->state;

						if (is_stopped(old))
						{
							return false;
						}

						if (!attempts)
						{
							// Skip checks which have been done already
							return true;
						}

						bool set_lr = false;
						const u32 raddr = _this->raddr;

						if (!raddr)
						{
							return true;
						}

						if (!vm::check_addr(raddr))
						{
							set_lr = true;
						}
						else if (!cmp_rdata(_this->rdata, *_this->resrv_mem))
						{
							auto& wait_addrs = _this->raddr_busy_wait_addr;

							if (vm::reservation_acquire(raddr) == _this->rtime && std::find(wait_addrs.begin(), wait_addrs.end(), raddr) == wait_addrs.end())
							{
								std::rotate(wait_addrs.rbegin(), wait_addrs.rbegin() + 1, wait_addrs.rend());
								wait_addrs[0] = raddr;
							}

							// Notify threads manually, memory data has likely changed and broke the reservation for others
							if (vm::reservation_notifier_count(raddr, _this->rtime) >= 2 && vm::reservation_acquire(raddr) == _this->rtime)
							{
								s_tls_try_notify = true;
							}

							set_lr = true;
						}

						if (set_lr)
						{
							_this->raddr = 0;
							_this->set_events(SPU_EVENT_LR);
							return false;
						}

						// Check other reservations in other threads
						lv2_obj::notify_all();

						return true;
					};

					if (auto [wait_var, flag_val] = vm::reservation_notifier_begin_wait(_raddr, rtime); wait_var)
					{
						if (!cmp_rdata(rdata, *resrv_mem))
						{
							raddr = 0;
							set_events(SPU_EVENT_LR);
						}
						else if (check_cache_line_waiter())
						{
							// vanillad1 (X549.2, SPUOUT = SP70): the event-status OS wait (Windows), and its wake
							const bool vd1_out = vd1::live(vd1::lf::SP70) != 0;
							if (vd1_out) [[unlikely]] vd1_jq::out_begin(*this, vd1_jq::oh_ewait);
							atomic_wait_engine::set_one_time_use_wait_callback(wait_cb);
							utils::bless<atomic_t<u32>>(&wait_var->raw().wait_flag)->wait(flag_val, atomic_wait_timeout{100'000});
							if (vd1_out) [[unlikely]] vd1_jq::out_end(static_cast<u32>(wait_var - vm::g_resrv_waiters_count.data()), vd1_changed(_raddr), 100);
						}

						vm::reservation_notifier_end_wait(*wait_var);
					}

					if (s_tls_try_notify && vm::reservation_notifier_count(_raddr, rtime) && vm::reservation_acquire(_raddr) == rtime)
					{
						vm::reservation_notifier_notify(_raddr, rtime);
					}
#endif
				}

				continue;
			}

			vd1_jq::out_scope vd1_os(*this, vd1_jq::oh_owait); // vanillad1 (X549.2, SPUOUT = SP70): an event wait with no LR
			thread_ctrl::wait_on(state, old, 100);
		}

		if (is_reservation_data_checking_thread)
		{
			s_is_reservation_data_checking_thread = 0;

			// Check again other reservations in other threads
			lv2_obj::notify_all();
		}

		deregister_cache_line_waiter(cache_line_waiter_index);

		const auto old = +state;

		if (is_paused(old - cpu_flag::suspend))
		{
			if (!raddr && old_raddr)
			{
				// Restore reservation address temporarily for debugging use
				raddr = old_raddr;
				check_state();
				raddr = 0;
			}
		}
		else if (!is_stopped(old))
		{
			wakeup_delay();
		}

		check_state();
		return events.events & mask1;
	}

	case SPU_RdMachStat:
	{
		// Return SPU Interrupt status in LSB
		return u32{interrupts_enabled} | (u32{get_type() == spu_type::isolated} << 1);
	}
	}

	fmt::throw_exception("Unknown/illegal channel in RDCH (ch=%d [%s])", ch, ch < 128 ? spu_ch_name[ch] : "???");
}

bool spu_thread::set_ch_value(u32 ch, u32 value)
{
	if (ch < 128) spu_log.trace("set_ch_value(ch=%s, value=0x%x)", spu_ch_name[ch], value);

	vd1::sw_scope vd1_sw_s(vd1::sw_wrch); // vanillad1 (X549 build 2): JQSW (SP85), a channel write's host time

	switch (ch)
	{
	case SPU_WrSRR0:
	{
		srr0 = value & 0x3fffc;
		return true;
	}

	case SPU_WrOutIntrMbox:
	{
		// Reset GETLLAR metadata
		last_getllar_addr = umax;

		if (get_type() >= spu_type::raw)
		{
			if (state & cpu_flag::pending)
			{
				do_mfc();
			}

			if (ch_out_intr_mbox.get_count())
			{
				state += cpu_flag::wait;
			}

			if (!ch_out_intr_mbox.push_wait(*this, value))
			{
				return false;
			}

			int_ctrl[2].set(SPU_INT2_STAT_MAILBOX_INT);
			wakeup_delay();
			check_state();
			return true;
		}

		state += cpu_flag::wait;

		lv2_obj::notify_all_t notify;

		const u32 code = value >> 24;
		{
			if (code < 64)
			{
				/* ===== sys_spu_thread_send_event (used by spu_printf) ===== */

				u32 spup = code & 63;
				u32 data = 0;

				if (!ch_out_mbox.try_pop(data))
				{
					fmt::throw_exception("sys_spu_thread_send_event(value=0x%x, spup=%d): Out_MBox is empty", value, spup);
				}

				spu_log.trace("sys_spu_thread_send_event(spup=%d, data0=0x%x, data1=0x%x)", spup, value & 0x00ffffff, data);

				spu_function_logger logger(*this, "sys_spu_thread_send_event");

				shared_ptr<lv2_event_queue> queue;
				{
					std::lock_guard lock(group->mutex);

					if (ch_in_mbox.get_count())
					{
						// TODO: Check this
						spu_log.error("sys_spu_thread_send_event(spup=%d, data0=0x%x, data1=0x%x): In_MBox is not empty (%d)", spup, (value & 0x00ffffff), data, ch_in_mbox.get_count());
						ch_in_mbox.set_values(1, CELL_EBUSY);
						return true;
					}

					// Reserve a place in the inbound mailbox
					ch_in_mbox.set_values(1, CELL_OK);
					queue = this->spup[spup];
				}

				const auto res = !queue ? CELL_ENOTCONN :
					queue->send(SYS_SPU_THREAD_EVENT_USER_KEY, lv2_id, (u64{spup} << 32) | (value & 0x00ffffff), data);

				if (res == CELL_ENOTCONN)
				{
					spu_log.warning("sys_spu_thread_send_event(spup=%d, data0=0x%x, data1=0x%x): error (%s)", spup, (value & 0x00ffffff), data, res);
				}

				if (res == CELL_EAGAIN)
				{
					// Restore mailboxes state
					ch_out_mbox.set_value(data);
					ch_in_mbox.try_pop(data);
					return false;
				}

				atomic_storage<u32>::release(ch_in_mbox.values.raw().value0, res);
				return true;
			}
			else if (code < 128)
			{
				/* ===== sys_spu_thread_throw_event ===== */

				u32 spup = code & 63;
				u32 data = 0;

				if (!ch_out_mbox.try_pop(data))
				{
					fmt::throw_exception("sys_spu_thread_throw_event(value=0x%x, spup=%d): Out_MBox is empty", value, spup);
				}

				spu_log.trace("sys_spu_thread_throw_event(spup=%d, data0=0x%x, data1=0x%x)", spup, value & 0x00ffffff, data);

				spu_function_logger logger(*this, "sys_spu_thread_throw_event");

				shared_ptr<lv2_event_queue> queue;
				{
					std::lock_guard lock{group->mutex};
					queue = this->spup[spup];
				}

				// TODO: check passing spup value
				if (auto res = queue ? queue->send(SYS_SPU_THREAD_EVENT_USER_KEY, lv2_id, (u64{spup} << 32) | (value & 0x00ffffff), data) : CELL_ENOTCONN)
				{
					if (res == CELL_EAGAIN)
					{
						ch_out_mbox.set_value(data);
						return false;
					}

					spu_log.warning("sys_spu_thread_throw_event(spup=%d, data0=0x%x, data1=0x%x) failed (error=%s)", spup, (value & 0x00ffffff), data, res);
				}

				return true;
			}
			else if (code == 128)
			{
				/* ===== sys_event_flag_set_bit ===== */

				u32 flag = value & 0xffffff;
				u32 data = 0;

				if (!ch_out_mbox.try_pop(data))
				{
					fmt::throw_exception("sys_event_flag_set_bit(value=0x%x (flag=%d)): Out_MBox is empty", value, flag);
				}

				spu_log.trace("sys_event_flag_set_bit(id=%d, value=0x%x (flag=%d))", data, value, flag);

				spu_function_logger logger(*this, "sys_event_flag_set_bit");

				{
					std::lock_guard lock(group->mutex);

					if (ch_in_mbox.get_count())
					{
						// TODO: Check this
						spu_log.error("sys_event_flag_set_bit(value=0x%x (flag=%d)): In_MBox is not empty (%d)", value, flag, ch_in_mbox.get_count());
						ch_in_mbox.set_values(1, CELL_EBUSY);
						return true;
					}

					// Reserve a place in the inbound mailbox
					ch_in_mbox.set_values(1, CELL_OK);
				}

				// Use the syscall to set flag
				const auto res = 0u + sys_event_flag_set(*this, data, 1ull << flag);

				if (res == CELL_EAGAIN)
				{
					// Restore mailboxes state
					ch_out_mbox.set_value(data);
					ch_in_mbox.try_pop(data);
					return false;
				}

				atomic_storage<u32>::release(ch_in_mbox.values.raw().value0, res);
				return true;
			}
			else if (code == 192)
			{
				/* ===== sys_event_flag_set_bit_impatient ===== */

				u32 flag = value & 0xffffff;
				u32 data = 0;

				if (!ch_out_mbox.try_pop(data))
				{
					fmt::throw_exception("sys_event_flag_set_bit_impatient(value=0x%x (flag=%d)): Out_MBox is empty", value, flag);
				}

				spu_log.trace("sys_event_flag_set_bit_impatient(id=%d, value=0x%x (flag=%d))", data, value, flag);

				spu_function_logger logger(*this, "sys_event_flag_set_bit_impatient");

				// Use the syscall to set flag
				if (sys_event_flag_set(*this, data, 1ull << flag) + 0u == CELL_EAGAIN)
				{
					ch_out_mbox.set_value(data);
					return false;
				}

				return true;
			}
			else
			{
				fmt::throw_exception("SPU_WrOutIntrMbox: unknown data (value=0x%x, Out_MBox=%s)", value, ch_out_mbox);
			}
		}
	}

	case SPU_WrOutMbox:
	{
		if (state & cpu_flag::pending)
		{
			do_mfc();
		}

		if (ch_out_mbox.get_count())
		{
			state += cpu_flag::wait;
		}

		if (!ch_out_mbox.push_wait(*this, value))
		{
			return false;
		}

		check_state();
		return true;
	}

	case MFC_WrTagMask:
	{
		ch_tag_mask = value;

		if (ch_tag_upd)
		{
			const u32 completed = get_mfc_completed();

			if (completed && ch_tag_upd == MFC_TAG_UPDATE_ANY)
			{
				ch_tag_stat.set_value(completed);
				ch_tag_upd = MFC_TAG_UPDATE_IMMEDIATE;
			}
			else if (completed == value && ch_tag_upd == MFC_TAG_UPDATE_ALL)
			{
				ch_tag_stat.set_value(completed);
				ch_tag_upd = MFC_TAG_UPDATE_IMMEDIATE;
			}
		}

		return true;
	}

	case MFC_WrTagUpdate:
	{
		if (value > MFC_TAG_UPDATE_ALL)
		{
			break;
		}

		const u32 completed = get_mfc_completed();

		if (!value)
		{
			ch_tag_upd = MFC_TAG_UPDATE_IMMEDIATE;
			ch_tag_stat.set_value(completed);
		}
		else if (completed && value == MFC_TAG_UPDATE_ANY)
		{
			ch_tag_upd = MFC_TAG_UPDATE_IMMEDIATE;
			ch_tag_stat.set_value(completed);
		}
		else if (completed == ch_tag_mask && value == MFC_TAG_UPDATE_ALL)
		{
			ch_tag_upd = MFC_TAG_UPDATE_IMMEDIATE;
			ch_tag_stat.set_value(completed);
		}
		else
		{
			ch_tag_upd = value;
		}

		return true;
	}

	case MFC_LSA:
	{
		ch_mfc_cmd.lsa = value;
		return true;
	}

	case MFC_EAH:
	{
		ch_mfc_cmd.eah = value;
		return true;
	}

	case MFC_EAL:
	{
		ch_mfc_cmd.eal = value;
		return true;
	}

	case MFC_Size:
	{
		ch_mfc_cmd.size = static_cast<u16>(std::min<u32>(value, 0xffff));
		return true;
	}

	case MFC_TagID:
	{
		ch_mfc_cmd.tag = value & 0x1f;
		return true;
	}

	case MFC_Cmd:
	{
		ch_mfc_cmd.cmd = MFC(value & 0xff);
		return process_mfc_cmd();
	}

	case MFC_WrListStallAck:
	{
		value &= 0x1f;

		// Reset stall status for specified tag
		const u32 tag_mask = std::rotl<u32>(1, value);

		if (ch_stall_mask & tag_mask)
		{
			ch_stall_mask &= ~tag_mask;

			for (u32 i = 0; i < mfc_size; i++)
			{
				if (mfc_queue[i].tag == (value | 0x80))
				{
					// Unset stall bit
					mfc_queue[i].tag &= 0x7f;
				}
			}

			do_mfc(true);
		}

		return true;
	}

	case SPU_WrDec:
	{
		get_events(SPU_EVENT_TM); // Don't discard possibly occured old event
		ch_dec_start_timestamp = get_timebased_time();
		ch_dec_value = value;
		is_dec_frozen = false;
		return true;
	}

	case SPU_WrEventMask:
	{
		get_events(value | static_cast<u32>(ch_events.load().mask));

		if (ch_events.atomic_op([&](ch_events_t& events)
		{
			events.mask = value;

			if (events.events & events.mask)
			{
				events.count = true;
				return true;
			}

			return !!events.count;
		}))
		{
			// Check interrupts in case count is 1
			if (check_mfc_interrupts(pc + 4))
			{
				spu_runtime::g_escape(this);
			}
		}

		return true;
	}

	case SPU_WrEventAck:
	{
		// "Collect" events before final acknowledgment
		get_events(value | static_cast<u32>(ch_events.load().mask));

		bool freeze_dec = false;

		const bool check_intr = ch_events.atomic_op([&](ch_events_t& events)
		{
			events.events &= ~value;

			freeze_dec = !!((value & SPU_EVENT_TM) & ~events.mask);

			if (events.events & events.mask)
			{
				events.count = true;
				return true;
			}

			return !!events.count;
		});

		if (!is_dec_frozen && freeze_dec)
		{
			// Save current time, this will be the reported value until the decrementer resumes
			ch_dec_value = read_dec().first;
			is_dec_frozen = true;
		}

		if (check_intr)
		{
			// Check interrupts in case count is 1
			if (check_mfc_interrupts(pc + 4))
			{
				spu_runtime::g_escape(this);
			}
		}

		return true;
	}

	case SPU_Set_Bkmk_Tag:
	case SPU_PM_Start_Ev:
	case SPU_PM_Stop_Ev:
	{
		return true;
	}
	}

	fmt::throw_exception("Unknown/illegal channel in WRCH (ch=%d [%s], value=0x%x)", ch, ch < 128 ? spu_ch_name[ch] : "???", value);
}

extern void resume_spu_thread_group_from_waiting(spu_thread& spu, std::array<shared_ptr<named_thread<spu_thread>>, 8>& notify_spus)
{
	const auto group = spu.group;

	std::lock_guard lock(group->mutex);

	if (group->run_state == SPU_THREAD_GROUP_STATUS_WAITING)
	{
		group->run_state = SPU_THREAD_GROUP_STATUS_RUNNING;
	}
	else if (group->run_state == SPU_THREAD_GROUP_STATUS_WAITING_AND_SUSPENDED)
	{
		group->run_state = SPU_THREAD_GROUP_STATUS_SUSPENDED;
		spu.state += cpu_flag::signal;
		ensure(spu.state & cpu_flag::suspend);
		return;
	}

	for (auto& thread : group->threads)
	{
		if (thread)
		{
			if (thread.get() == &spu)
			{
				constexpr auto flags = cpu_flag::suspend + cpu_flag::signal;
				ensure(((thread->state ^= flags) & flags) == cpu_flag::signal);
			}
			else
			{
				thread->state -= cpu_flag::suspend;
			}

			notify_spus[group->threads_map[thread->index]] = thread;
		}
	}
}

bool spu_thread::stop_and_signal(u32 code)
{
	// vanillad1 (X549 build 2): JQSW (SP85), stop and signal by code
	vd1::sw_scope vd1_sw_s(vd1::sw_stop);
	vd1_sw_s.arg = code;

	auto set_status_npc = [&]()
	{
		status_npc.atomic_op([&](status_npc_sync_var& state)
		{
			state.status = (state.status & 0xffff) | (code << 16);
			state.status |= SPU_STATUS_STOPPED_BY_STOP;
			state.status &= ~SPU_STATUS_RUNNING;
			state.npc = (pc + 4) | +interrupts_enabled;
		});
	};

	if (get_type() >= spu_type::raw)
	{
		spu_log.warning("stop_and_signal(code=0x%x)", code);

		// Save next PC and current SPU Interrupt Status
		state += cpu_flag::stop + cpu_flag::wait + cpu_flag::ret;
		set_status_npc();

		status_npc.notify_one();

		int_ctrl[2].set(SPU_INT2_STAT_SPU_STOP_AND_SIGNAL_INT);
		check_state();
		return true;
	}

	auto get_queue = [this](u32 spuq) -> const shared_ptr<lv2_event_queue>&
	{
		for (auto& v : this->spuq)
		{
			if (spuq == v.first)
			{
				if (lv2_obj::check(v.second))
				{
					return v.second;
				}
			}
		}

		static const shared_ptr<lv2_event_queue> empty;
		return empty;
	};

	switch (code)
	{
	case 0x001:
	{
		state += cpu_flag::wait;
		std::this_thread::sleep_for(1ms); // hack
		check_state();
		return true;
	}

	case 0x002:
	{
		state += cpu_flag::ret;
		return true;
	}

	case SYS_SPU_THREAD_STOP_RECEIVE_EVENT:
	{
		/* ===== sys_spu_thread_receive_event ===== */

		u32 spuq = 0;

		if (!ch_out_mbox.try_read(spuq))
		{
			fmt::throw_exception("sys_spu_thread_receive_event(): Out_MBox is empty");
		}

		if (u32 count = ch_in_mbox.get_count())
		{
			spu_log.error("sys_spu_thread_receive_event(): In_MBox is not empty (%d)", count);
			return ch_in_mbox.set_values(1, CELL_EBUSY), true;
		}

		struct clear_mbox
		{
			spu_thread& _this;

			~clear_mbox() noexcept
			{
				if (cpu_flag::again - _this.state)
				{
					u32 val = 0;
					_this.ch_out_mbox.try_pop(val);
				}
			}
		} clear{*this};

		spu_log.trace("sys_spu_thread_receive_event(spuq=0x%x)", spuq);

		if (!group->has_scheduler_context /*|| group->type & 0xf00*/)
		{
			spu_log.error("sys_spu_thread_receive_event(): Incompatible group type = 0x%x", group->type);
			return ch_in_mbox.set_values(1, CELL_EINVAL), true;
		}

		lv2_obj::prepare_for_sleep(*this);

		spu_function_logger logger(*this, "sys_spu_thread_receive_event");

		shared_ptr<lv2_event_queue> queue;

		while (true)
		{
			// Check group status (by actually checking thread status), wait if necessary
			while (true)
			{
				const auto old = +state;

				if (is_stopped(old))
				{
					state += cpu_flag::again;
					return false;
				}

				if (!is_paused(old))
				{
					// The group is not suspended (anymore)
					break;
				}

				thread_ctrl::wait_on(state, old);
			}

			reader_lock{group->mutex}, queue = get_queue(spuq);

			if (!queue)
			{
				return ch_in_mbox.set_values(1, CELL_EINVAL), true;
			}

			// Lock queue's mutex first, then group's mutex
			std::scoped_lock lock(queue->mutex, group->mutex);

			if (is_stopped())
			{
				state += cpu_flag::again;
				return false;
			}

			if (Emu.IsStarting())
			{
				// Deregister lv2_obj::g_to_sleep entry (savestates related)
				lv2_obj::sleep(*this);
			}

			if (group->run_state >= SPU_THREAD_GROUP_STATUS_WAITING && group->run_state <= SPU_THREAD_GROUP_STATUS_WAITING_AND_SUSPENDED)
			{
				// Try again
				ensure(state & cpu_flag::suspend);
				continue;
			}

			if (queue != get_queue(spuq))
			{
				// Try again
				continue;
			}

			if (!queue->exists)
			{
				return ch_in_mbox.set_values(1, CELL_EINVAL), true;
			}

			if (queue->events.empty())
			{
				lv2_obj::emplace(queue->sq, this);
				group->run_state = SPU_THREAD_GROUP_STATUS_WAITING;
				group->waiter_spu_index = index;

				for (auto& thread : group->threads)
				{
					if (thread)
					{
						thread->state += cpu_flag::suspend;
					}
				}

				// Wait
				break;
			}
			else
			{
				// Return the event immediately
				const auto event = queue->events.front();
				const auto data1 = static_cast<u32>(std::get<1>(event));
				const auto data2 = static_cast<u32>(std::get<2>(event));
				const auto data3 = static_cast<u32>(std::get<3>(event));
				ch_in_mbox.set_values(4, CELL_OK, data1, data2, data3);
				queue->events.pop_front();
				return true;
			}
		}

		lv2_obj::notify_all();

		while (auto old = +state)
		{
			if (old & cpu_flag::signal && state.test_and_reset(cpu_flag::signal))
			{
				break;
			}

			if (is_stopped(old))
			{
				std::lock_guard qlock(queue->mutex);

				old = state.fetch_sub(cpu_flag::signal);

				if (old & cpu_flag::signal)
				{
					break;
				}

				state += cpu_flag::again;
				return false;
			}

			thread_ctrl::wait_on(state, old);
		}

		wakeup_delay();
		return true;
	}

	case SYS_SPU_THREAD_STOP_TRY_RECEIVE_EVENT:
	{
		/* ===== sys_spu_thread_tryreceive_event ===== */

		u32 spuq = 0;

		if (!ch_out_mbox.try_pop(spuq))
		{
			fmt::throw_exception("sys_spu_thread_tryreceive_event(): Out_MBox is empty");
		}

		if (u32 count = ch_in_mbox.get_count())
		{
			spu_log.error("sys_spu_thread_tryreceive_event(): In_MBox is not empty (%d)", count);
			return ch_in_mbox.set_values(1, CELL_EBUSY), true;
		}

		spu_log.trace("sys_spu_thread_tryreceive_event(spuq=0x%x)", spuq);

		shared_ptr<lv2_event_queue> queue;

		reader_lock{group->mutex}, queue = get_queue(spuq);

		std::unique_lock<shared_mutex> qlock, group_lock;

		while (true)
		{
			if (!queue)
			{
				return ch_in_mbox.set_values(1, CELL_EINVAL), true;
			}

			// Lock queue's mutex first, then group's mutex
			qlock = std::unique_lock{queue->mutex};
			group_lock = std::unique_lock{group->mutex};

			if (const auto& queue0 = get_queue(spuq); queue != queue0)
			{
				// Keep atleast one reference of the pointer so mutex unlock can work
				const auto old_ref = std::exchange(queue, queue0);
				group_lock.unlock();
				qlock.unlock();
			}
			else
			{
				break;
			}
		}

		if (!queue->exists)
		{
			return ch_in_mbox.set_values(1, CELL_EINVAL), true;
		}

		if (queue->events.empty())
		{
			return ch_in_mbox.set_values(1, CELL_EBUSY), true;
		}

		const auto event = queue->events.front();
		const auto data1 = static_cast<u32>(std::get<1>(event));
		const auto data2 = static_cast<u32>(std::get<2>(event));
		const auto data3 = static_cast<u32>(std::get<3>(event));
		ch_in_mbox.set_values(4, CELL_OK, data1, data2, data3);
		queue->events.pop_front();
		return true;
	}

	case SYS_SPU_THREAD_STOP_SWITCH_SYSTEM_MODULE:
	{
		fmt::throw_exception("SYS_SPU_THREAD_STOP_SWITCH_SYSTEM_MODULE (op=0x%x, Out_MBox=%s)", code, _ref<u32>(pc), ch_out_mbox);
		return true;
	}

	case SYS_SPU_THREAD_STOP_YIELD:
	{
		// SPU thread group yield (TODO)
		if (ch_out_mbox.get_count())
		{
			fmt::throw_exception("STOP code 0x100: Out_MBox is not empty");
		}

		atomic_fence_seq_cst();
		return true;
	}

	case SYS_SPU_THREAD_STOP_GROUP_EXIT:
	{
		/* ===== sys_spu_thread_group_exit ===== */

		state += cpu_flag::wait;

		u32 value = 0;

		if (!ch_out_mbox.try_pop(value))
		{
			fmt::throw_exception("sys_spu_thread_group_exit(): Out_MBox is empty");
		}

		spu_log.trace("sys_spu_thread_group_exit(status=0x%x)", value);

		spu_function_logger logger(*this, "sys_spu_thread_group_exit");

		while (true)
		{
			// Check group status (by actually checking thread status), wait if necessary
			while (true)
			{
				const auto old = +state;

				if (is_stopped(old))
				{
					ch_out_mbox.set_value(value);
					state += cpu_flag::again;
					return false;
				}

				if (!is_paused(old))
				{
					// The group is not suspended (anymore)
					break;
				}

				thread_ctrl::wait_on(state, old);
			}

			std::lock_guard lock(group->mutex);

			if (auto _state = +group->run_state;
				_state >= SPU_THREAD_GROUP_STATUS_WAITING && _state <= SPU_THREAD_GROUP_STATUS_WAITING_AND_SUSPENDED)
			{
				// We can't exit while we are waiting on an SPU event
				continue;
			}

			if (std::exchange(group->set_terminate, true))
			{
				// Whoever terminated first decides the error status + cause
				return true;
			}

			for (auto& thread : group->threads)
			{
				if (thread)
				{
					thread->state.fetch_op([](bs_t<cpu_flag>& flags)
					{
						if (flags & cpu_flag::stop)
						{
							// In case the thread raised the ret flag itself at some point do not raise it again
							return false;
						}

						flags += cpu_flag::stop + cpu_flag::ret;
						return true;
					});
				}
			}

			group->exit_status = value;
			group->join_state = SYS_SPU_THREAD_GROUP_JOIN_GROUP_EXIT;
			set_status_npc();
			break;
		}

		u32 prev_resv = 0;
		u64 prev_rtime = 0;

		for (auto& thread : group->threads)
		{
			if (thread)
			{
				// Notify threads, guess which threads need a notification by checking cpu_flag::ret (redundant notification can only occur if thread has called an exit syscall itself as well)
				if (thread.get() != this && thread->state & cpu_flag::ret)
				{
					thread_ctrl::notify(*thread);

					if (u32 resv = atomic_storage<u32>::load(thread->raddr))
					{
						if (prev_resv && (prev_resv != resv || thread->rtime != prev_rtime))
						{
							// Batch reservation notifications if possible
							vm::reservation_notifier_notify(prev_resv, thread->rtime);
						}

						prev_resv = resv;
						prev_rtime = thread->rtime;
					}
				}
			}
		}

		if (prev_resv)
		{
			vm::reservation_notifier_notify(prev_resv, prev_rtime);
		}

		check_state();
		return true;
	}

	case SYS_SPU_THREAD_STOP_THREAD_EXIT:
	{
		/* ===== sys_spu_thread_exit ===== */

		state += cpu_flag::wait;

		u32 value;

		if (!ch_out_mbox.try_pop(value))
		{
			fmt::throw_exception("sys_spu_thread_exit(): Out_MBox is empty");
		}

		spu_function_logger logger(*this, "sys_spu_thread_exit");

		spu_log.trace("sys_spu_thread_exit(status=0x%x)", value);
		last_exit_status.release(value);
		set_status_npc();
		state += cpu_flag::stop + cpu_flag::ret;
		check_state();
		return true;
	}
	}

	fmt::throw_exception("Unknown STOP code: 0x%x (op=0x%x, Out_MBox=%s)", code, _ref<u32>(pc), ch_out_mbox);
}

void spu_thread::halt()
{
	spu_log.trace("halt()");

	if (get_type() >= spu_type::raw)
	{
		state += cpu_flag::stop + cpu_flag::wait;

		status_npc.atomic_op([this](status_npc_sync_var& state)
		{
			state.status |= SPU_STATUS_STOPPED_BY_HALT;
			state.status &= ~SPU_STATUS_RUNNING;
			state.npc = pc | +interrupts_enabled;
		});

		status_npc.notify_one();

		int_ctrl[2].set(SPU_INT2_STAT_SPU_HALT_OR_STEP_INT);

		spu_runtime::g_escape(this);
	}

	spu_log.fatal("Halt");
	spu_runtime::g_escape(this);
}

void spu_thread::fast_call(u32 ls_addr)
{
	// LS:0x0: this is originally the entry point of the interrupt handler, but interrupts are not implemented
	vd1_ls_written(0, 4); // vanillad1 (X550 R1a)
	_ref<u32>(0) = 0x00000002; // STOP 2

	auto old_pc = pc;
	auto old_lr = gpr[0]._u32[3];
	auto old_stack = gpr[1]._u32[3]; // only saved and restored (may be wrong)

	pc = ls_addr;
	gpr[0]._u32[3] = 0x0;

	cpu_task();

	state -= cpu_flag::ret;

	pc = old_pc;
	gpr[0]._u32[3] = old_lr;
	gpr[1]._u32[3] = old_stack;
}

spu_exec_object spu_thread::capture_memory_as_elf(std::span<spu_memory_segment_dump_data> segs, u32 pc_hint)
{
	spu_exec_object spu_exec;
	spu_exec.set_error(elf_error::ok);

	std::vector<u8> all_data(SPU_LS_SIZE);

	for (auto& seg : segs)
	{
		std::vector<uchar> data(seg.segment_size);

		if (auto [vm_addr, ok] = vm::try_get_addr(seg.src_addr); ok)
		{
			if (!vm::try_access(vm_addr, data.data(), seg.segment_size, false))
			{
				spu_log.error("capture_memory_as_elf(): Failed to read {0x%x..0x%x}, aborting capture.", +vm_addr, vm_addr + seg.segment_size - 1);
				spu_exec.set_error(elf_error::stream_data);
				return spu_exec;
			}
		}
		else
		{
			std::memcpy(data.data(), seg.src_addr, data.size());
		}

		std::memcpy(all_data.data() + seg.ls_addr, data.data(), data.size());

		auto& prog = spu_exec.progs.emplace_back(SYS_SPU_SEGMENT_TYPE_COPY, seg.flags & 0x7, seg.ls_addr, seg.segment_size, 8, std::move(data));

		prog.p_paddr = prog.p_vaddr;

		spu_log.success("Segment: p_type=0x%x, p_vaddr=0x%x, p_filesz=0x%x, p_memsz=0x%x", prog.p_type, prog.p_vaddr, prog.p_filesz, prog.p_memsz);
	}


	u32 pc0 = pc_hint;

	if (pc_hint != umax)
	{
		for (pc0 = pc_hint; pc0; pc0 -= 4)
		{
			const u32 op = read_from_ptr<be_t<u32>>(all_data, pc0 - 4);

			// Try to find function entry (if they are placed sequentially search for BI $LR of previous function)
			if (!op || op == 0x35000000u || g_spu_itype.decode(op) == spu_itype::UNK)
			{
				if (is_exec_code(pc0, { all_data.data(), SPU_LS_SIZE }))
					break;
			}
		}
	}
	else
	{
		for (pc0 = 0; pc0 < SPU_LS_SIZE; pc0 += 4)
		{
			// Try to find a function entry (very basic)
			if (is_exec_code(pc0, { all_data.data(), SPU_LS_SIZE }))
				break;
		}
	}

	spu_exec.header.e_entry = pc0;

	return spu_exec;
}

bool spu_thread::capture_state()
{
	ensure(state & cpu_flag::wait);

	// Save data as an executable segment, even the SPU stack
	// In the past, an optimization was made here to save only non-zero chunks of data
	// But Ghidra didn't like accessing memory out of chunks (pretty common)
	// So it has been reverted
	spu_memory_segment_dump_data single_seg{.ls_addr = 0, .src_addr = ls, .segment_size = SPU_LS_SIZE};
	spu_exec_object spu_exec = capture_memory_as_elf({&single_seg, 1}, pc);

	std::string name;

	if (get_type() == spu_type::threaded)
	{
		name = *spu_tname.load();

		if (name.empty())
		{
			// TODO: Maybe add thread group name here
			fmt::append(name, "SPU.0x%07x", lv2_id);
		}
	}
	else
	{
		fmt::append(name, "RawSPU.%u", lv2_id);
	}

	name = vfs::escape(name, true);
	std::replace(name.begin(), name.end(), ' ', '_');

	auto get_filename = [&]() -> std::string
	{
		return fs::get_cache_dir() + "spu_progs/" + Emu.GetTitleID() + "_" + vfs::escape(name, true) + '_' + date_time::current_time_narrow() + "_capture.elf";
	};

	auto elf_path = get_filename();

	if (fs::exists(elf_path))
	{
		// Wait 1 second so current_time_narrow() will return a different string
		std::this_thread::sleep_for(1s);

		if (elf_path = get_filename(); fs::exists(elf_path))
		{
			spu_log.error("Failed to create '%s' (error=%s)", elf_path, fs::g_tls_error);
			return false;
		}
	}

	fs::file temp(elf_path, fs::rewrite);

	if (!temp)
	{
		spu_log.error("Failed to create file '%s' (error=%s)", elf_path, fs::g_tls_error);
		return false;
	}

	auto data = spu_exec.save();

	if (temp.write(data.data(), data.size()) != data.size())
	{
		spu_log.error("Failed to write file '%s' (error=%s)", elf_path, fs::g_tls_error);
		return false;
	}

	spu_log.success("SPU Local Storage image saved to '%s'", elf_path);

	if (g_cfg.core.spu_decoder == spu_decoder_type::asmjit || g_cfg.core.spu_decoder == spu_decoder_type::llvm)
	{
		return true;
	}

	auto& rewind = rewind_captures[current_rewind_capture_idx++ % rewind_captures.size()];

	if (rewind)
	{
		spu_log.error("Due to resource limits the 16th SPU rewind capture is being overwritten with a new one. (free the most recent by loading it)");
		rewind.reset();
	}

	rewind = std::make_shared<utils::serial>();
	(*rewind)(std::span(spu_exec.progs[0].bin.data(), spu_exec.progs[0].bin.size())); // span serialization doesn't remember size which is what we need
	serialize_common(*rewind);

	// TODO: Save and restore decrementer state properly

	spu_log.success("SPU rewind image has been saved in memory. (%d free slots left)", std::count_if(rewind_captures.begin(), rewind_captures.end(), FN(!x.operator bool())));
	return true;
}

bool spu_thread::try_load_debug_capture()
{
	if (cpu_flag::wait - state)
	{
		return false;
	}

	auto rewind = std::move(rewind_captures[(current_rewind_capture_idx - 1) % rewind_captures.size()]);

	if (!rewind)
	{
		return false;
	}

	rewind->set_reading_state();
	(*rewind)(std::span(ls, SPU_LS_SIZE)); // span serialization doesn't remember size which is what we need
	serialize_common(*rewind);
	current_rewind_capture_idx--;

	spu_log.success("Last SPU rewind image has been loaded.");
	return true;
}

void spu_thread::wakeup_delay(u32 div) const
{
	if (g_cfg.core.spu_wakeup_delay_mask & (1u << index))
		thread_ctrl::wait_for_accurate(utils::aligned_div(+g_cfg.core.spu_wakeup_delay, div));
}

spu_function_logger::spu_function_logger(spu_thread& spu, const char* func) noexcept
	: spu(spu)
{
	spu.current_func = func;
	spu.start_time = get_system_time();
}

spu_thread::thread_name_t::operator std::string() const
{
	std::string full_name = fmt::format("%s[0x%07x]", [](spu_type type) -> std::string_view
	{
		switch (type)
		{
		case spu_type::threaded: return "SPU"sv;
		case spu_type::raw: return "RawSPU"sv;
		case spu_type::isolated: return "Iso"sv;
		default: fmt::throw_exception("Unreachable");
		}
	}(_this->get_type()), _this->lv2_id);

	if (const std::string name = *_this->spu_tname.load(); !name.empty())
	{
		fmt::append(full_name, " %s", name);
	}

	return full_name;
}

spu_thread::spu_prio_t spu_thread::priority_t::load() const
{
	if (_this->get_type() != spu_type::threaded || !_this->group->has_scheduler_context)
	{
		spu_thread::spu_prio_t prio{};
		prio.prio = s32{smax};
		return prio;
	}

	return _this->group->prio;
}

s64 spu_channel::pop_wait(cpu_thread& spu, bool pop)
{
	u64 old = data.fetch_op([&](u64& data)
	{
		if (data & bit_count) [[likely]]
		{
			if (pop)
			{
				data = 0;
				return true;
			}

			return false;
		}

		data = (pop ? bit_occupy : 0) | bit_wait;

		if (pop)
		{
			jostling_value.release(bit_occupy);
		}

		return true;
	}).first;

	if (old & bit_count)
	{
		return static_cast<u32>(old);
	}

	for (int i = 0; i < 10; i++)
	{
		busy_wait();

		if (!(data & bit_wait))
		{
			return static_cast<u32>(pop ? jostling_value.exchange(0) : +data);
		}
	}

	lv2_obj::notify_all();

	old = (pop ? bit_occupy : 0) | bit_wait;

	while (true)
	{
		const usz is_le = std::endian::native == std::endian::little ? 1 : 0;
		thread_ctrl::wait_on(utils::bless<atomic_t<u32>>(&data)[is_le], read_from_ptr_unsafe<u32>(reinterpret_cast<char*>(&old), is_le * 4));

		old = data;

		if (!(old & bit_wait))
		{
			return static_cast<u32>(pop ? jostling_value.exchange(0) : +data);
		}

		if (spu.is_stopped())
		{
			// Abort waiting and test if a value has been received
			if (pop)
			{
				if (u64 v = jostling_value.exchange(0); !(v & bit_occupy))
				{
					while (data & bit_wait)
					{
						// Wait until notifying thread finishes operation
						busy_wait(500);
					}

					return static_cast<u32>(v);
				}

				ensure(data.fetch_and(~(bit_wait | bit_occupy)) & bit_wait);
			}
			else
			{
				data.bit_test_reset(off_wait);
			}

			return -1;
		}
	}
}

// Waiting for channel push state availability, actually pushing if specified
bool spu_channel::push_wait(cpu_thread& spu, u32 value, bool push)
{
	u64 state{};
	data.fetch_op([&](u64& data)
	{
		if (data & bit_count) [[unlikely]]
		{
			jostling_value.release(push ? value : static_cast<u32>(data));
			data |= (push ? bit_occupy : 0) | bit_wait;
		}
		else if (push)
		{
			data = bit_count | value;
		}
		else
		{
			state = data;
			return false;
		}

		state = data;
		return true;
	});

	for (int i = 0; i < 10; i++)
	{
		if (!(state & bit_wait))
		{
			return true;
		}

		busy_wait();
		state = data;
	}

	while (true)
	{
		if (!(state & bit_wait))
		{
			return true;
		}

		if (spu.is_stopped())
		{
			return !data.bit_test_reset(off_wait);
		}

		const usz is_le = std::endian::native == std::endian::little ? 1 : 0;
		thread_ctrl::wait_on(utils::bless<atomic_t<u32>>(&data)[is_le], u32(state >> 32));
		state = data;
	}
}

std::pair<u32, u32> spu_channel_4_t::pop_wait(cpu_thread& spu, bool pop_value)
{
	auto old = values.fetch_op([&](sync_var_t& data)
	{
		if (data.count != 0)
		{
			if (!pop_value)
			{
				return;
			}

			data.waiting = 0;
			data.count--;

			data.value0 = data.value1;
			data.value1 = data.value2;
			data.value2 = this->value3;
		}
		else
		{
			data.waiting = (pop_value ? bit_occupy : 0) | bit_wait;
			jostling_value.release(pop_value ? jostling_flag : 0);
		}
	});

	if (old.count)
	{
		return {old.count, old.value0};
	}

	old.waiting = (pop_value ? bit_occupy : 0) | bit_wait;

	for (int i = 0; i < 10; i++)
	{
		busy_wait();

		if (!atomic_storage<u8>::load(values.raw().waiting))
		{
			return {1, static_cast<u32>(pop_value ? jostling_value.exchange(0) : 0)};
		}
	}

	while (true)
	{
		thread_ctrl::wait_on(utils::bless<atomic_t<u32>>(&values)[0], u32(u64(std::bit_cast<u128>(old))));
		old = values;

		if (~old.waiting & bit_wait)
		{
			// Count of 1 because a value has been inserted and popped in the same step.
			return {1, static_cast<u32>(pop_value ? jostling_value.exchange(0) : 0)};
		}

		if (spu.is_stopped())
		{
			if (pop_value)
			{
				// Abort waiting and test if a value has been received
				if (u64 v = jostling_value.exchange(0); !(v & jostling_flag))
				{
					return {1, static_cast<u32>(v)};
				}
			}

			if (~atomic_storage<u8>::exchange(values.raw().waiting, 0) & bit_wait)
			{
				// Count of 1 because a value has been inserted and popped in the same step.
				return {1, static_cast<u32>(pop_value ? jostling_value.exchange(0) : 0)};
			}

			return {};
		}
	}
}

spu_channel_op_state spu_channel_4_t::push(u32 value, bool postpone_notify)
{
	while (true)
	{
		value3.release(value);
		const auto [old, pushed_to_data] = values.fetch_op([&](sync_var_t& data)
		{
			if (data.waiting & bit_occupy)
			{
				return false;
			}

			switch (data.count++)
			{
			case 0: data.value0 = value; break;
			case 1: data.value1 = value; break;
			case 2: data.value2 = value; break;
			default:
			{
				data.count = 4;
				data.value3_inval++; // Ensure the SPU reads the most recent value3 write in try_pop by re-loading
				break;
			}
			}

			return true;
		});

		if (!pushed_to_data)
		{
			// Insert the pending value in special storage for waiting SPUs, leave no time in which the channel has data
			if (!jostling_value.compare_and_swap_test(jostling_flag, value))
			{
				// Other thread has inserted a value through jostling_value, retry
				continue;
			}
		}

		if (old.waiting & bit_wait)
		{
			// Turn off waiting bit manually (must succeed because waiting bit can only be resetted by the thread pushing to jostling_value)
			if (~atomic_storage<u8>::exchange(values.raw().waiting, 0) & bit_wait)
			{
				// Could be fatal or at emulation stopping, to be checked by the caller
				return { old.count, old.count, false, false };
			}

			if (!postpone_notify)
			{
				utils::bless<atomic_t<u32>>(&values)[0].notify_one();
			}
		}

		return { old.count, std::min<u8>(static_cast<u8>(old.count + 1), 4), !!(old.waiting & bit_wait), true };
	}
}

template <>
void fmt_class_string<spu_channel>::format(std::string& out, u64 arg)
{
	const auto& ch = get_object(arg);

	u32 data = 0;

	if (ch.try_read(data))
	{
		fmt::append(out, "0x%08x", data);
	}
	else
	{
		out += "empty";
	}
}

template <>
void fmt_class_string<spu_channel_4_t>::format(std::string& out, u64 arg)
{
	const auto& ch = get_object(arg);

	u32 vals[4]{};
	const uint count = ch.try_read(vals);

	if (count == 0u)
	{
		out += "empty\n\n";
		return;
	}

	fmt::append(out, "data:");

	if (count > 1u)
	{
		out += '\n';
	}
	else
	{
		out += ' ';
	}

	out += "{ ";

	for (u32 i = 0; i < count;)
	{
		fmt::append(out, "0x%x", vals[i]);

		if (++i != count)
		{
			out += ", ";
		}
	}

	out += " }\n";

	if (count <= 1u)
	{
		// Keep the amount of lines consistent
		out += '\n';
	}
}

DECLARE(spu_thread::g_raw_spu_ctr){};
DECLARE(spu_thread::g_raw_spu_id){};
DECLARE(spu_thread::g_spu_work_count){};
DECLARE(spu_thread::g_spu_waiters_by_value){};

// vanillad1 (X527.20) ------------------------------------------------------------------------------------------------
// SP37 (vd1_live.h): Destiny's edge_culling job, its transform + cull function (LS 0x72d8 -> 0x72e8 -> 0x6f20, ~52 % of
// the job's SPU time: re/notes/X527.20/edge_culling.md) run natively (vd1_edge_cull.h). The JIT calls vd1_ec_hook at the
// function's entry and at its one return site, only in a program whose words there are the job's (SPULLVMRecompiler.cpp);
// the host also checks the code and constants it stands for (a hash, taken again when a 16-word fingerprint changes).
//   SP37=1: the host writes every byte the function would (or declines: then the SPU runs it), sets r3 and resumes the
//           SPU at the return address.
//   SP37=2: check: the host computes into a copy of the LS, the SPU runs the function as stock, and at the return site
//           the whole LS (every byte) and r3 are compared with the copy; the first differences are logged.
//   SP37=3 / 4: the same as 1 / 2. They were "the PS3's rule" (backfaces culled in cull modes 2 / 3), but build
//           83e2d805 showed RPCS3 applies it too: the SPU thread rounds toward zero, so the job's FNMS mask trick keeps
//           the backface bit (edge_culling.md). One rule, bit-exact with RPCS3 and the PS3 alike.
//   0: stock (the hook returns at once).
// Every 10 s while SP37 is on: "vanillad1: ec 10s: SP37=<n>: calls <n>, replaced <n>, checked <n>: equal <n>, different
// <n> (r3 <n>, LS bytes <n>), missed <n>; declined: <reason> <n> ...; modes 0/1/2/3 <n>/<n>/<n>/<n>; vertices <n>;
// by cull mode 1/2/3: triangles <n>/<n>/<n>, kept <n>/<n>/<n>, kept without backface <n>/<n>/<n> (backface cut <pct> %);
// host <ms> (<us> a call), stock <ms> (<us> a call, check mode) (<s>)".
// "stock" is the SPU's own time for the function (entry to return, check mode): host / stock is the speed-up.
#include "vd1_edge_cull.h"
#include <chrono>
#include <string>
#include <vector>

namespace
{
	struct vd1_ec_stats_t
	{
		atomic_t<u64> calls{0}, replaced{0}, checked{0}, equal{0}, diff{0}, diff_r3{0}, diff_bytes{0}, missed{0};
		atomic_t<u64> declined[vd1_ec::r_count]{};
		atomic_t<u64> modes[4]{};
		atomic_t<u64> vertices{0};
		atomic_t<u64> triangles[4]{}, kept[4]{}, kept_nobf[4]{}; // by cull mode (1..3)
		atomic_t<u64> host_ns{0}, host_n{0}, stock_ns{0}, stock_n{0};
		atomic_t<u64> last_us{0};
		atomic_t<u32> diff_logged{0};
	};

	vd1_ec_stats_t s_vd1_ec;
	atomic_t<u32> s_vd1_ec_jit_fma{1};

	struct vd1_ec_pending_t
	{
		bool active = false;
		u32 reason = 0;
		u32 sp = 0;
		u32 r3 = 0;
		std::chrono::steady_clock::time_point t0{};
		std::vector<u8> ls;
	};

	thread_local vd1_ec_pending_t t_vd1_ec;

	u64 vd1_ec_ns(std::chrono::steady_clock::duration d)
	{
		return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
	}

	void vd1_ec_log()
	{
		auto& s = s_vd1_ec;
		const u64 now = get_system_time();
		const u64 last = s.last_us.load();

		if (!last)
		{
			s.last_us.compare_and_swap(0, now);
			return;
		}

		if (now - last < 10'000'000 || !s.last_us.compare_and_swap_test(last, now))
		{
			return;
		}

		std::string decl;

		for (u32 i = 1; i < vd1_ec::r_count; i++)
		{
			if (const u64 v = s.declined[i].exchange(0))
			{
				fmt::append(decl, " %s %llu", vd1_ec::reason_name(i), v);
			}
		}

		const u64 calls = s.calls.exchange(0), host_ns = s.host_ns.exchange(0), host_n = s.host_n.exchange(0);
		const u64 stock_ns = s.stock_ns.exchange(0), stock_n = s.stock_n.exchange(0);
		const u64 m0 = s.modes[0].exchange(0), m1 = s.modes[1].exchange(0), m2 = s.modes[2].exchange(0), m3 = s.modes[3].exchange(0);
		u64 tri[4]{}, kp[4]{}, kn[4]{};

		for (u32 i = 1; i < 4; i++)
		{
			tri[i] = s.triangles[i].exchange(0);
			kp[i] = s.kept[i].exchange(0);
			kn[i] = s.kept_nobf[i].exchange(0);
		}

		const u64 kp_all = kp[1] + kp[2] + kp[3], kn_all = kn[1] + kn[2] + kn[3];

		spu_log.warning("vanillad1: ec 10s: SP37=%u: calls %llu, replaced %llu, checked %llu: equal %llu, different %llu (r3 %llu, LS bytes %llu), missed %llu; declined:%s; modes 0/1/2/3 %llu/%llu/%llu/%llu; vertices %llu; by cull mode 1/2/3: triangles %llu/%llu/%llu, kept %llu/%llu/%llu, kept without backface %llu/%llu/%llu (backface cut %.1f %%); host %.2f ms (%.1f us a call), stock %.2f ms (%.1f us a call, check mode) (%.1f s)",
			vd1::live(vd1::lf::SP37), calls, s.replaced.exchange(0), s.checked.exchange(0), s.equal.exchange(0), s.diff.exchange(0), s.diff_r3.exchange(0),
			s.diff_bytes.exchange(0), s.missed.exchange(0), decl.empty() ? " none" : decl.c_str(), m0, m1, m2, m3, s.vertices.exchange(0),
			tri[1], tri[2], tri[3], kp[1], kp[2], kp[3], kn[1], kn[2], kn[3], kn_all ? 100. * (kn_all - kp_all) / kn_all : 0.,
			host_ns / 1e6, host_n ? host_ns / 1e3 / host_n : 0., stock_ns / 1e6, stock_n ? stock_ns / 1e3 / stock_n : 0., (now - last) / 1e6);
	}

	// At the return site in check mode: the SPU's LS and r3 against the host's copy
	void vd1_ec_compare(spu_thread& spu)
	{
		auto& p = t_vd1_ec;
		auto& s = s_vd1_ec;
		const u8* ls = spu._ptr<u8>(0);
		s.checked++;

		const bool r3_ok = spu.gpr[3]._u32[3] == p.r3;
		const bool ls_ok = std::memcmp(ls, p.ls.data(), SPU_LS_SIZE) == 0;

		if (r3_ok && ls_ok)
		{
			s.equal++;
			return;
		}

		s.diff++;

		if (!r3_ok)
		{
			s.diff_r3++;
		}

		u64 bytes = 0;
		u32 quads[4]{};
		u32 nq = 0;

		for (u32 a = 0; a < SPU_LS_SIZE; a += 16)
		{
			if (std::memcmp(ls + a, p.ls.data() + a, 16) == 0)
			{
				continue;
			}

			for (u32 i = 0; i < 16; i++)
			{
				bytes += ls[a + i] != p.ls[a + i];
			}

			if (nq < 4)
			{
				quads[nq++] = a;
			}
		}

		s.diff_bytes += bytes;

		if (s.diff_logged++ < 16)
		{
			std::string text;

			for (u32 i = 0; i < nq; i++)
			{
				fmt::append(text, " [0x%05x spu ", quads[i]);

				for (u32 j = 0; j < 16; j++)
				{
					fmt::append(text, "%02x", static_cast<u32>(ls[quads[i] + j]));
				}

				text += " host ";

				for (u32 j = 0; j < 16; j++)
				{
					fmt::append(text, "%02x", static_cast<u32>(p.ls[quads[i] + j]));
				}

				text += ']';
			}

			spu_log.error("vanillad1: ec check: r3 spu %u host %u, %llu LS bytes differ (sp 0x%05x):%s", spu.gpr[3]._u32[3], p.r3, bytes, p.sp, text);
		}
	}
}

void vd1_ec_set_jit_fma(bool on)
{
	s_vd1_ec_jit_fma = on ? 1 : 0;
}

bool vd1_ec_hook(spu_thread& spu, u32 pc)
{
	auto& p = t_vd1_ec;
	auto& s = s_vd1_ec;

	if (pc == vd1_ec::return_pc)
	{
		if (!p.active)
		{
			return false;
		}

		p.active = false;

		if (spu.gpr[1]._u32[3] != p.sp)
		{
			s.missed++;
			return false;
		}

		s.stock_ns += vd1_ec_ns(std::chrono::steady_clock::now() - p.t0);
		s.stock_n++;

		if (p.reason == vd1_ec::done)
		{
			vd1_ec_compare(spu);
		}

		return false;
	}

	if (pc != vd1_ec::entry_pc)
	{
		return false;
	}

	if (p.active)
	{
		p.active = false;
		s.missed++;
	}

	const u32 sw = vd1::live(vd1::lf::SP37);

	if (!sw)
	{
		return false;
	}

	vd1_ec_log();
	s.calls++;

	vd1_ec::input in{};
	in.ctx = spu.gpr[3]._u32[3];
	in.mode = spu.gpr[4]._u32[3];
	in.base = spu.gpr[5]._u32[3];
	in.sp = spu.gpr[1]._u32[3];

	// a register quad as stqd stores it (the preferred word first, big-endian)
	const auto quad = [&](u32 r, u8* dst)
	{
		for (u32 i = 0; i < 16; i++)
		{
			dst[i] = spu.gpr[r]._u8[15 - i];
		}
	};

	quad(0, in.r0);
	quad(1, in.r1);
	quad(4, in.r4);
	quad(126, in.r126);

	for (u32 i = 0; i < 14; i++)
	{
		quad(80 + i, in.r80[i]);
	}

	if (in.mode < 4)
	{
		s.modes[in.mode]++;
	}

	static const bool s_cpu_ok = utils::has_sse41();
	const bool use_fma = s_vd1_ec_jit_fma != 0;
	vd1_ec::result res{};

	// the counts of a call the host computed: kept, and kept without the backface term, by cull mode
	const auto count = [&]()
	{
		s.vertices += res.vertices;

		if (res.mode >= 1 && res.mode <= 3)
		{
			s.triangles[res.mode] += res.triangles;
			s.kept[res.mode] += res.kept;
			s.kept_nobf[res.mode] += res.kept_nobf;
		}
	};

	// 2 and 4: check; any other non-zero value: replace (3 = 1, 4 = 2: one rule since build 83e2d805's reading)
	if (sw == 2 || sw == 4)
	{
		p.ls.resize(SPU_LS_SIZE);
		std::memcpy(p.ls.data(), spu._ptr<u8>(0), SPU_LS_SIZE);
		const auto t0 = std::chrono::steady_clock::now();
		const u32 r = vd1_ec::run(p.ls.data(), in, res, use_fma, s_cpu_ok);
		s.host_ns += vd1_ec_ns(std::chrono::steady_clock::now() - t0);
		s.host_n++;

		if (r != vd1_ec::done)
		{
			s.declined[r]++;
		}
		else
		{
			count();
		}

		p.active = true;
		p.reason = r;
		p.sp = in.sp;
		p.r3 = res.r3;
		p.t0 = std::chrono::steady_clock::now();
		return false;
	}

	const auto t0 = std::chrono::steady_clock::now();
	const u32 r = vd1_ec::run(spu._ptr<u8>(0), in, res, use_fma, s_cpu_ok);
	s.host_ns += vd1_ec_ns(std::chrono::steady_clock::now() - t0);
	s.host_n++;

	if (r != vd1_ec::done)
	{
		s.declined[r]++;
		return false;
	}

	s.replaced++;
	count();

	// r3 = 3 x kept in all four words (the SPU's `ori r3, r80, 0` of a splat); the volatile registers it leaves
	// otherwise are dead at the return (the SPU ABI)
	for (u32 i = 0; i < 4; i++)
	{
		spu.gpr[3]._u32[i] = res.r3;
	}

	spu.pc = spu.gpr[0]._u32[3] & 0x3fffc;
	return true;
}
