#pragma once
// vanillad1 (X550 R2): Destiny's sdsm SPU job (spu_sdsm_job, docs/findings/spu_sdsm.md) as native code on host threads:
// the third form of the job, beside the SPUs' and the card's (VKGSRender.cpp "sdsm on the GPU", VD1GpuSdsm.glsl). Live
// switch SP87 (1 use, 2 check against the SPUs), SP88 = helper threads; the hooks and every guest-memory rule are in
// VKGSRender.cpp ("the shadow job in native code"). This file has no RPCS3 dependencies: the maths takes plain pointers,
// so re/notes/X550/r2/nsdsm_test.cpp compiles it alone against re/notes/perf_2026-11-01/deep_re/sdsm_oracle.py.
//
// What a tile (32 x 24 pixels, as the job's own) does, in the job's order of results:
//   the linear depth, in place over the raw word, the stencil byte kept                       (LS 0x06810)
//   half_a = the 2x2 minimum raw word, half_b = two truncated f16 of the linear max and min     (LS 0x068d8)
//   quarter = the 2x2 minimum of half_a                                                        (LS 0x06aa0)
//   per cascade the light-space box of the half-res pixels inside its depth range              (LS 0x06b88)
// The finaliser is the card's (vd1_sdsm_final.h).
//
// Arithmetic: IEEE single precision as RPCS3 runs the SPU code under accurate settings and as the card's shader does:
// a fused multiply-add where the SPU has one, a correctly rounded 1 / x for frest + fi. Every multiply that feeds an
// add is an explicit fma or an explicit separate statement whose product cannot be fused (see frame_setup), and the
// functions pin contraction off, so the compiler's -ffp-contract setting changes no word. The AVX2 + FMA tile and the
// scalar tile give the same words (fmadd, div and mul are correctly rounded in both); the caller picks at run time.
// The boxes are reduced on order-preserving integers, as the shader's atomicMin / atomicMax: the same words as the
// card's pass for every input (-0 below +0; a NaN is an ordinary large or small value).
#include "vd1_sdsm_final.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define VD1_NSDSM_X64 1
#include <immintrin.h>
#else
#define VD1_NSDSM_X64 0
#endif

// Contraction off inside a function body (clang: block scope). GCC has no block form: the region below is wrapped in
// push_options instead. MSVC does not contract under /fp:precise.
#if defined(__clang__)
#define VD1_NSDSM_NO_CONTRACT _Pragma("clang fp contract(off)")
#else
#define VD1_NSDSM_NO_CONTRACT
#endif
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

#if VD1_NSDSM_X64 && (defined(__clang__) || defined(__GNUC__))
#define VD1_NSDSM_AVX2 __attribute__((target("avx2,fma")))
#else
#define VD1_NSDSM_AVX2
#endif

namespace vd1_nsdsm
{
	constexpr uint32_t max_w = 2048, max_h = 1248;   // the card's path's limits (VKGSRender::vd1_sdsm_label)
	constexpr uint32_t max_helpers = 4;

	// One frame's constants and surfaces. The two tables hold the pixel ray per half-res column and row (the bounds
	// kernel's x and y terms): they depend only on the size and four words of P, so they are rebuilt only when those change.
	struct frame_t
	{
		uint32_t w = 0, h = 0, hw = 0, hh = 0, qw = 0, ncol = 0, nrow = 0, tiles = 0;
		float a = 0, b = 0;                 // linear depth = 1 / fma(z, a, b)
		float sc[3]{}, off[3]{};            // cascade i takes a pixel when |fma(d, sc, off)| <= 1
		float up[3][4]{}, vp[3][4]{};       // the cascades' u and v planes

		const uint8_t* src = nullptr;       // the depth words, guest order, w x h
		uint8_t* lin = nullptr;             // out: the linear depth, guest order, w x h (may be src: in place)
		uint8_t* ha = nullptr;              // out: half_a, guest order, (w/2) x (h/2)
		uint8_t* hb = nullptr;              // out: half_b
		uint8_t* q = nullptr;               // out: quarter, (w/4) x (h/4)

		uint32_t key[6]{};                  // w, h and P's 0x30, 0x60, 0x44, 0x64 the tables were built from
		bool key_valid = false;
		alignas(32) float rx[max_w / 2]{};  // per half-res column: fma(ndc x, M_A[0][0], M_A[3][0])
		alignas(32) float ry[max_h / 2]{};  // per half-res row:    fma(ndc y, M_A[1][1], M_A[3][1])
	};

	inline bool size_ok(uint32_t w, uint32_t h)
	{
		return w && h && !(w % 32) && !(h % 24) && w <= max_w && h <= max_h;
	}

	// P: the slot's 0x2b0-B parameter block as in guest memory. The surfaces' pointers are the caller's.
	inline void frame_setup(frame_t& f, const uint8_t* P, uint32_t w, uint32_t h)
	{
		VD1_NSDSM_NO_CONTRACT
		using vd1_sdsm::be32;
		using vd1_sdsm::bf;

		f.w = w;
		f.h = h;
		f.hw = w / 2;
		f.hh = h / 2;
		f.qw = w / 4;
		f.ncol = w / 32;
		f.nrow = h / 24;
		f.tiles = f.ncol * f.nrow;
		f.a = bf(be32(P + 0x284)) * bf(0x07000000u);   // * 2^-113
		f.b = bf(be32(P + 0x280));
		for (uint32_t i = 0; i < 3; i++)
		{
			f.sc[i] = bf(be32(P + 0x210 + 4 * i));
			f.off[i] = bf(be32(P + 0x21c + 4 * i));
			for (uint32_t k = 0; k < 4; k++)
			{
				f.up[i][k] = bf(be32(P + 0xc0 + 16 * i + 4 * k));
				f.vp[i][k] = bf(be32(P + 0xf0 + 16 * i + 4 * k));
			}
		}

		const uint32_t key[6] = { w, h, be32(P + 0x30), be32(P + 0x60), be32(P + 0x44), be32(P + 0x64) };
		if (f.key_valid && !std::memcmp(key, f.key, sizeof(key)))
		{
			return;
		}
		std::memcpy(f.key, key, sizeof(key));
		f.key_valid = true;

		// LS 0x06b88's pixel centres, as the oracle and the shader build them: the tile's origin by a division with one Newton
		// step, then the lane's offset. k * inv_hw goes through fma(k, inv_hw, 0): one rounding, and nothing a compiler could
		// fuse into the add after it.
		const float fhw = static_cast<float>(f.hw), fhh = static_cast<float>(f.hh);
		const float inv_hw = 1.0f / fhw, inv_hh = 1.0f / fhh;
		const float inv_w = inv_hw * 0.5f, inv_h = inv_hh * 0.5f;
		const float m00 = bf(key[2]), m30 = bf(key[3]), m11 = bf(key[4]), m31 = bf(key[5]);

		for (uint32_t c = 0; c < f.ncol; c++)
		{
			const float col = static_cast<float>(c * 16);
			const float tx0 = col * inv_hw;
			const float tx = std::fma(std::fma(-tx0, fhw, col), inv_hw, tx0);
			const float txw = tx + inv_w;
			for (uint32_t lx = 0; lx < 16; lx++)
			{
				const float kw = std::fma(static_cast<float>(lx & 3), inv_hw, 0.0f);
				const float xbase = txw + kw;
				const float xu = std::fma(static_cast<float>(lx & ~3u), inv_hw, xbase);
				const float xn = std::fma(2.0f, xu, -1.0f);
				f.rx[c * 16 + lx] = std::fma(xn, m00, m30);
			}
		}
		for (uint32_t r = 0; r < f.nrow; r++)
		{
			const float row = static_cast<float>(r * 12);
			const float ty0 = row * inv_hh;
			const float ty = std::fma(std::fma(-ty0, fhh, row), inv_hh, ty0);
			const float tyh = ty + inv_h;
			for (uint32_t i = 0; i < 12; i++)
			{
				const float yu = std::fma(static_cast<float>(i), inv_hh, tyh);
				const float y2 = 2.0f * yu;   // exact
				const float yn = 1.0f - y2;
				f.ry[r * 12 + i] = std::fma(yn, m11, m31);
			}
		}
	}

	// ---- the scalar tile -------------------------------------------------------------------------------------------------

	// LS 0x06810: 1 / (as_f32((raw >> 1) & ~0x7f) * a + b)
	inline float lin_depth(uint32_t raw, float a, float b)
	{
		const float v = vd1_sdsm::bf((raw >> 1) & 0xffffff80u);
		const float den = std::fma(v, a, b);
		return 1.0f / den;
	}

	// LS 0x069b4-0x06a80: IEEE half, truncated, by integer ops; 0 below 2^-15, 0x7bff from 65536 up
	inline uint32_t code16(float x)
	{
		const uint32_t bits = vd1_sdsm::fb(x);
		const uint32_t hix = bits >> 16;
		const uint32_t hi = ((bits - 0x38000000u) >> 16) & 0xffffu;
		const uint32_t rot = ((hi << 3) | (hi >> 13)) & 0xffffu;
		const uint32_t c = hix < 0x4780u ? rot : 0x7bffu;
		return hix < 0x3800u ? 0u : c;
	}

	// order-preserving float <-> u32 (the shader's f2o)
	inline uint32_t f2o(float f)
	{
		const uint32_t u = vd1_sdsm::fb(f);
		return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
	}
	inline float o2f(uint32_t o)
	{
		return vd1_sdsm::bf((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o);
	}

	// A box accumulator: 12 ordered words, cascade i at 4i: min u, min v, max u, max v. The identities: min lanes all ones,
	// max lanes zero.
	inline void box_init(uint32_t acc[12])
	{
		for (uint32_t i = 0; i < 12; i++)
		{
			acc[i] = ((i & 3) < 2) ? 0xffffffffu : 0u;
		}
	}
	inline void box_merge(uint32_t into[12], const uint32_t from[12])
	{
		for (uint32_t i = 0; i < 12; i++)
		{
			into[i] = ((i & 3) < 2) ? (from[i] < into[i] ? from[i] : into[i]) : (from[i] > into[i] ? from[i] : into[i]);
		}
	}
	// The job's reduce block: the merged boxes against its start (2, 2, -2, -2)
	inline void box_bounds(const uint32_t acc[12], float bounds[3][4])
	{
		uint32_t start[12];
		for (uint32_t i = 0; i < 12; i++)
		{
			start[i] = f2o(((i & 3) < 2) ? 2.0f : -2.0f);
		}
		box_merge(start, acc);
		for (uint32_t i = 0; i < 12; i++)
		{
			bounds[i / 4][i % 4] = o2f(start[i]);
		}
	}

	inline void tile_scalar(const frame_t& f, uint32_t col, uint32_t row, uint32_t acc[12])
	{
		VD1_NSDSM_NO_CONTRACT
		using vd1_sdsm::be32;
		using vd1_sdsm::put_be32;
		using vd1_sdsm::fb;

		const float a = f.a, b = f.b;
		uint32_t prev[16]{};

		for (uint32_t ly = 0; ly < 12; ly++)
		{
			const uint32_t hy = row * 12 + ly;
			const size_t o0 = (static_cast<size_t>(hy) * 2 * f.w + col * 32) * 4, o1 = o0 + static_cast<size_t>(f.w) * 4;

			// Both rows read before either is written: the linear depth may go in place
			uint32_t r0[32], r1[32];
			for (uint32_t x = 0; x < 32; x++)
			{
				r0[x] = be32(f.src + o0 + x * 4);
				r1[x] = be32(f.src + o1 + x * 4);
			}
			for (uint32_t x = 0; x < 32; x++)
			{
				put_be32(f.lin + o0 + x * 4, (fb(lin_depth(r0[x], a, b)) & 0xffffff00u) | (r0[x] & 0xffu));
				put_be32(f.lin + o1 + x * 4, (fb(lin_depth(r1[x], a, b)) & 0xffffff00u) | (r1[x] & 0xffu));
			}

			uint32_t mnv[16];
			const size_t ho = (static_cast<size_t>(hy) * f.hw + col * 16) * 4;
			const float ry = f.ry[hy];
			for (uint32_t lx = 0; lx < 16; lx++)
			{
				const uint32_t p0 = r0[2 * lx], p1 = r0[2 * lx + 1], p2 = r1[2 * lx], p3 = r1[2 * lx + 1];
				const uint32_t mn01 = p0 < p1 ? p0 : p1, mn23 = p2 < p3 ? p2 : p3, mn = mn01 < mn23 ? mn01 : mn23;
				const uint32_t mx01 = p0 > p1 ? p0 : p1, mx23 = p2 > p3 ? p2 : p3, mx = mx01 > mx23 ? mx01 : mx23;
				const float d = lin_depth(mn, a, b);
				const float dmx = lin_depth(mx, a, b);
				put_be32(f.ha + ho + lx * 4, mn);
				put_be32(f.hb + ho + lx * 4, (code16(dmx) << 16) | code16(d));
				mnv[lx] = mn;

				const float vx = f.rx[col * 16 + lx] * d;
				const float vy = ry * d;
				const float vz = -d;
				for (uint32_t c = 0; c < 3; c++)
				{
					const float t = std::fma(d, f.sc[c], f.off[c]);
					if (std::fabs(t) > 1.0f)
					{
						continue;
					}
					const float u = std::fma(vx, f.up[c][0], std::fma(vy, f.up[c][1], std::fma(vz, f.up[c][2], f.up[c][3])));
					const float v = std::fma(vx, f.vp[c][0], std::fma(vy, f.vp[c][1], std::fma(vz, f.vp[c][2], f.vp[c][3])));
					const uint32_t ou = f2o(u), ov = f2o(v);
					if (ou < acc[4 * c + 0]) acc[4 * c + 0] = ou;
					if (ov < acc[4 * c + 1]) acc[4 * c + 1] = ov;
					if (ou > acc[4 * c + 2]) acc[4 * c + 2] = ou;
					if (ov > acc[4 * c + 3]) acc[4 * c + 3] = ov;
				}
			}

			if (ly & 1)
			{
				const size_t qo = (static_cast<size_t>(row * 6 + ly / 2) * f.qw + col * 8) * 4;
				for (uint32_t qx = 0; qx < 8; qx++)
				{
					const uint32_t m0 = prev[2 * qx] < prev[2 * qx + 1] ? prev[2 * qx] : prev[2 * qx + 1];
					const uint32_t m1 = mnv[2 * qx] < mnv[2 * qx + 1] ? mnv[2 * qx] : mnv[2 * qx + 1];
					put_be32(f.q + qo + qx * 4, m0 < m1 ? m0 : m1);
				}
			}
			else
			{
				std::memcpy(prev, mnv, sizeof(prev));
			}
		}
	}

	// ---- the AVX2 + FMA tile (Zen 2 and up; the same words as the scalar tile) -------------------------------------------
#if VD1_NSDSM_X64
	VD1_NSDSM_AVX2 inline __m256i v_bswap(__m256i v)
	{
		const __m256i m = _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
		return _mm256_shuffle_epi8(v, m);
	}
	VD1_NSDSM_AVX2 inline __m256 v_lin(__m256i raw, __m256 a, __m256 b)
	{
		const __m256 v = _mm256_castsi256_ps(_mm256_and_si256(_mm256_srli_epi32(raw, 1), _mm256_set1_epi32(static_cast<int>(0xffffff80u))));
		return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_fmadd_ps(v, a, b));
	}
	// the in-place word: the linear depth's upper 24 bits, the raw word's stencil byte, guest order
	VD1_NSDSM_AVX2 inline __m256i v_lin_word(__m256i raw, __m256 a, __m256 b)
	{
		const __m256i l = _mm256_and_si256(_mm256_castps_si256(v_lin(raw, a, b)), _mm256_set1_epi32(static_cast<int>(0xffffff00u)));
		return v_bswap(_mm256_or_si256(l, _mm256_and_si256(raw, _mm256_set1_epi32(0xff))));
	}
	VD1_NSDSM_AVX2 inline __m256i v_code16(__m256 x)
	{
		const __m256i bits = _mm256_castps_si256(x);
		const __m256i hix = _mm256_srli_epi32(bits, 16);
		const __m256i hi = _mm256_srli_epi32(_mm256_sub_epi32(bits, _mm256_set1_epi32(0x38000000)), 16);
		const __m256i rot = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(hi, 3), _mm256_srli_epi32(hi, 13)), _mm256_set1_epi32(0xffff));
		// hix is at most 0xffff: the signed compares are the unsigned ones
		const __m256i c = _mm256_blendv_epi8(rot, _mm256_set1_epi32(0x7bff), _mm256_cmpgt_epi32(hix, _mm256_set1_epi32(0x477f)));
		return _mm256_andnot_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(0x3800), hix), c);
	}
	// 16 words in (x: columns 0-7, y: columns 8-15) -> the 8 minima / maxima of the adjacent pairs
	VD1_NSDSM_AVX2 inline __m256i v_pair_min(__m256i x, __m256i y)
	{
		const __m256i idx = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
		const __m256i px = _mm256_permutevar8x32_epi32(_mm256_min_epu32(x, _mm256_shuffle_epi32(x, 0xb1)), idx);
		const __m256i py = _mm256_permutevar8x32_epi32(_mm256_min_epu32(y, _mm256_shuffle_epi32(y, 0xb1)), idx);
		return _mm256_blend_epi32(px, py, 0xf0);
	}
	VD1_NSDSM_AVX2 inline __m256i v_pair_max(__m256i x, __m256i y)
	{
		const __m256i idx = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
		const __m256i px = _mm256_permutevar8x32_epi32(_mm256_max_epu32(x, _mm256_shuffle_epi32(x, 0xb1)), idx);
		const __m256i py = _mm256_permutevar8x32_epi32(_mm256_max_epu32(y, _mm256_shuffle_epi32(y, 0xb1)), idx);
		return _mm256_blend_epi32(px, py, 0xf0);
	}
	VD1_NSDSM_AVX2 inline __m256i v_f2o(__m256 f)
	{
		const __m256i u = _mm256_castps_si256(f);
		return _mm256_xor_si256(u, _mm256_or_si256(_mm256_srai_epi32(u, 31), _mm256_set1_epi32(static_cast<int>(0x80000000u))));
	}
	VD1_NSDSM_AVX2 inline uint32_t v_hmin(__m256i v)
	{
		__m128i m = _mm_min_epu32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
		m = _mm_min_epu32(m, _mm_shuffle_epi32(m, 0x4e));
		m = _mm_min_epu32(m, _mm_shuffle_epi32(m, 0xb1));
		return static_cast<uint32_t>(_mm_cvtsi128_si32(m));
	}
	VD1_NSDSM_AVX2 inline uint32_t v_hmax(__m256i v)
	{
		__m128i m = _mm_max_epu32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
		m = _mm_max_epu32(m, _mm_shuffle_epi32(m, 0x4e));
		m = _mm_max_epu32(m, _mm_shuffle_epi32(m, 0xb1));
		return static_cast<uint32_t>(_mm_cvtsi128_si32(m));
	}

	VD1_NSDSM_AVX2 inline void tile_avx2(const frame_t& f, uint32_t col, uint32_t row, uint32_t acc[12])
	{
		VD1_NSDSM_NO_CONTRACT
		const __m256 va = _mm256_set1_ps(f.a), vb = _mm256_set1_ps(f.b);
		const __m256 one = _mm256_set1_ps(1.0f), sign = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));

		// per cascade c: [2c] u, [2c + 1] v
		__m256i amin[6], amax[6];
		for (uint32_t i = 0; i < 6; i++)
		{
			amin[i] = _mm256_set1_epi32(-1);
			amax[i] = _mm256_setzero_si256();
		}
		__m256 sc[3], off[3], up[3][4], vp[3][4];
		for (uint32_t c = 0; c < 3; c++)
		{
			sc[c] = _mm256_set1_ps(f.sc[c]);
			off[c] = _mm256_set1_ps(f.off[c]);
			for (uint32_t k = 0; k < 4; k++)
			{
				up[c][k] = _mm256_set1_ps(f.up[c][k]);
				vp[c][k] = _mm256_set1_ps(f.vp[c][k]);
			}
		}

		__m256i prev[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() };

		for (uint32_t ly = 0; ly < 12; ly++)
		{
			const uint32_t hy = row * 12 + ly;
			const size_t o0 = (static_cast<size_t>(hy) * 2 * f.w + col * 32) * 4, o1 = o0 + static_cast<size_t>(f.w) * 4;

			// Both rows read before either is written: the linear depth may go in place
			__m256i r0[4], r1[4];
			for (uint32_t i = 0; i < 4; i++)
			{
				r0[i] = v_bswap(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(f.src + o0 + i * 32)));
				r1[i] = v_bswap(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(f.src + o1 + i * 32)));
			}
			for (uint32_t i = 0; i < 4; i++)
			{
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(f.lin + o0 + i * 32), v_lin_word(r0[i], va, vb));
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(f.lin + o1 + i * 32), v_lin_word(r1[i], va, vb));
			}

			const size_t ho = (static_cast<size_t>(hy) * f.hw + col * 16) * 4;
			const __m256 ryv = _mm256_set1_ps(f.ry[hy]);
			__m256i mn[2];

			for (uint32_t j = 0; j < 2; j++)
			{
				// the 2x2 minimum and maximum of the raw words (unsigned), 8 half-res pixels
				const __m256i lo_x = _mm256_min_epu32(r0[2 * j], r1[2 * j]), lo_y = _mm256_min_epu32(r0[2 * j + 1], r1[2 * j + 1]);
				const __m256i hi_x = _mm256_max_epu32(r0[2 * j], r1[2 * j]), hi_y = _mm256_max_epu32(r0[2 * j + 1], r1[2 * j + 1]);
				mn[j] = v_pair_min(lo_x, lo_y);
				const __m256i mx = v_pair_max(hi_x, hi_y);
				const __m256 d = v_lin(mn[j], va, vb);
				const __m256 dmx = v_lin(mx, va, vb);
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(f.ha + ho + j * 32), v_bswap(mn[j]));
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(f.hb + ho + j * 32),
					v_bswap(_mm256_or_si256(_mm256_slli_epi32(v_code16(dmx), 16), v_code16(d))));

				// LS 0x06b88: the boxes over the half-res linear minimum d
				const __m256 vx = _mm256_mul_ps(_mm256_loadu_ps(f.rx + col * 16 + j * 8), d);
				const __m256 vy = _mm256_mul_ps(ryv, d);
				const __m256 vz = _mm256_xor_ps(d, sign);
				for (uint32_t c = 0; c < 3; c++)
				{
					const __m256 t = _mm256_fmadd_ps(d, sc[c], off[c]);
					// out = |t| > 1 (false for a NaN, as the shader's test)
					const __m256i out = _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(sign, t), one, _CMP_GT_OQ));
					const __m256 u = _mm256_fmadd_ps(vx, up[c][0], _mm256_fmadd_ps(vy, up[c][1], _mm256_fmadd_ps(vz, up[c][2], up[c][3])));
					const __m256 v = _mm256_fmadd_ps(vx, vp[c][0], _mm256_fmadd_ps(vy, vp[c][1], _mm256_fmadd_ps(vz, vp[c][2], vp[c][3])));
					const __m256i ou = v_f2o(u), ov = v_f2o(v);
					amin[2 * c + 0] = _mm256_min_epu32(amin[2 * c + 0], _mm256_or_si256(ou, out));
					amin[2 * c + 1] = _mm256_min_epu32(amin[2 * c + 1], _mm256_or_si256(ov, out));
					amax[2 * c + 0] = _mm256_max_epu32(amax[2 * c + 0], _mm256_andnot_si256(out, ou));
					amax[2 * c + 1] = _mm256_max_epu32(amax[2 * c + 1], _mm256_andnot_si256(out, ov));
				}
			}

			if (ly & 1)
			{
				// LS 0x06aa0: quarter = the 2x2 minimum of half_a
				const size_t qo = (static_cast<size_t>(row * 6 + ly / 2) * f.qw + col * 8) * 4;
				const __m256i qv = v_pair_min(_mm256_min_epu32(prev[0], mn[0]), _mm256_min_epu32(prev[1], mn[1]));
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(f.q + qo), v_bswap(qv));
			}
			else
			{
				prev[0] = mn[0];
				prev[1] = mn[1];
			}
		}

		for (uint32_t c = 0; c < 3; c++)
		{
			const uint32_t mu = v_hmin(amin[2 * c + 0]), mv = v_hmin(amin[2 * c + 1]);
			const uint32_t xu = v_hmax(amax[2 * c + 0]), xv = v_hmax(amax[2 * c + 1]);
			if (mu < acc[4 * c + 0]) acc[4 * c + 0] = mu;
			if (mv < acc[4 * c + 1]) acc[4 * c + 1] = mv;
			if (xu > acc[4 * c + 2]) acc[4 * c + 2] = xu;
			if (xv > acc[4 * c + 3]) acc[4 * c + 3] = xv;
		}
	}
#endif

	using tile_fn = void (*)(const frame_t&, uint32_t col, uint32_t row, uint32_t acc[12]);

	// avx2_fma: the host has both (the caller's CPU test). Without them the scalar tile runs: the same words, slowly.
	inline tile_fn pick_tile(bool avx2_fma)
	{
#if VD1_NSDSM_X64
		if (avx2_fma)
		{
			return &tile_avx2;
		}
#endif
		static_cast<void>(avx2_fma);
		return &tile_scalar;
	}

	// The maths runs under the default control word (round to nearest, no flush-to-zero, no denormals-are-zero) on every
	// thread that takes a tile, whatever that thread's own setting: the words do not depend on who computed them.
	struct fp_scope
	{
#if VD1_NSDSM_X64
		unsigned saved;
		fp_scope() : saved(_mm_getcsr()) { _mm_setcsr(0x1f80u); }
		~fp_scope() { _mm_setcsr(saved); }
#endif
		fp_scope(const fp_scope&) = delete;
		fp_scope& operator=(const fp_scope&) = delete;
#if !VD1_NSDSM_X64
		fp_scope() = default;
#endif
	};

	inline void cpu_pause()
	{
#if VD1_NSDSM_X64
		_mm_pause();
#else
		std::this_thread::yield();
#endif
	}

	// ---- the tile pool ---------------------------------------------------------------------------------------------------
	// One owner (the graphics thread) and up to max_helpers helper threads. A frame is published as tiles claimed by an
	// atomic counter; the owner's finish() takes tiles itself until none are left, then spins (never sleeps) until the
	// helpers' last claimed tiles are merged. Rules that keep it race-free:
	// - frame is written only by the owner, between begin() and publish(): begin() closes the pool (open = 0) and waits
	//   until no helper is inside a frame (busy = 0); a helper announces itself (busy++) before it looks at open, so one of
	//   the two always sees the other (both sequentially consistent).
	// - a tile is claimed once (next.fetch_add), so a tile's words have one writer: the linear depth can go in place.
	// - a thread's box is merged under box_lock before its tiles count as done; finish() returns only when done == tiles.
	// A helper that wakes late finds the frame closed, or the next frame fully published, and either is safe.
	struct pool_t
	{
		frame_t frame;
		tile_fn fn = &tile_scalar;
		void (*on_helper_start)(uint32_t index) = nullptr;   // names the thread (the host's own call); set before the first publish

		// A frame's side task (the host's: SP87=4 and 5, a flush that must not run on the owner's thread). Helper 0 runs it
		// once, after its tiles and outside "busy", so the owner waits for it neither in finish() nor in the next begin().
		// It may use the argument only, never the frame.
		void (*after_task)(void* ctx, uint32_t arg) = nullptr;
		void* after_ctx = nullptr;
		uint32_t after_arg = 0;
		std::atomic<uint32_t> after{0};
		std::atomic<uint32_t> after_wait_owner{0}; // SP87=6: the task holds back until the owner says its frame's end is written
		std::atomic<uint32_t> owner_done{0};       // set by the owner (the host) at that end; cleared by publish_with_task

		std::atomic<uint32_t> next{0};       // the next tile to claim
		std::atomic<uint32_t> done{0};       // tiles finished, their boxes merged
		std::atomic<uint32_t> open{0};       // 1 while the frame takes claims
		std::atomic<uint32_t> busy{0};       // helpers inside a frame
		std::atomic<uint32_t> gen{0};        // the helpers' wake word: bumped per published frame
		std::atomic<uint32_t> want{0};       // helpers asked to take part in this frame
		std::atomic<bool> stop{false};
		std::atomic<uint32_t> tiles_owner{0}, tiles_helper{0};   // counted for the log; the reader exchanges them to 0

		std::mutex box_lock;
		uint32_t box[12]{};

		std::vector<std::thread> threads;

		pool_t() = default;
		pool_t(const pool_t&) = delete;
		pool_t& operator=(const pool_t&) = delete;

		~pool_t()
		{
			stop.store(true);
			gen.fetch_add(1);
			gen.notify_all();
			for (auto& t : threads)
			{
				if (t.joinable())
				{
					t.join();
				}
			}
		}

		// Claims tiles until none are left; returns how many this thread did
		uint32_t run()
		{
			const fp_scope fp;
			uint32_t acc[12];
			box_init(acc);
			const uint32_t total = frame.tiles, ncol = frame.ncol;
			uint32_t n = 0;
			for (;;)
			{
				const uint32_t t = next.fetch_add(1, std::memory_order_relaxed);
				if (t >= total || stop.load(std::memory_order_relaxed))   // stop: the pool is being destroyed, nobody waits for the frame
				{
					break;
				}
				fn(frame, t % ncol, t / ncol, acc);
				n++;
			}
			if (n)
			{
				{
					std::lock_guard lock(box_lock);
					box_merge(box, acc);
				}
				done.fetch_add(n);
			}
			return n;
		}

		void helper_main(uint32_t index)
		{
			if (on_helper_start)
			{
				on_helper_start(index);
			}
			uint32_t seen = gen.load();
			for (;;)
			{
				// stop is tested after seen is read and before every wait: the destructor sets stop, then bumps gen, so a
				// thread that read the bumped value sees stop here, and one that read the old value is woken by the bump
				if (stop.load())
				{
					return;
				}
				gen.wait(seen);
				const uint32_t g = gen.load();
				if (g == seen)
				{
					continue;
				}
				seen = g;
				if (index >= want.load())
				{
					continue;
				}
				busy.fetch_add(1);
				if (open.load())
				{
					tiles_helper.fetch_add(run(), std::memory_order_relaxed);
				}
				busy.fetch_sub(1);

				if (index == 0 && after_task && after.exchange(0))
				{
					after_task(after_ctx, after_arg);
				}
			}
		}

		// Owner: closes the pool and returns the frame to fill. The previous frame must be finished or abandoned by the
		// owner (an abandoned frame's claimed tiles are still completed by whoever claimed them before this returns).
		frame_t& begin()
		{
			open.store(0);
			next.store(frame.tiles);   // an abandoned frame hands out no further tile (a finished one has none left)
			while (busy.load())
			{
				cpu_pause();
			}
			return frame;
		}

		// Owner: after begin() and the frame's fill. helpers = how many helper threads take part (0 = the owner alone, at
		// finish()); threads are started on first need and then sleep on the wake word between frames.
		void publish(uint32_t helpers)
		{
			if (helpers > max_helpers)
			{
				helpers = max_helpers;
			}
			next.store(0);
			done.store(0);
			box_init(box);
			while (threads.size() < helpers)
			{
				const uint32_t index = static_cast<uint32_t>(threads.size());
				threads.emplace_back([this, index]() { helper_main(index); });
			}
			want.store(helpers);
			open.store(1);
			if (helpers)
			{
				gen.fetch_add(1);
				gen.notify_all();
			}
		}

		// Owner: publish() with the side task asked of helper 0 (helpers >= 1, or nobody would run it)
		void publish_with_task(uint32_t helpers, uint32_t arg, bool wait_owner = false)
		{
			if (helpers)
			{
				after_arg = arg;
				owner_done.store(0);
				after_wait_owner.store(wait_owner ? 1 : 0);
				after.store(1);
			}
			publish(helpers);
		}

		bool complete() const
		{
			return done.load() == frame.tiles;
		}

		// Owner: the frame's remaining tiles on this thread, then the helpers' last ones (a spin: they are mid-tile).
		// Returns the pause loops spent waiting for helpers. Afterwards every output word is written and box is final.
		uint64_t finish()
		{
			tiles_owner.fetch_add(run(), std::memory_order_relaxed);
			uint64_t spins = 0;
			while (done.load() != frame.tiles)
			{
				cpu_pause();
				spins++;
			}
			open.store(0);
			return spins;
		}

		// Owner, after finish(): the reduce block's values (the merged boxes against the job's start)
		void bounds(float out[3][4])
		{
			std::lock_guard lock(box_lock);
			box_bounds(box, out);
		}
	};
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
