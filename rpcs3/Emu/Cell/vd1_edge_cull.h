#pragma once

// vanillad1 (X527.20): Destiny's EDGE geometry job (`edge_culling`, image EBOOT 0x016edf00, 0x8f40 bytes at LS 0x4000):
// its transform + cull function (LS 0x72d8 -> 0x72e8 -> 0x6f20, ~52 % of the job's SPU time) run natively, bit-exact
// against RPCS3's own execution of it under Relaxed xfloat. Read with re/notes/X527.20/edge_culling.md; the reference
// is re/notes/X527.20/model.py (checked against the SPU code itself, every LS byte, in re/notes/X527.20/spusim.py).
//
// run() takes the LS and the registers at the function's entry and writes every byte the SPU code would write: the
// screen-space vertices (x, y, outcode flags), the triangle list compacted in place (with the loop's own leftovers after
// it), the count at ctx+0x190 and ctx+0x58, the stack frames (dead, but written the same) and the trash quads. It reads
// everything first and writes nothing when it declines (then the SPU runs the function as stock). It declines whatever
// it does not mirror exactly: a value outside the domain where host IEEE ops equal the JIT's Relaxed ones (non-finite
// results, w with a zero or very large exponent), the other cull loop (ctx[0x140] == 5), a transform callback, odd
// alignment, overlapping buffers, an index outside the transformed vertices.
//
// With ps3 (SP37=3) it writes the list the PS3's SPU writes instead: cull modes 2 / 3 also cull backfaces, a bit RPCS3's
// FNMS clamps drop (re/notes/X527.20/model.py checks it against the SPU code given the hardware FNMS result). Every call
// counts the triangles kept under both rules.
//
// Float ops are the JIT's: fm = mulps, fma / fnms = fused (FMA host) or in double (the JIT's non-FMA path; the caller
// passes the JIT's own choice), the reciprocal = the frest LUT + the fi integer step (the JIT leaves this loop's FI
// unmatched: "Unmatched spu_fi found" at 0x07198), fcgt on finite values = cmpgtps, cflts = cvttps2dq with the
// positive-overflow fix. The thread's FTZ / DAZ (SPU threads set them) applies to both.

#include "util/types.hpp"

#include <cstring>
#include <vector>

#if defined(ARCH_X64) && (defined(_MSC_VER) || (defined(__SSE4_1__) && defined(__FMA__)))
#define VD1_EC_NATIVE 1
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <immintrin.h>
#endif
#endif

namespace vd1_ec
{
	inline constexpr u32 entry_pc = 0x72d8;  // the cull function's entry (a thunk: stqd r126; ila r2; brsl r126, 0x72e8)
	inline constexpr u32 return_pc = 0x5a78; // its one call site's return address in the job's main (0x5a74: brsl lr, 0x72d8)

	// The program words the JIT checks before it emits a hook (see SPULLVMRecompiler.cpp)
	inline constexpr u32 sig_entry[4]{0x127edc20, 0x24fc40fe, 0x42397402, 0x330000fe}; // LS 0x72d8..0x72e4
	inline constexpr u32 sig_call = 0x33030c80;                                          // LS 0x5a74
	inline constexpr u32 sig_return[2]{0x4080003d, 0x34006d04};                          // LS 0x5a78, 0x5a7c

	// FNV-1a over little-endian u64 words of the code and constants the host version stands for (computed from the EBOOT)
	inline constexpr u32 hash_ranges[4][2]{{0x6f20, 0x7d20}, {0xc100, 0xc110}, {0xc2c0, 0xc340}, {0xc6b0, 0xcac0}};
	inline constexpr u64 code_hash_expected = 0x2f9d7de42a3efeb5ull;

	enum reason : u32
	{
		done = 0,
		r_mode0,    // mode 0: no culling (a few instructions on the SPU)
		r_assert,   // ctx[0] bit 7 clear: the job asserts
		r_callback, // a transform callback at ctx+0x184
		r_loop,     // mode > 3 or ctx[0x140] == 5: the other cull loop (0x79d4)
		r_align,    // ctx / buffers / sp not 16-aligned, no vertices, a range past the LS
		r_unsafe,   // a value outside the exact domain (non-finite, w exponent 0 or >= 0xfc)
		r_index,    // an index outside the transformed vertices
		r_overlap,  // buffers overlap (the SPU's interleaved reads and writes would differ from read-all-first)
		r_code,     // the LS code / constants differ from the EBOOT's
		r_cpu,      // no SSE4.1 (or a build without the native path)
		r_count
	};

	inline const char* reason_name(u32 r)
	{
		static constexpr const char* names[r_count]{"done", "mode0", "assert", "callback", "loop", "align", "unsafe", "index", "overlap", "code", "cpu"};
		return r < r_count ? names[r] : "?";
	}

	// Registers at the entry: preferred words, and quads in LS byte order (as stqd writes them)
	struct input
	{
		u32 ctx, mode, base, sp;
		u8 r0[16], r1[16], r4[16], r126[16];
		u8 r80[14][16]; // r80..r93
	};

	struct result
	{
		u32 r3 = 0;
		u32 vertices = 0;
		u32 triangles = 0;
		u32 kept = 0;       // the list written (RPCS3's rule, or the PS3's with ps3)
		u32 kept_rpcs3 = 0; // what RPCS3's execution keeps (backface never applied)
		u32 kept_ps3 = 0;   // what the PS3's SPU keeps (modes 2 / 3 also cull backfaces)
		u32 mode = 0;
	};

	inline u32 rd32(const u8* ls, u32 a)
	{
		a &= 0x3fffc;
		return (u32{ls[a]} << 24) | (u32{ls[a + 1]} << 16) | (u32{ls[a + 2]} << 8) | u32{ls[a + 3]};
	}

	inline u32 rd16(const u8* ls, u32 a)
	{
		a &= 0x3fffe;
		return (u32{ls[a]} << 8) | u32{ls[a + 1]};
	}

	inline u64 code_hash(const u8* ls)
	{
		u64 h = 0xcbf29ce484222325ull;

		for (const auto& r : hash_ranges)
		{
			for (u32 a = r[0]; a < r[1]; a += 8)
			{
				u64 w = 0;
				std::memcpy(&w, ls + a, 8); // x64: little-endian, as the expected value was computed
				h = (h ^ w) * 0x100000001b3ull;
			}
		}

		return h;
	}

	inline bool overlaps(u32 a0, u32 a1, u32 b0, u32 b1)
	{
		return a0 < b1 && b0 < a1;
	}

#ifdef VD1_EC_NATIVE
	// RPCS3's spu_frest_fraction_lut (SPUThread.cpp)
	inline constexpr u32 frest_lut[32]{
		0x7FFBE0, 0x7F87A6, 0x70EF72, 0x708B40, 0x638B12, 0x633AEA, 0x5792C4, 0x574AA0,
		0x4CCA7E, 0x4C9262, 0x430A44, 0x42D62A, 0x3A2E12, 0x39FDFA, 0x3215E4, 0x31F1D2,
		0x2AA9BE, 0x2A85AC, 0x23D59A, 0x23BD8E, 0x1D8576, 0x1D8576, 0x17AD5A, 0x17AD5A,
		0x124543, 0x124543, 0x0D392D, 0x0D392D, 0x08851A, 0x08851A, 0x041D07, 0x041D07};

	// a quad of LS (big-endian words) -> four host floats, lane i = SPU word i
	inline __m128i bswap32_mask()
	{
		return _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
	}

	inline __m128 ldq(const u8* ls, u32 a)
	{
		return _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ls + (a & 0x3fff0))), bswap32_mask()));
	}

	// SPU shufb on quads in LS byte order (byte 0 = the first byte in memory)
	inline __m128i shufb(__m128i a, __m128i b, __m128i c)
	{
		const __m128i idx = _mm_and_si128(c, _mm_set1_epi8(0x0f));
		const __m128i from_a = _mm_shuffle_epi8(a, idx);
		const __m128i from_b = _mm_shuffle_epi8(b, idx);
		const __m128i pick_b = _mm_cmpeq_epi8(_mm_and_si128(c, _mm_set1_epi8(0x10)), _mm_set1_epi8(0x10));
		const __m128i r = _mm_blendv_epi8(from_a, from_b, pick_b);
		const __m128i top = _mm_cmplt_epi8(c, _mm_setzero_si128()); // c & 0x80
		const __m128i e0 = _mm_and_si128(c, _mm_set1_epi8(static_cast<char>(0xe0)));
		const __m128i ff = _mm_cmpeq_epi8(e0, _mm_set1_epi8(static_cast<char>(0xc0)));
		const __m128i x80 = _mm_and_si128(_mm_cmpeq_epi8(e0, _mm_set1_epi8(static_cast<char>(0xe0))), _mm_set1_epi8(static_cast<char>(0x80)));
		return _mm_blendv_epi8(r, _mm_or_si128(ff, x80), top);
	}

	inline __m128i ldb(const u8* ls, u32 a)
	{
		return _mm_loadu_si128(reinterpret_cast<const __m128i*>(ls + (a & 0x3fff0)));
	}

	inline void stb(u8* ls, u32 a, __m128i v)
	{
		_mm_storeu_si128(reinterpret_cast<__m128i*>(ls + (a & 0x3fff0)), v);
	}

	inline void stq(u8* ls, u32 a, const u8* q)
	{
		std::memcpy(ls + (a & 0x3fff0), q, 16);
	}

	// a * b + c as the JIT computes it: fused on an FMA host, else the product and sum in double (fma32x4)
	template <bool Fma>
	inline __m128 fmadd(__m128 a, __m128 b, __m128 c)
	{
		if constexpr (Fma)
		{
			return _mm_fmadd_ps(a, b, c);
		}
		else
		{
			const __m128d r0 = _mm_add_pd(_mm_mul_pd(_mm_cvtps_pd(a), _mm_cvtps_pd(b)), _mm_cvtps_pd(c));
			const __m128d r1 = _mm_add_pd(_mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(a, a)), _mm_cvtps_pd(_mm_movehl_ps(b, b))), _mm_cvtps_pd(_mm_movehl_ps(c, c)));
			return _mm_movelh_ps(_mm_cvtpd_ps(r0), _mm_cvtpd_ps(r1));
		}
	}

	inline __m128 splat(__m128 v, int lane)
	{
		switch (lane)
		{
		case 0: return _mm_shuffle_ps(v, v, 0x00);
		case 1: return _mm_shuffle_ps(v, v, 0x55);
		case 2: return _mm_shuffle_ps(v, v, 0xaa);
		default: return _mm_shuffle_ps(v, v, 0xff);
		}
	}

	// lanes whose float is Inf / NaN (exponent field 0xff)
	inline __m128i nonfinite(__m128 v)
	{
		const __m128i e = _mm_set1_epi32(0x7f800000);
		return _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(v), e), e);
	}

	// cflts rt, ra, 173 (no scale): cvttps2dq, then 0x80000000 -> 0x7fffffff for a positive overflow (the JIT's xor)
	inline __m128i cflts173(__m128 a)
	{
		const __m128i r = _mm_cvttps_epi32(a);
		return _mm_xor_si128(r, _mm_cmpgt_epi32(_mm_castps_si128(a), _mm_set1_epi32(0x4effffff)));
	}

	struct scratch
	{
		std::vector<u8> screen;   // the transform's output quads, LS byte order
		std::vector<u32> sx, sy, fl; // per vertex: screen x / y bits, flags
		std::vector<u8> cull;     // per group of 4 triangles: the 4-bit mask (bit 3 = the first triangle)
	};

	template <bool Fma>
	u32 run_impl(u8* ls, const input& in, result& res, scratch& w, bool ps3)
	{
		const u32 ctx = in.ctx;
		const u32 mode = in.mode;
		const u32 sp = in.sp;
		res.mode = mode;

		if (mode == 0) return r_mode0;
		if ((ctx & 15) || (sp & 15) || ctx + 0x1a0 > 0x40000 || sp < 0x400 || sp + 0x20 > 0x40000) return r_align;
		if (!(ls[ctx] & 0x80)) return r_assert;
		if (rd32(ls, ctx + 0x184)) return r_callback;
		if (mode > 3 || ls[ctx + 0x140] == 5) return r_loop;

		const u32 n = rd16(ls, ctx + 8);
		const u32 k = ls[ctx] & 15;
		const u32 out = rd32(ls, ctx + 0x10 + 4 * k);
		const u32 pos = rd32(ls, ctx + 0x5c);
		const u32 idx = rd32(ls, ctx + 0x50);
		const u32 nidx = rd16(ls, ctx + 0x190);
		const u32 gv = (n + 3) >> 2;               // vertex groups of 4 (the padding lanes are transformed and stored too)
		const u32 tri = static_cast<u32>((u64{nidx} * 0xaaaaaaabull) >> 33) & 0xffff;
		const u32 gt = (tri + 3) >> 2;             // triangle groups of 4
		const u32 iend = idx + ((6 * tri + 15) & ~15u);

		if (!n || (out & 15) || (pos & 15) || (idx & 15)) return r_align;
		if (out + 64 * gv > 0x40000 || pos + 64 * gv > 0x40000 || idx + 24 * gt + 48 > 0x40000) return r_align;

		// Regions: the SPU interleaves reads and writes; read-all-first equals it only when they are apart. The list's
		// stores stay inside [idx, iend) (the trash quad takes the rest); the loop also reads up to 48 bytes past it, but
		// those bytes only ever fill lanes the tables drop
		const u32 frame0 = sp - 0x180, frame1 = sp + 0x20;
		const u32 out1 = out + 64 * gv, idx1 = iend;
		if (overlaps(frame0, frame1, ctx, ctx + 0x1a0) || overlaps(frame0, frame1, out, out1) || overlaps(frame0, frame1, idx, idx1) ||
			overlaps(frame0, frame1, pos, pos + 64 * gv) || overlaps(frame0, frame1, 0x4000, 0xcf40) ||
			overlaps(out, out1, idx, idx1) || overlaps(out, out1, ctx, ctx + 0x1a0) || overlaps(idx, idx1, ctx, ctx + 0x1a0) ||
			(out != pos && overlaps(out, out1, pos, pos + 64 * gv)) || overlaps(out, out1, 0x4000, 0xcf40) || overlaps(idx, idx1, 0x4000, 0xcf40))
		{
			return r_overlap;
		}

		// ---- 1. the transform (0x6f20): combined matrix rows = M1 (ctx+0xe0) x [A0; A1; A2; (0, 0, 0, 1)] (ctx+0xa0)
		const __m128 a0 = ldq(ls, ctx + 0xa0), a1 = ldq(ls, ctx + 0xb0), a2 = ldq(ls, ctx + 0xc0);
		const __m128 cst = _mm_setr_ps(0.f, 0.f, 0.f, 1.f);
		__m128 rows[4];
		__m128i bad = _mm_setzero_si128();

		for (u32 i = 0; i < 4; i++)
		{
			const __m128 m = ldq(ls, ctx + 0xe0 + 16 * i);
			__m128 r = _mm_mul_ps(splat(m, 0), a0);
			r = fmadd<Fma>(splat(m, 1), a1, r);
			r = fmadd<Fma>(splat(m, 2), a2, r);
			r = fmadd<Fma>(splat(m, 3), cst, r);
			rows[i] = r;
			bad = _mm_or_si128(bad, nonfinite(r));
		}

		// viewport (u16 x, y, width, height at ctx+0xd0), depth range (two floats, min / max by compare)
		const u32 vx = rd16(ls, ctx + 0xd0), vy = rd16(ls, ctx + 0xd2), vw = rd16(ls, ctx + 0xd4), vh = rd16(ls, ctx + 0xd6);
		const __m128 x0 = _mm_set1_ps(static_cast<f32>(vx));
		const __m128 y0 = _mm_set1_ps(static_cast<f32>(vy));
		const __m128 x1 = _mm_set1_ps(static_cast<f32>((vx + vw) & 0xffff));
		const __m128 y1 = _mm_set1_ps(static_cast<f32>((vy + vh) & 0xffff));
		const __m128 zab = ldq(ls, ctx + 0xd0);
		const __m128 za = splat(zab, 2), zb = splat(zab, 3);
		bad = _mm_or_si128(bad, _mm_or_si128(nonfinite(za), nonfinite(zb))); // words 0 / 1 are the u16 rectangle, not floats
		const __m128 zgt = _mm_cmpgt_ps(za, zb);
		const __m128 zmin = _mm_blendv_ps(za, zb, zgt);
		const __m128 zmax = _mm_blendv_ps(zb, za, zgt);
		const __m128 scale = ldq(ls, ctx + 0x120), offset = ldq(ls, ctx + 0x130);
		const __m128 scx = splat(scale, 0), scy = splat(scale, 1), scz = splat(scale, 2);
		const __m128 ofx = splat(offset, 0), ofy = splat(offset, 1), ofz = splat(offset, 2);
		const __m128 r0x = splat(rows[0], 0), r0y = splat(rows[0], 1), r0z = splat(rows[0], 2), r0w = splat(rows[0], 3);
		const __m128 r1x = splat(rows[1], 0), r1y = splat(rows[1], 1), r1z = splat(rows[1], 2), r1w = splat(rows[1], 3);
		const __m128 r2x = splat(rows[2], 0), r2y = splat(rows[2], 1), r2z = splat(rows[2], 2), r2w = splat(rows[2], 3);
		const __m128 r3x = splat(rows[3], 0), r3y = splat(rows[3], 1), r3z = splat(rows[3], 2), r3w = splat(rows[3], 3);
		const __m128 one = _mm_set1_ps(1.f);
		const __m128 zero = _mm_setzero_ps();
		const __m128i bsw = bswap32_mask();

		w.screen.resize(64 * gv);
		w.sx.resize(4 * gv);
		w.sy.resize(4 * gv);
		w.fl.resize(4 * gv);

		for (u32 g = 0; g < gv; g++)
		{
			__m128 px = ldq(ls, pos + 64 * g), py = ldq(ls, pos + 64 * g + 16), pz = ldq(ls, pos + 64 * g + 32), pw = ldq(ls, pos + 64 * g + 48);
			_MM_TRANSPOSE4_PS(px, py, pz, pw); // px = X, py = Y, pz = Z of the four vertices

			const __m128 cx = fmadd<Fma>(pz, r0z, fmadd<Fma>(py, r0y, fmadd<Fma>(px, r0x, r0w)));
			const __m128 cy = fmadd<Fma>(pz, r1z, fmadd<Fma>(py, r1y, fmadd<Fma>(px, r1x, r1w)));
			const __m128 cz = fmadd<Fma>(pz, r2z, fmadd<Fma>(py, r2y, fmadd<Fma>(px, r2x, r2w)));
			const __m128 cw = fmadd<Fma>(pz, r3z, fmadd<Fma>(py, r3y, fmadd<Fma>(px, r3x, r3w)));
			const __m128i wi = _mm_castps_si128(cw);
			const __m128i we = _mm_srli_epi32(_mm_and_si128(wi, _mm_set1_epi32(0x7f800000)), 23);

			bad = _mm_or_si128(bad, _mm_or_si128(_mm_or_si128(nonfinite(cx), nonfinite(cy)), _mm_or_si128(nonfinite(cz), nonfinite(cw))));
			bad = _mm_or_si128(bad, _mm_or_si128(_mm_cmpeq_epi32(we, _mm_setzero_si128()), _mm_cmpgt_epi32(we, _mm_set1_epi32(0xfb))));

			// frest (LUT) then fi (the integer step), as the JIT's spu_frest / spu_fi intrinsics
			alignas(16) u32 wl[4];
			alignas(16) u32 fr[4];
			_mm_store_si128(reinterpret_cast<__m128i*>(wl), wi);
			for (u32 i = 0; i < 4; i++) fr[i] = frest_lut[(wl[i] >> 18) & 0x1f];
			const __m128i ae = _mm_and_si128(wi, _mm_set1_epi32(0x7f800000));
			const __m128i rexp = _mm_subs_epu16(_mm_set1_epi32(0x7e800000), ae);
			const __m128i fix = _mm_blendv_epi8(_mm_set1_epi32(0x7f800000), rexp, _mm_xor_si128(_mm_cmpeq_epi32(ae, _mm_setzero_si128()), _mm_set1_epi32(-1)));
			const __m128i b = _mm_or_si128(_mm_or_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(fr)), fix), _mm_and_si128(wi, _mm_set1_epi32(static_cast<s32>(0x80000000u))));
			const __m128i base = _mm_slli_epi32(_mm_and_si128(b, _mm_set1_epi32(0x007ffc00)), 9);
			const __m128i ymul = _mm_mullo_epi32(_mm_and_si128(b, _mm_set1_epi32(0x3ff)), _mm_and_si128(wi, _mm_set1_epi32(0x7ffff)));
			const __m128i bias = _mm_set1_epi32(static_cast<s32>(0x80000000u));
			const __m128i cmp = _mm_cmpgt_epi32(_mm_xor_si128(ymul, bias), _mm_xor_si128(base, bias)); // unsigned ymul > base
			const __m128i diff = _mm_sub_epi32(base, ymul);
			const __m128i bnew = _mm_blendv_epi8(_mm_srli_epi32(diff, 9), _mm_srli_epi32(diff, 8), cmp);
			const __m128i aexp = _mm_sub_epi32(_mm_and_si128(b, _mm_set1_epi32(static_cast<s32>(0xff800000u))), _mm_and_si128(cmp, _mm_set1_epi32(1 << 23)));
			const __m128 est = _mm_castsi128_ps(_mm_or_si128(aexp, _mm_and_si128(bnew, _mm_set1_epi32(0x7fffff))));
			bad = _mm_or_si128(bad, nonfinite(est)); // clamp_smax would act (not reached in the safe domain)

			// fnms r2, est, w, 1.0; fma r2, r2, est, est
			__m128 rcp = fmadd<Fma>(_mm_xor_ps(est, _mm_set1_ps(-0.f)), cw, one);
			rcp = fmadd<Fma>(rcp, est, est);
			const __m128 sgn = _mm_castsi128_ps(_mm_and_si128(wi, _mm_set1_epi32(static_cast<s32>(0x80000000u))));
			const __m128 nx = _mm_xor_ps(_mm_mul_ps(cx, rcp), sgn);
			const __m128 ny = _mm_xor_ps(_mm_mul_ps(cy, rcp), sgn);
			const __m128 nz = _mm_xor_ps(_mm_mul_ps(cz, rcp), sgn);
			const __m128 sx = fmadd<Fma>(nx, scx, ofx);
			const __m128 sy = fmadd<Fma>(ny, scy, ofy);
			const __m128 sz = fmadd<Fma>(nz, scz, ofz);
			bad = _mm_or_si128(bad, _mm_or_si128(_mm_or_si128(nonfinite(rcp), nonfinite(sx)), _mm_or_si128(nonfinite(sy), nonfinite(sz))));

			__m128i fl = _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(sx, x1)), _mm_set1_epi32(0x80));
			fl = _mm_or_si128(fl, _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(x0, sx)), _mm_set1_epi32(0x40)));
			fl = _mm_or_si128(fl, _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(sy, y1)), _mm_set1_epi32(0x20)));
			fl = _mm_or_si128(fl, _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(y0, sy)), _mm_set1_epi32(0x10)));
			fl = _mm_or_si128(fl, _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(sz, zmax)), _mm_set1_epi32(0x08)));
			fl = _mm_or_si128(fl, _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(zmin, sz)), _mm_set1_epi32(0x04)));
			fl = _mm_or_si128(fl, _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(cw, zero)), _mm_set1_epi32(0x02)));

			// per vertex (sx, sy, flags, 0), stored in LS byte order
			const __m128 flf = _mm_castsi128_ps(fl);
			const __m128 lo = _mm_unpacklo_ps(sx, sy), hi = _mm_unpackhi_ps(sx, sy);
			const __m128 flo = _mm_unpacklo_ps(flf, zero), fhi = _mm_unpackhi_ps(flf, zero);
			const __m128 v[4]{_mm_movelh_ps(lo, flo), _mm_movehl_ps(flo, lo), _mm_movelh_ps(hi, fhi), _mm_movehl_ps(fhi, hi)};

			for (u32 i = 0; i < 4; i++)
			{
				_mm_storeu_si128(reinterpret_cast<__m128i*>(w.screen.data() + 64 * g + 16 * i), _mm_shuffle_epi8(_mm_castps_si128(v[i]), bsw));
			}

			_mm_storeu_si128(reinterpret_cast<__m128i*>(w.sx.data() + 4 * g), _mm_castps_si128(sx));
			_mm_storeu_si128(reinterpret_cast<__m128i*>(w.sy.data() + 4 * g), _mm_castps_si128(sy));
			_mm_storeu_si128(reinterpret_cast<__m128i*>(w.fl.data() + 4 * g), fl);
		}

		if (!_mm_testz_si128(bad, bad)) return r_unsafe;

		// ---- 2. the cull masks (the loop at 0x7680), RPCS3 semantics: frustum | (safe & degenerate); the backface term
		// reaches the mask through `fnms r87, r7, r66, r4`, which under the JIT's clamps always yields r4's bit.
		// The PS3's SPU (no NaN, saturating) gives r4 | r7 there when r66 is all ones (modes 2 / 3): with ps3 the mask
		// also takes safe & backface in those modes, where backface = fms(xB - xA, yC - yA, (yB - yA) * (xC - xA))
		// xor the winding sign > 0 (0x787c..0x77b0; the winding: 0x80000000 in modes 1 / 3, flipped by ctx[6] >> 4 in
		// {0, 2}). Both counts are kept whichever list is written.
		const __m128 snap = _mm_set1_ps(ls[ctx + 0x140] == 3 || ls[ctx + 0x140] == 4 ? 2.f : 1.f);
		const __m128 half = _mm_set1_ps(0.5f);
		const u32 vbase = out + 16 * in.base;
		const u32 wind = (mode == 1 || mode == 3 ? 0x80000000u : 0u) ^ ((ls[ctx + 6] >> 4) == 0 || (ls[ctx + 6] >> 4) == 2 ? 0x80000000u : 0u);
		const __m128 wind_v = _mm_castsi128_ps(_mm_cvtsi32_si128(static_cast<s32>(wind)));
		u32 kept_rpcs3 = 0, kept_ps3 = 0;
		w.cull.assign(gt, 0);

		for (u32 t = 0; t < 4 * gt; t++)
		{
			if (t >= tri)
			{
				w.cull[t / 4] |= static_cast<u8>(8u >> (t % 4));
				continue;
			}

			u32 e[3];

			for (u32 j = 0; j < 3; j++)
			{
				const u32 a = (vbase + 16 * rd16(ls, idx + 6 * t + 2 * j)) & 0x3fff0;
				const u32 rel = (a - out) & 0x3ffff;

				if (rel >= 64 * gv) return r_index;
				e[j] = rel / 16;
			}

			const u32 f_and = w.fl[e[0]] & w.fl[e[1]] & w.fl[e[2]];
			const u32 f_or = w.fl[e[0]] | w.fl[e[1]] | w.fl[e[2]];
			const bool safe = (f_and & 2) && !(f_or & 4);
			bool culled = (f_and & 0xfc) != 0;

			if (!culled && safe)
			{
				const __m128 xs = _mm_castsi128_ps(_mm_setr_epi32(static_cast<s32>(w.sx[e[0]]), static_cast<s32>(w.sx[e[1]]), static_cast<s32>(w.sx[e[2]]), static_cast<s32>(w.sx[e[2]])));
				const __m128 ys = _mm_castsi128_ps(_mm_setr_epi32(static_cast<s32>(w.sy[e[0]]), static_cast<s32>(w.sy[e[1]]), static_cast<s32>(w.sy[e[2]]), static_cast<s32>(w.sy[e[2]])));
				alignas(16) s32 qx[4];
				alignas(16) s32 qy[4];
				_mm_store_si128(reinterpret_cast<__m128i*>(qx), cflts173(fmadd<Fma>(xs, snap, half)));
				_mm_store_si128(reinterpret_cast<__m128i*>(qy), cflts173(fmadd<Fma>(ys, snap, half)));
				culled = (qx[0] == qx[1] && qx[1] == qx[2]) || (qy[0] == qy[1] && qy[1] == qy[2]);
			}

			bool culled_ps3 = culled;

			if (!culled && safe && (mode == 2 || mode == 3))
			{
				// fs, fs, fs, fs, fm, fms as the SPU code orders them (lane 0 only); a non-finite cross: not culled
				const auto lane = [&](const std::vector<u32>& v, u32 i) { return _mm_castsi128_ps(_mm_cvtsi32_si128(static_cast<s32>(v[e[i]]))); };
				const __m128 dxb = _mm_sub_ss(lane(w.sx, 1), lane(w.sx, 0));
				const __m128 dyc = _mm_sub_ss(lane(w.sy, 2), lane(w.sy, 0));
				const __m128 dyb = _mm_sub_ss(lane(w.sy, 1), lane(w.sy, 0));
				const __m128 dxc = _mm_sub_ss(lane(w.sx, 2), lane(w.sx, 0));
				const __m128 cross = fmadd<Fma>(dxb, dyc, _mm_xor_ps(_mm_mul_ss(dyb, dxc), _mm_set_ss(-0.f)));
				const __m128 signed_cross = _mm_xor_ps(cross, wind_v);
				culled_ps3 = _mm_cvtsi128_si32(nonfinite(cross)) == 0 && (_mm_movemask_ps(_mm_cmpgt_ss(signed_cross, _mm_setzero_ps())) & 1) != 0;
			}

			kept_rpcs3 += culled ? 0 : 1;
			kept_ps3 += culled_ps3 ? 0 : 1;

			if (ps3 ? culled_ps3 : culled)
			{
				w.cull[t / 4] |= static_cast<u8>(8u >> (t % 4));
			}
		}

		// ---- 3. every store, in the SPU's order
		const u32 sp2 = sp - 320;
		alignas(16) u8 q[16];
		stq(ls, sp - 0xf0, in.r126);   // the thunk at 0x72d8
		stq(ls, sp + 0x10, in.r0);     // 0x72e8: lr into the caller's frame, r80..r93, the back chain
		for (u32 i = 0; i < 14; i++) stq(ls, sp - 0x10 * (i + 1), in.r80[i]);
		stq(ls, sp - 0x140, in.r1);
		stq(ls, sp2 - 0x10, in.r4);    // 0x6f20: r80 (= the mode quad), r126 (the PIC delta), the back chain
		const u32 pic = 0u - 0x72e8u;
		const u32 pw[4]{0, pic, pic, pic};
		for (u32 i = 0; i < 4; i++) { q[4 * i] = static_cast<u8>(pw[i] >> 24); q[4 * i + 1] = static_cast<u8>(pw[i] >> 16); q[4 * i + 2] = static_cast<u8>(pw[i] >> 8); q[4 * i + 3] = static_cast<u8>(pw[i]); }
		stq(ls, sp2 - 0x20, q);
		for (u32 i = 0; i < 4; i++)
		{
			const u32 v = ((u32{in.r1[4 * i]} << 24) | (u32{in.r1[4 * i + 1]} << 16) | (u32{in.r1[4 * i + 2]} << 8) | in.r1[4 * i + 3]) - 320;
			q[4 * i] = static_cast<u8>(v >> 24); q[4 * i + 1] = static_cast<u8>(v >> 16); q[4 * i + 2] = static_cast<u8>(v >> 8); q[4 * i + 3] = static_cast<u8>(v);
		}
		stq(ls, sp2 - 0x40, q);

		std::memcpy(ls + out, w.screen.data(), 64 * gv); // the transform's stores (the pipeline's early junk is overwritten)

		// the compaction: G + 2 iterations, the first two with mask 15 (pipeline fill)
		const u32 trash = sp2 + 32;
		const __m128i ident = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
		__m128i r9 = _mm_setzero_si128(), r12 = _mm_setzero_si128();
		u32 o = 0, wp = idx, kept = 0;

		// the input list as the loop reads it (its stores never reach a quad before the loop has read it)
		std::vector<u8>& ib = w.screen; // reuse: the screen quads are already in LS
		ib.assign(ls + idx, ls + idx + 24 * gt + 48);

		for (u32 it = 1; it <= gt + 2; it++)
		{
			u32 m = 15;

			if (it >= 3)
			{
				const u32 g = it - 3;
				const u8* d = ib.data() + 24 * g;
				r9 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d));
				// r47 = shufb(r32, r32, r43): even groups the quad at +16, odd ones bytes +16..+24 then +8..+16
				const __m128i d16 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(d + 16));
				const __m128i tail = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(g % 2 == 0 ? d + 24 : d + 8));
				r12 = _mm_unpacklo_epi64(d16, tail);
				m = w.cull[g];
			}

			const __m128i new_lo = shufb(r9, r12, ldb(ls, 0xc7c0 + 16 * m));
			const __m128i new_hi = shufb(r12, r12, ldb(ls, 0xc8c0 + 16 * m));
			const __m128i rot = ldb(ls, 0xc9c0 + 16 * o);
			const __m128i keep_old = _mm_cmplt_epi8(ident, _mm_set1_epi8(static_cast<char>(o))); // first o bytes stay
			const __m128i sel = _mm_blendv_epi8(rot, ident, keep_old);
			stb(ls, wp, shufb(ldb(ls, wp), new_lo, sel));
			stb(ls, (static_cast<s32>(wp) > static_cast<s32>(iend - 17) ? trash : wp) + 16, shufb(new_lo, new_hi, rot));
			stb(ls, (static_cast<s32>(wp) > static_cast<s32>(iend - 33) ? trash : wp) + 32, shufb(new_hi, new_hi, rot));

			u32 cnt = 0;
			for (u32 b = m; b; b &= b - 1) cnt++;
			const u32 kept_here = 4 - cnt;
			kept += kept_here;
			wp += 6 * kept_here;
			o = (o + 6 * kept_here) & 15;
		}

		const u32 nout = 3 * kept;
		ls[(ctx + 0x190) & 0x3ffff] = static_cast<u8>(nout >> 8);
		ls[(ctx + 0x191) & 0x3ffff] = static_cast<u8>(nout);
		const u32 iend_out = (idx + 2 * nout + 15) & ~15u;
		ls[ctx + 0x58] = static_cast<u8>(iend_out >> 24);
		ls[ctx + 0x59] = static_cast<u8>(iend_out >> 16);
		ls[ctx + 0x5a] = static_cast<u8>(iend_out >> 8);
		ls[ctx + 0x5b] = static_cast<u8>(iend_out);

		res.r3 = nout;
		res.vertices = n;
		res.triangles = tri;
		res.kept = kept;
		res.kept_rpcs3 = kept_rpcs3;
		res.kept_ps3 = kept_ps3;
		return done;
	}
#endif

	// Writes the function's outputs into ls (the real LS, or a copy) or nothing. use_fma: the JIT's own choice.
	// ps3: the list the PS3's SPU would write (backfaces culled in modes 2 / 3), not bit-exact with RPCS3's run.
	inline u32 run(u8* ls, const input& in, result& res, bool use_fma, bool cpu_ok, bool ps3 = false)
	{
#ifdef VD1_EC_NATIVE
		if (!cpu_ok) return r_cpu;
		if (code_hash(ls) != code_hash_expected) return r_code;
		thread_local scratch t_w;
		return use_fma ? run_impl<true>(ls, in, res, t_w, ps3) : run_impl<false>(ls, in, res, t_w, ps3);
#else
		static_cast<void>(ls);
		static_cast<void>(in);
		static_cast<void>(res);
		static_cast<void>(use_fma);
		static_cast<void>(cpu_ok);
		static_cast<void>(ps3);
		return r_cpu;
#endif
	}
}
