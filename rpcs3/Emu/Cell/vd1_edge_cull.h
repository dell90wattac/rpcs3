#pragma once

// vanillad1 (X527.20): Destiny's EDGE geometry job (`edge_culling`, image EBOOT 0x016edf00, 0x8f40 bytes at LS 0x4000):
// its transform + cull function (LS 0x72d8 -> 0x72e8 -> 0x6f20) run natively, bit-exact against RPCS3's own execution
// of it under Relaxed xfloat. Read with re/notes/X527.20/edge_culling.md; the reference is re/notes/X527.20/model.py
// (checked against the SPU code itself, every LS byte, in re/notes/X527.20/spusim.py).
//
// run() takes the LS and the registers at the function's entry and writes every byte the SPU code would write: the
// screen-space vertices (x, y, outcode flags), the triangle list compacted in place (with the loop's own leftovers after
// it), the count at ctx+0x190 and ctx+0x58, the stack frames (dead, but written the same) and the trash quads. It reads
// everything first and writes nothing when it declines (then the SPU runs the function as stock). It declines whatever
// it does not mirror exactly: a w with a zero or very large exponent, a non-finite value, the other cull loop
// (ctx[0x140] == 5), a transform callback, odd alignment, overlapping buffers, an index outside the transformed vertices.
//
// The SPU thread runs with round-toward-zero, FTZ and DAZ (SPUThread.cpp: fesetround(FE_TOWARDZERO), then
// gv_set_zeroing_denormals); the host code runs on that thread, so every SSE op here rounds as the JIT's do. Under
// round-toward-zero the job's float-mask trick `fnms r87, r7, r66, r4` (0x7810) gives the PS3's result: FLT_MAX x
// -FLT_MAX is -FLT_MAX (bit 0 set), so cull modes 2 / 3 do cull backfaces under RPCS3 too (the first reading assumed
// round-to-nearest and missed it). Float ops are the JIT's: fm = mulps, fma / fnms / fms = fused (FMA host) or in
// double (the JIT's non-FMA path; the caller passes the JIT's own choice), the reciprocal = the frest LUT + the fi
// integer step (the JIT leaves this loop's FI unmatched: "Unmatched spu_fi found" at 0x07198), fcgt on finite values =
// cmpgtps, cflts = cvttps2dq with the positive-overflow fix.
//
// Speed (X527.20 build 83e2d805 read 4.7 us a call against 3.1 for the JIT): 4 vertices and 4 triangles per SSE pass,
// each vertex snapped once (not once per triangle), the vertex record (x, y, snapped x, y) one 16-byte load per
// corner, the compaction's shuffles precomputed as pshufb pairs, and the code hash taken only when a 16-word
// fingerprint of the image changes (a serial multiply chain over 4.8 KB: ~0.6 us a call, estimated).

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

	// 16 u64 words inside those ranges: the full hash is taken again only when one of them changes
	inline constexpr u32 fp_offsets[16]{0x6f20, 0x7040, 0x7198, 0x72d8, 0x7400, 0x7590, 0x7680, 0x7810, 0x7a00, 0x7c80, 0xc100, 0xc2c0, 0xc6e0, 0xc7c0, 0xc8c0, 0xc9c0};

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
		u32 kept = 0;      // triangles kept (the job's rule: in modes 2 / 3 backfaces are culled, as on the PS3)
		u32 kept_nobf = 0; // triangles kept without the backface term (kept_nobf - kept = what backface culling removes)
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

	// An SPU shufb control byte as two pshufb mask bytes (from operand a, from operand b) and a constant byte
	inline void split_ctl(u8 c, u8& ma, u8& mb, u8& kc)
	{
		ma = 0x80;
		mb = 0x80;
		kc = 0;

		if (c & 0x80)
		{
			kc = (c & 0xe0) == 0xc0 ? 0xff : (c & 0xe0) == 0xe0 ? 0x80 : 0;
		}
		else if (c & 0x10)
		{
			mb = c & 0x0f;
		}
		else
		{
			ma = c & 0x0f;
		}
	}

#ifdef VD1_EC_NATIVE
	// RPCS3's spu_frest_fraction_lut (SPUThread.cpp)
	inline constexpr u32 frest_lut[32]{
		0x7FFBE0, 0x7F87A6, 0x70EF72, 0x708B40, 0x638B12, 0x633AEA, 0x5792C4, 0x574AA0,
		0x4CCA7E, 0x4C9262, 0x430A44, 0x42D62A, 0x3A2E12, 0x39FDFA, 0x3215E4, 0x31F1D2,
		0x2AA9BE, 0x2A85AC, 0x23D59A, 0x23BD8E, 0x1D8576, 0x1D8576, 0x17AD5A, 0x17AD5A,
		0x124543, 0x124543, 0x0D392D, 0x0D392D, 0x08851A, 0x08851A, 0x041D07, 0x041D07};

	inline constexpr u8 popcnt4[16]{0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};
	inline constexpr u8 rev4[16]{0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15}; // movemask lane t -> SPU bit 3 - t

	// a quad of LS (big-endian words) -> four host floats, lane i = SPU word i
	inline __m128i bswap32_mask()
	{
		return _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
	}

	inline __m128 ldq(const u8* ls, u32 a)
	{
		return _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ls + (a & 0x3fff0))), bswap32_mask()));
	}

	inline __m128i ldb(const u8* p)
	{
		return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
	}

	inline void stb(u8* ls, u32 a, __m128i v)
	{
		_mm_storeu_si128(reinterpret_cast<__m128i*>(ls + (a & 0x3fff0)), v);
	}

	inline void stq(u8* ls, u32 a, const u8* q)
	{
		std::memcpy(ls + (a & 0x3fff0), q, 16);
	}

	// a shufb with a fixed control: from two operands, or from one operand twice
	struct shuf2_t
	{
		u8 a[16], b[16], k[16];
	};

	struct shuf1_t
	{
		u8 m[16], k[16];
	};

	inline __m128i shuf2(__m128i a, __m128i b, const shuf2_t& s)
	{
		return _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(a, ldb(s.a)), _mm_shuffle_epi8(b, ldb(s.b))), ldb(s.k));
	}

	inline __m128i shuf1(__m128i a, const shuf1_t& s)
	{
		return _mm_or_si128(_mm_shuffle_epi8(a, ldb(s.m)), ldb(s.k));
	}

	inline void make_shuf2(const u8* ctl, shuf2_t& s)
	{
		for (u32 i = 0; i < 16; i++) split_ctl(ctl[i], s.a[i], s.b[i], s.k[i]);
	}

	inline void make_shuf1(const u8* ctl, shuf1_t& s)
	{
		for (u32 i = 0; i < 16; i++)
		{
			u8 ma, mb;
			split_ctl(ctl[i], ma, mb, s.k[i]);
			s.m[i] = ma != 0x80 ? ma : mb; // both operands are the same register
		}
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

	// 4 x 4 transpose of 32-bit lanes
	inline void transpose4(__m128i& r0, __m128i& r1, __m128i& r2, __m128i& r3)
	{
		const __m128i t0 = _mm_unpacklo_epi32(r0, r1), t1 = _mm_unpacklo_epi32(r2, r3);
		const __m128i t2 = _mm_unpackhi_epi32(r0, r1), t3 = _mm_unpackhi_epi32(r2, r3);
		r0 = _mm_unpacklo_epi64(t0, t1);
		r1 = _mm_unpackhi_epi64(t0, t1);
		r2 = _mm_unpacklo_epi64(t2, t3);
		r3 = _mm_unpackhi_epi64(t2, t3);
	}

	struct scratch
	{
		std::vector<u8> screen;  // the transform's output quads, LS byte order
		std::vector<u32> rec;    // per vertex: screen x bits, y bits, snapped x, snapped y
		std::vector<u32> fl;     // per vertex: the flags
		std::vector<u8> cull;    // per group of 4 triangles: the 4-bit mask (bit 3 = the first triangle)
		std::vector<u8> ib;      // the index list as the loop reads it

		// the image this thread last verified, and the compaction's shuffles built from its tables
		bool verified = false;
		u64 fp[16]{};
		shuf2_t t1[16];  // new_lo = shufb(r9, r12, T1[mask])
		shuf1_t t2[16];  // new_hi = shufb(r12, r12, T2[mask])
		shuf2_t q0[16];  // q0 = shufb(old quad, new_lo, first o bytes kept + T3[o])
		shuf2_t t3[16];  // q1 = shufb(new_lo, new_hi, T3[o])
		shuf1_t t3s[16]; // q2 = shufb(new_hi, new_hi, T3[o])
	};

	// The code hash on a changed fingerprint only; the shuffles rebuilt from the LS tables then
	inline bool image_ok(const u8* ls, scratch& w)
	{
		u64 fp[16];

		for (u32 i = 0; i < 16; i++)
		{
			std::memcpy(&fp[i], ls + fp_offsets[i], 8);
		}

		if (w.verified && std::memcmp(fp, w.fp, sizeof(fp)) == 0)
		{
			return true;
		}

		w.verified = false;

		if (code_hash(ls) != code_hash_expected)
		{
			return false;
		}

		for (u32 i = 0; i < 16; i++)
		{
			make_shuf2(ls + 0xc7c0 + 16 * i, w.t1[i]);
			make_shuf1(ls + 0xc8c0 + 16 * i, w.t2[i]);
			make_shuf2(ls + 0xc9c0 + 16 * i, w.t3[i]);
			make_shuf1(ls + 0xc9c0 + 16 * i, w.t3s[i]);

			u8 sel[16];
			for (u32 j = 0; j < 16; j++) sel[j] = j < i ? static_cast<u8>(j) : ls[0xc9c0 + 16 * i + j];
			make_shuf2(sel, w.q0[i]);
		}

		std::memcpy(w.fp, fp, sizeof(fp));
		w.verified = true;
		return true;
	}

	template <bool Fma>
	u32 run_impl(u8* ls, const input& in, result& res, scratch& w)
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
		const __m128 snap = _mm_set1_ps(ls[ctx + 0x140] == 3 || ls[ctx + 0x140] == 4 ? 2.f : 1.f);
		const __m128 half = _mm_set1_ps(0.5f);
		const __m128i bsw = bswap32_mask();
		const __m128i exp_mask = _mm_set1_epi32(0x7f800000);
		const __m128i sign_mask = _mm_set1_epi32(static_cast<s32>(0x80000000u));

		if (w.screen.size() < 64 * gv) w.screen.resize(64 * gv);
		if (w.rec.size() < 16 * gv) w.rec.resize(16 * gv);
		if (w.fl.size() < 4 * gv) w.fl.resize(4 * gv);

		for (u32 g = 0; g < gv; g++)
		{
			__m128 px = ldq(ls, pos + 64 * g), py = ldq(ls, pos + 64 * g + 16), pz = ldq(ls, pos + 64 * g + 32), pw = ldq(ls, pos + 64 * g + 48);
			_MM_TRANSPOSE4_PS(px, py, pz, pw); // px = X, py = Y, pz = Z of the four vertices

			const __m128 cx = fmadd<Fma>(pz, r0z, fmadd<Fma>(py, r0y, fmadd<Fma>(px, r0x, r0w)));
			const __m128 cy = fmadd<Fma>(pz, r1z, fmadd<Fma>(py, r1y, fmadd<Fma>(px, r1x, r1w)));
			const __m128 cz = fmadd<Fma>(pz, r2z, fmadd<Fma>(py, r2y, fmadd<Fma>(px, r2x, r2w)));
			const __m128 cw = fmadd<Fma>(pz, r3z, fmadd<Fma>(py, r3y, fmadd<Fma>(px, r3x, r3w)));
			const __m128i wi = _mm_castps_si128(cw);
			const __m128i ae = _mm_and_si128(wi, exp_mask);
			const __m128i we = _mm_srli_epi32(ae, 23);

			bad = _mm_or_si128(bad, _mm_or_si128(_mm_or_si128(nonfinite(cx), nonfinite(cy)), _mm_or_si128(nonfinite(cz), nonfinite(cw))));
			bad = _mm_or_si128(bad, _mm_or_si128(_mm_cmpeq_epi32(we, _mm_setzero_si128()), _mm_cmpgt_epi32(we, _mm_set1_epi32(0xfb))));

			// frest (LUT) then fi (the integer step), as the JIT's spu_frest / spu_fi intrinsics; w's exponent is in
			// [1, 0xfb] on every call kept, so frest's exponent is 0x7e80 - e << 7 without saturation
			const __m128i fr = _mm_setr_epi32(static_cast<s32>(frest_lut[(static_cast<u32>(_mm_cvtsi128_si32(wi)) >> 18) & 0x1f]),
				static_cast<s32>(frest_lut[(static_cast<u32>(_mm_extract_epi32(wi, 1)) >> 18) & 0x1f]),
				static_cast<s32>(frest_lut[(static_cast<u32>(_mm_extract_epi32(wi, 2)) >> 18) & 0x1f]),
				static_cast<s32>(frest_lut[(static_cast<u32>(_mm_extract_epi32(wi, 3)) >> 18) & 0x1f]));
			const __m128i rexp = _mm_subs_epu16(_mm_set1_epi32(0x7e800000), ae);
			const __m128i b = _mm_or_si128(_mm_or_si128(fr, rexp), _mm_and_si128(wi, sign_mask));
			const __m128i base = _mm_slli_epi32(_mm_and_si128(b, _mm_set1_epi32(0x007ffc00)), 9);
			const __m128i ymul = _mm_mullo_epi32(_mm_and_si128(b, _mm_set1_epi32(0x3ff)), _mm_and_si128(wi, _mm_set1_epi32(0x7ffff)));
			const __m128i cmp = _mm_cmpgt_epi32(_mm_xor_si128(ymul, sign_mask), _mm_xor_si128(base, sign_mask)); // unsigned ymul > base
			const __m128i diff = _mm_sub_epi32(base, ymul);
			const __m128i bnew = _mm_blendv_epi8(_mm_srli_epi32(diff, 9), _mm_srli_epi32(diff, 8), cmp);
			const __m128i aexp = _mm_sub_epi32(_mm_and_si128(b, _mm_set1_epi32(static_cast<s32>(0xff800000u))), _mm_and_si128(cmp, _mm_set1_epi32(1 << 23)));
			const __m128 est = _mm_castsi128_ps(_mm_or_si128(aexp, _mm_and_si128(bnew, _mm_set1_epi32(0x7fffff))));

			// fnms r2, est, w, 1.0; fma r2, r2, est, est
			__m128 rcp = fmadd<Fma>(_mm_xor_ps(est, _mm_castsi128_ps(sign_mask)), cw, one);
			rcp = fmadd<Fma>(rcp, est, est);
			const __m128 sgn = _mm_castsi128_ps(_mm_and_si128(wi, sign_mask));
			const __m128 sx = fmadd<Fma>(_mm_xor_ps(_mm_mul_ps(cx, rcp), sgn), scx, ofx);
			const __m128 sy = fmadd<Fma>(_mm_xor_ps(_mm_mul_ps(cy, rcp), sgn), scy, ofy);
			const __m128 sz = fmadd<Fma>(_mm_xor_ps(_mm_mul_ps(cz, rcp), sgn), scz, ofz);
			bad = _mm_or_si128(bad, _mm_or_si128(_mm_or_si128(nonfinite(est), nonfinite(sx)), _mm_or_si128(nonfinite(sy), nonfinite(sz))));

			__m128i fl = _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(sx, x1)), _mm_set1_epi32(0x80));
			fl = _mm_or_si128(fl, _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(x0, sx)), _mm_set1_epi32(0x40)));
			fl = _mm_or_si128(fl, _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(sy, y1)), _mm_set1_epi32(0x20)));
			fl = _mm_or_si128(fl, _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(y0, sy)), _mm_set1_epi32(0x10)));
			fl = _mm_or_si128(fl, _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(sz, zmax)), _mm_set1_epi32(0x08)));
			fl = _mm_or_si128(fl, _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(zmin, sz)), _mm_set1_epi32(0x04)));
			fl = _mm_or_si128(fl, _mm_and_si128(_mm_castps_si128(_mm_cmpgt_ps(cw, zero)), _mm_set1_epi32(0x02)));

			// per vertex (sx, sy, flags, 0), stored in LS byte order
			__m128i o0 = _mm_castps_si128(sx), o1 = _mm_castps_si128(sy), o2 = fl, o3 = _mm_setzero_si128();
			transpose4(o0, o1, o2, o3);
			u8* sc = w.screen.data() + 64 * g;
			_mm_storeu_si128(reinterpret_cast<__m128i*>(sc), _mm_shuffle_epi8(o0, bsw));
			_mm_storeu_si128(reinterpret_cast<__m128i*>(sc + 16), _mm_shuffle_epi8(o1, bsw));
			_mm_storeu_si128(reinterpret_cast<__m128i*>(sc + 32), _mm_shuffle_epi8(o2, bsw));
			_mm_storeu_si128(reinterpret_cast<__m128i*>(sc + 48), _mm_shuffle_epi8(o3, bsw));

			// the cull's per-vertex values: x, y and the snapped x, y (cflts 173 of fma(x, s, 0.5), as at 0x76e0 / 0x7730)
			__m128i v0 = _mm_castps_si128(sx), v1 = _mm_castps_si128(sy), v2 = cflts173(fmadd<Fma>(sx, snap, half)), v3 = cflts173(fmadd<Fma>(sy, snap, half));
			transpose4(v0, v1, v2, v3);
			u32* rc = w.rec.data() + 16 * g;
			_mm_storeu_si128(reinterpret_cast<__m128i*>(rc), v0);
			_mm_storeu_si128(reinterpret_cast<__m128i*>(rc + 4), v1);
			_mm_storeu_si128(reinterpret_cast<__m128i*>(rc + 8), v2);
			_mm_storeu_si128(reinterpret_cast<__m128i*>(rc + 12), v3);
			_mm_storeu_si128(reinterpret_cast<__m128i*>(w.fl.data() + 4 * g), fl);
		}

		if (!_mm_testz_si128(bad, bad)) return r_unsafe;

		// ---- 2. the cull masks (the loop at 0x7680), 4 triangles a pass: frustum | (safe & degenerate) | (modes 2 / 3:
		// safe & backface), backface = fms(xB - xA, yC - yA, (yB - yA) * (xC - xA)) xor the winding sign > 0 (0x787c..
		// 0x77b0; the winding: 0x80000000 in modes 1 / 3, flipped when ctx[6] >> 4 is 0 or 2). Under the thread's
		// round-toward-zero the backface bit survives the `fnms r87, r7, r66, r4` mask trick in modes 2 / 3.
		const bool bfmode = mode == 2 || mode == 3;
		const u32 wind = (mode == 1 || mode == 3 ? 0x80000000u : 0u) ^ ((ls[ctx + 6] >> 4) == 0 || (ls[ctx + 6] >> 4) == 2 ? 0x80000000u : 0u);
		const __m128 wind_v = _mm_castsi128_ps(_mm_set1_epi32(static_cast<s32>(wind)));
		const __m128i mA0 = _mm_setr_epi8(1, 0, -128, -128, 7, 6, -128, -128, 13, 12, -128, -128, -128, -128, -128, -128);
		const __m128i mA1 = _mm_setr_epi8(-128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, 3, 2, -128, -128);
		const __m128i mB0 = _mm_setr_epi8(3, 2, -128, -128, 9, 8, -128, -128, 15, 14, -128, -128, -128, -128, -128, -128);
		const __m128i mB1 = _mm_setr_epi8(-128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, 5, 4, -128, -128);
		const __m128i mC0 = _mm_setr_epi8(5, 4, -128, -128, 11, 10, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128);
		const __m128i mC1 = _mm_setr_epi8(-128, -128, -128, -128, -128, -128, -128, -128, 1, 0, -128, -128, 7, 6, -128, -128);
		const __m128i basev = _mm_set1_epi32(static_cast<s32>(in.base));
		const __m128i m3fff = _mm_set1_epi32(0x3fff);
		const __m128i nv4 = _mm_set1_epi32(static_cast<s32>(4 * gv));
		const __m128i lanes = _mm_setr_epi32(0, 1, 2, 3);
		const __m128i izero = _mm_setzero_si128();

		w.ib.resize(24 * gt + 48);
		std::memcpy(w.ib.data(), ls + idx, 24 * gt + 48); // the input list as the loop reads it (its stores never reach a quad before the loop has read it)
		if (w.cull.size() < gt) w.cull.resize(gt);
		u32 kept = 0, kept_nobf = 0;
		const u32* rec = w.rec.data();
		const u32* flv = w.fl.data();

		for (u32 g = 0; g < gt; g++)
		{
			const u8* d = w.ib.data() + 24 * g;
			const __m128i q0 = ldb(d);
			const __m128i q1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(d + 16));
			const u32 nvalid = tri - 4 * g >= 4 ? 4 : tri - 4 * g;
			const __m128i valid = _mm_cmpgt_epi32(_mm_set1_epi32(static_cast<s32>(nvalid)), lanes);

			// vertex entry of each corner: (base + index) & 0x3fff (the SPU's (out + 16 (base + i)) & 0x3fff0); unused lanes -> 0
			const __m128i ea = _mm_and_si128(_mm_and_si128(_mm_add_epi32(_mm_or_si128(_mm_shuffle_epi8(q0, mA0), _mm_shuffle_epi8(q1, mA1)), basev), m3fff), valid);
			const __m128i eb = _mm_and_si128(_mm_and_si128(_mm_add_epi32(_mm_or_si128(_mm_shuffle_epi8(q0, mB0), _mm_shuffle_epi8(q1, mB1)), basev), m3fff), valid);
			const __m128i ec = _mm_and_si128(_mm_and_si128(_mm_add_epi32(_mm_or_si128(_mm_shuffle_epi8(q0, mC0), _mm_shuffle_epi8(q1, mC1)), basev), m3fff), valid);
			const __m128i inside = _mm_and_si128(_mm_cmplt_epi32(ea, nv4), _mm_and_si128(_mm_cmplt_epi32(eb, nv4), _mm_cmplt_epi32(ec, nv4)));

			if (_mm_movemask_ps(_mm_castsi128_ps(inside)) != 0xf) return r_index;

			alignas(16) u32 ia[4];
			alignas(16) u32 ib4[4];
			alignas(16) u32 ic[4];
			_mm_store_si128(reinterpret_cast<__m128i*>(ia), ea);
			_mm_store_si128(reinterpret_cast<__m128i*>(ib4), eb);
			_mm_store_si128(reinterpret_cast<__m128i*>(ic), ec);

			__m128i xa = ldb(reinterpret_cast<const u8*>(rec + 4 * ia[0])), ya = ldb(reinterpret_cast<const u8*>(rec + 4 * ia[1]));
			__m128i qxa = ldb(reinterpret_cast<const u8*>(rec + 4 * ia[2])), qya = ldb(reinterpret_cast<const u8*>(rec + 4 * ia[3]));
			transpose4(xa, ya, qxa, qya);
			__m128i xb = ldb(reinterpret_cast<const u8*>(rec + 4 * ib4[0])), yb = ldb(reinterpret_cast<const u8*>(rec + 4 * ib4[1]));
			__m128i qxb = ldb(reinterpret_cast<const u8*>(rec + 4 * ib4[2])), qyb = ldb(reinterpret_cast<const u8*>(rec + 4 * ib4[3]));
			transpose4(xb, yb, qxb, qyb);
			__m128i xc = ldb(reinterpret_cast<const u8*>(rec + 4 * ic[0])), yc = ldb(reinterpret_cast<const u8*>(rec + 4 * ic[1]));
			__m128i qxc = ldb(reinterpret_cast<const u8*>(rec + 4 * ic[2])), qyc = ldb(reinterpret_cast<const u8*>(rec + 4 * ic[3]));
			transpose4(xc, yc, qxc, qyc);

			const __m128i fa = _mm_setr_epi32(static_cast<s32>(flv[ia[0]]), static_cast<s32>(flv[ia[1]]), static_cast<s32>(flv[ia[2]]), static_cast<s32>(flv[ia[3]]));
			const __m128i fb = _mm_setr_epi32(static_cast<s32>(flv[ib4[0]]), static_cast<s32>(flv[ib4[1]]), static_cast<s32>(flv[ib4[2]]), static_cast<s32>(flv[ib4[3]]));
			const __m128i fc = _mm_setr_epi32(static_cast<s32>(flv[ic[0]]), static_cast<s32>(flv[ic[1]]), static_cast<s32>(flv[ic[2]]), static_cast<s32>(flv[ic[3]]));
			const __m128i f_and = _mm_and_si128(fa, _mm_and_si128(fb, fc));
			const __m128i f_or = _mm_or_si128(fa, _mm_or_si128(fb, fc));

			const __m128i not_frustum = _mm_cmpeq_epi32(_mm_and_si128(f_and, _mm_set1_epi32(0xfc)), izero);
			const __m128i safe = _mm_andnot_si128(_mm_cmpeq_epi32(_mm_and_si128(f_and, _mm_set1_epi32(2)), izero), _mm_cmpeq_epi32(_mm_and_si128(f_or, _mm_set1_epi32(4)), izero));
			const __m128i degen = _mm_or_si128(_mm_and_si128(_mm_cmpeq_epi32(qxa, qxb), _mm_cmpeq_epi32(qxb, qxc)), _mm_and_si128(_mm_cmpeq_epi32(qya, qyb), _mm_cmpeq_epi32(qyb, qyc)));
			const __m128i culled_nobf = _mm_or_si128(_mm_xor_si128(not_frustum, _mm_set1_epi32(-1)), _mm_and_si128(safe, degen));
			__m128i culled = culled_nobf;

			if (bfmode)
			{
				// fs, fs, fs, fs, fm, fms in the SPU code's order (finite in, finite out under round-toward-zero)
				const __m128 dxb = _mm_sub_ps(_mm_castsi128_ps(xb), _mm_castsi128_ps(xa));
				const __m128 dyc = _mm_sub_ps(_mm_castsi128_ps(yc), _mm_castsi128_ps(ya));
				const __m128 dyb = _mm_sub_ps(_mm_castsi128_ps(yb), _mm_castsi128_ps(ya));
				const __m128 dxc = _mm_sub_ps(_mm_castsi128_ps(xc), _mm_castsi128_ps(xa));
				const __m128 cross = fmadd<Fma>(dxb, dyc, _mm_xor_ps(_mm_mul_ps(dyb, dxc), _mm_castsi128_ps(sign_mask)));
				const __m128i back = _mm_castps_si128(_mm_cmpgt_ps(_mm_xor_ps(cross, wind_v), zero));
				culled = _mm_or_si128(culled, _mm_and_si128(safe, back));
			}

			const u32 unused = (1u << (4 - nvalid)) - 1; // SPU bits of the lanes past the list (the loop's invalid-lane mask)
			const u32 m = rev4[_mm_movemask_ps(_mm_castsi128_ps(culled))] | unused;
			const u32 m_nobf = rev4[_mm_movemask_ps(_mm_castsi128_ps(culled_nobf))] | unused;
			w.cull[g] = static_cast<u8>(m);
			kept += 4 - popcnt4[m];
			kept_nobf += 4 - popcnt4[m_nobf];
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
		__m128i r9 = _mm_setzero_si128(), r12 = _mm_setzero_si128();
		u32 o = 0, wp = idx, kept_all = 0;

		for (u32 it = 1; it <= gt + 2; it++)
		{
			u32 m = 15;

			if (it >= 3)
			{
				const u32 g = it - 3;
				const u8* d = w.ib.data() + 24 * g;
				r9 = ldb(d);
				// r47 = shufb(r32, r32, r43): even groups the quad at +16, odd ones bytes +16..+24 then +8..+16
				r12 = _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(d + 16)), _mm_loadl_epi64(reinterpret_cast<const __m128i*>(g % 2 == 0 ? d + 24 : d + 8)));
				m = w.cull[g];
			}

			const __m128i new_lo = shuf2(r9, r12, w.t1[m]);
			const __m128i new_hi = shuf1(r12, w.t2[m]);
			stb(ls, wp, shuf2(ldb(ls + (wp & 0x3fff0)), new_lo, w.q0[o]));
			stb(ls, (static_cast<s32>(wp) > static_cast<s32>(iend - 17) ? trash : wp) + 16, shuf2(new_lo, new_hi, w.t3[o]));
			stb(ls, (static_cast<s32>(wp) > static_cast<s32>(iend - 33) ? trash : wp) + 32, shuf1(new_hi, w.t3s[o]));

			const u32 kept_here = 4 - popcnt4[m];
			kept_all += kept_here;
			wp += 6 * kept_here;
			o = (o + 6 * kept_here) & 15;
		}

		const u32 nout = 3 * kept_all;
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
		res.kept_nobf = kept_nobf;
		return done;
	}
#endif

	// Writes the function's outputs into ls (the real LS, or a copy) or nothing. use_fma: the JIT's own choice.
	inline u32 run(u8* ls, const input& in, result& res, bool use_fma, bool cpu_ok)
	{
#ifdef VD1_EC_NATIVE
		if (!cpu_ok) return r_cpu;
		thread_local scratch t_w;
		if (!image_ok(ls, t_w)) return r_code;
		return use_fma ? run_impl<true>(ls, in, res, t_w) : run_impl<false>(ls, in, res, t_w);
#else
		static_cast<void>(ls);
		static_cast<void>(in);
		static_cast<void>(res);
		static_cast<void>(use_fma);
		static_cast<void>(cpu_ok);
		return r_cpu;
#endif
	}
}
