#pragma once

// vanillad1: X548.1 instruments (docs/plans/windows_frame/measure.md "Step 3"): TEXTIME 10s, live SP65 (non-zero = on): the RSX
// thread's time on CPU texture uploads, every 10 s while on (a window starts again when SP65 goes on; switched off, the
// window and the "uploaded before" sets are dropped). Header only, RSX thread only (vd1_wait::tl_rsx). Off: one flag load at
// each counted site and no clock. All times are host TSC on the RSX thread; counts, MiB and ms are given a second.
//   - the cache's miss path, whole: texture_cache.h upload_texture's "direct upload from CPU" (the layout, the lock upgrade, the
//     range's invalidation (it can read back), the pack's lookup, the upload); count, ms, and the worst single one (its address,
//     size, format)
//   - inside it, from vd1_texrepl.h: the pack lookup (FNV over the guest's block rows and the index searches: MiB hashed, ms),
//     the recheck's hash after the protect (MiB, ms), the pack file's reads (count, MiB, ms) or entries served from the mapped
//     pack (PACKMAP=1: no read; the page-ins then land in the upload's copy)
//   - images uploaded by VKTextureCache.cpp upload_image_from_cpu: the CPU's part (the source copied or converted into the
//     upload heap, the copy recorded in the command buffer; the card's own transfer is not on this thread): from the pack, the
//     guest's (shader reads), for the blit engine; count, MiB of source bytes, ms, the worst one
//   - sent again: a pack entry uploaded again (same entry and image shape) since SP65 went on, and a guest image uploaded
//     again at the same address, format, size and mip count (its bytes are not compared: it may be new content); a texture is
//     uploaded only when the cache has no section for it, so either is an image the cache dropped and the game used again
//   - TEXREUSE: pack uploads skipped because the image was still on the card (live TEXREUSE=1)
// Line: "vanillad1: TEXTIME 10s: ...".

#include "util/types.hpp"
#include "util/tsc.hpp"
#include "util/sysinfo.hpp"
#include "util/logs.hpp"
#include "Emu/vd1_live.h"
#include "Emu/RSX/vd1_rsxwait.h"
#include "Emu/RSX/vd1_build.h" // vanillad1: X548.3 V1: VD1_NOINSTR

#include <algorithm>
#include <unordered_set>
#include <vector>

namespace rsx::vd1_textime
{
	enum up_kind : u8 { up_pack, up_guest, up_blit, up_count };

	struct counters
	{
		u64 t0 = 0;        // the window's start (TSC); 0 = not started
		bool on = false;   // SP65 at the last flip

		u32 miss_n = 0;
		u64 miss_tsc = 0, miss_max = 0;
		u32 miss_max_addr = 0, miss_max_fmt = 0;
		u16 miss_max_w = 0, miss_max_h = 0;

		u64 hash_bytes = 0, hash_tsc = 0;
		u64 recheck_bytes = 0, recheck_tsc = 0;
		u32 read_n = 0, mapped_n = 0;
		u64 read_bytes = 0, read_tsc = 0, mapped_bytes = 0;

		u32 up_n[up_count]{};
		u64 up_bytes[up_count]{}, up_tsc[up_count]{};
		u64 up_max = 0;

		u32 again_pack_n = 0, again_guest_n = 0;
		u64 again_pack_bytes = 0, again_guest_bytes = 0;
		u32 reuse_skipped = 0;
		u32 forgot = 0;    // times a "uploaded before" set was emptied at its cap
	};

	inline counters g_ctr;
	inline std::unordered_set<u64> g_seen_pack, g_seen_guest; // since SP65 went on
	inline constexpr usz seen_cap = 1u << 18;

	inline bool on()
	{
#if VD1_NOINSTR // vanillad1: X548.3 V1: TEXTIME compiled out: every site's clock and count folds away (SP65 does nothing)
		return false;
#else
		return vd1::live(vd1::lf::SP65) != 0 && vd1_wait::tl_rsx;
#endif
	}

	// The TSC when on, else 0 (nothing timed)
	inline u64 clock_if_on()
	{
		return on() ? utils::get_tsc() : 0;
	}

	// The pack lookup: its hashes and index searches (vd1_texrepl.h prepare); t0 from clock_if_on()
	inline void add_hash(u64 bytes, u64 t0)
	{
		if (!t0) return;
		g_ctr.hash_bytes += bytes;
		g_ctr.hash_tsc += utils::get_tsc() - t0;
	}

	inline void add_recheck(u64 bytes, u64 t0)
	{
		if (!t0) return;
		g_ctr.recheck_bytes += bytes;
		g_ctr.recheck_tsc += utils::get_tsc() - t0;
	}

	inline void add_pack_read(u64 bytes, u64 t0)
	{
		if (!t0) return;
		g_ctr.read_n++;
		g_ctr.read_bytes += bytes;
		g_ctr.read_tsc += utils::get_tsc() - t0;
	}

	inline void add_pack_mapped(u64 bytes)
	{
		if (!on()) return;
		g_ctr.mapped_n++;
		g_ctr.mapped_bytes += bytes;
	}

	inline void add_reuse_skip()
	{
		if (!on()) return;
		g_ctr.reuse_skipped++;
	}

	// The miss path, whole (texture_cache.h upload_texture)
	struct miss_scope
	{
		u64 t0;
		u32 addr, fmt;
		u16 w, h;

		miss_scope(u32 a, u16 width, u16 height, u32 format) : t0(clock_if_on()), addr(a), fmt(format), w(width), h(height) {}
		~miss_scope()
		{
			if (!t0) return;
			const u64 dt = utils::get_tsc() - t0;
			auto& c = g_ctr;
			c.miss_n++;
			c.miss_tsc += dt;
			if (dt > c.miss_max)
			{
				c.miss_max = dt;
				c.miss_max_addr = addr;
				c.miss_max_fmt = fmt;
				c.miss_max_w = w;
				c.miss_max_h = h;
			}
		}
		miss_scope(const miss_scope&) = delete;
		miss_scope& operator=(const miss_scope&) = delete;
	};

	// The source bytes of a layout (each subresource's span)
	template <typename Layout>
	inline u64 layout_bytes(const std::vector<Layout>& layout)
	{
		u64 n = 0;
		for (const auto& l : layout) n += l.data.size();
		return n;
	}

	// One image uploaded (VKTextureCache.cpp upload_image_from_cpu); key: what "the same image" is (0 = not tracked)
	struct upload_scope
	{
		u64 t0;
		u8 kind;
		u64 bytes, key;

		upload_scope(u8 k, u64 b, u64 again_key) : t0(clock_if_on()), kind(k), bytes(b), key(again_key) {}
		~upload_scope()
		{
			if (!t0) return;
			const u64 dt = utils::get_tsc() - t0;
			auto& c = g_ctr;
			c.up_n[kind]++;
			c.up_bytes[kind] += bytes;
			c.up_tsc[kind] += dt;
			c.up_max = std::max(c.up_max, dt);
			if (!key || kind == up_blit) return;
			auto& seen = kind == up_pack ? g_seen_pack : g_seen_guest;
			if (seen.size() >= seen_cap)
			{
				seen.clear();
				c.forgot++;
			}
			if (!seen.insert(key).second)
			{
				(kind == up_pack ? c.again_pack_n : c.again_guest_n)++;
				(kind == up_pack ? c.again_pack_bytes : c.again_guest_bytes) += bytes;
			}
		}
		upload_scope(const upload_scope&) = delete;
		upload_scope& operator=(const upload_scope&) = delete;
	};

	// A guest image's identity for "sent again": address, format, size and mips (not its bytes)
	inline u64 guest_key(u32 address, u32 gcm_format, u16 w, u16 h, u16 depth, u16 mips)
	{
		u64 k = (u64{address} << 32) | (u64{gcm_format & 0xffff} << 16) | mips;
		k ^= ((u64{w} << 32) | (u64{h} << 16) | depth) * 0x9e3779b97f4a7c15ull;
		return k ? k : 1;
	}

	// thread::flip (guest flips, the RSX thread): the 10-s line while SP65 is on
	inline void on_flip()
	{
#if VD1_NOINSTR
		return; // vanillad1: X548.3 V1: TEXTIME compiled out
#endif
		auto& c = g_ctr;
		const bool now_on = on();
		if (now_on != c.on)
		{
			const u64 t = now_on ? utils::get_tsc() : 0;
			c = {};
			c.on = now_on;
			c.t0 = t;
			if (!now_on)
			{
				std::unordered_set<u64>().swap(g_seen_pack);
				std::unordered_set<u64>().swap(g_seen_guest);
			}
			return;
		}
		if (!now_on)
		{
			return;
		}

		static const u64 s_freq = utils::get_tsc_freq();
		const u64 now = utils::get_tsc();
		if (!s_freq || now - c.t0 < s_freq * 10)
		{
			return;
		}

		const f64 ms_per_tick = 1000. / static_cast<f64>(s_freq);
		const f64 secs = static_cast<f64>(now - c.t0) * ms_per_tick / 1000.;
		const auto ms = [&](u64 t) { return static_cast<f64>(t) * ms_per_tick / secs; };    // ms a second
		const auto mib = [&](u64 b) { return static_cast<f64>(b) / 1048576. / secs; };       // MiB a second
		const auto per = [&](u64 n) { return static_cast<f64>(n) / secs; };                  // a second

		rsx_log.notice("vanillad1: TEXTIME 10s: SP65=%u, %.2f s, a second on the RSX thread: CPU texture uploads (the cache's miss path, whole) "
			"%.2f ms (%.1f, the worst %.2f ms: 0x%08x %ux%u fmt 0x%x); in them: the pack lookup (hashes and index searches) %.2f ms "
			"(%.2f MiB hashed), the recheck's hash %.2f ms (%.2f MiB); pack file reads %.1f (%.2f MiB, %.2f ms), served from the mapped pack %.1f (%.2f MiB, no read: its page-ins land "
			"in the upload); images uploaded (into the upload heap, the copy recorded): from the pack %.1f (%.2f MiB, %.2f ms), the guest's %.1f "
			"(%.2f MiB, %.2f ms), for the blit engine %.1f (%.2f MiB, %.2f ms), the worst one %.2f ms; sent again since SP65 went on: pack "
			"entries %.1f (%.2f MiB), guest images at the same address and shape %.1f (%.2f MiB; bytes not compared)%s; TEXREUSE skipped %.1f",
			vd1::live(vd1::lf::SP65), secs, ms(c.miss_tsc), per(c.miss_n), static_cast<f64>(c.miss_max) * ms_per_tick, c.miss_max_addr,
			c.miss_max_w, c.miss_max_h, c.miss_max_fmt, ms(c.hash_tsc), mib(c.hash_bytes), ms(c.recheck_tsc), mib(c.recheck_bytes),
			per(c.read_n), mib(c.read_bytes), ms(c.read_tsc), per(c.mapped_n), mib(c.mapped_bytes),
			per(c.up_n[up_pack]), mib(c.up_bytes[up_pack]), ms(c.up_tsc[up_pack]), per(c.up_n[up_guest]), mib(c.up_bytes[up_guest]),
			ms(c.up_tsc[up_guest]), per(c.up_n[up_blit]), mib(c.up_bytes[up_blit]), ms(c.up_tsc[up_blit]),
			static_cast<f64>(c.up_max) * ms_per_tick, per(c.again_pack_n), mib(c.again_pack_bytes), per(c.again_guest_n),
			mib(c.again_guest_bytes), c.forgot ? fmt::format(" (the sets emptied at %u entries %u times)", static_cast<u32>(seen_cap), c.forgot) : std::string(),
			per(c.reuse_skipped));

		const u32 forgot = c.forgot;
		c = {};
		c.on = true;
		c.t0 = now;
		c.forgot = forgot;
	}
}
