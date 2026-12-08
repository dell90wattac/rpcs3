#pragma once

#include "Emu/RSX/Common/simple_array.hpp"
#include "Emu/vd1_live.h"
#include "Emu/RSX/Core/RSXContext.h"
#include "Emu/RSX/RSXThread.h"
#include "Emu/RSX/Utils/algorithm.hpp"

#include "texture_cache_utils.h"
#include "texture_cache_predictor.h"
#include "texture_cache_helpers.h"
#include "texture_cache_blit_helpers.h"
#include "surface_utils.h" // vanillad1: RCB range (P13): vd1_rcb_covers
#include "vd1_texrepl.h" // vanillad1: X515.1 texture replacement
#include "Emu/RSX/vd1_rsxwait.h" // vanillad1: X548.1 instruments: RSXWAIT (the readback's address, the cache's lock)
#include "Emu/RSX/vd1_build.h" // vanillad1: X548.3 V1: VD1_NOINSTR
#include "util/asm.hpp" // vanillad1: X548.3 S2 EXPWB: utils::pause

#include <unordered_map>
#include <array> // vanillad1: X527.15 SP5
#include <atomic> // vanillad1: X301 counters
#include <cstdlib> // vanillad1: WCB only range (P5)
#include <thread> // vanillad1: X548.3 S2 EXPWB: the upgrade's yield
#include <utility>
#include <vector>

#define RSX_GCM_FORMAT_IGNORED 0

namespace rsx
{
	namespace helpers = rsx::texture_cache_helpers;

	// vanillad1: no speculative readback (P13.1): VANILLAD1_NO_SPEC_FLUSH=<lo>-<hi>[,<lo>-<hi>...] (hex, hi exclusive, read once). Sections
	// overlapping a range are never read back speculatively; unset / empty / unparsable = false (stock).
	inline bool vd1_nospec_covers(const utils::address_range32& range)
	{
		static const std::vector<std::pair<u32, u32>> s_ranges = []()
		{
			std::vector<std::pair<u32, u32>> out;
			const char* env = std::getenv("VANILLAD1_NO_SPEC_FLUSH");
			if (!env || !*env) return out;
			for (const char* p = env;;)
			{
				char* rest = nullptr;
				const u32 lo = static_cast<u32>(std::strtoul(p, &rest, 16));
				u32 hi = 0;
				if (rest && *rest == '-') hi = static_cast<u32>(std::strtoul(rest + 1, &rest, 16));
				if (hi <= lo)
				{
					rsx_log.error("vanillad1: VANILLAD1_NO_SPEC_FLUSH=%s not understood; speculative readbacks as stock", env);
					out.clear();
					return out;
				}
				out.emplace_back(lo, hi);
				if (!rest || *rest != ',') break;
				p = rest + 1;
			}
			for (const auto& [lo, hi] : out)
				rsx_log.notice("vanillad1: no speculative readback for 0x%x-0x%x (VANILLAD1_NO_SPEC_FLUSH)", lo, hi);
			return out;
		}();

		for (const auto& [lo, hi] : s_ranges)
		{
			if (range.start < hi && range.end >= lo)
			{
				return true;
			}
		}

		return false;
	}

	// vanillad1: fault stats (X300.3): VANILLAD1_FAULT_STATS=<seconds> (decimal, 1-600, read once; unset / 0 = off). Every
	// fault VKGSRender::on_access_violation sees is timed and counted by section (VKGSRender.cpp vd1_fault); the RSX thread
	// logs the totals and the top rows every <seconds> as rsx_log warnings "vanillad1 faults: ...". Here:
	// invalidate_range_impl_base notes the first section hit (thrashed_set vd1_*), flush_set its GPU copies and
	// write-backs, flush_all whether the cache changed under the fault, do_update its re-locks of bound targets.
	inline u32 vd1_fault_stats_secs()
	{
		static const u32 s_secs = []() -> u32
		{
			const char* env = std::getenv("VANILLAD1_FAULT_STATS");
			const u32 n = (env && *env) ? std::min<u32>(static_cast<u32>(std::strtoul(env, nullptr, 10)), 600) : 0u;
			if (n) rsx_log.notice("vanillad1: texture cache fault stats every %u s (VANILLAD1_FAULT_STATS)", n);
			return n;
		}();
		return s_secs;
	}

	// vanillad1: fault stats (X300.3): do_update's re-locks of bound render targets that lost their protection (a CPU
	// access flushed them); the count, and per section base (RSX thread only, like the dump that reads it)
	inline atomic_t<u64> g_vd1_fault_rearms{0};
	inline std::unordered_map<u32, u32> g_vd1_fault_rearm_bases;

	// vanillad1: fault fast path (X300.3): a "<lo>-<hi>[,<lo>-<hi>...]" list (hex, hi exclusive) from the environment, read once
	// by its caller's static; empty when unset or unparsable
	inline std::vector<std::pair<u32, u32>> vd1_env_ranges(const char* name, const char* what)
	{
		std::vector<std::pair<u32, u32>> out;
		const char* env = std::getenv(name);
		if (!env || !*env) return out;
		for (const char* p = env;;)
		{
			char* rest = nullptr;
			const u32 lo = static_cast<u32>(std::strtoul(p, &rest, 16));
			u32 hi = 0;
			if (rest && *rest == '-') hi = static_cast<u32>(std::strtoul(rest + 1, &rest, 16));
			if (hi <= lo)
			{
				rsx_log.error("vanillad1: %s=%s not understood; off", name, env);
				out.clear();
				return out;
			}
			out.emplace_back(lo, hi);
			if (!rest || *rest != ',') break;
			p = rest + 1;
		}
		for (const auto& [lo, hi] : out)
			rsx_log.notice("vanillad1: %s for 0x%x-0x%x (%s)", what, lo, hi, name);
		return out;
	}

	inline bool vd1_ranges_overlap(const std::vector<std::pair<u32, u32>>& ranges, const utils::address_range32& range)
	{
		for (const auto& [lo, hi] : ranges)
		{
			if (range.start < hi && range.end >= lo)
			{
				return true;
			}
		}

		return false;
	}

	// vanillad1: CPU uploads by address (X302): while UPLOADS is on, the direct uploads by (address, shape, format), printed
	// every 2000 uploads (a few hundred frames). RSX thread only.
	inline void vd1_upload_note(u32 addr, u32 w, u32 h, u32 d, u32 pitch, u32 format)
	{
		struct entry { u32 addr, w, h, d, pitch, format, count; };
		static entry s_table[64]{};
		static u32 s_used = 0;
		static u32 s_total = 0;

		u32 i = 0;
		for (; i < s_used; i++)
		{
			const auto& e = s_table[i];
			if (e.addr == addr && e.w == w && e.h == h && e.d == d && e.pitch == pitch && e.format == format) break;
		}

		if (i < s_used)
		{
			s_table[i].count++;
		}
		else if (s_used < 64)
		{
			s_table[s_used++] = { addr, w, h, d, pitch, format, 1 };
		}

		if (++s_total < 2000) return;

		rsx_log.notice("vanillad1: CPU uploads: %u in this window, %u kinds", s_total, s_used);
		for (u32 n = 0; n < s_used; n++)
		{
			const auto& e = s_table[n];
			rsx_log.notice("vanillad1: CPU upload 0x%08x %ux%ux%u pitch %u format 0x%x: %u", e.addr, e.w, e.h, e.d, e.pitch, e.format, e.count);
		}
		s_used = 0;
		s_total = 0;
	}

	// vanillad1: fault fast path (X300.3): VANILLAD1_FAULT_FAST=<lo>-<hi>[,...]. A flushable section overlapping a range is
	// read back at every speculative point (unbind in prepare_rtts, after a blit) without the predictor, a GPU write the
	// cache does not see as a bind drops that copy (a blit into the locked target, the X300.2 lighting pass), and a CPU
	// fault there whose sections all hold a finished copy is flushed by the faulting thread itself: no flush request, the
	// RSX thread neither waited for nor parked (VKGSRender::on_access_violation). Unset / unparsable = stock.
	inline bool vd1_fault_fast_covers(const utils::address_range32& range)
	{
		static const auto s_ranges = vd1_env_ranges("VANILLAD1_FAULT_FAST", "eager readback, faults flushed without the RSX thread");
		return !s_ranges.empty() && vd1::live(vd1::lf::A1) && vd1_ranges_overlap(s_ranges, range); // vanillad1: live switch A1 (X302): on at boot when the env is set
	}

	// vanillad1: X301: the fault fast path's lock switches (FFTRY, FFLOCK): counters, logged every 10 s while one is on
	namespace vd1_ff_stats
	{
		inline std::atomic<u64> g_wb_skips{0};  // FFTRY: write-back rounds skipped on a busy cache lock
		inline std::atomic<u64> g_fast{0};      // faults the fast path handled
		inline std::atomic<u64> g_stock{0};     // faults it handed to the stock flush request
		inline std::atomic<u64> g_tries{0};     // FFLOCK: lock rounds taken again while a copy was still on the GPU
		inline std::atomic<u64> g_timeouts{0};  // FFLOCK: waits that ran out (the stock path took them)
		inline std::atomic<u64> g_last_log{0};
	}

	// vanillad1: X527: why vd1_flush_all_ready took or declined a fault, and why a copy was not ready (vd1_copy_done), counted
	// while VANILLAD1_FAULT_STATS is set; VKGSRender logs them every 10 s ("vanillad1: ff why 10s: ...")
	namespace vd1_ff_why
	{
		enum : u32
		{
			empty, retag_clean, retag_stock, notsync, always, range, excl_fb, notready, pending, ok,
			cd_nofence, cd_unsub, cd_timeout, cd_done, cd_set,
			count
		};

		inline std::atomic<u64> g[count]{};

		inline void bump(u32 r)
		{
			if (vd1_fault_stats_secs()) [[unlikely]]
			{
				g[r].fetch_add(1, std::memory_order_relaxed);
			}
		}
	}

	// vanillad1: X548.3 S2 census split: a game thread's fault books its own exclusive holds of the cache lock and the parts of
	// them, thread-local (VKGSRender.cpp on_access_violation sets tl_on for a non-RSX thread with RSXWAIT SP62=1 or EXPWB on,
	// and folds the numbers into the "RSXWAIT 10s holders" line and EXPWB's). With tl_on false a part costs one thread-local
	// test. Parts nest (classify holds a write-back and an unprotect when it flushes itself): each books its own time only.
	namespace vd1_xc
	{
		enum part : u32
		{
			p_classify,       // invalidate_range_impl_base (the fault's classification; the stock retag path's re-classify)
			p_writeback,      // flush_set: a transfer recorded (and submitted), imp_flush's event wait, the copy to guest memory
			p_unprotect,      // unprotect_set without its page protection calls: the ranges, the sections discarded
			p_protect,        // unprotect_set's page protection calls (mm_protect) under the exclusive lock
			p_shared_protect, // EXPWB: the same calls under the reader lock (not part of the exclusive hold)
			p_count
		};

		inline thread_local bool tl_on = false;
		inline thread_local u64 tl_x0 = 0;   // the exclusive hold's start (RSXWAIT SP62=1 only: the census mutex's lock)
		inline thread_local u64 tl_hold = 0; // exclusive holds summed over this fault (SP62=1 only)
		inline thread_local u64 tl_inner = 0;
		inline thread_local u64 tl_part[p_count]{};

		inline void reset()
		{
			tl_x0 = 0;
			tl_hold = 0;
			tl_inner = 0;
			for (u64& v : tl_part) v = 0;
		}

		inline void held()
		{
			if (tl_on) tl_x0 = utils::get_tsc();
		}

		inline void released()
		{
			if (tl_x0)
			{
				tl_hold += utils::get_tsc() - tl_x0;
				tl_x0 = 0;
			}
		}

#if VD1_NOINSTR
		// vanillad1: X548.3 V1: the census split compiled out: a part scope is nothing (no gate read, no clock)
		struct part_scope
		{
			explicit part_scope(u32) {}
			part_scope(const part_scope&) = delete;
			part_scope& operator=(const part_scope&) = delete;
		};
#else
		struct part_scope
		{
			u64 t0 = 0;
			u64 saved = 0;
			u32 k;

			explicit part_scope(u32 kind) : k(kind)
			{
				// vanillad1: X548.3 s2b: the global gate first (SP62=1 or EXPWB on): off, no thread-local test
				if (rsx::vd1_wait::g_xc_on.load(std::memory_order_relaxed) && tl_on) [[unlikely]]
				{
					t0 = utils::get_tsc();
					saved = tl_inner;
					tl_inner = 0;
				}
			}

			~part_scope()
			{
				if (t0) [[unlikely]]
				{
					const u64 dt = utils::get_tsc() - t0;
					tl_part[k] += dt - std::min(dt, tl_inner);
					tl_inner = saved + dt;
				}
			}

			part_scope(const part_scope&) = delete;
			part_scope& operator=(const part_scope&) = delete;
		};
#endif // VD1_NOINSTR
	}

	// vanillad1: fault fast path (X300.3): VANILLAD1_FAULT_FAST_WAIT_US=<n> (decimal, read once; default 1000, 0 = never wait):
	// how long a fault waits for a copy whose command buffer was submitted but has not finished on the GPU, before it falls
	// back to the stock flush request
	inline u64 vd1_fault_fast_wait_us()
	{
		static const u64 s_us = []() -> u64
		{
			const char* env = std::getenv("VANILLAD1_FAULT_FAST_WAIT_US");
			return (env && *env) ? std::strtoull(env, nullptr, 10) : 1000;
		}();

		// vanillad1: X301: live switch FFWAIT=<us> overrides the env's wait (0 = the env's, or 1000); vd1_ff_stats below
		if (const u32 live_us = vd1::live(vd1::lf::FFWAIT))
		{
			return live_us;
		}

		return s_us;
	}

	// vanillad1: fault fast path (X300.3): VANILLAD1_FAULT_FAST_WB=1 (read once): the RSX thread itself writes an eager copy
	// in VANILLAD1_FAULT_FAST back to guest memory and unprotects the section once the GPU has finished it, so the CPU
	// access that follows does not fault at all (VKGSRender::do_local_task)
	inline bool vd1_fault_fast_wb()
	{
		static const bool s_on = []()
		{
			const char* env = std::getenv("VANILLAD1_FAULT_FAST_WB");
			const bool on = env && *env == '1';
			if (on) rsx_log.notice("vanillad1: the RSX thread writes finished eager copies back (VANILLAD1_FAULT_FAST_WB=1)");
			return on;
		}();
		return s_on || vd1::live(vd1::lf::FFWB) != 0; // vanillad1: X301 p24: live switch FFWB, the same write-back
	}

	// vanillad1: fault fast path (X300.3): VANILLAD1_FAULT_FAST_EAGER=1 (read once): VANILLAD1_FAULT_FAST's ranges are read
	// back at every speculative point without the predictor and the per-frame cap (and _WB writes those copies back);
	// unset, the fast path uses the copies stock speculation makes
	inline bool vd1_fault_fast_eager()
	{
		static const bool s_on = []()
		{
			const char* env = std::getenv("VANILLAD1_FAULT_FAST_EAGER");
			const bool on = env && *env == '1';
			if (on) rsx_log.notice("vanillad1: eager readback in the VANILLAD1_FAULT_FAST ranges (VANILLAD1_FAULT_FAST_EAGER=1)");
			return on;
		}();
		return s_on || vd1::live(vd1::lf::FFEAGER) != 0; // vanillad1: X301 p25: live switch FFEAGER (FFWB acts only on eager copies)
	}

	// vanillad1: fault fast path (X300.3): sections the RSX thread wrote back itself (VANILLAD1_FAULT_FAST_WB)
	inline atomic_t<u64> g_vd1_fault_rsx_wb{0};

	// vanillad1: no re-lock (X300.3): VANILLAD1_FAULT_NOREARM=<lo>-<hi>[,...]. do_update does not re-lock a bound render
	// target overlapping a range after a CPU access flushed it (the next draw would otherwise re-arm the fault and the
	// CPU's next access flush it again); binding it again (prepare_rtts) or a blit locks it as usual. Unset = stock.
	inline bool vd1_fault_norearm_covers(const utils::address_range32& range)
	{
		static const auto s_ranges = vd1_env_ranges("VANILLAD1_FAULT_NOREARM", "bound render targets not re-locked after a CPU flush");
		// vanillad1: X301 p25: live switch FFNOREARM, the same rule over VANILLAD1_FAULT_FAST's ranges
		return (!s_ranges.empty() && vd1_ranges_overlap(s_ranges, range)) || (vd1::live(vd1::lf::FFNOREARM) && vd1_fault_fast_covers(range));
	}

	// vanillad1: WCB only range (P5): VANILLAD1_WCB_ONLY=<lo>-<hi>[,<lo>-<hi>...] (hex, read once). With Write Color
	// Buffers on, only colour targets overlapping a range are locked and written back; the rest
	// behave as with WCB off. Unset / unparsable = true for every range (stock). log: RSX thread only.
	inline bool vd1_wcb_covers(const utils::address_range32& range, bool log = false)
	{
		static const std::vector<std::pair<u32, u32>> s_ranges = []()
		{
			std::vector<std::pair<u32, u32>> out;
			const char* env = std::getenv("VANILLAD1_WCB_ONLY");
			if (!env || !*env) return out;
			for (const char* p = env;;)
			{
				char* rest = nullptr;
				const u32 lo = static_cast<u32>(std::strtoul(p, &rest, 16));
				u32 hi = 0;
				if (rest && *rest == '-') hi = static_cast<u32>(std::strtoul(rest + 1, &rest, 16));
				if (hi <= lo)
				{
					rsx_log.error("vanillad1: VANILLAD1_WCB_ONLY=%s not understood; every colour target written back", env);
					out.clear();
					return out;
				}
				out.emplace_back(lo, hi);
				if (!rest || *rest != ',') break;
				p = rest + 1;
			}
			for (const auto& [lo, hi] : out)
				rsx_log.notice("vanillad1: colour write-back only for 0x%x-0x%x (VANILLAD1_WCB_ONLY)", lo, hi);
			return out;
		}();

		if (s_ranges.empty() || !vd1::live(vd1::lf::B3)) return true; // vanillad1: live switch B3 (X302): on at boot when the env is set

		bool covered = false;
		for (const auto& [lo, hi] : s_ranges)
		{
			if (range.start < hi && range.end >= lo)
			{
				covered = true;
				break;
			}
		}

		if (log)
		{
			static std::unordered_map<u32, bool> s_seen;
			if (s_seen.size() < 256 && s_seen.emplace(range.start, covered).second)
				rsx_log.notice("vanillad1: colour target 0x%x-0x%x %s (VANILLAD1_WCB_ONLY)", range.start, range.end,
					covered ? "written back" : "not written back");
		}

		return covered;
	}

	template <typename derived_type, typename _traits>
	class texture_cache
	{
	public:
		using traits = _traits;

		using commandbuffer_type   = typename traits::commandbuffer_type;
		using section_storage_type = typename traits::section_storage_type;
		using image_resource_type  = typename traits::image_resource_type;
		using image_view_type      = typename traits::image_view_type;
		using image_storage_type   = typename traits::image_storage_type;
		using texture_format       = typename traits::texture_format;
		using viewable_image_type  = typename traits::viewable_image_type;

		using predictor_type       = texture_cache_predictor<traits>;
		using ranged_storage       = rsx::ranged_storage<traits>;
		using ranged_storage_block = typename ranged_storage::block_type;

		using copy_region_descriptor = copy_region_descriptor_base<typename traits::image_resource_type>;

	private:
		static_assert(std::is_base_of_v<rsx::cached_texture_section<section_storage_type, traits>, section_storage_type>, "section_storage_type must derive from rsx::cached_texture_section");

		/**
		 * Helper structs/enums
		 */

		// Keep track of cache misses to pre-emptively flush some addresses
		struct framebuffer_memory_characteristics
		{
			u32 misses;
			texture_format format;
		};

	public:
		//Struct to hold data on sections to be paged back onto cpu memory
		struct thrashed_set
		{
			bool violation_handled = false;
			bool flushed = false;
			bool invalidate_samplers = false;
			invalidation_cause cause;
			std::vector<section_storage_type*> sections_to_flush; // Sections to be flushed
			std::vector<section_storage_type*> sections_to_unprotect; // These sections are to be unpotected and discarded by caller
			std::vector<section_storage_type*> sections_to_exclude; // These sections are do be excluded from protection manipulation (subtracted from other sections)
			u32 num_flushable = 0;
			u32 num_excluded = 0;  // Sections-to-exclude + sections that would have been excluded but are false positives
			u32 num_discarded = 0;
			u64 cache_tag = 0;

			address_range32 fault_range;
			address_range32 invalidate_range;

			// vanillad1: fault stats (X300.3): the first section hit and what the flush did (filled with VANILLAD1_FAULT_STATS only)
			u32 vd1_base = 0;
			u32 vd1_size = 0;
			u32 vd1_fmt = 0;
			u16 vd1_w = 0;
			u16 vd1_h = 0;
			u8 vd1_ctx = 0;          // rsx::texture_upload_context of that section
			u8 vd1_nsec = 0;         // sections to flush + sections to unprotect
			u8 vd1_xfer = 0;         // GPU copies flush_set recorded (a section with no copy yet)
			u8 vd1_wb = 0;           // sections whose flush wrote GPU data to guest memory (new data since the lock)
			bool vd1_sync = false;   // every section to flush already held a readback copy (speculative)
			bool vd1_bound = false;  // a section to flush is flush_always (a bound render target)
			bool vd1_retag = false;  // flush_all found the cache changed since the fault and invalidated again

			void clear_sections()
			{
				sections_to_flush = {};
				sections_to_unprotect = {};
				sections_to_exclude = {};
				num_flushable = 0;
			}

			bool empty() const
			{
				return sections_to_flush.empty() && sections_to_unprotect.empty() && sections_to_exclude.empty();
			}

			bool is_flushed() const
			{
				return flushed || sections_to_flush.empty();
			}

#ifdef TEXTURE_CACHE_DEBUG
			void check_pre_sanity() const
			{
				usz flush_and_unprotect_count = sections_to_flush.size() + sections_to_unprotect.size();
				usz exclude_count = sections_to_exclude.size();

				//-------------------------
				// It is illegal to have only exclusions except when reading from a range with only RO sections
				ensure(flush_and_unprotect_count > 0 || exclude_count == 0 || cause.is_read());
				if (flush_and_unprotect_count == 0 && exclude_count > 0)
				{
					// double-check that only RO sections exists
					for (auto *tex : sections_to_exclude)
						ensure(tex->get_protection() == utils::protection::ro);
				}

				//-------------------------
				// Check that the number of sections we "found" matches the sections known to be in the fault range
				const auto min_overlap_fault_no_ro = tex_cache_checker.get_minimum_number_of_sections(fault_range);
				const auto min_overlap_invalidate_no_ro = tex_cache_checker.get_minimum_number_of_sections(invalidate_range);

				const u16 min_overlap_fault = min_overlap_fault_no_ro.first + (cause.is_read() ? 0 : min_overlap_fault_no_ro.second);
				const u16 min_overlap_invalidate = min_overlap_invalidate_no_ro.first + (cause.is_read() ? 0 : min_overlap_invalidate_no_ro.second);
				AUDIT(min_overlap_fault <= min_overlap_invalidate);

				const u16 min_flush_or_unprotect = min_overlap_fault;

				// we must flush or unprotect *all* sections that partially overlap the fault range
				ensure(flush_and_unprotect_count >= min_flush_or_unprotect);

				// result must contain *all* sections that overlap (completely or partially) the invalidation range
				ensure(flush_and_unprotect_count + exclude_count >= min_overlap_invalidate);
			}

			void check_post_sanity() const
			{
				AUDIT(is_flushed());

				// Check that the number of sections we "found" matches the sections known to be in the fault range
				tex_cache_checker.check_unprotected(fault_range, cause.is_read() && invalidation_keep_ro_during_read, true);

				// Check that the cache has the correct protections
				tex_cache_checker.verify();
			}
#endif // TEXTURE_CACHE_DEBUG
		};

		struct intersecting_set
		{
			rsx::simple_array<section_storage_type*> sections = {};
			address_range32 invalidate_range = {};
			bool has_flushables = false;
		};

		struct deferred_subresource : image_section_attributes_t
		{
			image_resource_type external_handle = 0;
			rsx::simple_array<copy_region_descriptor> sections_to_copy;
			texture_channel_remap_t remap;
			deferred_request_command op = deferred_request_command::nop;
			u32 external_ref_addr = 0;

			utils::address_range32 cache_range;
			bool do_not_cache = false;
			bool force_bg_load = false;

			using section_array_type = rsx::simple_array<copy_region_descriptor>;

			deferred_subresource() = default;

			//
			// Named constructor wrappers - tighten the API contracts a bit.
			// Replaces the giant ctor which was very error-prone and had many unused or conditionally used inputs.
			//

			// Single-section transfer. src_rect is in source image space, dst_rect in destination image space.
			static deferred_subresource create_copy(
				image_resource_type src,
				const image_section_attributes_t& attr,
				const coord3u& src_rect,
				const coord3u& dst_rect,
				rsx::surface_transform xform,
				const texture_channel_remap_t& remap,
				bool cyclic_reference = false)
			{
				ensure(src);

				deferred_subresource result{};
				static_cast<image_section_attributes_t&>(result) = attr;
				result.external_handle = src;
				result.op = cyclic_reference
					? deferred_request_command::copy_image_dynamic
					: deferred_request_command::copy_image_static;
				result.remap = remap;
				result.add_copy_region(src, src_rect, dst_rect, attr.address, xform);
				return result;
			}

			// Shorthand for transfers where the source and destination regions are equal.
			// xform allows to declare both as native or request conversion at the consumer side.
			static deferred_subresource create_copy(
				image_resource_type src,
				const image_section_attributes_t& attr,
				const coord3u& rect,
				rsx::surface_transform xform,
				const texture_channel_remap_t& remap,
				bool cyclic_reference = false)
			{
				return create_copy(src, attr, rect, rect, xform, remap, cyclic_reference);
			}

			// One large surface to be partitioned into cubemap faces.
			static deferred_subresource create_cubemap_unwrap(
				image_resource_type src,
				const position2u& src_offset,
				const image_section_attributes_t& attr,
				const texture_channel_remap_t& remap)
			{
				return make_unwrap(deferred_request_command::cubemap_unwrap, src, src_offset, attr, remap);
			}

			// One large surface to be partitioned into a 3D array.
			static deferred_subresource create_3d_unwrap(
				image_resource_type src,
				const position2u& src_offset,
				const image_section_attributes_t& attr,
				const texture_channel_remap_t& remap)
			{
				return make_unwrap(deferred_request_command::_3d_unwrap, src, src_offset, attr, remap);
			}

			// 2D section splat
			static deferred_subresource create_atlas_gather(
				const image_section_attributes_t& attr,
				section_array_type&& sections,
				const texture_channel_remap_t& remap,
				bool force_bg_load = false)
			{
				return make_gather(deferred_request_command::atlas_gather, attr, std::move(sections), remap, force_bg_load);
			}

			// Cubemap builder from discrete images per face and/or mip
			static deferred_subresource create_cubemap_gather(
				const image_section_attributes_t& attr,
				section_array_type&& sections,
				const texture_channel_remap_t& remap,
				bool force_bg_load = false)
			{
				return make_gather(deferred_request_command::cubemap_gather, attr, std::move(sections), remap, force_bg_load);
			}

			// 3D builder from discrete images per face and/or mip
			static deferred_subresource create_3d_gather(
				const image_section_attributes_t& attr,
				section_array_type&& sections,
				const texture_channel_remap_t& remap,
				bool force_bg_load = false)
			{
				return make_gather(deferred_request_command::_3d_gather, attr, std::move(sections), remap, force_bg_load);
			}

			// 2D mipchain builder
			static deferred_subresource create_mipmap_gather(
				const image_section_attributes_t& attr,
				section_array_type&& sections,
				const texture_channel_remap_t& remap,
				bool force_bg_load = false)
			{
				return make_gather(deferred_request_command::mipmap_gather, attr, std::move(sections), remap, force_bg_load);
			}

			void add_copy_region(
				image_resource_type src,
				const coord3u& src_rect,
				const coord3u& dst_rect,
				u32 base_addr = 0,
				flags32_t xform = rsx::surface_transform::identity,
				u8 level = 0)
			{
				sections_to_copy.push_back({
					.src = src,
					.xform = xform,
					.base_addr = base_addr,
					.level = level,
					.src_x = static_cast<u16>(src_rect.x),
					.src_y = static_cast<u16>(src_rect.y),
					.dst_x = static_cast<u16>(dst_rect.x),
					.dst_y = static_cast<u16>(dst_rect.y),
					.dst_z = static_cast<u16>(dst_rect.z),
					.src_w = static_cast<u16>(src_rect.width),
					.src_h = static_cast<u16>(src_rect.height),
					.dst_w = static_cast<u16>(dst_rect.width),
					.dst_h = static_cast<u16>(dst_rect.height),
				});
			}

			// Key layout:
			//   [00..15] width      - 4096 native, but res scaling can get this up to 64k.
			//   [16..31] height     - ditto
			//   [32..42] depth      - 512 max on RSX. One spare bit in case we ever expand 3D host-side.
			//   [43..47] mipmaps    - log2(4096) + 1 = 13 max. Allow upto 31.
			//   [48..55] gcm_format - only a few actual enumerants but the values are in the 0x80-0x9F range
			//   [56..60] op         - deferred_request_command, 10 values defined, allow upto 31
			//   [61..63] unused
			u64 encoded_properties() const
			{
				return (static_cast<u64>(width)) |
					(static_cast<u64>(height) << 16) |
					((static_cast<u64>(depth) & 0x7ff) << 32) |
					((static_cast<u64>(mipmaps) & 0x1f) << 43) |
					((static_cast<u64>(gcm_format) & 0xff) << 48) |
					((static_cast<u64>(op) & 0x1f) << 56);
			}

			viewable_image_type as_viewable() const
			{
				return static_cast<viewable_image_type>(external_handle);
			}

			image_resource_type src0() const
			{
				if (external_handle)
				{
					return external_handle;
				}

				if (!sections_to_copy.empty())
				{
					return sections_to_copy[0].src;
				}

				// Return typed null
				return external_handle;
			}

			position2u unwrap_offset() const
			{
				ensure(op == deferred_request_command::cubemap_unwrap || op == deferred_request_command::_3d_unwrap);
				ensure(sections_to_copy.size() == 1);
				const auto& section = sections_to_copy.front();
				return { section.src_x, section.src_y };
			}

			u8 exact_mip_count() const
			{
				switch (op)
				{
				case rsx::deferred_request_command::cubemap_unwrap:
					return static_cast<u8>(mipmaps);
				case rsx::deferred_request_command::mipmap_gather:
					return static_cast<u8>(sections_to_copy.size());
				default:
					break;
				}

				return 1 + sections_to_copy.reduce(0, FN(std::max<u8>(x, y.level)));
			}

		private:
			static void embed_src_offset(deferred_subresource& target, const position2u& offset)
			{
				ensure(target.sections_to_copy.empty());
				// Embed a single copy block with the src offsets.
				target.sections_to_copy.push_back({});
				target.sections_to_copy.back().src_x = static_cast<u16>(offset.x);
				target.sections_to_copy.back().src_y = static_cast<u16>(offset.y);
			}

			static deferred_subresource make_unwrap(
				deferred_request_command op,
				image_resource_type src,
				const position2u& src_offset,
				const image_section_attributes_t& attr,
				const texture_channel_remap_t& remap)
			{
				ensure(src);

				// Unwrap commands do not define sections by themselves. That data is autogenerated at the consumer site.
				deferred_subresource result{};
				static_cast<image_section_attributes_t&>(result) = attr;
				result.external_handle = src;
				result.op = op;
				result.remap = remap;
				embed_src_offset(result, src_offset);
				return result;
			}

			static deferred_subresource make_gather(
				deferred_request_command op,
				const image_section_attributes_t& attr,
				section_array_type&& sections,
				const texture_channel_remap_t& remap,
				bool force_bg_load)
			{
				deferred_subresource result{};
				static_cast<image_section_attributes_t&>(result) = attr;
				result.op = op;
				result.remap = remap;
				result.sections_to_copy = std::move(sections);
				result.force_bg_load = force_bg_load;
				return result;
			}
		};

		struct sampled_image_descriptor : public sampled_image_descriptor_base
		{
			// Lets the templated helpers in texture_cache_helpers.h name the deferred type.
			using deferred_subresource_type = deferred_subresource;

			image_view_type image_handle = 0;
			deferred_subresource external_subresource_desc = {};
			bool flag = false;

			sampled_image_descriptor() = default;

			sampled_image_descriptor(
				image_view_type handle,
				texture_upload_context ctx,
				rsx::format_class ftype,
				size3f scale,
				rsx::texture_dimension_extended type,
				u32 ref_address_,
				bool cyclic_reference = false,
				u8 msaa_samples = 1)
			{
				image_handle = handle;
				upload_context = ctx;
				format_class = ftype;
				is_cyclic_reference = cyclic_reference;
				image_type = type;
				samples = msaa_samples;
				ref_address = ref_address_;

				texcoord_xform.scale[0] = scale.width;
				texcoord_xform.scale[1] = scale.height;
				texcoord_xform.scale[2] = scale.depth;
				texcoord_xform.bias[0] = 0.;
				texcoord_xform.bias[1] = 0.;
				texcoord_xform.bias[2] = 0.;
				texcoord_xform.clamp = false;
			}

			sampled_image_descriptor(
				deferred_subresource&& desc,
				texture_upload_context ctx,
				rsx::format_class ftype,
				size3f scale,
				rsx::texture_dimension_extended type,
				u32 ref_address_)
			{
				external_subresource_desc = std::move(desc);

				image_handle = 0;
				upload_context = ctx;
				format_class = ftype;
				image_type = type;
				ref_address = ref_address_;

				texcoord_xform.scale[0] = scale.width;
				texcoord_xform.scale[1] = scale.height;
				texcoord_xform.scale[2] = scale.depth;
				texcoord_xform.bias[0] = 0.;
				texcoord_xform.bias[1] = 0.;
				texcoord_xform.bias[2] = 0.;
				texcoord_xform.clamp = false;
			}

			inline bool section_fills_target(const copy_region_descriptor& cpy) const
			{
				return cpy.dst_x == 0 && cpy.dst_y == 0 &&
					cpy.dst_w == external_subresource_desc.width && cpy.dst_h == external_subresource_desc.height;
			}

			inline bool section_is_transfer_only(const copy_region_descriptor& cpy) const
			{
				return cpy.src_w == cpy.dst_w && cpy.src_h == cpy.dst_h;
			}

			void simplify()
			{
				if (external_subresource_desc.op != deferred_request_command::atlas_gather)
				{
					// Only atlas simplification supported for now
					return;
				}

				auto& sections = external_subresource_desc.sections_to_copy;
				if (sections.size() > 1)
				{
					// GPU image copies are expensive, cull unnecessary transfers if possible
					for (auto idx = sections.size() - 1; idx >= 1; idx--)
					{
						if (section_fills_target(sections[idx]))
						{
							const auto remaining = sections.size() - idx;
							std::memmove(
								sections.data(),
								&sections[idx],
								remaining * sizeof(sections[0])
							);
							sections.resize(remaining);
							break;
						}
					}
				}

				// Optimizations in the straightforward methods copy_image_static and copy_image_dynamic make them preferred over the atlas method
				if (sections.size() == 1 && section_fills_target(sections[0]))
				{
					const auto& cpy = sections[0];
					external_subresource_desc.external_ref_addr = cpy.base_addr;

					if (section_is_transfer_only(cpy))
					{
						// Change the command to copy_image_static
						external_subresource_desc.external_handle = cpy.src;
						external_subresource_desc.op = deferred_request_command::copy_image_static;
					}
					else
					{
						// Blit op is a semantic variant of the copy and atlas ops.
						// We can simply reuse the atlas handler for this for now, but this allows simplification.
						external_subresource_desc.op = deferred_request_command::blit_image_static;
					}
				}
			}

			// Returns true if at least threshold% is covered in pixels
			bool atlas_covers_target_area(int threshold) const
			{
				const int target_area = (external_subresource_desc.width * external_subresource_desc.height * external_subresource_desc.depth * threshold) / 100;
				int covered_area = 0;
				areai bbox{smax, smax, 0, 0};

				for (const auto& section : external_subresource_desc.sections_to_copy)
				{
					if (section.level != 0)
					{
						// Ignore other slices other than mip0
						continue;
					}

					// Calculate virtual Y coordinate
					const auto dst_y = (section.dst_z * external_subresource_desc.height) + section.dst_y;

					// Add this slice's dimensions to the total
					covered_area += section.dst_w * section.dst_h;

					// Extend the covered bbox
					bbox.x1 = std::min<int>(section.dst_x, bbox.x1);
					bbox.x2 = std::max<int>(section.dst_x + section.dst_w, bbox.x2);
					bbox.y1 = std::min<int>(dst_y, bbox.y1);
					bbox.y2 = std::max<int>(dst_y + section.dst_h, bbox.y2);
				}

				if (covered_area < target_area)
				{
					return false;
				}

				if (const auto bounds_area = bbox.width() * bbox.height();
					bounds_area < target_area)
				{
					return false;
				}

				return true;
			}

			u32 encoded_component_map() const override
			{
				if (image_handle)
				{
					return image_handle->encoded_component_map();
				}

				return 0;
			}

			bool validate() const
			{
				return (image_handle || external_subresource_desc.op != deferred_request_command::nop);
			}

			/**
			 * Returns a boolean true/false if the descriptor is expired
			 * Optionally returns a second variable that contains the surface reference.
			 * The surface reference can be used to insert a texture barrier or inject a deferred resource
			 */
			template <typename surface_store_type, typename surface_type = typename surface_store_type::surface_type>
			std::pair<bool, surface_type> is_expired(surface_store_type& surface_cache)
			{
				if (upload_context != rsx::texture_upload_context::framebuffer_storage)
				{
					return {};
				}

				// Expired, but may still be valid. Check if the texture is still accessible
				auto ref_image = image_handle ? image_handle->image() : external_subresource_desc.external_handle;
				surface_type surface = dynamic_cast<surface_type>(ref_image);

				// Try and grab a cache reference in case of MSAA resolve target or compositing op
				if (!surface)
				{
					if (!(surface = surface_cache.get_surface_at(ref_address)))
					{
						// Surface cache does not have our image. Two possibilities:
						// 1. It was never a real RTT, just some op like dynamic/static-copy/composite request. image_ref is null in such cases.
						// 2. It was real but probably deleted some time ago and we have a bogus pointer. Discard it in this case.
						if (!ref_image)
						{
							// Compositing op. Just ignore expiry for now
							return {};
						}

						// We have a real image but surface cache says it doesn't exist any more. Force a reupload.
						// Normally the global samplers dirty flag should have been set to invalidate all references.
						ensure(external_subresource_desc.op == deferred_request_command::nop);
						rsx_log.warning("Renderer is holding a stale reference to a surface that no longer exists!");
						return { true, nullptr };
					}
				}

				ensure(surface);
				if (!ref_image || surface->get_surface(rsx::surface_access::gpu_reference) == ref_image)
				{
					// Same image, so configuration did not change.
					if (surface_cache.cache_tag <= surface_cache_tag &&
						surface->last_use_tag <= surface_cache_tag)
					{
						external_subresource_desc.do_not_cache = false;
						return {};
					}

					// Image was written to since last bind. Insert texture barrier.
					surface_cache_tag = surface->last_use_tag;
					is_cyclic_reference = surface_cache.address_is_bound(ref_address);
					external_subresource_desc.do_not_cache = is_cyclic_reference;

					switch (external_subresource_desc.op)
					{
					case deferred_request_command::copy_image_dynamic:
					case deferred_request_command::copy_image_static:
						external_subresource_desc.op = (is_cyclic_reference) ? deferred_request_command::copy_image_dynamic : deferred_request_command::copy_image_static;
						[[ fallthrough ]];
					default:
						return { false, surface };
					}
				}

				// Reupload
				return { true, nullptr };
			}
		};


	protected:

		/**
		 * Variable declarations
		 */

#if VD1_NOINSTR
		// vanillad1: X548.3 V1: the census compiled out: stock's plain lock. EXPWB's downgrade / upgrade are the lock's own.
		shared_mutex m_cache_mutex;
		using vd1_cache_mutex_t = shared_mutex;
		void vd1_cache_downgrade() { m_cache_mutex.lock_downgrade(); }
		bool vd1_cache_try_upgrade() { return m_cache_mutex.try_lock_upgrade(); }
#else
		// vanillad1: X548.3 build W: the lock notes its exclusive holder for RSXWAIT's census (SP62=1 only; shared holders not)
		// vanillad1: X548.3 S2 census split: with SP62=1 a game thread's fault also times its own exclusive hold (vd1_xc held /
		// released, thread-local, only while its tl_on is set); EXPWB turns its hold into a reader lock and back (vd1_downgrade,
		// vd1_try_upgrade: no other writer can run in between, see vd1_expwb_flush_all)
		struct vd1_census_mutex // shared_mutex is final: held, not derived
		{
			shared_mutex m;
			void lock() { m.lock(); if (rsx::vd1_wait::mode() == 1) [[unlikely]] { rsx::vd1_wait::note_holder(); vd1_xc::held(); } }
			bool try_lock() { if (!m.try_lock()) return false; if (rsx::vd1_wait::mode() == 1) [[unlikely]] { rsx::vd1_wait::note_holder(); vd1_xc::held(); } return true; }
			void unlock() { if (rsx::vd1_wait::holder_noted()) [[unlikely]] { vd1_xc::released(); rsx::vd1_wait::clear_holder(); } m.unlock(); }
			void lock_shared() { m.lock_shared(); }
			bool try_lock_shared() { return m.try_lock_shared(); }
			void unlock_shared() { m.unlock_shared(); }
			operator shared_mutex&() { return m; } // reader_lock (shared: not noted)

			// The exclusive hold becomes a reader lock at once (writers already queued stay queued; new readers get in while
			// none is queued)
			void vd1_downgrade() { if (rsx::vd1_wait::holder_noted()) [[unlikely]] { vd1_xc::released(); rsx::vd1_wait::clear_holder(); } m.lock_downgrade(); }
			// The reader lock becomes the exclusive one only if this is the last reader: no queued writer gets in first
			bool vd1_try_upgrade() { if (!m.try_lock_upgrade()) return false; if (rsx::vd1_wait::mode() == 1) [[unlikely]] { rsx::vd1_wait::note_holder(); vd1_xc::held(); } return true; }
		};
		vd1_census_mutex m_cache_mutex;
		using vd1_cache_mutex_t = vd1_census_mutex; // vanillad1: X548.3 V1: the lock's type and EXPWB's two calls, either form
		void vd1_cache_downgrade() { m_cache_mutex.vd1_downgrade(); }
		bool vd1_cache_try_upgrade() { return m_cache_mutex.vd1_try_upgrade(); }
#endif // VD1_NOINSTR

		// vanillad1: RSX timers (P3): time the RSX thread blocked on m_cache_mutex (debug overlay only). A pre-wait:
		// try the lock; only when it is taken, a timed lock / unlock, then the site locks as usual.
		// vanillad1: X548.1 instruments: also with RSXWAIT (live SP62=1), booked there as a lock wait (an OS wait after a short spin)
		void vd1_wait_cache_mutex(bool exclusive)
		{
#if VD1_NOINSTR
			// vanillad1: X548.3 V1: stock's form (the profiler's own pre-wait; FRAME / RSXWAIT and the census compiled out)
			auto* rsxthr = rsx::get_current_renderer();
			if (!rsxthr || !rsxthr->profiling_enabled() || !rsxthr->is_current_thread()) [[likely]]
			{
				return;
			}

			if (exclusive ? m_cache_mutex.try_lock() : m_cache_mutex.try_lock_shared())
			{
				exclusive ? m_cache_mutex.unlock() : m_cache_mutex.unlock_shared();
				return;
			}

			const u64 t0 = get_system_time();
			if (exclusive)
			{
				m_cache_mutex.lock();
				m_cache_mutex.unlock();
			}
			else
			{
				m_cache_mutex.lock_shared();
				m_cache_mutex.unlock_shared();
			}
			rsxthr->get_stats().vd1_cachewait += static_cast<s64>(get_system_time() - t0);
#else
			// vanillad1: X548.3 build W: timed whenever FRAME runs (SP62 != 2), so FRAME 5s carries the lock in play (was SP62=1 only)
			const bool vd1_rw = rsx::vd1_wait::tl_rsx && rsx::vd1_wait::mode() != 2;
			auto* rsxthr = rsx::get_current_renderer();
			if (!rsxthr || !(rsxthr->profiling_enabled() || vd1_rw) || !rsxthr->is_current_thread()) [[likely]]
			{
				return;
			}

			if (exclusive ? m_cache_mutex.try_lock() : m_cache_mutex.try_lock_shared())
			{
				exclusive ? m_cache_mutex.unlock() : m_cache_mutex.unlock_shared();
				return;
			}

			rsx::vd1_wait::scope vd1_ws(rsx::vd1_wait::k_lock, rsx::vd1_wait::ls_texcache, rsx::vd1_wait::m_sleep);
			const bool vd1_census = rsx::vd1_wait::mode() == 1; // vanillad1: X548.3 build W: who holds it, as noted now
			const rsx::vd1_wait::holder_snap vd1_h = vd1_census ? rsx::vd1_wait::snap_holder() : rsx::vd1_wait::holder_snap{};
			const u64 vd1_c0 = vd1_census ? utils::get_tsc() : 0;
			const u64 t0 = get_system_time();
			if (exclusive)
			{
				m_cache_mutex.lock();
				m_cache_mutex.unlock();
			}
			else
			{
				m_cache_mutex.lock_shared();
				m_cache_mutex.unlock_shared();
			}
			if (vd1_census) rsx::vd1_wait::count_holder(vd1_h, utils::get_tsc() - vd1_c0); // vanillad1: X548.3 build W
			if (rsxthr->profiling_enabled()) rsxthr->get_stats().vd1_cachewait += static_cast<s64>(get_system_time() - t0); // vanillad1: X548.1: the profiler's own
#endif // VD1_NOINSTR
		}
		ranged_storage m_storage;
		std::unordered_multimap<u32, std::pair<deferred_subresource, image_view_type>> m_temporary_subresource_cache;
		std::vector<image_view_type> m_uncached_subresources;
		predictor_type m_predictor;

		atomic_t<u64> m_cache_update_tag = {0};

		address_range32 read_only_range;
		address_range32 no_access_range;

		//Map of messages to only emit once
		std::unordered_set<std::string> m_once_only_messages_set;

		//Set when a shader read-only texture data suddenly becomes contested, usually by fbo memory
		bool read_only_tex_invalidate = false;

		//Store of all objects in a flush_always state. A lazy readback is attempted every draw call
		std::unordered_map<address_range32, section_storage_type*> m_flush_always_cache;
		u64 m_flush_always_update_timestamp = 0;

		// vanillad1: fault fast path (X300.3): eager copies the RSX thread writes back once done (VANILLAD1_FAULT_FAST_WB);
		// touched under the exclusive m_cache_mutex, on the RSX thread only
		std::vector<section_storage_type*> m_vd1_wb_pending;

		// vanillad1: X527.14 RB32: pages of tiny read-back targets waiting for their copies (vd1_rb32_writeback); RSX thread only
		std::vector<u32> m_vd1_rb32_pages;

		//Memory usage
		const u32 m_max_zombie_objects = 64; //Limit on how many texture objects to keep around for reuse after they are invalidated

		//Other statistics
		atomic_t<u32> m_flushes_this_frame = { 0 };
		atomic_t<u32> m_misses_this_frame  = { 0 };
		atomic_t<u32> m_speculations_this_frame = { 0 };
		atomic_t<u32> m_unavoidable_hard_faults_this_frame = { 0 };
		atomic_t<u32> m_texture_upload_calls_this_frame = { 0 };
		atomic_t<u32> m_texture_upload_misses_this_frame = { 0 };
		atomic_t<u32> m_texture_copies_ellided_this_frame = { 0 };
		static const u32 m_predict_max_flushes_per_frame = 50; // Above this number the predictions are disabled

		// Invalidation
		static const bool invalidation_ignore_unsynchronized = true; // If true, unsynchronized sections don't get forcefully flushed unless they overlap the fault range
		static const bool invalidation_keep_ro_during_read = true; // If true, RO sections are not invalidated during read faults




		/**
		 * Virtual Methods
		 */
		virtual image_view_type create_temporary_subresource_view(commandbuffer_type&, const deferred_subresource& desc) = 0;
		virtual void release_temporary_subresource(image_view_type rsc) = 0;
		virtual section_storage_type* create_new_texture(commandbuffer_type&, const address_range32 &rsx_range, u16 width, u16 height, u16 depth, u16 mipmaps, u32 pitch, u32 gcm_format,
			rsx::texture_upload_context context, rsx::texture_dimension_extended type, bool swizzled, component_order swizzle_flags, rsx::flags32_t flags) = 0;
		virtual section_storage_type* upload_image_from_cpu(commandbuffer_type&, const address_range32 &rsx_range, u16 width, u16 height, u16 depth, u16 mipmaps, u32 pitch, u32 gcm_format, texture_upload_context context,
			const std::vector<rsx::subresource_layout>& subresource_layout, rsx::texture_dimension_extended type, bool swizzled) = 0;
		virtual section_storage_type* create_nul_section(commandbuffer_type&, const address_range32 &rsx_range, const image_section_attributes_t& attrs, const GCM_tile_reference& tile, bool memory_load) = 0;
		virtual void set_component_order(section_storage_type& section, u32 gcm_format, component_order expected) = 0;
		virtual void insert_texture_barrier(commandbuffer_type&, image_storage_type* tex, bool strong_ordering = true) = 0;
		virtual image_view_type generate_cubemap_from_images(commandbuffer_type&, const deferred_subresource& desc) = 0;
		virtual image_view_type generate_3d_from_2d_images(commandbuffer_type&, const deferred_subresource& desc) = 0;
		virtual image_view_type generate_reinterpreted_from_surface(commandbuffer_type&, const deferred_subresource&) { return {}; } // vanillad1: LUT on the GPU (X302): Vulkan only
		virtual image_view_type generate_atlas_from_images(commandbuffer_type&, const deferred_subresource& desc) = 0;
		virtual image_view_type generate_2d_mipmaps_from_images(commandbuffer_type&, const deferred_subresource& desc) = 0;
		virtual void update_image_contents(commandbuffer_type&, image_view_type dst, const deferred_subresource& desc) = 0;
		virtual bool render_target_format_is_compatible(image_storage_type* tex, u32 gcm_format) = 0;
		virtual void prepare_for_dma_transfers(commandbuffer_type&) = 0;
		virtual void cleanup_after_dma_transfers(commandbuffer_type&) = 0;

	public:
		virtual void destroy() = 0;
		virtual bool is_depth_texture(u32, u32) = 0;
		virtual void on_section_destroyed(section_storage_type& /*section*/)
		{}


	protected:
		/**
		 * Helpers
		 */
		// vanillad1: X527.15 SP21: why the tag moved (counted while SP5 is on; the "tsmemo 10s" line): 0 other, 1 flush_set,
		// 2 invalidate, 3 lock_memory_region, 4 a new section, 5-7 blits, 8 a new texture, 9 a DMA-only section
		std::array<atomic_t<u32>, 10> m_vd1_tag_why{};

		inline void update_cache_tag(u32 vd1_why = 0)
		{
			m_cache_update_tag = rsx::get_shared_tag();
			if (vd1::live(vd1::lf::SP5)) [[unlikely]] m_vd1_tag_why[vd1_why < 10 ? vd1_why : 0]++;
		}

		template <typename CharT, usz N, typename... Args>
		void emit_once(bool error, const CharT(&fmt)[N], const Args&... params)
		{
			const auto result = m_once_only_messages_set.emplace(fmt::format(fmt, params...));
			if (!result.second)
				return;

			if (error)
				rsx_log.error("%s", *result.first);
			else
				rsx_log.warning("%s", *result.first);
		}

		template <typename CharT, usz N, typename... Args>
		void err_once(const CharT(&fmt)[N], const Args&... params)
		{
			emit_once(true, fmt, params...);
		}

		template <typename CharT, usz N, typename... Args>
		void warn_once(const CharT(&fmt)[N], const Args&... params)
		{
			emit_once(false, fmt, params...);
		}

		/**
		 * Internal implementation methods and helpers
		 */

		inline bool region_intersects_cache(const address_range32 &test_range, bool is_writing)
		{
			AUDIT(test_range.valid());

			// Quick range overlaps with cache tests
			if (!is_writing)
			{
				if (!no_access_range.valid() || !test_range.overlaps(no_access_range))
					return false;
			}
			else
			{
				if (!read_only_range.valid() || !test_range.overlaps(read_only_range))
				{
					//Doesnt fall in the read_only textures range; check render targets
					if (!no_access_range.valid() || !test_range.overlaps(no_access_range))
						return false;
				}
			}

			// Check that there is at least one valid (locked) section in the test_range
			vd1_wait_cache_mutex(false);
			reader_lock lock(m_cache_mutex);
			if (m_storage.range_begin(test_range, locked_range, true) == m_storage.range_end())
				return false;

			// We do intersect the cache
			return true;
		}

		/**
		 * Section invalidation
		 */
	private:
		template <typename ...Args>
		void flush_set(commandbuffer_type& cmd, thrashed_set& data, std::function<void()> on_data_transfer_completed, Args&&... extras)
		{
			AUDIT(!data.flushed);
			rsx::vd1_wait::tag vd1_tag(rsx::vd1_wait::cs_readback, data.fault_range.start); // vanillad1: X548.1 instruments: the RSX thread's own readback
			const vd1_xc::part_scope vd1_xps(vd1_xc::p_writeback); // vanillad1: X548.3 S2 census split

			if (data.sections_to_flush.size() > 1)
			{
				// Sort with oldest data first
				// Ensures that new data tramples older data
				std::sort(data.sections_to_flush.begin(), data.sections_to_flush.end(), FN(x->last_write_tag < y->last_write_tag));
			}

			rsx::simple_array<section_storage_type*> sections_to_transfer;
			for (auto &surface : data.sections_to_flush)
			{
				if (!surface->is_synchronized())
				{
					sections_to_transfer.push_back(surface);
				}
				else if (surface->get_memory_read_flags() == rsx::memory_read_flags::flush_always)
				{
					// This region is set to always read from itself (unavoidable hard sync)
					const auto ROP_timestamp = rsx::get_current_renderer()->ROP_sync_timestamp;
					if (ROP_timestamp > surface->get_sync_timestamp())
					{
						sections_to_transfer.push_back(surface);
					}
				}
			}

			// vanillad1: fault stats (X300.3)
			const bool vd1_stats = vd1_fault_stats_secs() != 0;
			if (vd1_stats) [[unlikely]]
			{
				data.vd1_xfer = static_cast<u8>(std::min<usz>(255, data.vd1_xfer + sections_to_transfer.size()));
			}

			if (!sections_to_transfer.empty())
			{
				// Batch all hard faults together
				prepare_for_dma_transfers(cmd);

				for (auto &surface : sections_to_transfer)
				{
					surface->copy_texture(cmd, true, std::forward<Args>(extras)...);
				}

				cleanup_after_dma_transfers(cmd);
			}

			if (on_data_transfer_completed)
			{
				on_data_transfer_completed();
			}

			for (auto &surface : data.sections_to_flush)
			{
				// vanillad1: fault stats (X300.3): the flush below writes the surface to guest memory (new GPU data since the lock)
				if (vd1_stats && !surface->is_flushed() && surface->should_flush() && data.vd1_wb < 255) [[unlikely]]
				{
					data.vd1_wb++;
				}

				surface->flush();

				// Exclude this region when flushing other sections that should not trample it
				// If we overlap an excluded RO, set it as dirty
				for (auto &other : data.sections_to_exclude)
				{
					AUDIT(other != surface);
					if (!other->is_flushable())
					{
						if (other->overlaps(*surface, section_bounds::confirmed_range))
						{
							// This should never happen. It will raise exceptions later due to a dirty region being locked
							rsx_log.error("Excluded region overlaps with flushed surface!");
							other->set_dirty(true);
						}
					}
					else if(surface->last_write_tag > other->last_write_tag)
					{
						other->add_flush_exclusion(surface->get_confirmed_range());
					}
				}
			}

			// Resync any exclusions that do not require flushing
			rsx::simple_array<section_storage_type*> surfaces_to_inherit;
			for (auto& surface : data.sections_to_exclude)
			{
				if (surface->get_context() != texture_upload_context::framebuffer_storage)
				{
					continue;
				}

				// Check for any 'newer' flushed overlaps. Memory must be re-acquired to avoid holding stale contents
				// Note that the surface cache inheritance will minimize the impact
				surfaces_to_inherit.clear();

				for (auto& flushed_surface : data.sections_to_flush)
				{
					if (flushed_surface->get_context() != texture_upload_context::framebuffer_storage ||
						flushed_surface->last_write_tag <= surface->last_write_tag ||
						!flushed_surface->get_confirmed_range().overlaps(surface->get_confirmed_range()))
					{
						continue;
					}

					surfaces_to_inherit.push_back(flushed_surface);
				}

				surface->sync_surface_memory(surfaces_to_inherit);
			}

			data.flushed = true;
			update_cache_tag(1);
		}


		// Merges the protected ranges of the sections in "sections" into "result"
		void merge_protected_ranges(address_range_vector32 &result, const std::vector<section_storage_type*> &sections)
		{
			result.reserve(result.size() + sections.size());

			// Copy ranges to result, merging them if possible
			for (const auto &section : sections)
			{
				ensure(section->is_locked(true));
				const auto &new_range = section->get_locked_range();
				AUDIT(new_range.is_page_range());

				result.merge(new_range);
			}
		}

		// vanillad1: X548.3 S2 EXPWB: unprotect_set's two halves as members, so vd1_expwb_flush_all can make the page protection
		// calls under the reader lock and the discards under the exclusive one; unprotect_set runs both as before, in the same order
		static void vd1_protect_ranges(address_range_vector32& _set, utils::protection _prot)
		{
			//u32 count = 0;
			for (auto &range : _set)
			{
				if (range.valid())
				{
					rsx::memory_protect(range, _prot);
					//count++;
				}
			}
			//rsx_log.error("Set protection of %d blocks to 0x%x", count, static_cast<u32>(prot));
		}

		void vd1_unprotect_discard(thrashed_set& data)
		{
			auto discard_set = [](std::vector<section_storage_type*>& _set)
			{
				for (auto* section : _set)
				{
					ensure(section->is_flushed() || section->is_dirty());

					section->discard(/*set_dirty*/ false);
				}
			};

			discard_set(data.sections_to_unprotect);
			discard_set(data.sections_to_flush);

#ifdef TEXTURE_CACHE_DEBUG
			// Check that the cache looks sane
			data.check_post_sanity();
#endif // TEXTURE_CACHE_DEBUG
		}

		// NOTE: It is *very* important that data contains exclusions for *all* sections that overlap sections_to_unprotect/flush
		//       Otherwise the page protections will end up incorrect and things will break!
		// vanillad1: X548.3 S2 EXPWB: with vd1_rw / vd1_ro given, the ranges are only computed and handed out (nothing protected,
		// nothing discarded): the caller runs vd1_protect_ranges (rw, then ro) and vd1_unprotect_discard itself
		void unprotect_set(thrashed_set& data, address_range_vector32* vd1_rw = nullptr, address_range_vector32* vd1_ro = nullptr)
		{
			const vd1_xc::part_scope vd1_xps(vd1_xc::p_unprotect); // vanillad1: X548.3 S2 census split

			// Sanity checks
			AUDIT(data.fault_range.is_page_range());
			AUDIT(data.invalidate_range.is_page_range());
			AUDIT(data.is_flushed());

			// Merge ranges to unprotect
			address_range_vector32 ranges_to_unprotect;
			address_range_vector32 ranges_to_protect_ro;
			ranges_to_unprotect.reserve(data.sections_to_unprotect.size() + data.sections_to_flush.size() + data.sections_to_exclude.size());

			merge_protected_ranges(ranges_to_unprotect, data.sections_to_unprotect);
			merge_protected_ranges(ranges_to_unprotect, data.sections_to_flush);
			AUDIT(!ranges_to_unprotect.empty());

			// Apply exclusions and collect ranges of excluded pages that need to be reprotected RO (i.e. only overlap RO regions)
			if (!data.sections_to_exclude.empty())
			{
				ranges_to_protect_ro.reserve(data.sections_to_exclude.size());

				u32 no_access_count = 0;
				for (const auto &excluded : data.sections_to_exclude)
				{
					ensure(excluded->is_locked(true));
					address_range32 exclusion_range = excluded->get_locked_range();

					// We need to make sure that the exclusion range is *inside* invalidate range
					exclusion_range.intersect(data.invalidate_range);

					// Sanity checks
					AUDIT(exclusion_range.is_page_range());
					AUDIT((data.cause.is_read() && !excluded->is_flushable()) || data.cause.skip_fbos() || !exclusion_range.overlaps(data.fault_range));

					// Apply exclusion
					ranges_to_unprotect.exclude(exclusion_range);

					// Keep track of RO exclusions
					// TODO ruipin: Bug here, we cannot add the whole exclusion range to ranges_to_reprotect, only the part inside invalidate_range
					utils::protection prot = excluded->get_protection();
					if (prot == utils::protection::ro)
					{
						ranges_to_protect_ro.merge(exclusion_range);
					}
					else if (prot == utils::protection::no)
					{
						no_access_count++;
					}
					else
					{
						fmt::throw_exception("Unreachable");
					}
				}

				// Exclude NA ranges from ranges_to_reprotect_ro
				if (no_access_count > 0 && !ranges_to_protect_ro.empty())
				{
					for (auto &exclusion : data.sections_to_exclude)
					{
						if (exclusion->get_protection() != utils::protection::ro)
						{
							ranges_to_protect_ro.exclude(exclusion->get_locked_range());
						}
					}
				}
			}
			AUDIT(!ranges_to_unprotect.empty());

			// Exclude the fault range if told to do so (this means the fault_range got unmapped or is otherwise invalid)
			if (data.cause.keep_fault_range_protection())
			{
				ranges_to_unprotect.exclude(data.fault_range);
				ranges_to_protect_ro.exclude(data.fault_range);

				AUDIT(!ranges_to_unprotect.overlaps(data.fault_range));
				AUDIT(!ranges_to_protect_ro.overlaps(data.fault_range));
			}
			else
			{
				AUDIT(ranges_to_unprotect.inside(data.invalidate_range));
				AUDIT(ranges_to_protect_ro.inside(data.invalidate_range));
			}
			AUDIT(!ranges_to_protect_ro.overlaps(ranges_to_unprotect));

			if (vd1_rw) [[unlikely]] // vanillad1: X548.3 S2 EXPWB: the ranges only
			{
				*vd1_rw = std::move(ranges_to_unprotect);
				*vd1_ro = std::move(ranges_to_protect_ro);
				return;
			}

			// Unprotect and discard
			{
				const vd1_xc::part_scope vd1_xpp(vd1_xc::p_protect); // vanillad1: X548.3 S2 census split
				vd1_protect_ranges(ranges_to_unprotect, utils::protection::rw);
				vd1_protect_ranges(ranges_to_protect_ro, utils::protection::ro);
			}

			vd1_unprotect_discard(data);
		}

		// Return a set containing all sections that should be flushed/unprotected/reprotected
		atomic_t<u64> m_last_section_cache_tag = 0;
		intersecting_set get_intersecting_set(const address_range32 &fault_range)
		{
			AUDIT(fault_range.is_page_range());

			const u64 cache_tag = ++m_last_section_cache_tag;

			intersecting_set result = {};
			address_range32 &invalidate_range = result.invalidate_range;
			invalidate_range = fault_range; // Sections fully inside this range will be invalidated, others will be deemed false positives

			// Loop through cache and find pages that overlap the invalidate_range
			u32 last_dirty_block = -1;
			bool repeat_loop = false;

			auto It = m_storage.range_begin(invalidate_range, locked_range, true); // will iterate through locked sections only
			while (It != m_storage.range_end())
			{
				const u32 base = It.get_block().get_start();

				// On the last loop, we stop once we're done with the last dirty block
				if (!repeat_loop && base > last_dirty_block) // note: blocks are iterated in order from lowest to highest base address
					break;

				auto &tex = *It;

				AUDIT(tex.is_locked()); // we should be iterating locked sections only, but just to make sure...
				AUDIT(tex.cache_tag != cache_tag || last_dirty_block != umax); // cache tag should not match during the first loop

				if (tex.cache_tag != cache_tag) //flushable sections can be 'clean' but unlocked. TODO: Handle this better
				{
					const rsx::section_bounds bounds = tex.get_overlap_test_bounds();

					if (locked_range == bounds || tex.overlaps(invalidate_range, bounds))
					{
						const auto new_range = tex.get_min_max(invalidate_range, bounds).to_page_range();
						AUDIT(new_range.is_page_range() && invalidate_range.inside(new_range));

						// The various chaining policies behave differently
						bool extend_invalidate_range = tex.overlaps(fault_range, bounds);

						// Extend the various ranges
						if (extend_invalidate_range && new_range != invalidate_range)
						{
							if (new_range.end > invalidate_range.end)
								It.set_end(new_range.end);

							invalidate_range = new_range;
							repeat_loop = true; // we will need to repeat the loop again
							last_dirty_block = base; // stop the repeat loop once we finish this block
						}

						// Add texture to result, and update its cache tag
						tex.cache_tag = cache_tag;
						result.sections.push_back(&tex);

						if (tex.is_flushable())
						{
							result.has_flushables = true;
						}
					}
				}

				// Iterate
				It++;

				// repeat_loop==true means some blocks are still dirty and we need to repeat the loop again
				if (repeat_loop && It == m_storage.range_end())
				{
					It = m_storage.range_begin(invalidate_range, locked_range, true);
					repeat_loop = false;
				}
			}

			AUDIT(result.invalidate_range.is_page_range());

#ifdef TEXTURE_CACHE_DEBUG
			// naive check that sections are not duplicated in the results
			for (auto &section1 : result.sections)
			{
				usz count = 0;
				for (auto &section2 : result.sections)
				{
					if (section1 == section2) count++;
				}
				ensure(count == 1);
			}
#endif //TEXTURE_CACHE_DEBUG

			return result;
		}


		//Invalidate range base implementation
		// vanillad1: X527.15 SP24: the invalidation running on this thread, for the vertex watches' dirty counters
		static u32 vd1_vx_cause_of(const invalidation_cause& c)
		{
			if (!c.valid()) return 5;
			if (c == invalidation_cause::committed_as_fbo || c == invalidation_cause::superseded_by_fbo) return 3;
			if (c == invalidation_cause::unmap) return 4;
			return c.is_read() ? 2 : 1;
		}

		struct vd1_vx_cause_scope
		{
			u32 saved;
			explicit vd1_vx_cause_scope(u32 c) : saved(rsx::g_vd1_vx_cause) { rsx::g_vd1_vx_cause = c; }
			~vd1_vx_cause_scope() { rsx::g_vd1_vx_cause = saved; }
		};

		template <typename ...Args>
		thrashed_set invalidate_range_impl_base(
			commandbuffer_type& cmd,
			const address_range32 &fault_range_in,
			invalidation_cause cause,
			std::function<void()> on_data_transfer_completed = {},
			Args&&... extras)
		{
			const vd1_vx_cause_scope vd1_vx_scope(vd1_vx_cause_of(cause)); // vanillad1: X527.15 SP24
			const vd1_xc::part_scope vd1_xps(vd1_xc::p_classify); // vanillad1: X548.3 S2 census split
#ifdef TEXTURE_CACHE_DEBUG
			// Check that the cache has the correct protections
			tex_cache_checker.verify();
#endif // TEXTURE_CACHE_DEBUG

			AUDIT(cause.valid());
			AUDIT(fault_range_in.valid());
			address_range32 fault_range = fault_range_in.to_page_range();

			intersecting_set trampled_set = get_intersecting_set(fault_range);

			thrashed_set result = {};
			result.cause = cause;
			result.fault_range = fault_range;
			result.invalidate_range = trampled_set.invalidate_range;

			if (cause.use_strict_data_bounds())
			{
				// Drop all sections outside the actual target range. This is useful when we simply need to tag that we'll be updating some memory content on the CPU
				// But we don't really care about writeback or invalidation of anything outside the update range.
				if (trampled_set.sections.erase_if(FN(!x->overlaps(fault_range_in, section_bounds::full_range))))
				{
					trampled_set.has_flushables = trampled_set.sections.any(FN(x->is_flushable()));
				}
			}

			if (trampled_set.sections.empty())
			{
				return {};
			}

			// Fast code-path for keeping the fault range protection when not flushing anything
			if (cause.keep_fault_range_protection() && cause.skip_flush() && !trampled_set.sections.empty())
			{
				ensure(cause != invalidation_cause::committed_as_fbo);

				// We discard all sections fully inside fault_range
				for (auto &obj : trampled_set.sections)
				{
					auto &tex = *obj;
					if (tex.overlaps(fault_range, section_bounds::locked_range))
					{
						if (cause == invalidation_cause::superseded_by_fbo &&
							tex.is_flushable() &&
							tex.get_section_base() != fault_range_in.start)
						{
							// HACK: When being superseded by an fbo, we preserve overlapped flushables unless the start addresses match
							continue;
						}
						else if (tex.inside(fault_range, section_bounds::locked_range))
						{
							// Discard - this section won't be needed any more
							tex.discard(/* set_dirty */ true);
							result.invalidate_samplers = true;
							result.num_discarded++;
						}
						else if (g_cfg.video.strict_texture_flushing && tex.is_flushable())
						{
							tex.add_flush_exclusion(fault_range);
						}
						else
						{
							tex.set_dirty(true);
							result.invalidate_samplers = true;
						}

						if (tex.is_dirty() && tex.get_context() == rsx::texture_upload_context::framebuffer_storage)
						{
							// Make sure the region is not going to get immediately reprotected
							m_flush_always_cache.erase(tex.get_section_range());
						}
					}
				}

#ifdef TEXTURE_CACHE_DEBUG
				// Notify the checker that fault_range got discarded
				tex_cache_checker.discard(fault_range);
#endif

				// If invalidate_range is fault_range, we can stop now
				const address_range32 invalidate_range = trampled_set.invalidate_range;
				if (invalidate_range == fault_range)
				{
					result.violation_handled = true;
					result.invalidate_samplers = true;
#ifdef TEXTURE_CACHE_DEBUG
					// Post-check the result
					result.check_post_sanity();
#endif
					return result;
				}

				AUDIT(fault_range.inside(invalidate_range));
			}


			// Decide which sections to flush, unprotect, and exclude
			update_cache_tag(2);

			for (auto &obj : trampled_set.sections)
			{
				auto &tex = *obj;

				if (!tex.is_locked())
					continue;

				const rsx::section_bounds bounds = tex.get_overlap_test_bounds();
				const bool overlaps_fault_range = tex.overlaps(fault_range, bounds);

				if (
					// RO sections during a read invalidation can be ignored (unless there are flushables in trampled_set, since those could overwrite RO data)
					(invalidation_keep_ro_during_read && !trampled_set.has_flushables && cause.is_read() && !tex.is_flushable()) ||
					// Sections that are not fully contained in invalidate_range can be ignored
					!tex.inside(trampled_set.invalidate_range, bounds) ||
					// Unsynchronized sections (or any flushable when skipping flushes) that do not overlap the fault range directly can also be ignored
					(invalidation_ignore_unsynchronized && tex.is_flushable() && (cause.skip_flush() || !tex.is_synchronized()) && !overlaps_fault_range) ||
					// HACK: When being superseded by an fbo, we preserve other overlapped flushables unless the start addresses match
					// If region is committed as fbo, all non-flushable data is removed but all flushables in the region must be preserved if possible
					(overlaps_fault_range && tex.is_flushable() && cause.skip_fbos() && tex.get_section_base() != fault_range_in.start)
					)
				{
					// False positive
					if (tex.is_locked(true))
					{
						// Do not exclude hashed pages from unprotect! They will cause protection holes
						result.sections_to_exclude.push_back(&tex);
					}
					result.num_excluded++;
					continue;
				}

				if (tex.is_flushable())
				{
					// Write if and only if no one else has trashed section memory already
					// TODO: Proper section management should prevent this from happening
					// TODO: Blit engine section merge support and/or partial texture memory buffering
					if (tex.is_dirty())
					{
						// Contents clobbered, destroy this
						if (!tex.is_dirty())
						{
							tex.set_dirty(true);
						}

						result.sections_to_unprotect.push_back(&tex);
					}
					else if (vd1_commit_cleared && cause == invalidation_cause::committed_as_fbo && vd1::live(vd1::lf::CFDROP) &&
						tex.get_context() == rsx::texture_upload_context::framebuffer_storage &&
						tex.get_section_base() == fault_range_in.start && tex.get_section_range().inside(fault_range_in) &&
						tex.get_memory_read_flags() != memory_read_flags::flush_always &&
						!vd1_fault_fast_covers(tex.get_section_range()) && !vd1_rcb_covers(tex.get_section_range()) &&
						!vd1_rcb_stock_covers(tex.get_section_range()))
					{
						// vanillad1: X527 CFDROP: dead bytes under a full depth clear: drop, don't write back
						tex.set_dirty(true);
						result.sections_to_unprotect.push_back(&tex);
						vd1_cf_drop++;
					}
					else
					{
						if (cause == invalidation_cause::committed_as_fbo) vd1_cf_flush++; // vanillad1: X527 CFDROP counter
						result.sections_to_flush.push_back(&tex);
					}

					continue;
				}
				else
				{
					// deferred_flush = true and not synchronized
					if (!tex.is_dirty())
					{
						AUDIT(tex.get_memory_read_flags() != memory_read_flags::flush_always);
						tex.set_dirty(true);
					}

					// vanillad1: X527.14 TINYTEX (live): a CPU write faulted on a page-guarded tiny shader_read texture: learn its base
					if ((cause == invalidation_cause::write || cause == invalidation_cause::deferred_write) && tex.is_locked(true) &&
						tex.get_context() == texture_upload_context::shader_read && tex.get_section_size() <= vd1_tinytex::max_size &&
						vd1::live(vd1::lf::TINYTEX))
					{
						vd1_tinytex::note_write(tex.get_section_base());
					}

					if (tex.is_locked(true))
					{
						result.sections_to_unprotect.push_back(&tex);
					}
					else
					{
						// No need to waste resources on hashed section, just discard immediately
						tex.discard(true);
						result.invalidate_samplers = true;
						result.num_discarded++;
					}

					continue;
				}

				fmt::throw_exception("Unreachable");
			}

			result.violation_handled = true;
#ifdef TEXTURE_CACHE_DEBUG
			// Check that result makes sense
			result.check_pre_sanity();
#endif // TEXTURE_CACHE_DEBUG

			// vanillad1: fault stats (X300.3): the first section this invalidation hit (a flushable one first)
			if (vd1_fault_stats_secs()) [[unlikely]]
			{
				const auto& vd1_v = result.sections_to_flush.empty() ? result.sections_to_unprotect : result.sections_to_flush;
				if (!vd1_v.empty())
				{
					const section_storage_type& vd1_s = *vd1_v.front();
					result.vd1_base = vd1_s.get_section_base();
					result.vd1_size = vd1_s.get_section_size();
					result.vd1_fmt = vd1_s.get_gcm_format();
					result.vd1_w = vd1_s.get_width();
					result.vd1_h = vd1_s.get_height();
					result.vd1_ctx = static_cast<u8>(vd1_s.get_context());
				}

				result.vd1_nsec = static_cast<u8>(std::min<usz>(255, result.sections_to_flush.size() + result.sections_to_unprotect.size()));
				result.vd1_sync = !result.sections_to_flush.empty();

				for (const auto* vd1_t : result.sections_to_flush)
				{
					result.vd1_sync = result.vd1_sync && vd1_t->is_synchronized();
					result.vd1_bound = result.vd1_bound || vd1_t->get_memory_read_flags() == memory_read_flags::flush_always;
				}
			}

			const bool has_flushables = !result.sections_to_flush.empty();
			const bool has_unprotectables = !result.sections_to_unprotect.empty();

			if (cause.deferred_flush() && has_flushables)
			{
				// There is something to flush, but we've been asked to defer it
				result.num_flushable = static_cast<int>(result.sections_to_flush.size());
				result.cache_tag = m_cache_update_tag.load();
				return result;
			}
			else if (has_flushables || has_unprotectables)
			{
				AUDIT(!has_flushables || !cause.deferred_flush());

				// We have something to flush and are allowed to flush now
				// or there is nothing to flush but we have something to unprotect
				if (has_flushables && !cause.skip_flush())
				{
					flush_set(cmd, result, on_data_transfer_completed, std::forward<Args>(extras)...);
				}

				unprotect_set(result);

				// Everything has been handled
				result.clear_sections();
			}
			else
			{
				// This is a read and all overlapping sections were RO and were excluded (except for cause == superseded_by_fbo)
				// Can also happen when we have hash strat in use, since we "unlock" sections by just discarding
				AUDIT(cause.skip_fbos() || (cause.is_read() && result.num_excluded > 0) || result.num_discarded > 0);

				// We did not handle this violation
				result.clear_sections();
				result.violation_handled = false;
			}

			result.invalidate_samplers |= result.violation_handled;

#ifdef TEXTURE_CACHE_DEBUG
			// Post-check the result
			result.check_post_sanity();
#endif // TEXTURE_CACHE_DEBUG

			return result;
		}

		template <typename ...FlushArgs, typename ...Args>
		section_storage_type* lock_memory_region_impl(commandbuffer_type& cmd, image_storage_type* image, const address_range32& rsx_range, bool is_active_surface, u16 width, u16 height, u32 pitch, Args&&... extras)
		{
			// Find a cached section to use
			image_section_attributes_t search_desc = { .gcm_format = RSX_GCM_FORMAT_IGNORED, .width = width, .height = height };
			section_storage_type& region = *find_cached_texture(rsx_range, search_desc, true, true, false);

			// Prepare and initialize fbo region
			if (region.exists() && region.get_context() != texture_upload_context::framebuffer_storage)
			{
				//This space was being used for other purposes other than framebuffer storage
				//Delete used resources before attaching it to framebuffer memory
				read_only_tex_invalidate = true;
			}

			if (!region.is_locked() || region.get_context() != texture_upload_context::framebuffer_storage)
			{
				// Invalidate sections from surface cache occupying same address range
				invalidate_range_impl_base(cmd, rsx_range, invalidation_cause::superseded_by_fbo);
			}

			if (!region.is_locked() || region.can_be_reused())
			{
				// New region, we must prepare it
				region.reset(rsx_range);
				no_access_range = region.get_min_max(no_access_range, rsx::section_bounds::locked_range);
				region.set_context(texture_upload_context::framebuffer_storage);
				region.set_image_type(rsx::texture_dimension_extended::texture_dimension_2d);
			}
			else
			{
				// Re-using clean fbo region
				ensure(region.matches(rsx_range));
				ensure(region.get_context() == texture_upload_context::framebuffer_storage);
				ensure(region.get_image_type() == rsx::texture_dimension_extended::texture_dimension_2d);
			}

			region.create(width, height, 1, 1, image, pitch, false, std::forward<Args>(extras)...);
			region.reprotect(utils::protection::no, { 0, rsx_range.length() });

			region.set_dirty(false);
			region.touch(m_cache_update_tag);

			if (is_active_surface)
			{
				// Add to flush always cache
				if (region.get_memory_read_flags() != memory_read_flags::flush_always)
				{
					region.set_memory_read_flags(memory_read_flags::flush_always, false);
					update_flush_always_cache(region, true);
				}
				else
				{
					AUDIT(m_flush_always_cache.find(region.get_section_range()) != m_flush_always_cache.end());
				}
			}

			update_cache_tag(3);

#ifdef TEXTURE_CACHE_DEBUG
			// Check that the cache makes sense
			tex_cache_checker.verify();
#endif // TEXTURE_CACHE_DEBUG

			return &region;
		}

		// Pseudo-manespace wrapper. Functions extracted from upload_scaled_image
		struct blit_engine_internals
		{
			// Confirms that an FBO-backed section is still locked/consistent before we treat it as a valid GPU source or target.
			static bool validate_fbo_integrity(texture_cache* cache, const utils::address_range32& range, bool is_depth_texture)
			{
				const bool will_upload = is_depth_texture ? !!g_cfg.video.read_depth_buffer :
					(!!g_cfg.video.read_color_buffers || vd1_rcb_stock_covers(range)); // vanillad1: RCB stock range (P13.2)
				if (!will_upload)
				{
					// Give a pass. The data is lost anyway.
					return true;
				}

				const bool should_be_locked = is_depth_texture ? !!g_cfg.video.write_depth_buffer :
					(!!g_cfg.video.write_color_buffers && vd1_wcb_covers(range)); // vanillad1: WCB only range (P5)
				if (!should_be_locked)
				{
					// Data is lost anyway.
					return true;
				}

				// Optimal setup. We have ideal conditions presented so we can correctly decide what to do here.
				const auto section = cache->find_cached_texture(range, { .gcm_format = RSX_GCM_FORMAT_IGNORED }, false, false, false);
				return section && section->is_locked();
			}

			// Finds a render target in the surface store that overlaps the requested region (extracted from upload_scaled_image).
			template <typename surface_store_type>
			static
				typename surface_store_type::surface_overlap_info rtt_lookup(
					surface_store_type& m_rtts,
					commandbuffer_type& cmd,
					u32 address,
					u32 width,
					u32 height,
					u32 pitch,
					u8 bpp,
					rsx::flags32_t access,
					bool allow_clipped,
					f32 scale_x,
					f32 scale_y)
			{
				const auto list = m_rtts.get_merged_texture_memory_region(cmd, address, width, height, pitch, bpp, access);
				if (list.empty())
				{
					return {};
				}

				for (auto It = list.rbegin(); It != list.rend(); ++It)
				{
					if (!(It->surface->memory_usage_flags & rsx::surface_usage_flags::attachment))
					{
						// HACK
						// TODO: Properly analyse the input here to determine if it can properly fit what we need
						// This is a problem due to chunked transfer
						// First 2 512x720 blocks go into a cpu-side buffer but suddenly when its time to render the final 256x720
						// it falls onto some storage buffer in surface cache that has bad dimensions
						// Proper solution is to always merge when a cpu resource is created (it should absorb the render targets in range)
						// We then should not have any 'dst-is-rendertarget' surfaces in use
						// Option 2: Make surfaces here part of surface cache and do not pad them for optimization
						// Surface cache is good at merging for resolve operations. This keeps integrity even when drawing to the rendertgargets
						// This option needs a lot more work
						continue;
					}

					if (!It->is_clipped || allow_clipped)
					{
						return *It;
					}

					const auto _w = It->dst_area.width;
					const auto _h = It->dst_area.height;

					if (_w < width)
					{
						if ((_w * scale_x) <= 1.f)
							continue;
					}

					if (_h < height)
					{
						if ((_h * scale_y) <= 1.f)
							continue;
					}

					// Some surface exists, but its size is questionable
					// Opt to re-upload (needs WCB/WDB to work properly)
					break;
				}

				return {};
			}

			// Resolves the blit source when it is not already a render target: reuses an overlapping cached texture if one matches, otherwise uploads the source image from CPU.
			// Out parameters: cached_src, vram_texture, the src side of typeless_info and adjusts src_area.
			template <typename ...Args>
			static void get_or_create_blit_src(
				texture_cache* cache,
				commandbuffer_type& cmd,
				const rsx::blit_src_info& src,
				const rsx::blit_dst_info& dst,
				u32 src_address,
				u32 src_payload_length,
				u8 src_bpp,
				u16 src_h,
				bool src_is_argb8,
				bool dst_is_render_target,
				bool dst_is_depth_surface,
				bool is_copy_op,
				bool is_format_convert,
				areai& src_area,
				/*out*/ section_storage_type*& cached_src,
				/*out*/ image_resource_type& vram_texture,
				/*out*/ typeless_xfer& typeless_info,
				reader_lock& lock,
				Args&&... extras)
			{
				// NOTE: Src address already takes into account the flipped nature of the overlap!
				const u32 lookup_mask = rsx::texture_upload_context::blit_engine_src | rsx::texture_upload_context::shader_read;
				auto overlapping_surfaces = cache->find_texture_from_range<false>(address_range32::start_length(src_address, src_payload_length), src.pitch, lookup_mask);
				auto old_src_area = src_area;

				for (const auto& surface : overlapping_surfaces)
				{
					if (!surface->is_locked())
					{
						// TODO: Rejecting unlocked blit_engine dst causes stutter in SCV
						// Surfaces marked as dirty have already been removed, leaving only flushed blit_dst data
						continue;
					}

					// Force format matching; only accept 16-bit data for 16-bit transfers, 32-bit for 32-bit transfers
					if (!blit_engine_helpers::is_blit_source_format_compatible(surface->get_gcm_format(), src_is_argb8, is_copy_op, dst_is_render_target))
					{
						continue;
					}

					const auto this_address = surface->get_section_base();
					if (this_address > src_address)
					{
						continue;
					}

					if (const u32 address_offset = src_address - this_address)
					{
						const u32 offset_y = address_offset / src.pitch;
						const u32 offset_x = address_offset % src.pitch;
						const u32 offset_x_in_block = offset_x / src_bpp;

						src_area.x1 += offset_x_in_block;
						src_area.x2 += offset_x_in_block;
						src_area.y1 += offset_y;
						src_area.y2 += offset_y;
					}

					if (src_area.x2 <= surface->get_width() &&
						src_area.y2 <= surface->get_height())
					{
						cached_src = surface;
						break;
					}

					src_area = old_src_area;
				}

				if (!cached_src)
				{
					const u16 full_width = src.pitch / src_bpp;
					u32 image_base = src.rsx_address;
					u16 image_width = full_width;
					u16 image_height = src.height;

					// Check if memory is valid
					const bool use_full_range = blit_engine_helpers::validate_memory_range(
						image_base,
						(src_address + src_payload_length),
						image_base + (image_height * src.pitch));

					if (use_full_range && dst.scale_x > 0.f && dst.scale_y > 0.f) [[likely]]
					{
						// Loading full image from the corner address
						// Translate src_area into the declared block
						src_area.x1 += src.offset_x;
						src_area.x2 += src.offset_x;
						src_area.y1 += src.offset_y;
						src_area.y2 += src.offset_y;
					}
					else
					{
						image_base = src_address;
						image_height = src_h;
					}

					std::vector<rsx::subresource_layout> subresource_layout;
					rsx::subresource_layout subres = {};
					subres.width_in_block = subres.width_in_texel = image_width;
					subres.height_in_block = subres.height_in_texel = image_height;
					subres.pitch_in_block = full_width;
					subres.depth = 1;
					subres.data = { vm::_ptr<const std::byte>(image_base), static_cast<std::span<const std::byte>::size_type>(src.pitch * image_height) };
					subresource_layout.push_back(std::move(subres));

					const u32 gcm_format = helpers::get_sized_blit_format(src_is_argb8, dst_is_depth_surface, is_format_convert);
					const auto rsx_range = address_range32::start_length(image_base, src.pitch * image_height);

					lock.upgrade();

					cache->invalidate_range_impl_base(cmd, rsx_range, invalidation_cause::read, {}, std::forward<Args>(extras)...);

					cached_src = cache->upload_image_from_cpu(cmd, rsx_range, image_width, image_height, 1, 1, src.pitch, gcm_format, texture_upload_context::blit_engine_src,
						subresource_layout, rsx::texture_dimension_extended::texture_dimension_2d, dst.swizzled);

					typeless_info.src_gcm_format = gcm_format;
				}
				else
				{
					typeless_info.src_gcm_format = cached_src->get_gcm_format();
				}

				cached_src->add_ref();
				vram_texture = cached_src->get_raw_texture();
				typeless_info.src_context = cached_src->get_context();
			}

			// Creates the blit destination when it is neither an existing render target nor an existing DMA section.
			// Out params: cached_dest, or promotes dst to a render target (dst_subres/dst_is_render_target/dest_texture and the dst side of typeless_info) and adjusts dst_dimensions/dst_area.
			template <typename surface_store_type, typename ...Args>
			static void create_blit_dst(
				texture_cache* cache,
				commandbuffer_type& cmd,
				surface_store_type& m_rtts,
				const rsx::blit_dst_info& dst,
				u32 dst_address,
				u32 dst_payload_length,
				u32 dst_base_address,
				u16 dst_w,
				u8 dst_bpp,
				const address_range32& dst_range,
				const GCM_tile_reference& dst_tile,
				const position2i& dst_offset,
				u32 preferred_dst_format,
				bool src_is_render_target,
				bool dst_is_argb8,
				bool use_null_region,
				bool vd1_src_packed, // vanillad1: green menus (VANILLAD1_BLIT_DST_PACKED)
				/*out*/ size2i& dst_dimensions,
				/*out*/ areai& dst_area,
				/*out*/ section_storage_type*& cached_dest,
				/*out*/ typename surface_store_type::surface_overlap_info& dst_subres,
				/*out*/ bool& dst_is_render_target,
				/*out*/ image_resource_type& dest_texture,
				/*out*/ typeless_xfer& typeless_info,
				reader_lock& lock,
				Args&&... extras)
			{
				ensure(!dest_texture);

				// Need to calculate the minimum required size that will fit the data, anchored on the rsx_address
				// If the application starts off with an 'inseted' section, the guessed dimensions may not fit!
				const u32 write_end = dst_address + dst_payload_length;
				u32 block_end = dst_base_address + (dst.pitch * dst_dimensions.height);

				// Confirm if the pages actually exist in vm
				if (!blit_engine_helpers::validate_memory_range(dst_base_address, write_end, block_end))
				{
					block_end = write_end;
				}
				else if (!use_null_region && block_end > write_end)
				{
					// Before attempting to create any surface that would exceed our bounds, ensure we don't end up in a pitch conflict!
					// TODO: Remove this when pitch conversion is implemented or at least revise usefulness. It may still be beneficial to some extent.
					const auto prev_surface = m_rtts.get_surface_at(dst_base_address);
					const u64 reference_tag = prev_surface ? prev_surface->last_use_tag : 0ull;

					const u32 block_length = block_end - dst_base_address;
					const u32 safe_length = m_rtts.truncate_memory_range_by_pitch(dst_base_address, dst.pitch, block_length, reference_tag);

					if (safe_length < block_length) [[ unlikely ]]
					{
						// We have pitch conflicts. Play it safe.
						const auto aligned_safe_length = (safe_length / dst.pitch) * dst.pitch; // <- Align safe_length down to a multiple of pitch.
						const auto proposed_end = aligned_safe_length + dst_base_address;
						block_end = std::max(proposed_end, write_end);
					}
				}

				const u32 usable_section_length = std::max(write_end, block_end) - dst_base_address;
				dst_dimensions.height = align2(usable_section_length, dst.pitch) / dst.pitch;

				const u32 full_section_length = ((dst_dimensions.height - 1) * dst.pitch) + (dst_dimensions.width * dst_bpp);
				const auto rsx_range = address_range32::start_length(dst_base_address, full_section_length);

				lock.upgrade();

				if (use_null_region) [[likely]]
				{
					// NOTE: Write flag set to remove all other overlapping regions (e.g shader_read or blit_src)
					// NOTE: This step can potentially invalidate the newly created src image as well.
					cache->invalidate_range_impl_base(cmd, rsx_range, invalidation_cause::cause_is_write | invalidation_cause::cause_uses_strict_data_bounds, {}, std::forward<Args>(extras)...);

					bool force_dma_load = false;
					if ((dst_w * dst_bpp) != dst.pitch)
					{
						// Keep Cell from touching the range we need
						const auto prot_range = dst_range.to_page_range();
						utils::memory_protect(vm::base(prot_range.start), prot_range.length(), utils::protection::no);

						force_dma_load = true;
					}

					const image_section_attributes_t attrs =
					{
						.pitch = dst.pitch,
						.width = static_cast<u16>(dst_dimensions.width),
						.height = static_cast<u16>(dst_dimensions.height),
						.bpp = dst_bpp
					};
					cached_dest = cache->create_nul_section(cmd, rsx_range, attrs, dst_tile, force_dma_load);
				}
				else
				{
					// render target data is already in correct swizzle layout
					[[maybe_unused]] auto channel_order = src_is_render_target ? rsx::component_order::native :
						dst_is_argb8 ? rsx::component_order::default_ :
						rsx::component_order::swapped_native;

					// Translate dst_area into the 'full' dst block based on dst.rsx_address as (0, 0)
					dst_area.x1 += dst_offset.x;
					dst_area.x2 += dst_offset.x;
					dst_area.y1 += dst_offset.y;
					dst_area.y2 += dst_offset.y;

					// We have to create the surface in the surface cache
					const rsx::image_section_attributes_t section_attr
					{
						.address = rsx_range.start,
						.gcm_format = preferred_dst_format,
						.pitch = dst.pitch,
						.width = static_cast<u16>(dst_dimensions.width),
						.height = static_cast<u16>(dst_dimensions.height),
						.depth = 1,
						.mipmaps = 1,
						.slice_h = static_cast<u16>(dst_dimensions.height),
						.bpp = dst_bpp,
						.swizzled = false,
						.edge_clamped = false
					};

					surface_scaling_config_t scaling_config{};
					// vanillad1: X467.2 p28 (f): VANILLAD1_BLIT_DST_NOSCALE: a destination of guest-memory data stays at its guest size
					const bool vd1_noscale = (!src_is_render_target && rsx::vd1_blit_dst_noscale()) || vd1_src_packed; // vanillad1: green menus
					if (vd1_src_packed) rsx::g_vd1_rcb.bd_packed++;
					if (!g_cfg.video.disable_blit_engine_upscaling && !vd1_noscale)
					{
						scaling_config =
						{
							.scale_percent = static_cast<u16>(g_cfg.video.resolution_scale_percent),
							.min_scalable_dimension = static_cast<u16>(g_cfg.video.min_scalable_dimension),
						};
					}

					auto dst_surface = m_rtts.create_surface_from_rsx_section(
						cmd,
						section_attr,
						scaling_config,
						std::forward<Args>(extras)...);

					ensure(dst_surface, "Failed to create target surface");
					//dst_surface->set_name(fmt::format("Blit target @0x%x", section_attr.address));

					if (!dst_area.x1 && !dst_area.y1 && dst_area.x2 == dst_dimensions.width && dst_area.y2 == dst_dimensions.height)
					{
						// Nothing to do, not even a background erase is needed here
						dst_surface->state_flags &= ~rsx::surface_state_flags::erase_bkgnd;
					}
					else
					{
						// HACK: workaround for data race with Cell
						// Pre-lock the memory range we'll be touching, then load with super_ptr
						const auto prot_range = dst_range.to_page_range();
						utils::memory_protect(vm::base(prot_range.start), prot_range.length(), utils::protection::no);

						dst_surface->state_flags |= rsx::surface_state_flags::force_data_load | rsx::surface_state_flags::erase_bkgnd;
						// set_component_order(*cached_dest, preferred_dst_format, channel_order);
					}

					// Lock this for readback. That also creates a matching section
					cache->lock_memory_region_impl(
						cmd, dst_surface, dst_surface->get_memory_range(), false,
						dst_surface->template get_surface_width<rsx::surface_metrics::pixels>(),
						dst_surface->template get_surface_height<rsx::surface_metrics::pixels>(),
						dst_surface->get_rsx_pitch(),
						dst_surface);

					// Fake RTT cache hit
					dst_subres.surface = dst_surface;
					dst_subres.base_address = section_attr.address;
					dst_is_render_target = true;

					dest_texture = dst_surface->get_surface(rsx::surface_access::transfer_write);
					typeless_info.dst_context = texture_upload_context::framebuffer_storage;
					typeless_info.dst_gcm_format = preferred_dst_format;
				}
			}
		};

	public:

		texture_cache() : m_storage(this), m_predictor(this) {}
		~texture_cache() = default;

		// vanillad1: X527 CFDROP (live): the backend sets this around a depth commit that a full-surface depth clear opens
		// (VKGSRender::clear_surface -> prepare_rtts). On a PS3 that clear overwrites the memory, so the flushable colour section
		// at the same start (the stock commit writes it back first, waiting for the GPU to reach its readback copy: ~12 % of the
		// RSX thread at the plaza, X527) holds dead bytes: it is dropped (dirty + unprotected, stock's route for a clobbered
		// section) instead. Counters for the backend's 10-s line.
		bool vd1_commit_cleared = false;
		u32 vd1_cf_flush = 0, vd1_cf_drop = 0;

		void clear()
		{
			// Release objects used for frame data
			on_frame_end();

			// Nuke the permanent storage pool
			m_storage.clear();
			m_predictor.clear();
			m_vd1_tsm.fill({}); // vanillad1: X527.15 SP5: the memo's section pointers go with the storage
		}

		virtual void on_frame_end()
		{
			vd1_conv_frame_end(); // vanillad1: X527.15 SP6-SP8

			// Must manually release each cached entry
			for (auto& entry : m_temporary_subresource_cache)
			{
				release_temporary_subresource(entry.second.second);
			}

			m_temporary_subresource_cache.clear();
			m_predictor.on_frame_end();
			reset_frame_statistics();
		}

		template <bool check_unlocked = false>
		rsx::simple_array<section_storage_type*> find_texture_from_range(const address_range32 &test_range, u32 required_pitch = 0, u32 context_mask = 0xFF)
		{
			rsx::simple_array<section_storage_type*> results;

			for (auto It = m_storage.range_begin(test_range, full_range, check_unlocked); It != m_storage.range_end(); It++)
			{
				auto &tex = *It;

				if (!tex.is_dirty() && (context_mask & static_cast<u32>(tex.get_context())))
				{
					if (required_pitch && !rsx::pitch_compatible<false>(&tex, required_pitch, -1))
					{
						continue;
					}

					if (!tex.sync_protection())
					{
						continue;
					}

					results.push_back(&tex);
				}
			}

			return results;
		}

		template <bool check_unlocked = false>
		section_storage_type *find_texture_from_dimensions(u32 rsx_address, u32 format, u16 width = 0, u16 height = 0, u16 depth = 0, u16 mipmaps = 0)
		{
			auto &block = m_storage.block_for(rsx_address);
			for (auto &tex : block)
			{
				if constexpr (check_unlocked)
				{
					if (!tex.is_locked())
					{
						continue;
					}
				}

				if (!tex.is_dirty() &&
					tex.matches(rsx_address, format, width, height, depth, mipmaps) &&
					tex.sync_protection())
				{
					return &tex;
				}
			}

			return nullptr;
		}

		section_storage_type* find_cached_texture(const address_range32 &range, const image_section_attributes_t& attr, bool create_if_not_found, bool confirm_dimensions, bool allow_dirty)
		{
			auto &block = m_storage.block_for(range);

			section_storage_type *dimensions_mismatch = nullptr;
			section_storage_type *best_fit = nullptr;
			section_storage_type *reuse = nullptr;
#ifdef TEXTURE_CACHE_DEBUG
			section_storage_type *res = nullptr;
#endif

			// Try to find match in block
			for (auto &tex : block)
			{
				if (tex.get_context() == texture_upload_context::vd1_vertex) [[unlikely]]
				{
					continue; // vanillad1: X527.15 SP24: the vertex watches are never handed out as textures or surfaces
				}

				if (tex.matches(range))
				{
					// We must validate
					tex.sync_protection();

					if (allow_dirty || !tex.is_dirty())
					{
						if (!confirm_dimensions || tex.matches(attr.gcm_format, attr.width, attr.height, attr.depth, attr.mipmaps))
						{
#ifndef TEXTURE_CACHE_DEBUG
							return &tex;
#else
							ensure(res == nullptr);
							res = &tex;
#endif
						}
						else if (dimensions_mismatch == nullptr)
						{
							dimensions_mismatch = &tex;
						}
					}
					else if (best_fit == nullptr && tex.can_be_reused())
					{
						// By grabbing a ref to a matching entry, duplicates are avoided
						best_fit = &tex;
					}
				}
				else if (reuse == nullptr && tex.can_be_reused())
				{
					reuse = &tex;
				}
			}

#ifdef TEXTURE_CACHE_DEBUG
			if (res != nullptr)
				return res;
#endif

			if (dimensions_mismatch != nullptr)
			{
				auto &tex = *dimensions_mismatch;

				// vanillad1 (X300.3): VANILLAD1_TC_WARN_EVERY=<n> (decimal, read once; unset / 0 / 1 = stock, every time): this
				// warning only every <n>-th time, with the running count. At the plaza two textures flip size every frame (~51
				// lines a second): 5 % of the RSX thread, in the logger's heap calls, once the RSX thread paces the frame.
				static const u32 s_vd1_warn_every = []() -> u32
				{
					const char* env = std::getenv("VANILLAD1_TC_WARN_EVERY");
					const u32 n = (env && *env) ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 0u;
					if (n > 1) rsx_log.notice("vanillad1: the texture cache's size-mismatch warning every %u times (VANILLAD1_TC_WARN_EVERY)", n);
					return n;
				}();

				if (s_vd1_warn_every <= 1)
				{
					rsx_log.warning("Cached object for address 0x%X was found, but it does not match stored parameters (width=%d vs %d; height=%d vs %d; depth=%d vs %d; mipmaps=%d vs %d)",
						range.start, attr.width, tex.get_width(), attr.height, tex.get_height(), attr.depth, tex.get_depth(), attr.mipmaps, tex.get_mipmaps());
				}
				else
				{
					static atomic_t<u64> s_vd1_warn_count{0};

					if (const u64 vd1_n = s_vd1_warn_count++; vd1_n % s_vd1_warn_every == 0)
					{
						rsx_log.warning("Cached object for address 0x%X was found, but it does not match stored parameters (width=%d vs %d; height=%d vs %d; depth=%d vs %d; mipmaps=%d vs %d) (vanillad1: %llu so far)",
							range.start, attr.width, tex.get_width(), attr.height, tex.get_height(), attr.depth, tex.get_depth(), attr.mipmaps, tex.get_mipmaps(), vd1_n + 1);
					}
				}
			}

			if (!create_if_not_found)
				return nullptr;

			// If found, use the best fitting section
			if (best_fit != nullptr)
			{
				if (best_fit->exists())
				{
					best_fit->destroy();
				}

				return best_fit;
			}

			// Return the first dirty section found, if any
			if (reuse != nullptr)
			{
				if (reuse->exists())
				{
					reuse->destroy();
				}

				return reuse;
			}

			// Create and return a new section
			update_cache_tag(4);
			auto tex = &block.create_section();
			return tex;
		}

		section_storage_type* find_flushable_section(const address_range32 &memory_range)
		{
			auto &block = m_storage.block_for(memory_range);
			for (auto &tex : block)
			{
				if (tex.is_dirty()) continue;
				if (!tex.is_flushable() && !tex.is_flushed()) continue;

				if (tex.matches(memory_range))
					return &tex;
			}

			return nullptr;
		}

		template <typename ...FlushArgs, typename ...Args>
		void lock_memory_region(commandbuffer_type& cmd, image_storage_type* image, const address_range32& rsx_range, bool is_active_surface, u16 width, u16 height, u32 pitch, Args&&... extras)
		{
			AUDIT(g_cfg.video.write_color_buffers || g_cfg.video.write_depth_buffer); // this method is only called when either WCB or WDB are enabled

			vd1_wait_cache_mutex(true);
			std::lock_guard lock(m_cache_mutex);

			lock_memory_region_impl(cmd, image, rsx_range, is_active_surface, width, height, pitch, std::forward<Args>(extras)...);
		}

		template <typename ...Args>
		void commit_framebuffer_memory_region(commandbuffer_type& cmd, const address_range32 &rsx_range, Args&&... extras)
		{
			AUDIT(!g_cfg.video.write_color_buffers || !g_cfg.video.write_depth_buffer);

			if (!region_intersects_cache(rsx_range, true))
				return;

			vd1_wait_cache_mutex(true);
			std::lock_guard lock(m_cache_mutex);
			invalidate_range_impl_base(cmd, rsx_range, invalidation_cause::committed_as_fbo, {}, std::forward<Args>(extras)...);
		}

		template <typename ...Args>
		void discard_framebuffer_memory_region(commandbuffer_type& /*cmd*/, const address_range32& rsx_range, Args&&... /*extras*/)
		{
			auto* region_ptr = find_cached_texture(rsx_range, { .gcm_format = RSX_GCM_FORMAT_IGNORED }, false, false, false);
			if (region_ptr && region_ptr->is_locked() && region_ptr->get_context() == texture_upload_context::framebuffer_storage)
			{
				ensure(region_ptr->get_protection() == utils::protection::no);
				region_ptr->discard(false);
			}
		}

		void set_memory_read_flags(const address_range32 &memory_range, memory_read_flags flags)
		{
			vd1_wait_cache_mutex(true);
			std::lock_guard lock(m_cache_mutex);

			auto* region_ptr = find_cached_texture(memory_range, { .gcm_format = RSX_GCM_FORMAT_IGNORED }, false, false, true);
			if (region_ptr == nullptr)
			{
				AUDIT(m_flush_always_cache.find(memory_range) == m_flush_always_cache.end());
				rsx_log.error("set_memory_flags(0x%x, 0x%x, %d): region_ptr == nullptr", memory_range.start, memory_range.end, static_cast<u32>(flags));
				return;
			}

			if (region_ptr->is_dirty())
			{
				// Previously invalidated
				return;
			}

			auto& region = *region_ptr;

			if (!region.exists() || region.is_dirty() || region.get_context() != texture_upload_context::framebuffer_storage)
			{
#ifdef TEXTURE_CACHE_DEBUG
				if (!region.is_dirty())
				{
					if (flags == memory_read_flags::flush_once)
						ensure(m_flush_always_cache.find(memory_range) == m_flush_always_cache.end());
					else
						ensure(m_flush_always_cache[memory_range] == &region);
				}
#endif // TEXTURE_CACHE_DEBUG
				return;
			}

			update_flush_always_cache(region, flags == memory_read_flags::flush_always);
			region.set_memory_read_flags(flags, false);
		}

		virtual void on_memory_read_flags_changed(section_storage_type &section, rsx::memory_read_flags flags)
		{
#ifdef TEXTURE_CACHE_DEBUG
			const auto &memory_range = section.get_section_range();
			if (flags == memory_read_flags::flush_once)
				ensure(m_flush_always_cache[memory_range] == &section);
			else
				ensure(m_flush_always_cache.find(memory_range) == m_flush_always_cache.end());
#endif
			update_flush_always_cache(section, flags == memory_read_flags::flush_always);
		}

	private:
		inline void update_flush_always_cache(section_storage_type &section, bool add)
		{
			const address_range32& range = section.get_section_range();
			if (add)
			{
				// Add to m_flush_always_cache
				AUDIT(m_flush_always_cache.find(range) == m_flush_always_cache.end());
				m_flush_always_cache[range] = &section;
			}
			else
			{
				// Remove from m_flush_always_cache
				AUDIT(m_flush_always_cache[range] == &section);
				m_flush_always_cache.erase(range);
			}
		}

	public:

		template <typename ...Args>
		thrashed_set invalidate_address(
			commandbuffer_type& cmd,
			u32 address,
			invalidation_cause cause,
			std::function<void()> on_data_transfer_completed = {},
			Args&&... extras)
		{
			// Test before trying to acquire the lock
			const auto range = page_for(address);
			if (!region_intersects_cache(range, !cause.is_read()))
				return{};

			vd1_wait_cache_mutex(true);
			std::lock_guard lock(m_cache_mutex);
			return invalidate_range_impl_base(cmd, range, cause, on_data_transfer_completed, std::forward<Args>(extras)...);
		}

		template <typename ...Args>
		thrashed_set invalidate_range(
			commandbuffer_type& cmd,
			const address_range32 &range,
			invalidation_cause cause,
			std::function<void()> on_data_transfer_completed = {},
			Args&&... extras)
		{
			// Test before trying to acquire the lock
			if (!region_intersects_cache(range, !cause.is_read()))
				return {};

			vd1_wait_cache_mutex(true);
			std::lock_guard lock(m_cache_mutex);
			return invalidate_range_impl_base(cmd, range, cause, on_data_transfer_completed, std::forward<Args>(extras)...);
		}

		template <typename ...Args>
		bool flush_all(commandbuffer_type& cmd, thrashed_set& data, std::function<void()> on_data_transfer_completed = {}, Args&&... extras)
		{
			vd1_wait_cache_mutex(true);
			std::lock_guard lock(m_cache_mutex);
			return vd1_flush_all_locked(cmd, data, on_data_transfer_completed, std::forward<Args>(extras)...);
		}

		// vanillad1: X548.3 S2 EXPWB: flush_all's body, under the exclusive lock its caller holds (flush_all; EXPWB's fallback and
		// check mode run the same code)
		template <typename ...Args>
		bool vd1_flush_all_locked(commandbuffer_type& cmd, thrashed_set& data, std::function<void()>& on_data_transfer_completed, Args&&... extras)
		{
			const vd1_vx_cause_scope vd1_vx_scope(vd1_vx_cause_of(data.cause)); // vanillad1: X527.15 SP24

			AUDIT(data.cause.deferred_flush());
			AUDIT(!data.flushed);

			if (m_cache_update_tag.load() == data.cache_tag)
			{
				//1. Write memory to cpu side
				flush_set(cmd, data, on_data_transfer_completed, std::forward<Args>(extras)...);

				//2. Release all obsolete sections
				unprotect_set(data);
			}
			else
			{
				// The cache contents have changed between the two readings. This means the data held is useless
				const auto vd1_again = invalidate_range_impl_base(cmd, data.fault_range, data.cause.undefer(), on_data_transfer_completed, std::forward<Args>(extras)...);

				// vanillad1: fault stats (X300.3): what the second reading flushed
				data.vd1_retag = true;
				data.vd1_xfer = vd1_again.vd1_xfer;
				data.vd1_wb = vd1_again.vd1_wb;
			}

			return true;
		}

		// vanillad1: X548.3 S2 EXPWB (live; VKGSRender::on_access_violation: a game thread's fault on the stock path, after its
		// flush request was served). With TCWAIT the job threads still hold the lock 16-23 ms a second in flush_all after their
		// copies are done: the write-back (0x200 bytes for the exposure targets) and unprotect_set, whose page protection calls
		// (mm_protect: VirtualProtect, the deferred queue) are system calls. 1 = when the cache is as the fault read it and every
		// section to flush is synchronized, needs no new transfer and its copy is done (ready), flush_all is split in three:
		//   A, exclusive: flush_set as stock (no transfer is recorded, so the callback releases the RSX thread at once, as in
		//     stock); the write-back to guest memory and the render targets' memory tags (on_flush) are done here, before any
		//     page opens, as in stock; unprotect_set's ranges computed.
		//   B, the reader lock (the hold downgraded in place: no writer gets in between): the page protection calls. Readers
		//     (the RSX thread's texture lookups, other faults' first look, TCWAIT's looks) run meanwhile; no section changes (any
		//     change needs the exclusive lock, and no reader writes a section or a page's protection).
		//   C, exclusive again, by try_lock_upgrade only: it succeeds only for the last reader, ahead of any queued writer, so no
		//     writer ever sees these sections locked over pages already open; the sections discarded (unprotect_set's end).
		// The write-back is not moved out of A: its bookkeeping (on_flush: the predictor's map, the memory tag) needs the
		// exclusive lock and must come before the pages open; the copy itself is 0x200 bytes (or none with passthrough DMA).
		// Anything else runs flush_all's body under the same exclusive lock (the fallback; why in out.why). apply = false (2,
		// check mode): flush_all's body always, timed, and whether 1 would have taken the fault.
		enum vd1_expwb_why : u32 { ew_taken, ew_retag, ew_empty, ew_transfer, ew_notdone, ew_count };

		struct vd1_expwb_out
		{
			u32 why = ew_count; // ew_taken: taken (check mode: would be); else why not
			u64 x_ticks = 0;    // the exclusive hold (EXPWB: A + C; stock: flush_all's body, the check included)
			u64 p_ticks = 0;    // the page protection calls (EXPWB: B, under the reader lock; stock: inside the exclusive hold)
			u64 u_ticks = 0;    // EXPWB: B's end to C's start (the other readers leaving)
		};

		template <typename Ready>
		u32 vd1_expwb_check(thrashed_set& data, Ready& ready)
		{
			if (m_cache_update_tag.load() != data.cache_tag)
			{
				return ew_retag; // flush_all re-classifies (and may record a transfer): stock
			}

			if (data.sections_to_flush.empty())
			{
				return ew_empty;
			}

			const auto ROP_timestamp = rsx::get_current_renderer()->ROP_sync_timestamp;

			for (auto* surface : data.sections_to_flush)
			{
				// flush_set's own test for a transfer (it needs the GPU and the RSX thread parked): stock
				if (!surface->is_synchronized() ||
					(surface->get_memory_read_flags() == memory_read_flags::flush_always && ROP_timestamp > surface->get_sync_timestamp()))
				{
					return ew_transfer;
				}

				if (!ready(*surface))
				{
					return ew_notdone; // imp_flush would wait for the GPU here: stock (TCWAIT waits before the lock)
				}
			}

			return ew_taken;
		}

		template <typename Ready, typename ...Args>
		void vd1_expwb_flush_all(commandbuffer_type& cmd, thrashed_set& data, std::function<void()>& on_data_transfer_completed, bool apply,
			vd1_expwb_out& out, Ready&& ready, Args&&... extras)
		{
			struct guard_t // unlocks what is held if anything below throws
			{
				vd1_cache_mutex_t& m; // vanillad1: X548.3 V1: either lock form
				u32 held = 2; // 2 exclusive, 1 reader
				~guard_t() { if (held == 2) m.unlock(); else if (held == 1) m.unlock_shared(); }
			};

			vd1_wait_cache_mutex(true);
			m_cache_mutex.lock();
			guard_t guard{ m_cache_mutex };

			const u64 t0 = utils::get_tsc();
			out.why = vd1_expwb_check(data, ready);

			if (!apply || out.why != ew_taken)
			{
				// Stock: flush_all's body under this lock; its page protection calls timed by unprotect_set (vd1_xc, tl_on set
				// by the caller)
				const u64 p0 = vd1_xc::tl_part[vd1_xc::p_protect];
				vd1_flush_all_locked(cmd, data, on_data_transfer_completed, std::forward<Args>(extras)...);
				out.x_ticks = utils::get_tsc() - t0;
				out.p_ticks = vd1_xc::tl_part[vd1_xc::p_protect] - p0;
				return;
			}

			const vd1_vx_cause_scope vd1_vx_scope(vd1_vx_cause_of(data.cause)); // vanillad1: X527.15 SP24 (as flush_all)

			AUDIT(data.cause.deferred_flush());
			AUDIT(!data.flushed);

			// A (exclusive): flush_all's step 1 as stock, step 2's ranges
			flush_set(cmd, data, on_data_transfer_completed, std::forward<Args>(extras)...);

			address_range_vector32 vd1_rw, vd1_ro;
			unprotect_set(data, &vd1_rw, &vd1_ro);

			const u64 t1 = utils::get_tsc();
			out.x_ticks = t1 - t0;

			// B (reader): the pages open, rw first, then ro, as unprotect_set
			vd1_cache_downgrade(); // vanillad1: X548.3 V1: either lock form
			guard.held = 1;
			{
				const vd1_xc::part_scope vd1_xps(vd1_xc::p_shared_protect);
				vd1_protect_ranges(vd1_rw, utils::protection::rw);
				vd1_protect_ranges(vd1_ro, utils::protection::ro);
			}

			const u64 t2 = utils::get_tsc();
			out.p_ticks = t2 - t1;

			// C (exclusive, once the other readers have left; never the blocking upgrade, which may queue behind a writer)
			for (u32 i = 0; !vd1_cache_try_upgrade(); i++) // vanillad1: X548.3 V1: either lock form
			{
				if (i < 256)
				{
					utils::pause();
				}
				else
				{
					std::this_thread::yield();
				}
			}

			guard.held = 2;
			const u64 t3 = utils::get_tsc();
			out.u_ticks = t3 - t2;

			{
				const vd1_xc::part_scope vd1_xps(vd1_xc::p_unprotect);
				vd1_unprotect_discard(data);
			}

			out.x_ticks += utils::get_tsc() - t3;
		}

		// vanillad1: fault fast path (X300.3): flush_all without the RSX thread (VANILLAD1_FAULT_FAST). Taken only when the
		// cache is as the fault read it and every section to flush already holds a readback copy (synchronized) of an
		// unbound target (flush_once) in the configured ranges, and no excluded render target needs a resync: then flush_set
		// records no GPU work, so the RSX thread need not submit its command buffer or park. ready(section) says the copy has
		// finished on the GPU (it may wait a bounded time for one already submitted). false = nothing done: the stock path.
		template <typename Ready, typename ...Args>
		int vd1_flush_all_ready(commandbuffer_type& cmd, thrashed_set& data, Ready&& ready, Args&&... extras)
		{
			vd1_wait_cache_mutex(true);
			std::lock_guard lock(m_cache_mutex);

			AUDIT(data.cause.deferred_flush());
			AUDIT(!data.flushed);

			if (data.sections_to_flush.empty())
			{
				vd1_ff_why::bump(vd1_ff_why::empty);
				return 0;
			}

			if (m_cache_update_tag.load() != data.cache_tag)
			{
				// The SPUs fault together on one surface: another thread's flush got here first (X300.3's stats: 1198 of
				// 1238 faults). Classify again under the lock: with a deferred cause and nothing flushable left (it was
				// written back and unprotected), invalidate_range_impl_base unprotects what remains itself and the fault
				// is handled with no flush request. Something flushable again: hand the fresh classification to the stock path.
				thrashed_set again = invalidate_range_impl_base(cmd, data.fault_range, data.cause, {}, std::forward<Args>(extras)...);

				if (again.num_flushable == 0)
				{
					data.vd1_retag = true;
					vd1_ff_why::bump(vd1_ff_why::retag_clean);
					return 1;
				}

				again.vd1_base = data.vd1_base;
				again.vd1_size = data.vd1_size;
				again.vd1_fmt = data.vd1_fmt;
				again.vd1_w = data.vd1_w;
				again.vd1_h = data.vd1_h;
				again.vd1_ctx = data.vd1_ctx;
				again.vd1_nsec = data.vd1_nsec;
				again.vd1_sync = data.vd1_sync;
				again.vd1_bound = data.vd1_bound;
				again.vd1_retag = true;
				data = std::move(again);

				// vanillad1: X527 FFRECHECK (live): the fresh classification was made under this lock with the current tag, so it
				// is checked below like a new fault's instead of going to the stock path (X527, 200 %: ~600 of 955 hand-off faults
				// in 10 s were "cache changed" with sections still flushable, each a flush request that parks the RSX thread)
				if (!vd1::live(vd1::lf::FFRECHECK))
				{
					vd1_ff_why::bump(vd1_ff_why::retag_stock);
					return 0;
				}
			}

			for (const auto* surface : data.sections_to_flush)
			{
				// flush_always: a draw since the copy needs a new one (flush_set would record it); stock path
				if (!surface->is_synchronized() || surface->get_memory_read_flags() == memory_read_flags::flush_always ||
					!vd1_fault_fast_covers(surface->get_section_range()))
				{
					vd1_ff_why::bump(!surface->is_synchronized() ? vd1_ff_why::notsync :
						surface->get_memory_read_flags() == memory_read_flags::flush_always ? vd1_ff_why::always : vd1_ff_why::range);
					return 0;
				}
			}

			for (const auto* excluded : data.sections_to_exclude)
			{
				// flush_set would resync this render target from the flushed ones (the surface cache's state): stock path
				if (excluded->get_context() == texture_upload_context::framebuffer_storage)
				{
					vd1_ff_why::bump(vd1_ff_why::excl_fb);
					return 0;
				}
			}

			// X301: ready() may say 2 (submitted, still on the GPU): the caller waits outside this lock and calls again
			int vd1_pending = 0;
			for (auto* surface : data.sections_to_flush)
			{
				const int vd1_state = static_cast<int>(ready(*surface));
				if (vd1_state == 0)
				{
					vd1_ff_why::bump(vd1_ff_why::notready);
					return 0;
				}
				if (vd1_state == 2)
				{
					vd1_pending = 2;
				}
			}

			if (vd1_pending)
			{
				vd1_ff_why::bump(vd1_ff_why::pending);
				return vd1_pending;
			}

			// No transfer below (every section is synchronized and flush_once): the write-back to guest memory and the unprotect
			flush_set(cmd, data, {}, std::forward<Args>(extras)...);
			unprotect_set(data);
			vd1_ff_why::bump(vd1_ff_why::ok);
			return 1;
		}

		// vanillad1: fault fast path (X300.3): VANILLAD1_FAULT_FAST_WB. The RSX thread (do_local_task) writes back the eager
		// copies the GPU has finished and unprotects them, before a CPU access faults on them. Only a section nothing else
		// overlaps (one section to flush, nothing to transfer, exclude or resync); anything else is left to its fault.
		// Returns whether samplers must be invalidated.
		template <typename Ready, typename ...Args>
		bool vd1_writeback_ready(commandbuffer_type& cmd, Ready&& ready, Args&&... extras)
		{
			if (m_vd1_wb_pending.empty())
			{
				return false;
			}

			// X301: live switch FFTRY: the write-back is opportunistic, so a cache lock held elsewhere (an SPU's fault fast
			// path waiting on the GPU) skips this round instead of parking the RSX thread behind it
			std::unique_lock lock(m_cache_mutex, std::defer_lock); // vanillad1: X548.3 build W: the census mutex's own lock()
			if (vd1::live(vd1::lf::FFTRY))
			{
				if (!lock.try_lock())
				{
					vd1_ff_stats::g_wb_skips++;
					return false;
				}
			}
			else
			{
				vd1_wait_cache_mutex(true);
				lock.lock();
			}

			bool invalidate_samplers = false;

			for (usz i = 0; i < m_vd1_wb_pending.size();)
			{
				section_storage_type& section = *m_vd1_wb_pending[i];
				const bool live = section.is_locked() && section.is_flushable() && section.is_synchronized() && !section.is_dirty() &&
					section.get_memory_read_flags() != memory_read_flags::flush_always && vd1_fault_fast_covers(section.get_section_range());

				if (live && !ready(section))
				{
					// Still on the GPU: look again at the next local task
					i++;
					continue;
				}

				m_vd1_wb_pending.erase(m_vd1_wb_pending.begin() + i);

				if (!live)
				{
					continue;
				}

				const auto range = section.get_section_range();
				bool alone = true;

				for (auto It = m_storage.range_begin(range.to_page_range(), locked_range, true); It != m_storage.range_end(); ++It)
				{
					if (&(*It) != &section)
					{
						alone = false;
						break;
					}
				}

				if (!alone)
				{
					continue;
				}

				// The fault's own path: a deferred read classifies (this section only), flush_set writes it back (no transfer:
				// synchronized), unprotect_set releases the pages
				thrashed_set data = invalidate_range_impl_base(cmd, range, invalidation_cause::deferred_read, {}, std::forward<Args>(extras)...);

				if (data.num_flushable > 0)
				{
					flush_set(cmd, data, {}, std::forward<Args>(extras)...);
					unprotect_set(data);
					invalidate_samplers = invalidate_samplers || data.invalidate_samplers;
					g_vd1_fault_rsx_wb++;
				}
			}

			return invalidate_samplers;
		}

		// vanillad1: X527.14 RB32 (live): tiny render targets the CPU reads back (X527 fight: 0xCF880000 / 0400 / 0800, 32x1
		// RGBA32F, 0x200 bytes each on one page; PPU pc 0x59793c, 167 reads per 10 s, each a fault that waited ~3.2 ms for the
		// GPU to reach the readback copy recorded at the target's unbind). The backend queues the page when that copy is
		// recorded (and submits it at once); the RSX thread writes the page back here once every copy on it has finished, so
		// the game's read finds current, unprotected memory. Only a page whose every locked section is a synchronized,
		// clean, flush_once render target inside it; anything else is left to its fault. RSX thread only.
		u32 vd1_rb32_stats[5]{}; // pages queued, submits, pages written back, pages that would be (check mode), pages declined

		// vanillad1: X527.14i RMEMO: the cache's update tag (every classification, flush, lock and new section moves it)
		u64 vd1_cache_tag() const
		{
			return m_cache_update_tag.load();
		}

		// vanillad1: X527.14j RMEMO: the epoch of the 1 MiB block holding addr (X527.15's vd1_epoch: a section there made
		// clean, reset or given resources, e.g. a texture replacement's new image, without the update tag moving)
		u64 vd1_block_epoch(u32 addr)
		{
			return m_storage.block_for(addr).vd1_epoch.load();
		}

		void vd1_rb32_queue(u32 page)
		{
			if (m_vd1_rb32_pages.size() < 8 && std::find(m_vd1_rb32_pages.begin(), m_vd1_rb32_pages.end(), page) == m_vd1_rb32_pages.end())
			{
				m_vd1_rb32_pages.push_back(page);
				vd1_rb32_stats[0]++;
			}
		}

		// apply = false (check mode): the pages are looked at and counted, nothing written. Returns whether samplers must be
		// invalidated. Never waits: the cache lock is only tried, and a copy still on the GPU is looked at again next time.
		template <typename Ready, typename ...Args>
		bool vd1_rb32_writeback(commandbuffer_type& cmd, bool apply, Ready&& ready, Args&&... extras)
		{
			if (m_vd1_rb32_pages.empty())
			{
				return false;
			}

			std::unique_lock lock(m_cache_mutex, std::defer_lock); // vanillad1: X548.3 build W: the census mutex's own lock()
			if (!lock.try_lock())
			{
				return false;
			}

			bool invalidate_samplers = false;

			for (usz i = 0; i < m_vd1_rb32_pages.size();)
			{
				const address_range32 page = address_range32::start_length(m_vd1_rb32_pages[i], 4096);
				int state = 1; // 1 = every copy done, 2 = one still on the GPU, 0 = not ours to write back
				bool any = false;

				for (auto It = m_storage.range_begin(page, locked_range, true); It != m_storage.range_end(); ++It)
				{
					auto& section = *It;
					any = true;

					if (!section.is_flushable() || !section.is_synchronized() || section.is_dirty() ||
						section.get_memory_read_flags() == memory_read_flags::flush_always ||
						section.get_context() != texture_upload_context::framebuffer_storage ||
						!section.get_section_range().inside(page) || !section.get_locked_range().inside(page))
					{
						state = 0;
						break;
					}

					if (!ready(section))
					{
						state = 2;
					}
				}

				if (any && state == 2)
				{
					i++;
					continue;
				}

				m_vd1_rb32_pages.erase(m_vd1_rb32_pages.begin() + i);

				if (!any)
				{
					continue; // nothing guarded there any more (a fault or a rebind got there first)
				}

				if (state == 0)
				{
					vd1_rb32_stats[4]++;
					continue;
				}

				if (!apply)
				{
					vd1_rb32_stats[3]++;
					continue;
				}

				// The fault's own path, as vd1_writeback_ready: a deferred read classifies the page (synchronized flushables
				// only, checked above), flush_set writes them back (no transfer), unprotect_set releases the page
				thrashed_set data = invalidate_range_impl_base(cmd, page, invalidation_cause::deferred_read, {}, std::forward<Args>(extras)...);

				if (data.num_flushable > 0)
				{
					flush_set(cmd, data, {}, std::forward<Args>(extras)...);
					unprotect_set(data);
					invalidate_samplers = invalidate_samplers || data.invalidate_samplers;
					vd1_rb32_stats[2]++;
				}
			}

			return invalidate_samplers;
		}

		// vanillad1: fault fast path (X300.3): a GPU write into a surface that the texture cache does not see as a bind (the
		// X300.2 lighting pass) makes a readback copy of its locked section stale: drop the copy (the next access reads the
		// surface again). Not under m_cache_mutex already (the blit path drops its copy inline).
		void vd1_drop_copies(const address_range32& range)
		{
			if (!vd1_fault_fast_covers(range))
			{
				return;
			}

			vd1_wait_cache_mutex(true);
			std::lock_guard lock(m_cache_mutex);

			for (auto It = m_storage.range_begin(range.to_page_range(), locked_range, true); It != m_storage.range_end(); ++It)
			{
				auto& section = *It;

				if (section.is_flushable() && section.is_synchronized())
				{
					section.reprotect(utils::protection::no);
				}
			}
		}

		template <typename ...Args>
		bool flush_if_cache_miss_likely(commandbuffer_type& cmd, const address_range32 &range, Args&&... extras)
		{
			u32 cur_flushes_this_frame = (m_flushes_this_frame + m_speculations_this_frame);

			// vanillad1: fault fast path (X300.3): a target in VANILLAD1_FAULT_FAST is read back here regardless of the
			// predictor and of the per-frame cap, so the CPU access that follows finds a finished copy
			// (X300.3: only with VANILLAD1_FAULT_FAST_EAGER=1 too: stock speculation already held a copy for 97 % of the
			// faults, and the eager copies cost the RSX thread 4.5 % FPS at the plaza)
			const bool vd1_eager = vd1_fault_fast_eager() && vd1_fault_fast_covers(range);

			if (cur_flushes_this_frame > m_predict_max_flushes_per_frame && !vd1_eager)
				return false;

			auto& block = m_storage.block_for(range);
			if (block.empty())
				return false;

			vd1_wait_cache_mutex(false);
			reader_lock lock(m_cache_mutex);

			// Try to find matching regions
			bool result = false;
			for (auto &region : block)
			{
				if (region.is_dirty() || region.is_synchronized() || !region.is_flushable())
					continue;

				if (!region.matches(range))
					continue;

				// vanillad1: no speculative readback (P13.1): the read that needs this section does a fresh synchronous copy instead
				if (vd1_nospec_covers(region.get_section_range()))
				{
					static u32 s_skipped = 0;
					if (++s_skipped % 1000 == 1)
					{
						rsx_log.notice("vanillad1: speculative readback of 0x%x skipped (%u times, VANILLAD1_NO_SPEC_FLUSH)",
							region.get_section_base(), s_skipped);
					}
					continue;
				}

				if (vd1_eager) // vanillad1: fault fast path (X300.3): no predictor; a bound target (flush_always) would be stale at its next draw
				{
					if (region.get_memory_read_flags() == memory_read_flags::flush_always)
						continue;
				}
				else
				{
					if (!region.tracked_by_predictor())
						continue;

					if (!m_predictor.predict(region))
						continue;
				}

				lock.upgrade();

				// vanillad1: fault fast path (X300.3): the upgrade may have let a fault's flush in (copy_texture asserts !synchronized)
				if (vd1_eager && (region.is_dirty() || region.is_synchronized() || !region.is_flushable()))
					continue;

				region.copy_texture(cmd, false, std::forward<Args>(extras)...);
				result = true;

				// vanillad1: fault fast path (X300.3): VANILLAD1_FAULT_FAST_WB: the RSX thread writes it back once the GPU is done
				if (vd1_eager && vd1_fault_fast_wb() && m_vd1_wb_pending.size() < 16 &&
					std::find(m_vd1_wb_pending.begin(), m_vd1_wb_pending.end(), &region) == m_vd1_wb_pending.end())
				{
					m_vd1_wb_pending.push_back(&region);
				}

				cur_flushes_this_frame++;
				if (cur_flushes_this_frame > m_predict_max_flushes_per_frame && !vd1_eager)
					return result;
			}

			return result;
		}

		void purge_unreleased_sections()
		{
			vd1_wait_cache_mutex(true);
			std::lock_guard lock(m_cache_mutex);

			m_storage.purge_unreleased_sections();
		}

		virtual bool handle_memory_pressure(problem_severity severity)
		{
			if (m_storage.m_unreleased_texture_objects)
			{
				m_storage.purge_unreleased_sections();
				return true;
			}

			if (severity >= problem_severity::severe)
			{
				// Things are bad, previous check should have released 'unreleased' pool
				return m_storage.purge_unlocked_sections();
			}

			return false;
		}

		void trim_sections()
		{
			vd1_wait_cache_mutex(true);
			std::lock_guard lock(m_cache_mutex);

			m_storage.trim_sections();
		}

		bool evict_unused(const std::set<u32>& exclusion_list)
		{
			// Some sanity checks. Do not evict if the cache is currently in use.
			ensure(rsx::get_current_renderer()->is_current_thread());
			std::unique_lock lock(m_cache_mutex, std::defer_lock);

			if (!lock.try_lock())
			{
				rsx_log.warning("Unable to evict the texture cache because we're faulting from within in the texture cache!");
				return false;
			}

			rsx_log.warning("[PERFORMANCE WARNING] Texture cache is running eviction routine. This will affect performance.");

			thrashed_set evicted_set;
			const u32 type_to_evict = rsx::texture_upload_context::shader_read | rsx::texture_upload_context::blit_engine_src;
			for (auto It = m_storage.begin(); It != m_storage.end(); ++It)
			{
				auto& block = *It;
				if (block.empty())
				{
					continue;
				}

				for (auto& region : block)
				{
					if (region.is_dirty() || !(region.get_context() & type_to_evict))
					{
						continue;
					}

					ensure(region.is_locked());

					const u32 this_address = region.get_section_base();
					if (exclusion_list.contains(this_address))
					{
						continue;
					}

					evicted_set.violation_handled = true;
					region.set_dirty(true);

					if (region.is_locked(true))
					{
						evicted_set.sections_to_unprotect.push_back(&region);
					}
					else
					{
						region.discard(true);
					}
				}
			}

			unprotect_set(evicted_set);
			return evicted_set.violation_handled;
		}

		// Expands a _3d_unwrap descriptor into the explicit slice list used by _3d_gather.
		static void expand_3d_unwrap_sections(rsx::simple_array<copy_region_descriptor>& sections, const deferred_subresource& desc, u8 level)
		{
			sections.reserve(sections.size() + desc.depth);
			const auto src_offset = desc.unwrap_offset();

			for (u16 n = 0; n < desc.depth; ++n)
			{
				sections.push_back(
				{
					.src = desc.external_handle,
					.xform = surface_transform::coordinate_transform,
					.level = level,
					.src_x = static_cast<u16>(src_offset.x),
					.src_y = static_cast<u16>(src_offset.y + (desc.slice_h * n)),
					.dst_x = 0,
					.dst_y = 0,
					.dst_z = n,
					.src_w = desc.width,
					.src_h = desc.height,
					.dst_w = desc.width,
					.dst_h = desc.height
				});
			}
		}

		// Expands a cube_unwrap descriptor into explicit slice list for use with cube_gather
		static void expand_cube_unwrap_sections(rsx::simple_array<copy_region_descriptor>& sections, const deferred_subresource& desc)
		{
			sections.resize(6u * desc.mipmaps);
			const auto src_offset = desc.unwrap_offset();

			for (u16 n = 0, section_id = 0; n < 6; ++n)
			{
				u16 mip_w = desc.width, mip_h = desc.height;
				u16 y_offset = static_cast<u16>(src_offset.y + (desc.slice_h * n));

				for (u8 mip = 0; mip < desc.mipmaps; ++mip)
				{
					sections[section_id++] =
					{
						.src = desc.external_handle,
						.xform = surface_transform::coordinate_transform,
						.level = mip,
						.src_x = static_cast<u16>(src_offset.x),
						.src_y = y_offset,
						.dst_x = 0,
						.dst_y = 0,
						.dst_z = n,
						.src_w = mip_w,
						.src_h = mip_h,
						.dst_w = mip_w,
						.dst_h = mip_h
					};

					y_offset += mip_h;
					mip_w = std::max<u16>(mip_w / 2, 1);
					mip_h = std::max<u16>(mip_h / 2, 1);
				}
			}
		}

		// vanillad1: X527.15 SP24 (live): the vertex reuse's watches (VKVertexBuffers.cpp; re/notes/X527.15/vertex_reuse.md).
		// A 64 KiB range under a section of context vd1_vertex (no image, never looked up), protected read-only by the cache
		// itself, counted in read_only_range so the cache's fault handler owns writes there: a write fault, a surface committed
		// over it or a write-back beside it discard it like any read-only section. Refused (nullptr): pages not all mapped and
		// writable (another section already guards them), or a locked no-access section in the range (read-only would loosen it).
		section_storage_type* vd1_vx_arm(u32 base, u32 length, u32& conflicts)
		{
			const auto range = address_range32::start_length(base, length);
			if (!vm::check_addr(base, static_cast<u8>(vm::page_readable | vm::page_writable), length))
			{
				conflicts++;
				return nullptr;
			}

			vd1_wait_cache_mutex(true);
			std::lock_guard lock(m_cache_mutex);

			for (auto It = m_storage.range_begin(range, rsx::section_bounds::locked_range, true); It != m_storage.range_end(); It++)
			{
				if ((*It).get_protection() == utils::protection::no)
				{
					conflicts++;
					return nullptr;
				}
			}

			auto& block = m_storage.block_for(range);
			section_storage_type* sec = nullptr;
			for (auto& tex : block)
			{
				if (tex.get_context() == texture_upload_context::vd1_vertex && !tex.is_locked() && tex.get_section_range() == range)
				{
					sec = &tex;
					break;
				}
			}

			if (!sec)
			{
				update_cache_tag(4);
				sec = &block.create_section();
			}

			sec->reset(range);
			sec->set_context(texture_upload_context::vd1_vertex);
			sec->protect(utils::protection::ro);
			sec->set_dirty(false);
			read_only_range = sec->get_min_max(read_only_range, rsx::section_bounds::locked_range);
			update_cache_tag(0);
			return sec;
		}

		// Still ours, armed and unwritten (the caller holds vd1_vx_lock())
		static bool vd1_vx_clean(const section_storage_type* sec, u32 base, u32 length)
		{
			return sec && sec->get_context() == texture_upload_context::vd1_vertex && sec->is_locked() && !sec->is_dirty() &&
				sec->get_section_base() == base && sec->get_section_size() == length;
		}

		// A reader lock on the cache for a run of vd1_vx_clean calls
		template <typename F>
		void vd1_vx_locked(F&& f)
		{
			vd1_wait_cache_mutex(false);
			reader_lock lock(m_cache_mutex);
			f();
		}

		// vanillad1: X527.15 SP6 / SP7 / SP8 (live, the conversion memo): a view made from one surface by a copy or a blit
		// (copy_image_static / _dynamic, blit_image_static, atlas_gather with one section) into X32_FLOAT (SP6), RGBA FP16 (SP7)
		// or Y16X16 FP16 (SP8) is kept for the frame with the source's content version (render_target_descriptor::vd1_version:
		// every draw into it, every on_write, the backend's loads, clears and resolves move it) and handed back while the
		// version holds, instead of converting again (stock converts again after every bind of an overlapping target, and for
		// every bind of an RCB-range or cyclic source). A source the backend cannot version (not a surface, or with pending
		// changes) goes stock. =2 runs stock and counts what =1 would reuse. Released at the frame's end.
		struct vd1_conv_entry_t
		{
			u64 props = 0;
			u32 address = 0;
			u32 remap = 0;
			u32 cls = 0;
			u64 version = 0;
			copy_region_descriptor region{};
			image_view_type view{};
		};
		std::vector<vd1_conv_entry_t> m_vd1_conv;
		struct vd1_conv_stats_t
		{
			u32 frames = 0, other = 0;
			std::array<u32, 3> asked{}, unversioned{}, reused{}, would{}, changed{}, made{};
			u64 last_ms = 0;
		} m_vd1_conv_stats{};

		// The source's content version, 0 = cannot tell (the backend: a surface with no pending changes)
		virtual u64 vd1_source_version(image_resource_type /*src*/) const
		{
			return 0;
		}

		static u32 vd1_conv_class(const deferred_subresource& desc)
		{
			if (desc.sections_to_copy.size() != 1 ||
				(desc.op != deferred_request_command::copy_image_static && desc.op != deferred_request_command::copy_image_dynamic &&
				 desc.op != deferred_request_command::blit_image_static && desc.op != deferred_request_command::atlas_gather))
			{
				return 0;
			}

			switch (desc.gcm_format)
			{
			case CELL_GCM_TEXTURE_X32_FLOAT: return 1;
			case CELL_GCM_TEXTURE_W16_Z16_Y16_X16_FLOAT: return 2;
			case CELL_GCM_TEXTURE_Y16_X16_FLOAT: return 3;
			default: return 4; // counted only
			}
		}

		static u32 vd1_conv_mode(u32 cls)
		{
			switch (cls)
			{
			case 1: return vd1::live(vd1::lf::SP6);
			case 2: return vd1::live(vd1::lf::SP7); // vanillad1: X527.15 SP7: RGBA16F (census (b))
			case 3: return vd1::live(vd1::lf::SP8); // vanillad1: X527.15 SP8: RG16F (census (c))
			default: return 0;
			}
		}

		static bool vd1_conv_same_region(const copy_region_descriptor& a, const copy_region_descriptor& b)
		{
			return a.src == b.src && a.xform == b.xform && a.base_addr == b.base_addr && a.level == b.level &&
				a.src_x == b.src_x && a.src_y == b.src_y && a.src_w == b.src_w && a.src_h == b.src_h &&
				a.dst_x == b.dst_x && a.dst_y == b.dst_y && a.dst_z == b.dst_z && a.dst_w == b.dst_w && a.dst_h == b.dst_h;
		}

		// The frame's end: the memo's views go; one line every 10 s while any of the three is on
		void vd1_conv_frame_end()
		{
			for (auto& e : m_vd1_conv)
			{
				if (e.view) release_temporary_subresource(e.view);
			}
			m_vd1_conv.clear();

			auto& s = m_vd1_conv_stats;
			const u32 m6 = vd1::live(vd1::lf::SP6), m7 = vd1::live(vd1::lf::SP7), m8 = vd1::live(vd1::lf::SP8);
			if (!(m6 | m7 | m8))
			{
				s = {};
				return;
			}

			s.frames++;
			const u64 now = get_system_time() / 1000;
			if (!s.last_ms)
			{
				s.last_ms = now;
				return;
			}
			if (now - s.last_ms < 10'000)
			{
				return;
			}

			rsx_log.notice("vanillad1: convmemo 10s: frames %u; SP6=%u (X32F) asked %u, unversioned %u, made %u, reused %u, would reuse %u, source changed %u; "
				"SP7=%u (RGBA16F) asked %u, unversioned %u, made %u, reused %u, would reuse %u, source changed %u; "
				"SP8=%u (RG16F) asked %u, unversioned %u, made %u, reused %u, would reuse %u, source changed %u; other one-source conversions %u",
				s.frames, m6, s.asked[0], s.unversioned[0], s.made[0], s.reused[0], s.would[0], s.changed[0],
				m7, s.asked[1], s.unversioned[1], s.made[1], s.reused[1], s.would[1], s.changed[1],
				m8, s.asked[2], s.unversioned[2], s.made[2], s.reused[2], s.would[2], s.changed[2], s.other);
			s = {};
			s.last_ms = now;
		}

		image_view_type create_temporary_subresource(commandbuffer_type &cmd, deferred_subresource& desc)
		{
			// vanillad1: RCB range (P13): a view converted from a surface in VANILLAD1_RCB_RANGE is never cached (released
			// after the draw): each bind converts again from the surface as it is now
			if (!desc.do_not_cache && vd1_rcb_covers(utils::address_range32::start_length(desc.address,
				std::max<u32>(std::max<u32>(desc.pitch, desc.width * desc.bpp), 1u) * std::max<u16>(desc.height, 1))))
			{
				desc.do_not_cache = true;
			}

			if (!desc.do_not_cache) [[likely]]
			{
				const auto desc_key = desc.encoded_properties();
				const auto found = m_temporary_subresource_cache.equal_range(desc.address);
				for (auto It = found.first; It != found.second; ++It)
				{
					if (It->second.first.encoded_properties() != desc_key)
						continue;

					if (desc.op == deferred_request_command::copy_image_dynamic)
						update_image_contents(cmd, It->second.second, desc);

					return It->second.second;
				}
			}

			vd1_wait_cache_mutex(true);
			std::lock_guard lock(m_cache_mutex);
			image_view_type result = 0;

			// vanillad1: X527.15 SP6-SP8: the conversion memo (see vd1_conv_entry_t)
			const u32 vd1_cls = vd1_conv_class(desc);
			const u32 vd1_mode = vd1_conv_mode(vd1_cls);
			u64 vd1_ver = 0;
			u32 vd1_remap = 0;
			if (vd1_cls == 4 && (vd1::live(vd1::lf::SP6) | vd1::live(vd1::lf::SP7) | vd1::live(vd1::lf::SP8)))
			{
				m_vd1_conv_stats.other++;
			}
			if (vd1_mode)
			{
				const u32 ci = vd1_cls - 1;
				m_vd1_conv_stats.asked[ci]++;
				vd1_ver = vd1_source_version(desc.sections_to_copy[0].src);
				vd1_remap = rsx::get_remap_encoding(desc.remap);
				if (!vd1_ver)
				{
					m_vd1_conv_stats.unversioned[ci]++;
				}
				else
				{
					const u64 props = desc.encoded_properties();
					for (auto it = m_vd1_conv.begin(); it != m_vd1_conv.end(); ++it)
					{
						if (it->props != props || it->address != desc.address || it->remap != vd1_remap ||
							!vd1_conv_same_region(it->region, desc.sections_to_copy[0]))
						{
							continue;
						}

						if (it->version == vd1_ver)
						{
							if (vd1_mode == 1 && it->view)
							{
								m_vd1_conv_stats.reused[ci]++;
								return it->view;
							}
							m_vd1_conv_stats.would[ci]++;
						}
						else
						{
							m_vd1_conv_stats.changed[ci]++;
						}

						// replaced by this request's own conversion below
						if (it->view) release_temporary_subresource(it->view);
						m_vd1_conv.erase(it);
						break;
					}
				}
			}

			switch (desc.op)
			{
			case deferred_request_command::cubemap_gather:
			{
				result = generate_cubemap_from_images(cmd, desc);
				break;
			}
			case deferred_request_command::cubemap_unwrap:
			{
				rsx::simple_array<copy_region_descriptor> sections;
				expand_cube_unwrap_sections(sections, desc);

				auto unwrap_desc = desc;
				unwrap_desc.op = deferred_request_command::cubemap_gather;
				unwrap_desc.sections_to_copy = std::move(sections);

				result = generate_cubemap_from_images(cmd, unwrap_desc);
				break;
			}
			case deferred_request_command::_3d_gather:
			{
				result = generate_3d_from_2d_images(cmd, desc);
				break;
			}
			case deferred_request_command::linear_reinterpret: // vanillad1: LUT on the GPU (X302)
			{
				result = generate_reinterpreted_from_surface(cmd, desc);
				break;
			}
			case deferred_request_command::_3d_unwrap:
			{
				rsx::simple_array<copy_region_descriptor> sections;
				expand_3d_unwrap_sections(sections, desc, 0);

				auto unwrap_desc = desc;
				unwrap_desc.op = deferred_request_command::_3d_gather;
				unwrap_desc.sections_to_copy = std::move(sections);

				result = generate_3d_from_2d_images(cmd, unwrap_desc);
				break;
			}
			case deferred_request_command::atlas_gather:
			case deferred_request_command::blit_image_static:
			{
				result = generate_atlas_from_images(cmd, desc);
				break;
			}
			case deferred_request_command::copy_image_static:
			case deferred_request_command::copy_image_dynamic:
			{
				result = create_temporary_subresource_view(cmd, desc);
				break;
			}
			case deferred_request_command::mipmap_gather:
			{
				result = generate_2d_mipmaps_from_images(cmd, desc);
				break;
			}
			default:
			{
				//Throw
				fmt::throw_exception("Invalid deferred command op 0x%X", static_cast<u32>(desc.op));
			}
			}

			// vanillad1: X527.15 SP6-SP8: =1 the memo owns the view (out of the stock caches: no stale hit there, released at the
			// frame's end); =2 only the key and the version, the view goes the stock way
			if (result && vd1_mode && vd1_ver)
			{
				m_vd1_conv_stats.made[vd1_cls - 1]++;
				if (m_vd1_conv.size() >= 32)
				{
					if (m_vd1_conv.front().view) release_temporary_subresource(m_vd1_conv.front().view);
					m_vd1_conv.erase(m_vd1_conv.begin());
				}

				vd1_conv_entry_t e{};
				e.props = desc.encoded_properties();
				e.address = desc.address;
				e.remap = vd1_remap;
				e.cls = vd1_cls;
				e.version = vd1_ver;
				e.region = desc.sections_to_copy[0];
				e.view = (vd1_mode == 1) ? result : image_view_type{};
				m_vd1_conv.push_back(e);

				if (vd1_mode == 1)
				{
					return result;
				}
			}

			if (result) [[likely]]
			{
				if (!desc.do_not_cache) [[likely]]
				{
					m_temporary_subresource_cache.insert({ desc.address,{ desc, result } });
				}
				else
				{
					m_uncached_subresources.push_back(result);
				}
			}

			return result;
		}

		void release_uncached_temporary_subresources()
		{
			for (auto& view : m_uncached_subresources)
			{
				release_temporary_subresource(view);
			}

			m_uncached_subresources.clear();
		}

		void notify_surface_changed(const utils::address_range32& range)
		{
			for (auto It = m_temporary_subresource_cache.begin(); It != m_temporary_subresource_cache.end();)
			{
				const auto& desc = It->second.first;
				if (range.overlaps(desc.cache_range))
				{
					release_temporary_subresource(It->second.second);
					It = m_temporary_subresource_cache.erase(It);
				}
				else
				{
					++It;
				}
			}
		}

		// vanillad1: X527.15 SP5 (live, the texture lookup memo): fast_texture_search is 2.2-2.5 % of the RSX thread at the plaza
		// and in the fight (X527). Most calls end at a cached section found by a walk: the block's sections (compressed formats)
		// or the sections in the range (find_texture_from_range, others). A hit of either walk is remembered by its key while
		// the cache's update tag stays the same (any section created, invalidated or flushed moves it), and the next call with
		// that key takes the section again after the checks the walk made on it (not dirty, the same address, format and size,
		// the same swizzle for the range walk, the protection synced). The ROP-bound (cyclic) check runs first as before; a
		// lookup that prefers the surface cache is never remembered. SP5=1 on; =2 runs stock and counts a different section.
		struct vd1_tsm_entry_t
		{
			u64 tag = 0; // m_cache_update_tag when stored; 0 = empty
			u32 address = 0, format = 0, pitch = 0, range_len = 0, bits = 0;
			u16 width = 0, height = 0, depth = 0;
			section_storage_type* sec = nullptr;
		};
		std::array<vd1_tsm_entry_t, 4096> m_vd1_tsm{}; // X527.15 SP5 build 3: 4,096 slots, a multiplicative hash (512 by address bits collided)
		section_storage_type* m_vd1_tsm_last = nullptr; // the section the stock search returned directly (local hit), or null
		struct vd1_tsm_stats_t
		{
			u32 calls = 0, eligible = 0, hits = 0, stored = 0, old_tag = 0, failed_check = 0, compared = 0, different = 0;
			u32 eligible_c = 0, hits_c = 0; // vanillad1: X527.15 SP21: of them, compressed formats
			u64 last_ms = 0;
		} m_vd1_tsm_stats{};

		template <typename SurfaceStoreType, typename... Args>
		sampled_image_descriptor fast_texture_search(
			commandbuffer_type& cmd,
			const image_section_attributes_t& attr,
			const size3f& scale,
			const texture_channel_remap_t& remap,
			const texture_cache_search_options& options,
			const utils::address_range32& memory_range,
			rsx::texture_dimension_extended extended_dimension,
			SurfaceStoreType& m_rtts, Args&&... extras)
		{
			const u32 vd1_mode = vd1::live(vd1::lf::SP5);
			if (!vd1_mode) [[likely]]
			{
				return vd1_fts_stock(cmd, attr, scale, remap, options, memory_range, extended_dimension, m_rtts, std::forward<Args>(extras)...);
			}

			auto& st = m_vd1_tsm_stats;
			st.calls++;
			if (!(st.calls & 255))
			{
				const u64 now = get_system_time() / 1000;
				if (!st.last_ms)
				{
					st.last_ms = now;
				}
				else if (now - st.last_ms >= 10'000)
				{
					auto& w = m_vd1_tag_why;
					rsx_log.notice("vanillad1: tsmemo 10s: SP5=%u SP21=%u lookups %u, could be remembered %u (compressed %u), taken from the memo %u "
						"(compressed %u), stored %u, cache changed since %u, failed the checks %u; =2 compared %u, different %u; the cache tag "
						"moved by: flush %u, invalidate %u, lock_memory_region %u, new section %u, blits %u/%u/%u, new texture %u, DMA section %u, other %u",
						vd1_mode, vd1::live(vd1::lf::SP21), st.calls, st.eligible, st.eligible_c, st.hits, st.hits_c, st.stored, st.old_tag,
						st.failed_check, st.compared, st.different, w[1].load(), w[2].load(), w[3].load(), w[4].load(), w[5].load(), w[6].load(),
						w[7].load(), w[8].load(), w[9].load(), w[0].load());
					for (auto& c : w) c = 0;
					st = {};
					st.last_ms = now;
				}
			}

			// Only the two direct section hits are remembered: a compressed format's block walk, or the range walk with no
			// surface preference. The cyclic (ROP-bound) check comes first in stock for non-compressed formats: kept live
			const bool vd1_compressed = options.is_compressed_format;
			const bool vd1_eligible = vd1_compressed || (!options.prefer_surface_cache && !m_rtts.address_is_bound(attr.address));
			if (!vd1_eligible)
			{
				return vd1_fts_stock(cmd, attr, scale, remap, options, memory_range, extended_dimension, m_rtts, std::forward<Args>(extras)...);
			}
			st.eligible++;

			// vanillad1: X527.15 SP21 (live): a compressed format's walk reads only the sections its address's 1 MiB block owns, so
			// its memo holds while that block's epoch does (vd1_epoch: a section there made clean, reset or given resources), not
			// the whole cache's update tag (which every invalidation, lock and blit anywhere moves). Others keep the global tag.
			const bool vd1_blockv = vd1_compressed && vd1::live(vd1::lf::SP21);
			if (vd1_compressed) st.eligible_c++;
			const u32 vd1_bits = (vd1_compressed ? 1u : 0u) | (attr.swizzled ? 2u : 0u) | ((options.lookup_mask & 0xffu) << 8) |
				(static_cast<u32>(extended_dimension) << 16) | (vd1_blockv ? (1u << 24) : 0u);
			const u32 vd1_len = memory_range.length();
			auto& e = m_vd1_tsm[static_cast<u32>(((u64{attr.address} ^ (u64{attr.gcm_format} << 32) ^ (u64{attr.width} << 40) ^ (u64{attr.height} << 52) ^ u64{vd1_bits} * 0x51ED27u) * 0x9E3779B97F4A7C15ull) >> 52) & 4095u];
			auto vd1_validity = [&]() -> u64
			{
				return vd1_blockv ? m_storage.block_for(attr.address).vd1_epoch.load() : m_cache_update_tag.load();
			};
			const u64 vd1_tag = vd1_validity();
			const bool vd1_key_same = e.tag && e.address == attr.address && e.format == attr.gcm_format && e.pitch == attr.pitch &&
				e.range_len == vd1_len && e.bits == vd1_bits && e.width == attr.width && e.height == attr.height && e.depth == attr.depth;

			section_storage_type* vd1_sec = nullptr;
			if (vd1_key_same)
			{
				if (e.tag != vd1_tag)
				{
					st.old_tag++;
				}
				else if (!e.sec->is_dirty() && e.sec->matches(attr.address, attr.gcm_format, attr.width, attr.height, attr.depth, 0) &&
					(vd1_compressed || e.sec->is_swizzled() == attr.swizzled) && e.sec->sync_protection())
				{
					vd1_sec = e.sec;
				}
				else
				{
					st.failed_check++;
				}
			}

			if (vd1_sec && vd1_mode == 1)
			{
				st.hits++;
				if (vd1_compressed) st.hits_c++;
				return
				{
					vd1_sec->get_view(remap),
					vd1_sec->get_context(),
					vd1_sec->get_format_class(),
					scale,
					vd1_sec->get_image_type(),
					vd1_sec->get_section_base()
				};
			}

			m_vd1_tsm_last = nullptr;
			auto vd1_result = vd1_fts_stock(cmd, attr, scale, remap, options, memory_range, extended_dimension, m_rtts, std::forward<Args>(extras)...);

			if (vd1_sec)
			{
				st.compared++;
				if (m_vd1_tsm_last != vd1_sec) st.different++;
			}

			if (m_vd1_tsm_last && vd1_validity() == vd1_tag)
			{
				e = { vd1_tag, attr.address, attr.gcm_format, attr.pitch, vd1_len, vd1_bits, attr.width, attr.height, attr.depth, m_vd1_tsm_last };
				if (m_vd1_tsm_last != vd1_sec) st.stored++; // =2: a would-be hit (counted in "compared") is not a new store
			}
			else if (vd1_key_same)
			{
				e.tag = 0;
			}

			m_vd1_tsm_last = nullptr;
			return vd1_result;
		}

		template <typename SurfaceStoreType, typename... Args>
		sampled_image_descriptor vd1_fts_stock(
			commandbuffer_type& cmd,
			const image_section_attributes_t& attr,
			const size3f& scale,
			const texture_channel_remap_t& remap,
			const texture_cache_search_options& options,
			const utils::address_range32& memory_range,
			rsx::texture_dimension_extended extended_dimension,
			SurfaceStoreType& m_rtts, Args&&... /*extras*/)
		{
			if (options.is_compressed_format) [[likely]]
			{
				// Most mesh textures are stored as compressed to make the most of the limited memory
				if (auto cached_texture = find_texture_from_dimensions(attr.address, attr.gcm_format, attr.width, attr.height, attr.depth))
				{
					m_vd1_tsm_last = cached_texture; // vanillad1: X527.15 SP5
					return
					{
						cached_texture->get_view(remap),
						cached_texture->get_context(),
						cached_texture->get_format_class(),
						scale,
						cached_texture->get_image_type(),
						cached_texture->get_section_base()
					};
				}

				return {};
			}

			// Fast lookup for cyclic reference
			if (m_rtts.address_is_bound(attr.address)) [[unlikely]]
			{
				if (auto texptr = m_rtts.get_surface_at(attr.address);
					helpers::check_framebuffer_resource(texptr, attr, extended_dimension))
				{
					const bool force_convert = !render_target_format_is_compatible(texptr, attr.gcm_format);

					auto result = helpers::process_framebuffer_resource_fast<sampled_image_descriptor>(
						cmd, texptr, attr, {}, scale, extended_dimension, remap, true, force_convert);

					if (!options.skip_texture_barriers && result.is_cyclic_reference)
					{
						// A texture barrier is only necessary when the rendertarget is going to be bound as a shader input.
						// If a temporary copy is to be made, this should not be invoked
						insert_texture_barrier(cmd, texptr);
					}

					return result;
				}
			}

			rsx::simple_array<typename SurfaceStoreType::surface_overlap_info> overlapping_fbos;
			rsx::simple_array<section_storage_type*> overlapping_locals;

			auto fast_fbo_check = [&]() -> sampled_image_descriptor
			{
				const auto& last = overlapping_fbos.back();

				if (!last.is_clipped) //<- A non-clipped hit fully contains the requested box. We're good to go with the framebuffer processing.
				{
					const bool force_convert = !render_target_format_is_compatible(last.surface, attr.gcm_format);

					// Need to check for cyclic ref since we now allow offsets.
					const bool surface_is_rop_target = m_rtts.address_is_bound(last.base_address);

					auto result = helpers::process_framebuffer_resource_fast<sampled_image_descriptor>(
						cmd, last.surface, attr, position2u(last.src_area.x, last.src_area.y), scale, extended_dimension, remap, surface_is_rop_target, force_convert);

					if (!options.skip_texture_barriers && result.is_cyclic_reference)
					{
						ensure(surface_is_rop_target);
						insert_texture_barrier(cmd, last.surface);
					}

					return result;
				}

				return {};
			};

			// Check surface cache early if the option is enabled
			if (options.prefer_surface_cache)
			{
				const u32 block_h = (attr.depth * attr.slice_h);
				overlapping_fbos = m_rtts.get_merged_texture_memory_region(cmd, attr.address, attr.width, block_h, attr.pitch, attr.bpp, rsx::surface_access::shader_read);

				if (!overlapping_fbos.empty())
				{
					if (auto result = fast_fbo_check(); result.validate())
					{
						return result;
					}

					if (options.skip_texture_merge)
					{
						overlapping_fbos.clear();
					}
				}
			}

			// Check shader_read storage. In a given scene, reads from local memory far outnumber reads from the surface cache
			const u32 lookup_mask = rsx::texture_upload_context::shader_read | rsx::texture_upload_context::blit_engine_dst | rsx::texture_upload_context::blit_engine_src;
			overlapping_locals = find_texture_from_range<true>(memory_range, attr.height > 1 ? attr.pitch : 0, lookup_mask & options.lookup_mask);

			// Search for exact match if possible
			for (auto& cached_texture : overlapping_locals)
			{
				if (cached_texture->matches(attr.address, attr.gcm_format, attr.width, attr.height, attr.depth, 0))
				{
#ifdef TEXTURE_CACHE_DEBUG
					if (!memory_range.inside(cached_texture->get_confirmed_range()))
					{
						// TODO. This is easily possible for blit_dst textures if the blit is incomplete in Y
						// The possibility that a texture will be split into parts on the CPU like this is very rare
						continue;
					}
#endif
					if (attr.swizzled != cached_texture->is_swizzled())
					{
						// We can have the correct data in cached_texture but it needs decoding before it can be sampled.
						// Usually a sign of a game bug where the developer forgot to mark the texture correctly the first time we see it.
						// TODO: This section should execute under an exclusive lock, but we're not actually modifying any object references, only flags
						rsx_log.warning("A texture was found in cache for address 0x%x, but swizzle flag does not match", attr.address);
						cached_texture->unprotect();
						cached_texture->set_dirty(true);
						break;
					}

					m_vd1_tsm_last = cached_texture; // vanillad1: X527.15 SP5
					return
					{
						cached_texture->get_view(remap),
						cached_texture->get_context(),
						cached_texture->get_format_class(),
						scale,
						cached_texture->get_image_type(),
						cached_texture->get_section_base()
					};
				}
			}

			if (!overlapping_locals.empty())
			{
				// Remove everything that is not a transfer target
				overlapping_locals.erase_if([](const auto& e)
				{
					return e->is_dirty() || (e->get_context() != rsx::texture_upload_context::blit_engine_dst);
				});
			}

			if (!options.prefer_surface_cache)
			{
				// Now check for surface cache hits
				const u32 block_h = (attr.depth * attr.slice_h);
				overlapping_fbos = m_rtts.get_merged_texture_memory_region(cmd, attr.address, attr.width, block_h, attr.pitch, attr.bpp, rsx::surface_access::shader_read);
			}

			// vanillad1: LUT on the GPU (X302): a linear colour target re-read over exactly its bytes as a 3D texture (the 16^3
			// grading LUT in a 256x16 target). The surface lookup rejects it on pitch, and the CPU path behind this flushes the
			// target with a hard GPU wait. Anything not matching exactly stays on that path.
			if (vd1::live(vd1::lf::E18) && overlapping_fbos.empty() && overlapping_locals.empty() && !attr.swizzled &&
				extended_dimension == rsx::texture_dimension_extended::texture_dimension_3d && attr.mipmaps <= 1 && attr.pitch == attr.width * attr.bpp)
			{
				if (auto surface = m_rtts.get_surface_at(attr.address); surface && !surface->is_depth_surface() && surface->get_spp() == 1 &&
					surface->get_bpp() == attr.bpp && surface->get_rsx_pitch() == surface->get_native_pitch() &&
					surface->get_memory_range().length() == memory_range.length() &&
					surface->width() * surface->height() * attr.bpp == memory_range.length() &&
					render_target_format_is_compatible(surface, attr.gcm_format))
				{
					surface->memory_barrier(cmd, rsx::surface_access::transfer_read);
					if (surface->test())
					{
						const coord3u src_rect = { 0, 0, 0, surface->width(), surface->height(), 1 };
						const coord3u dst_rect = { 0, 0, 0, attr.width, attr.height, attr.depth };
						auto desc = deferred_subresource::create_copy(surface->get_surface(rsx::surface_access::transfer_read),
							attr, src_rect, dst_rect, rsx::surface_transform::identity, remap);
						desc.op = deferred_request_command::linear_reinterpret;
						desc.do_not_cache = m_rtts.address_is_bound(attr.address);
						return { std::move(desc), texture_upload_context::framebuffer_storage, classify_format(attr.gcm_format), scale, extended_dimension, attr.address };
					}
				}
			}

			if (!overlapping_fbos.empty() || !overlapping_locals.empty())
			{
				int _pool = -1;
				if (overlapping_locals.empty()) [[likely]]
				{
					_pool = 0;
				}
				else if (overlapping_fbos.empty())
				{
					_pool = 1;
				}
				else
				{
					_pool = (overlapping_locals.back()->last_write_tag < overlapping_fbos.back().surface->last_use_tag) ? 0 : 1;
				}

				if (_pool == 0)
				{
					// Surface cache data is newer, check if this thing fits our search parameters
					if (!options.prefer_surface_cache)
					{
						if (auto result = fast_fbo_check(); result.validate())
						{
							return result;
						}
					}
				}
				else if (extended_dimension <= rsx::texture_dimension_extended::texture_dimension_2d)
				{
					const auto last = overlapping_locals.back();
					const auto src_bpp = get_format_block_size_in_bytes(last->get_gcm_format());
					const auto normalized_width = u16((last->get_width() * src_bpp) / attr.bpp);

					if (last->get_section_base() == attr.address &&
						normalized_width >= attr.width && last->get_height() >= attr.height)
					{
						u32  gcm_format = attr.gcm_format;
						const bool gcm_format_is_depth = helpers::is_gcm_depth_format(attr.gcm_format);

						if (!gcm_format_is_depth && last->is_depth_texture())
						{
							// While the copy routines can perform a typeless cast, prefer to not cross the aspect barrier if possible
							gcm_format = helpers::get_compatible_depth_format(attr.gcm_format);
						}

						auto new_attr = attr;
						new_attr.gcm_format = gcm_format;

						if (last->get_gcm_format() == attr.gcm_format && attr.edge_clamped)
						{
							// Clipped view
							auto viewed_image = last->get_raw_texture();
							sampled_image_descriptor result =
							{
								viewed_image->get_view(remap),
								last->get_context(),
								viewed_image->format_class(),
								scale,
								extended_dimension,
								attr.address,
								false,
								viewed_image->samples()
							};

							helpers::calculate_sample_clip_parameters(result, position2i(0, 0), size2i(attr.width, attr.height), size2i(normalized_width, last->get_height()));
							return result;
						}

						// Declare transfer rect in dest space and request coordinate transform
						const coord3u xfer_rect = { 0, 0, 0, attr.width, attr.height, 1 };
						return
						{
							deferred_subresource::create_copy(
								last->get_raw_texture(),
								new_attr,
								xfer_rect,
								surface_transform::coordinate_transform,
								remap),
							last->get_context(),
							classify_format(gcm_format),
							scale,
							extended_dimension,
							attr.address
						};
					}
				}

				auto result = helpers::merge_cache_resources<sampled_image_descriptor>(
					cmd, overlapping_fbos, overlapping_locals, attr, scale, extended_dimension, remap, _pool);

				const bool is_simple_subresource_copy =
					(result.external_subresource_desc.op == deferred_request_command::copy_image_static) ||
					(result.external_subresource_desc.op == deferred_request_command::copy_image_dynamic) ||
					(result.external_subresource_desc.op == deferred_request_command::blit_image_static);

				if (attr.edge_clamped &&
					!g_cfg.video.strict_rendering_mode &&
					is_simple_subresource_copy &&
					render_target_format_is_compatible(result.external_subresource_desc.src0(), attr.gcm_format))
				{
					helpers::convert_image_transfer_to_clip_descriptor(result, remap, false);

					if (!!result.ref_address && m_rtts.address_is_bound(result.ref_address))
					{
						result.is_cyclic_reference = true;

						auto texptr = ensure(m_rtts.get_surface_at(result.ref_address));
						insert_texture_barrier(cmd, texptr);
					}

					return result;
				}

				if (options.skip_texture_merge)
				{
					if (is_simple_subresource_copy)
					{
						return result;
					}

					return {};
				}

				const auto section_count = result.external_subresource_desc.sections_to_copy.size();
				if (section_count == 0)
				{
					// Fail
					return {};
				}

				bool result_is_valid = result.atlas_covers_target_area(section_count == 1 ? 99 : 90);
				// vanillad1: WCB only range (P5): a sampled range outside the ranges was not written back: as with WCB off
				const bool vd1_wcb = !!g_cfg.video.write_color_buffers && vd1_wcb_covers(utils::address_range32::start_length(
					attr.address, std::max<u32>(std::max<u32>(attr.pitch, attr.width * attr.bpp), 1u) * std::max<u16>(attr.height, 1)));
				if (_pool == 0 && !result_is_valid && !vd1_wcb && !g_cfg.video.write_depth_buffer)
				{
					// Avoid WCB requirement for some games with wrongly declared sampler dimensions.
					// Some games may render a small region (e.g 1024x256x2) and sample a huge texture (e.g 1024x1024).
					// Seen in APF2k8 - this causes missing bits to be reuploaded from CPU which can cause WCB requirement.
					// We work around the issue by forcing a background data load on the subresource to fill the missing data hole.
					result_is_valid = true;
					result.external_subresource_desc.force_bg_load = true;
				}

				if (!result_is_valid)
				{
					return {};
				}

				// Check for possible duplicates
				usz max_overdraw_ratio = u32{ umax };
				usz max_safe_sections = u32{ umax };

				switch (result.external_subresource_desc.op)
				{
				case deferred_request_command::atlas_gather:
					max_overdraw_ratio = 150;
					max_safe_sections = 8 + 2 * attr.mipmaps;
					break;
				case deferred_request_command::cubemap_gather:
					max_overdraw_ratio = 150;
					max_safe_sections = 6 * 2 * attr.mipmaps;
					break;
				case deferred_request_command::_3d_gather:
					// 3D gather can have very many input sections, try to keep section count low
					max_overdraw_ratio = 125;
					max_safe_sections = (attr.depth * attr.mipmaps * 110) / 100;
					break;
				default:
					break;
				}

				if (overlapping_fbos.size() > max_safe_sections)
				{
					// Are we really over-budget?
					u32 coverage_size = 0;
					for (const auto& section : overlapping_fbos)
					{
						const auto area = section.surface->get_native_pitch() * section.surface->template get_surface_height<rsx::surface_metrics::bytes>();
						coverage_size += area;
					}

					if (const auto coverage_ratio = (coverage_size * 100ull) / memory_range.length();
						coverage_ratio > max_overdraw_ratio)
					{
						rsx_log.warning("[Performance warning] Texture gather routine encountered too many objects! Operation=%d, Mipmaps=%d, Depth=%d, Sections=%zu, Ratio=%llu%",
							static_cast<int>(result.external_subresource_desc.op), attr.mipmaps, attr.depth, overlapping_fbos.size(), coverage_ratio);
						m_rtts.check_for_duplicates(overlapping_fbos);
					}
				}

				// Optionally disallow caching if resource is being written to as it is being read from
				for (const auto& section : overlapping_fbos)
				{
					if (m_rtts.address_is_bound(section.base_address))
					{
						if (result.external_subresource_desc.op == deferred_request_command::copy_image_static)
						{
							result.external_subresource_desc.op = deferred_request_command::copy_image_dynamic;
						}
						else
						{
							result.external_subresource_desc.do_not_cache = true;
						}

						break;
					}
				}

				return result;
			}

			return {};
		}

		template <typename surface_store_type, typename RsxTextureType>
		bool test_if_descriptor_expired(commandbuffer_type& cmd, surface_store_type& surface_cache, sampled_image_descriptor* descriptor, const RsxTextureType& tex)
		{
			// vanillad1: X527.14 TINYTEX (1, and 0 after 1: a section keeps its hash guard until it is reset): a hash-guarded texture
			// raises no fault when the CPU writes it, so nothing marks the samplers dirty: its descriptor is looked up again at
			// every draw (find_cached_texture compares the hash there)
			if (descriptor->ref_address && descriptor->upload_context == texture_upload_context::shader_read &&
				vd1::live(vd1::lf::TINYTEX) != 2 && vd1_tinytex::is_hot(descriptor->ref_address))
			{
				vd1_tinytex::g_relooks.fetch_add(1, std::memory_order_relaxed);
				return true;
			}

			// vanillad1: RCB keep (P13.1): a sampler over VANILLAD1_RCB_RANGE is re-resolved every draw, so the fetch always goes
			// upload_texture -> get_merged_texture_memory_region -> memory_barrier(shader_read) (the P13 reload)
			// vanillad1: cached RCB test (X302): the ranges never change, so the answer holds while ref_address does
			if (descriptor->ref_address)
			{
				bool vd1_hit;
				if (vd1::live(vd1::lf::E3B))
				{
					if (descriptor->vd1_rcb_addr != descriptor->ref_address)
					{
						descriptor->vd1_rcb_addr = descriptor->ref_address;
						descriptor->vd1_rcb_hit = vd1_rcb_covers(utils::address_range32::start_length(descriptor->ref_address, 1));
					}
					vd1_hit = descriptor->vd1_rcb_hit;
				}
				else
				{
					vd1_hit = vd1_rcb_covers(utils::address_range32::start_length(descriptor->ref_address, 1));
				}

				if (vd1_hit)
				{
					g_vd1_rcb.forced++;
					return true;
				}
			}

			auto result = descriptor->is_expired(surface_cache);
			if (result.second && descriptor->is_cyclic_reference)
			{
				/* NOTE: All cyclic descriptors updated via fast update must have a barrier check
				 * It is possible for the following sequence of events to break common-sense tests
				 * 1. Cyclic ref occurs normally in upload_texture
				 * 2. Surface is swappd out, but texture is not updated
				 * 3. Surface is swapped back in. Surface cache resets layout to optimal rasterization layout
				 * 4. During bind, the surface is converted to shader layout because it is not in GENERAL layout
				 */
				if (!texture_cache_helpers::force_strict_fbo_sampling(result.second->samples()))
				{
					insert_texture_barrier(cmd, result.second, false);
				}
				else if (descriptor->image_handle)
				{
					// Sanity check
					ensure(descriptor->format_ex.format_bits == tex.format());

					// Rebuild duplicate surface
					auto src = descriptor->image_handle->image();
					rsx::image_section_attributes_t attr;
					attr.address = descriptor->ref_address;
					attr.gcm_format = descriptor->format_ex.format();
					attr.width = src->width();
					attr.height = src->height();
					attr.depth = 1;
					attr.mipmaps = 1;
					attr.pitch = 0;  // Unused
					attr.slice_h = src->height();
					attr.bpp = get_format_block_size_in_bytes(attr.gcm_format);
					attr.swizzled = false;

					// Sanity checks
					const bool gcm_format_is_depth = helpers::is_gcm_depth_format(attr.gcm_format);
					const bool bound_surface_is_depth = surface_cache.m_bound_depth_stencil.first == attr.address;
					if (!gcm_format_is_depth && bound_surface_is_depth)
					{
						// While the copy routines can perform a typeless cast, prefer to not cross the aspect barrier if possible
						// This avoids messing with other solutions such as texture redirection as well
						attr.gcm_format = helpers::get_compatible_depth_format(attr.gcm_format);
					}

					const coord3u copy_rect = { 0, 0, 0, attr.width, attr.height, 1 };
					descriptor->external_subresource_desc = deferred_subresource::create_copy(
						src, attr, copy_rect, rsx::surface_transform::identity, rsx::default_remap_vector, true);

					descriptor->external_subresource_desc.do_not_cache = true;
					descriptor->image_handle = nullptr;
				}
				else
				{
					// Force reupload
					return true;
				}
			}

			return result.first;
		}

		// Combine multiple mip level scan results into one gather op
		template <typename RsxTextureType, typename surface_store_type, typename ...Args>
		void gather_3d_mipmap_levels(
			commandbuffer_type& cmd,
			sampled_image_descriptor& base_level,
			const RsxTextureType& tex,
			const image_section_attributes_t& attributes,
			const size3f& scale,
			texture_cache_search_options options,
			surface_store_type& m_rtts,
			Args&&... extras)
		{
			auto& desc = base_level.external_subresource_desc;
			rsx::simple_array<copy_region_descriptor> sections;
			auto attr2 = attributes;
			u32 mipchain_length = static_cast<u32>(get_texture_size(tex, 0));
			bool force_bg_load = desc.force_bg_load;
			u16 levels_found = 1;

			options.skip_texture_merge = true;         //<- We expect all the data to live on either host or guest. Gaps here will be closed by the blit-engine surface cache integration work later (e.g mipchain gen using nv3089).
			options.skip_texture_barriers = true;      //<- We'll be copying the data out, ignore texture barriers.
			options.prefer_surface_cache = (base_level.upload_context == rsx::texture_upload_context::framebuffer_storage);

			for (u8 level = 1; level < attributes.mipmaps; ++level)
			{
				attr2.address = attributes.address + mipchain_length;
				attr2.width = std::max<u16>(attr2.width / 2, 1);
				attr2.height = std::max<u16>(attr2.height / 2, 1);
				attr2.depth = std::max<u16>(attr2.depth / 2, 1);
				attr2.mipmaps = 1;

				// NOTE: Linear textures have the higher mip levels keep the same pitch as the base. This does not work for swizzled though.
				if (attributes.swizzled)
				{
					attr2.pitch = get_format_packed_pitch(attr2.gcm_format, attr2.width, tex.border_type() == CELL_GCM_TEXTURE_BORDER_TEXTURE, true);
				}

				const u32 level_size = static_cast<u32>(get_texture_size(tex, level));
				if (!level_size || !attr2.pitch)
				{
					break;
				}

				attr2.slice_h = static_cast<u16>((level_size / attr2.pitch) / attr2.depth);

				const auto range = utils::address_range32::start_length(attr2.address, level_size);
				auto ret = fast_texture_search(cmd, attr2, scale, tex.decoded_remap(),
					options, range, rsx::texture_dimension_extended::texture_dimension_3d,
					m_rtts, std::forward<Args>(extras)...);

				if (!ret.validate() || ret.image_handle)
				{
					// Level is unavailable, or resolved to a whole image which we cannot splice in as a 2D source.
					break;
				}

				if (sections.empty())
				{
					// Expand the base sections here. One-shot.
					if (desc.op == deferred_request_command::_3d_unwrap)
					{
						expand_3d_unwrap_sections(sections, desc, 0);
					}
					else
					{
						sections = std::move(desc.sections_to_copy);
					}

					ensure(!sections.empty()); // Impossible situation
				}

				auto& sub_desc = ret.external_subresource_desc;
				const auto insert_pos = sections.size();

				switch (sub_desc.op)
				{
				case deferred_request_command::_3d_unwrap:
					expand_3d_unwrap_sections(sections, sub_desc, level);
					break;
				case deferred_request_command::copy_image_static:
				case deferred_request_command::copy_image_dynamic:
				case deferred_request_command::blit_image_static:
				case deferred_request_command::atlas_gather:
					if (attr2.depth > 1) break;
					[[ fallthrough ]];
				case deferred_request_command::_3d_gather:
					for (const auto& section : sub_desc.sections_to_copy)
					{
						sections.push_back(section);
						sections.back().level = level;
					}
					break;
				default:
					break;
				}

				if (sections.size() == insert_pos)
				{
					// Nothing was added.
					break;
				}

				force_bg_load |= sub_desc.force_bg_load;
				mipchain_length += level_size;
				levels_found++;
			}

			if (levels_found == 1)
			{
				// No new mip levels found. Restore the original desc if it was modified.
				if (desc.sections_to_copy.empty() &&
					desc.op != deferred_request_command::_3d_unwrap)
				{
					ensure(!sections.empty());
					desc.sections_to_copy = std::move(sections);
				}
				return;
			}

			// Create the new descriptor for all our new data.
			desc.op = deferred_request_command::_3d_gather;
			desc.mipmaps = levels_found;
			desc.force_bg_load = force_bg_load;
			desc.sections_to_copy = std::move(sections);
			desc.cache_range = utils::address_range32::start_length(attributes.address, mipchain_length);
		}

		// vanillad1: X515.10 p30: VANILLAD1_TEX_TRACE: the name of a deferred request, for the result line
		static const char* vd1_tex_trace_op(deferred_request_command op)
		{
			switch (op)
			{
			case deferred_request_command::copy_image_static: return "copy of one section (cached)";
			case deferred_request_command::copy_image_dynamic: return "copy of one section (not cached)";
			case deferred_request_command::cubemap_gather: return "cubemap gather";
			case deferred_request_command::cubemap_unwrap: return "cubemap unwrap";
			case deferred_request_command::atlas_gather: return "atlas merged from sections";
			case deferred_request_command::_3d_gather: return "3D gather";
			case deferred_request_command::_3d_unwrap: return "3D unwrap";
			case deferred_request_command::mipmap_gather: return "mipmap gather";
			case deferred_request_command::blit_image_static: return "scaled copy of one section";
			case deferred_request_command::linear_reinterpret: return "linear reinterpret";
			default: return "nothing";
			}
		}

		// vanillad1: X515.10 p30: VANILLAD1_TEX_TRACE: how upload_texture satisfied one sampled texture in the range: the path, the
		// texture coordinate transform, the surface or the copy regions behind it, and the bound colour target (which pass this is)
		template <typename SurfaceStoreType>
		void vd1_tex_trace_result(const image_section_attributes_t& attr, const sampled_image_descriptor& result, SurfaceStoreType& rtts)
		{
			u32 rt_addr = 0, rt_w = 0, rt_h = 0;
			rtts.vd1_bound_color_target(rt_addr, rt_w, rt_h);

			const bool is_view = result.image_handle ? true : false;
			const bool is_deferred = !is_view && result.external_subresource_desc.op != deferred_request_command::nop;
			const bool is_surface = result.upload_context == texture_upload_context::framebuffer_storage;

			const char* path = "upload from guest memory";
			s32 scale_x = 0, scale_y = 0, bias_x = 0, bias_y = 0;
			u32 clamped = 0;
			if (is_view)
			{
				if (is_surface)
				{
					path = result.is_cyclic_reference ? "surface used directly (bound now, cyclic)" :
						result.texcoord_xform.clamp ? "surface with a clip" : "surface used directly";
				}
				else
				{
					path = result.texcoord_xform.clamp ? "cached section with a clip" : "cached section";
				}
			}
			else if (is_deferred)
			{
				path = vd1_tex_trace_op(result.external_subresource_desc.op);
			}

			if (is_view || is_deferred)
			{
				scale_x = static_cast<s32>(result.texcoord_xform.scale[0] * 10000.f);
				scale_y = static_cast<s32>(result.texcoord_xform.scale[1] * 10000.f);
				bias_x = static_cast<s32>(result.texcoord_xform.bias[0] * 10000.f);
				bias_y = static_cast<s32>(result.texcoord_xform.bias[1] * 10000.f);
				clamped = result.texcoord_xform.clamp ? 1u : 0u;
			}

			rsx_log.notice("vanillad1: tex trace: 0x%x %ux%u fmt 0x%x pitch %u: %s | context %u ref 0x%x scale %d,%d bias %d,%d /10000 clamp %u sections %u | target 0x%x %ux%u",
				attr.address, static_cast<u32>(attr.width), static_cast<u32>(attr.height), attr.gcm_format, attr.pitch, path,
				static_cast<u32>(result.upload_context), result.ref_address, scale_x, scale_y, bias_x, bias_y, clamped,
				static_cast<u32>(result.external_subresource_desc.sections_to_copy.size()), rt_addr, rt_w, rt_h);

			if (is_view && is_surface)
			{
				if (auto surface = rtts.get_surface_at(result.ref_address))
				{
					rsx_log.notice("vanillad1: tex trace:   the surface: 0x%x %ux%u pitch %u bpp %u %s tag %llu memory %s",
						result.ref_address, surface->get_surface_width(), surface->get_surface_height(), surface->get_rsx_pitch(),
						static_cast<u32>(surface->get_bpp()), surface->is_depth_surface() ? "depth" : "colour", surface->last_use_tag,
						surface->test() ? "same" : "changed");
				}
			}

			for (const auto& section : result.external_subresource_desc.sections_to_copy)
			{
				u32 guest_w = 0, guest_h = 0, guest_pitch = 0, guest_bpp = 0;
				u64 tag = 0;
				const char* kind = "not a surface";
				const char* memory = "-";
				if (auto surface = rtts.get_surface_at(section.base_addr))
				{
					guest_w = surface->get_surface_width();
					guest_h = surface->get_surface_height();
					guest_pitch = surface->get_rsx_pitch();
					guest_bpp = surface->get_bpp();
					tag = surface->last_use_tag;
					kind = surface->is_depth_surface() ? "depth" : "colour";
					memory = surface->test() ? "same" : "changed";
				}

				u32 image_w = 0, image_h = 0;
				if (section.src)
				{
					image_w = static_cast<u32>(section.src->width());
					image_h = static_cast<u32>(section.src->height());
				}

				rsx_log.notice("vanillad1: tex trace:   copy from 0x%x image %ux%u: src %u,%u %ux%u -> dst %u,%u %ux%u slice %u level %u xform %u | guest %ux%u pitch %u bpp %u %s tag %llu memory %s",
					section.base_addr, image_w, image_h,
					static_cast<u32>(section.src_x), static_cast<u32>(section.src_y), static_cast<u32>(section.src_w), static_cast<u32>(section.src_h),
					static_cast<u32>(section.dst_x), static_cast<u32>(section.dst_y), static_cast<u32>(section.dst_w), static_cast<u32>(section.dst_h),
					static_cast<u32>(section.dst_z), static_cast<u32>(section.level), static_cast<u32>(section.xform),
					guest_w, guest_h, guest_pitch, guest_bpp, kind, tag, memory);
			}
		}

		template <typename RsxTextureType, typename surface_store_type, typename ...Args>
		sampled_image_descriptor upload_texture(commandbuffer_type& cmd, const RsxTextureType& tex, surface_store_type& m_rtts, Args&&... extras)
		{
			m_texture_upload_calls_this_frame++;

			image_section_attributes_t attributes{};
			texture_cache_search_options options{};
			attributes.address = rsx::get_address(tex.offset(), tex.location());
			attributes.gcm_format = tex.format() & ~(CELL_GCM_TEXTURE_LN | CELL_GCM_TEXTURE_UN);
			attributes.bpp = get_format_block_size_in_bytes(attributes.gcm_format);
			attributes.width = tex.width();
			attributes.height = tex.height();
			attributes.mipmaps = tex.get_exact_mipmap_count();
			attributes.swizzled = !(tex.format() & CELL_GCM_TEXTURE_LN);

			const bool is_unnormalized = !!(tex.format() & CELL_GCM_TEXTURE_UN);
			auto extended_dimension = tex.get_extended_texture_dimension();

			options.is_compressed_format = helpers::is_compressed_gcm_format(attributes.gcm_format);

			u32 tex_size = 0, required_surface_height = 1;
			u8 subsurface_count = 1;
			size3f scale{ 1.f, 1.f, 1.f };

			if (is_unnormalized)
			{
				switch (extended_dimension)
				{
				case rsx::texture_dimension_extended::texture_dimension_3d:
				case rsx::texture_dimension_extended::texture_dimension_cubemap:
					scale.depth /= attributes.depth;
					[[ fallthrough ]];
				case rsx::texture_dimension_extended::texture_dimension_2d:
					scale.height /= attributes.height;
					[[ fallthrough ]];
				default:
					scale.width /= attributes.width;
					break;
				}
			}

			const auto packed_pitch = get_format_packed_pitch(attributes.gcm_format, attributes.width, !tex.border_type(), attributes.swizzled);
			if (!attributes.swizzled) [[likely]]
			{
				if (attributes.pitch = tex.pitch(); !attributes.pitch)
				{
					attributes.pitch = packed_pitch;
					scale = { 1.f, 0.f, 0.f };
				}
				else if (packed_pitch > attributes.pitch && !options.is_compressed_format)
				{
					scale.width *= f32(packed_pitch) / attributes.pitch;
					attributes.width = attributes.pitch / attributes.bpp;
				}
			}
			else
			{
				attributes.pitch = packed_pitch;
			}

			switch (extended_dimension)
			{
			case rsx::texture_dimension_extended::texture_dimension_1d:
				attributes.depth = 1;
				attributes.height = 1;
				attributes.slice_h = 1;
				attributes.edge_clamped = (tex.wrap_s() == rsx::texture_wrap_mode::clamp_to_edge);
				scale.height = scale.depth = 0.f;
				subsurface_count = 1;
				required_surface_height = 1;
				break;
			case rsx::texture_dimension_extended::texture_dimension_2d:
				attributes.depth = 1;
				attributes.edge_clamped = (tex.wrap_s() == rsx::texture_wrap_mode::clamp_to_edge && tex.wrap_t() == rsx::texture_wrap_mode::clamp_to_edge);
				scale.depth = 0.f;
				subsurface_count = options.is_compressed_format? 1 : tex.get_exact_mipmap_count();
				attributes.slice_h = required_surface_height = attributes.height;
				break;
			case rsx::texture_dimension_extended::texture_dimension_cubemap:
				attributes.depth = 6;
				subsurface_count = 1;
				tex_size = static_cast<u32>(get_texture_size(tex));
				required_surface_height = tex_size / attributes.pitch;                                   //<- Cubemap mipmaps are laid inline with their respective faces.
				attributes.slice_h = required_surface_height / attributes.depth;                         //<- Slice height should match attr.height * 2 assuming full mipchain per face.
				break;
			case rsx::texture_dimension_extended::texture_dimension_3d:
				attributes.depth = tex.depth();
				subsurface_count = 1;
				required_surface_height = static_cast<u32>(get_texture_size(tex, 0)) / attributes.pitch; //<- Mipmaps for 3D are laid out one at a time, we compute only level 0 size.
				attributes.slice_h = required_surface_height / attributes.depth;                         //<- Should match attr.height for most cases unless block textures or borders are involved.
				break;
			default:
				fmt::throw_exception("Unsupported texture dimension %d", static_cast<int>(extended_dimension));
			}

			// Validation
			if (!attributes.width || !attributes.height || !attributes.depth)
			{
				rsx_log.warning("Image at address 0x%x has invalid dimensions. Type=%d, Dims=%dx%dx%d",
					attributes.address, static_cast<s32>(extended_dimension),
					attributes.width, attributes.height, attributes.depth);
				return {};
			}

			if (options.is_compressed_format)
			{
				// Compressed textures cannot be 1D in some APIs
				extended_dimension = std::max(extended_dimension, rsx::texture_dimension_extended::texture_dimension_2d);
			}

			const auto lookup_range = utils::address_range32::start_length(attributes.address, attributes.pitch * required_surface_height);
			vd1_wait_cache_mutex(false);
			reader_lock lock(m_cache_mutex);

			// vanillad1: X515.10 p30: VANILLAD1_TEX_TRACE: a texture in the range (within the 10 s budget) has its lookup and its result logged
			const bool vd1_tt = rsx::vd1_tex_trace_covers(attributes.address) && rsx::vd1_tex_trace_take();
			rsx::vd1_tex_trace_on = vd1_tt;

			auto result = fast_texture_search(cmd, attributes, scale, tex.decoded_remap(),
				options, lookup_range, extended_dimension, m_rtts,
				std::forward<Args>(extras)...);

			rsx::vd1_tex_trace_on = false;
			if (vd1_tt) [[unlikely]]
			{
				vd1_tex_trace_result(attributes, result, m_rtts);
			}

			if (result.validate())
			{
				if (!result.image_handle) [[unlikely]]
				{
					// Deferred reconstruct
					result.external_subresource_desc.cache_range = lookup_range;
				}
				else if (result.texcoord_xform.clamp)
				{
					m_texture_copies_ellided_this_frame++;
				}

				if (!result.ref_address)
				{
					result.ref_address = attributes.address;
				}

				result.surface_cache_tag = m_rtts.write_tag;

				// A 3D texture keeps each mipmap level in its own group of depth slices separate as complete sub-textures.
				// Scan for each of the mip levels individually. Best-effort impl, we cannot promise to capture all of them.
				if (attributes.mipmaps > 1 && !result.image_handle &&
					(result.external_subresource_desc.op == deferred_request_command::_3d_gather ||
					 result.external_subresource_desc.op == deferred_request_command::_3d_unwrap))
				{
					gather_3d_mipmap_levels(cmd, result, tex, attributes, scale, options, m_rtts, std::forward<Args>(extras)...);
				}

				if (subsurface_count == 1)
				{
					return result;
				}

				switch (result.upload_context)
				{
				case rsx::texture_upload_context::blit_engine_dst:
				case rsx::texture_upload_context::framebuffer_storage:
					break;
				case rsx::texture_upload_context::shader_read:
					if (!result.image_handle)
						break;
					[[fallthrough]];
				default:
					return result;
				}

				// Traverse the mipmap tree
				// Some guarantees here include:
				// 1. Only 2D images will invoke this routine
				// 2. The image has to have been generated on the GPU (fbo or blit target only)

				rsx::simple_array<copy_region_descriptor> sections;
				const bool use_upscaling = (result.upload_context == rsx::texture_upload_context::framebuffer_storage);
				auto to_surface_type = [](const copy_region_descriptor& rgn) -> typename surface_store_type::surface_type
				{
					return static_cast<typename surface_store_type::surface_type>(rgn.src);
				};

				if (!helpers::append_mipmap_level(to_surface_type, sections, result, attributes, 0, use_upscaling, attributes)) [[unlikely]]
				{
					// Abort if mip0 is not compatible
					return result;
				}

				auto attr2 = attributes;
				sections.reserve(subsurface_count);

				options.skip_texture_merge = true;
				options.skip_texture_barriers = true;
				options.prefer_surface_cache = (result.upload_context == rsx::texture_upload_context::framebuffer_storage);

				for (u8 subsurface = 1; subsurface < subsurface_count; ++subsurface)
				{
					attr2.address += (attr2.pitch * attr2.height);
					attr2.width = std::max(attr2.width / 2, 1);
					attr2.height = std::max(attr2.height / 2, 1);
					attr2.slice_h = attr2.height;

					if (attributes.swizzled)
					{
						attr2.pitch = attr2.width * attr2.bpp;
					}

					const auto range = utils::address_range32::start_length(attr2.address, attr2.pitch * attr2.height);
					auto ret = fast_texture_search(cmd, attr2, scale, tex.decoded_remap(),
						options, range, extended_dimension, m_rtts, std::forward<Args>(extras)...);

					if (!ret.validate() ||
						!helpers::append_mipmap_level(to_surface_type, sections, ret, attr2, subsurface, use_upscaling, attributes))
					{
						// Abort
						break;
					}
				}

				if (sections.size() == 1) [[unlikely]]
				{
					return result;
				}
				else
				{
					// Grab the correct image dimensions from the base mipmap level before the list is consumed
					const auto mip0 = sections.front();

					// NOTE: Do not disable 'cyclic ref' since the texture_barrier may have already been issued!
					result.image_handle = 0;
					result.format_class = rsx::classify_format(attributes.gcm_format);
					result.external_subresource_desc = deferred_subresource::create_mipmap_gather(
						attributes, std::move(sections), tex.decoded_remap());

					if (result.texcoord_xform.clamp)
					{
						// Revert clamp configuration
						result.pop_texcoord_xform();
					}

					if (use_upscaling)
					{
						result.external_subresource_desc.width = mip0.dst_w;
						result.external_subresource_desc.height = mip0.dst_h;
					}

					const u32 cache_end = attr2.address + (attr2.pitch * attr2.height);
					result.external_subresource_desc.cache_range = utils::address_range32::start_end(attributes.address, cache_end);

					return result;
				}
			}

			// Do direct upload from CPU as the last resort
			m_texture_upload_misses_this_frame++;
			const vd1_textime::miss_scope vd1_textime_scope(attributes.address, attributes.width, attributes.height, attributes.gcm_format); // vanillad1: X548.1 TEXTIME (SP65)
			if (vd1::live(vd1::lf::UPLOADS)) vd1_upload_note(attributes.address, attributes.width, attributes.height, attributes.depth, attributes.pitch, attributes.gcm_format); // vanillad1: CPU uploads by address (X302)

			const auto subresources_layout = get_subresources_layout(tex);
			const auto format_class = classify_format(attributes.gcm_format);

			if (!tex_size)
			{
				tex_size = static_cast<u32>(get_texture_size(tex));
			}

			lock.upgrade();

			// Invalidate
			const address_range32 tex_range = address_range32::start_length(attributes.address, tex_size);
			invalidate_range_impl_base(cmd, tex_range, invalidation_cause::read, {}, std::forward<Args>(extras)...);

			// vanillad1: X515.1 texture replacement (A-D): log the bind's keys and arm its replacement for the upload below
			const bool vd1_texrepl_on = vd1_texrepl::any_on();
			if (vd1_texrepl_on)
			{
				vd1_texrepl::prepare(std::is_same_v<RsxTextureType, rsx::fragment_texture>, attributes.address, attributes.width, attributes.height,
					attributes.mipmaps, attributes.pitch, attributes.gcm_format, attributes.swizzled, is_unnormalized, extended_dimension,
					static_cast<u32>(tex.min_filter()), tex.min_lod(), tex.max_lod(), subresources_layout);
			}

			// Upload from CPU. Note that sRGB conversion is handled in the FS
			auto uploaded = upload_image_from_cpu(cmd, tex_range, attributes.width, attributes.height, attributes.depth, tex.get_exact_mipmap_count(), attributes.pitch, attributes.gcm_format,
				texture_upload_context::shader_read, subresources_layout, extended_dimension, attributes.swizzled);

			if (vd1_texrepl_on)
			{
				vd1_texrepl::disarm();
			}

			return
			{
				uploaded->get_view(tex.decoded_remap()),
				texture_upload_context::shader_read,
				format_class,
				scale,
				extended_dimension,
				attributes.address
			};
		}

		// FIXME: This function is way too large and needs an urgent refactor.
		template <typename surface_store_type, typename blitter_type, typename ...Args>
		blit_op_result upload_scaled_image(const rsx::blit_src_info& src_info, const rsx::blit_dst_info& dst_info, bool interpolate, commandbuffer_type& cmd, surface_store_type& m_rtts, blitter_type& blitter, Args&&... extras)
		{
			// Local working copy. We may modify the descriptors for optimization purposes
			auto src = src_info;
			auto dst = dst_info;

			bool src_is_render_target = false;
			bool dst_is_render_target = false;
			const bool dst_is_argb8 = (dst.format == rsx::blit_engine::transfer_destination_format::a8r8g8b8);
			const bool src_is_argb8 = (src.format == rsx::blit_engine::transfer_source_format::a8r8g8b8);
			const u8 src_bpp = src_is_argb8 ? 4 : 2;
			const u8 dst_bpp = dst_is_argb8 ? 4 : 2;

			typeless_xfer typeless_info = {};
			image_resource_type vram_texture = 0;
			image_resource_type dest_texture = 0;

			const u32 dst_address = vm::get_addr(dst.pixels);
			u32 src_address = vm::get_addr(src.pixels);

			const f32 scale_x = fabsf(dst.scale_x);
			const f32 scale_y = fabsf(dst.scale_y);

			const bool is_copy_op = (fcmp(scale_x, 1.f) && fcmp(scale_y, 1.f));
			const bool is_format_convert = (dst_is_argb8 != src_is_argb8);
			const bool is_graphics2d = !is_copy_op || (dst.clip_height > 1 && ((static_cast<u32>(dst.clip_width) * dst.bpp) < dst.pitch));

			// Offset in x and y for src is 0 (it is already accounted for when getting pixels_src)
			// Reproject final clip onto source...
			u16 src_w = static_cast<u16>(dst.clip_width / scale_x);
			u16 src_h = static_cast<u16>(dst.clip_height / scale_y);

			u16 dst_w = dst.clip_width;
			u16 dst_h = dst.clip_height;

			blit_engine_helpers::apply_pixel_transforms(src, dst, typeless_info, src_address, src_w, src_h, src_bpp);

			const auto get_tiled_region = [&](const utils::address_range32& range)
			{
				auto rsxthr = rsx::get_current_renderer();
				return rsxthr->get_tiled_memory_region(range);
			};

			// Check tiled mem
			const auto dst_tile = get_tiled_region(utils::address_range32::start_length(dst_address, dst.pitch * dst.clip_height));
			const auto src_tile = get_tiled_region(utils::address_range32::start_length(src_address, src.pitch * src.height));
			const auto dst_is_tiled = !!dst_tile;
			const auto src_is_tiled = !!src_tile;

			// Check if src/dst are parts of render targets
			typename surface_store_type::surface_overlap_info dst_subres;
			bool use_null_region = false;

			// TODO: Handle cases where src or dst can be a depth texture while the other is a color texture - requires a render pass to emulate
			// NOTE: Grab the src first as requirements for reading are more strict than requirements for writing
			auto src_subres = blit_engine_internals::rtt_lookup(m_rtts, cmd, src_address, src_w, src_h, src.pitch, src_bpp, surface_access::transfer_read, false, scale_x, scale_y);
			src_is_render_target = src_subres.surface != nullptr;

			// All blit targets now live in surface cache. We must check for a match there first before proceeding.
			dst_subres = blit_engine_internals::rtt_lookup(m_rtts, cmd, dst_address, dst_w, dst_h, dst.pitch, dst_bpp, surface_access::transfer_write, false, scale_x, scale_y);
			dst_is_render_target = dst_subres.surface != nullptr;

			if (!dst_is_render_target && get_location(dst_address) != CELL_GCM_LOCATION_LOCAL)
			{
				// Surface only exists in main memory.
				// Now we have a blit write into main memory. This really could be anything, so we need to be careful here.
				// If we have a pitched write, or a suspiciously large transfer, we likely have a valid write.
				// vanillad1: RCB keep (P13.1): a destination in VANILLAD1_RCB_RANGE stays a render target (never a dma nul section)
				const bool vd1_keep = vd1_rcb_covers(utils::address_range32::start_length(dst_address, dst.pitch * dst_h)) ||
					vd1_gpu_light_keep(utils::address_range32::start_length(dst_address, dst.pitch * dst_h)); // vanillad1: GPU lighting (X300.2)
				if (vd1_keep && is_copy_op && !is_format_convert && !is_graphics2d)
				{
					g_vd1_rcb.nul_kept++;
					vd1_rcb_tick();
				}
				if (use_null_region = (is_copy_op && !is_format_convert && !is_graphics2d && !vd1_keep); use_null_region)
				{
					// Invalidate surfaces in range. Sample tests should catch overlaps in theory.
					// We only do this for non-2D sections though, since blit_dst targets now live in the surface cache always.
					m_rtts.invalidate_range(utils::address_range32::start_length(dst_address, dst.pitch * dst_h));
				}
			}

			// FBO re-validation. It is common for GPU and CPU data to desync as we do not have a way to share memory pages directly between the two (in most setups)
			// To avoid losing data, we need to do some gymnastics
			if (src_is_render_target &&
				!src_subres.is_reloaded &&
				!blit_engine_internals::validate_fbo_integrity(this, src_subres.surface->get_memory_range(), src_subres.is_depth))
			{
				src_is_render_target = false;
				src_subres.surface = nullptr;
			}

			if (dst_is_render_target &&
				!dst_subres.is_reloaded &&
				!blit_engine_internals::validate_fbo_integrity(this, dst_subres.surface->get_memory_range(), dst_subres.is_depth))
			{
				// This is a lot more serious that the src case. We have to signal surface cache to reload the memory and discard what we have GPU-side.
				// Do the transfer CPU side and we should eventually "read" the data on RCB/RDB barrier.
				dst_subres.surface->invalidate_GPU_memory();
				dst_subres.surface->state_flags |= rsx::surface_state_flags::force_data_load;
			}

			if (src_is_render_target)
			{
				const auto surf = src_subres.surface;
				const auto bpp = surf->get_bpp();
				blit_engine_helpers::configure_typeless_format(typeless_info.src_is_typeless, typeless_info.src_scaling_hint, typeless_info.src_gcm_format, bpp, src_bpp, src_is_argb8, src_subres.is_depth, is_format_convert);

				if (surf->template get_surface_width<rsx::surface_metrics::pixels>() != surf->width() ||
					surf->template get_surface_height<rsx::surface_metrics::pixels>() != surf->height())
				{
					// Must go through a scaling operation due to resolution scaling being present
					ensure(src_subres.surface->resolution_scaling_config.scale_percent != 100);
					use_null_region = false;
				}
			}
			else
			{
				const auto decision = blit_engine_helpers::configure_transfer_mode(
					src, dst, dst_is_render_target, is_copy_op, is_format_convert,
					dst_is_tiled, src_is_tiled, src_w, src_h, dst_w, dst_h, dst_address);

				if (decision.fall_back_to_cpu)
				{
					return false;
				}

				if (decision.discard_dst_render_target)
				{
					dst_is_render_target = false;
					dst_subres = {};
				}
			}

			if (dst_is_render_target)
			{
				const auto bpp = dst_subres.surface->get_bpp();
				blit_engine_helpers::configure_typeless_format(typeless_info.dst_is_typeless, typeless_info.dst_scaling_hint, typeless_info.dst_gcm_format, bpp, dst_bpp, dst_is_argb8, dst_subres.is_depth, is_format_convert);
			}

			section_storage_type* cached_dest = nullptr;
			section_storage_type* cached_src = nullptr;
			bool dst_is_depth_surface = false;
			u16 max_dst_width = dst.width;
			u16 max_dst_height = dst.height;
			areai src_area = { 0, 0, src_w, src_h };
			areai dst_area = { 0, 0, dst_w, dst_h };

			size2i dst_dimensions = { static_cast<s32>(dst.pitch / dst_bpp), dst.height };
			position2i dst_offset = { dst.offset_x, dst.offset_y };
			u32 dst_base_address = dst.rsx_address;

			const auto src_payload_length = (src.pitch * (src_h - 1) + (src_w * src_bpp));
			const auto dst_payload_length = (dst.pitch * (dst_h - 1) + (dst_w * dst_bpp));
			const auto dst_range = address_range32::start_length(dst_address, dst_payload_length);

			if (!use_null_region && !dst_is_render_target)
			{
				size2u src_dimensions = { 0, 0 };
				if (src_is_render_target)
				{
					src_dimensions.width = src_subres.surface->template get_surface_width<rsx::surface_metrics::samples>();
					src_dimensions.height = src_subres.surface->template get_surface_height<rsx::surface_metrics::samples>();
				}

				const auto props = texture_cache_helpers::get_optimal_blit_target_properties(
					src_is_render_target,
					dst_range,
					dst.pitch,
					src_dimensions,
					static_cast<size2u>(dst_dimensions),
					dst_tile
				);

				if (props.use_dma_region)
				{
					// Try to use a dma flush
					use_null_region = (is_copy_op && !is_format_convert);
				}
				else
				{
					if (props.offset)
					{
						// Calculate new offsets
						dst_base_address = props.offset;
						const auto new_offset = (dst_address - dst_base_address);

						// Generate new offsets
						dst_offset.y = new_offset / dst.pitch;
						dst_offset.x = (new_offset % dst.pitch) / dst_bpp;
					}

					dst_dimensions.width = static_cast<s32>(props.width);
					dst_dimensions.height = static_cast<s32>(props.height);
				}
			}

			vd1_wait_cache_mutex(false);
			reader_lock lock(m_cache_mutex);

			if (dst_is_render_target)
			{
				// Destination dimensions are relaxed (true)
				dst_area = dst_subres.src_area;

				dest_texture = dst_subres.surface->get_surface(rsx::surface_access::transfer_write);
				typeless_info.dst_context = texture_upload_context::framebuffer_storage;
				dst_is_depth_surface = typeless_info.dst_is_typeless ? false : dst_subres.is_depth;

				max_dst_width = static_cast<u16>(dst_subres.surface->template get_surface_width<rsx::surface_metrics::samples>() * typeless_info.dst_scaling_hint);
				max_dst_height = dst_subres.surface->template get_surface_height<rsx::surface_metrics::samples>();
			}
			else if (use_null_region)
			{
				// Check for any available DMA region that will fit this one and attach to it.
				// NOTE: Everything else (2D blit destinations) is created as a render target further below.
				auto overlapping_surfaces = find_texture_from_range(dst_range, dst.pitch, texture_upload_context::dma);
				for (const auto &surface : overlapping_surfaces)
				{
					if (!surface->is_locked())
					{
						// Discard
						surface->set_dirty(true);
						continue;
					}

					if (cached_dest)
					{
						// Nothing to do
						continue;
					}

					if (!dst_range.inside(surface->get_section_range()))
					{
						// Hit test failed
						continue;
					}

					// Attach to existing region
					// Technically it is totally possible to just extend a pre-existing section
					// Will leave this as a TODO
					cached_dest = surface;
				}
			}

			// Create source texture if does not exist
			// TODO: This can be greatly improved with DMA optimizations. Most transfer operations here are actually non-graphical (no transforms applied)
			if (!src_is_render_target)
			{
				blit_engine_internals::get_or_create_blit_src(
					this,
					cmd,
					src,
					dst,
					src_address,
					src_payload_length,
					src_bpp,
					src_h,
					src_is_argb8,
					dst_is_render_target,
					dst_is_depth_surface,
					is_copy_op,
					is_format_convert,
					src_area,
					cached_src,
					vram_texture,
					typeless_info,
					lock,
					std::forward<Args>(extras)...);

				// Disable interpolation if we're doing a simple copy
				if (is_copy_op)
				{
					interpolate = false;
				}
			}
			else
			{
				src_area = src_subres.src_area;
				vram_texture = src_subres.surface->get_surface(rsx::surface_access::transfer_read);
				typeless_info.src_context = texture_upload_context::framebuffer_storage;
			}

			//const auto src_is_depth_format = helpers::is_gcm_depth_format(typeless_info.src_gcm_format);
			const auto preferred_dst_format = helpers::get_sized_blit_format(dst_is_argb8, false, is_format_convert);

			// Reverse-project the clip rect to the source to avoid post-transfer clipping.
			blit_engine_helpers::reproject_clip_offsets(dst, src_area, max_dst_width, max_dst_height, scale_x, scale_y, typeless_info);

			// vanillad1: green menus (VANILLAD1_BLIT_DST_PACKED): the source is a render target of another texel width, at guest size
			const bool vd1_src_packed = rsx::vd1_blit_dst_packed() && src_is_render_target && src_subres.surface &&
				typeless_info.src_is_typeless && typeless_info.src_scaling_hint != 1.f &&
				src_subres.surface->template get_surface_width<rsx::surface_metrics::pixels>() == src_subres.surface->width() &&
				src_subres.surface->template get_surface_height<rsx::surface_metrics::pixels>() == src_subres.surface->height();

			if (!cached_dest && !dst_is_render_target)
			{
				blit_engine_internals::create_blit_dst(
					this,
					cmd,
					m_rtts,
					dst,
					dst_address,
					dst_payload_length,
					dst_base_address,
					dst_w,
					dst_bpp,
					dst_range,
					dst_tile,
					dst_offset,
					preferred_dst_format,
					src_is_render_target,
					dst_is_argb8,
					use_null_region,
					vd1_src_packed,
					dst_dimensions,
					dst_area,
					cached_dest,
					dst_subres,
					dst_is_render_target,
					dest_texture,
					typeless_info,
					lock,
					std::forward<Args>(extras)...);
			}

			ensure(cached_dest || dst_is_render_target);

			// Invalidate any cached subresources in modified range
			notify_surface_changed(dst_range);

			// What type of data is being moved?
			const auto raster_type = src_is_render_target ? src_subres.surface->raster_type : rsx::surface_raster_type::undefined;

			if (cached_dest)
			{
				// Validate modified range
				u32 mem_offset = dst_address - cached_dest->get_section_base();
				ensure((mem_offset + dst_payload_length) <= cached_dest->get_section_size());

				lock.upgrade();

				cached_dest->reprotect(utils::protection::no, { mem_offset, dst_payload_length });
				cached_dest->touch(m_cache_update_tag);
				update_cache_tag(5);

				// Set swizzle flag
				cached_dest->set_swizzled(raster_type == rsx::surface_raster_type::swizzle || dst.swizzled);
			}
			else
			{
				// Reset this object's synchronization status if it is locked
				lock.upgrade();

				// We also want to grab the section alias while we're at it to make sure the memory is sane
				section_storage_type* dest_section = nullptr;

				// Write back all host data if we're expecting to miss data on super_ptr path...
				const auto test_range = dst_subres.surface->get_memory_range();
				bool require_range_flush = false;

				for (auto It = m_storage.range_begin(test_range, section_bounds::locked_range, true); It != m_storage.range_end(); ++It)
				{
					auto& section = *It;
					if (!section.is_flushable())
					{
						continue;
					}

					// If we reached here, we overlap the output range and we're locked (have host-side data)
					if (section.get_rsx_pitch() != dst_subres.surface->get_rsx_pitch() ||
						section.get_context() != rsx::texture_upload_context::framebuffer_storage)
					{
						// Invalidate the range if we need to upload data.
						require_range_flush = true;
						continue;
					}

					if (section.matches(test_range))
					{
						// vanillad1: fault fast path (X300.3): this blit makes a readback copy of the locked target stale (stock
						// keeps it: the next CPU read would skip the transfer); drop it in VANILLAD1_FAULT_FAST ranges
						if (section.is_synchronized() && vd1_fault_fast_covers(section.get_section_range()))
						{
							section.reprotect(utils::protection::no);
						}

						section.touch(m_cache_update_tag);
						update_cache_tag(6);

						ensure(!dest_section, "More than one section matches our surface!");
						dest_section = &section;
					}
				}

				if (!dest_section || !dest_section->is_locked())
				{
					// Check if the transfer operation fully covers the destination...
					const bool skip_data_load =
						dst_area.x1 == 0 &&
						dst_area.y1 == 0 &&
						dst_area.x2 == dst_subres.surface->template get_surface_width<rsx::surface_metrics::samples, int>() &&
						dst_area.y2 == dst_subres.surface->template get_surface_height<rsx::surface_metrics::samples, int>();

					// Forced write-back if we actually need to upload.
					if (require_range_flush && !skip_data_load)
					{
						invalidate_range_impl_base(
							cmd,
							dst_subres.surface->get_memory_range(),
							invalidation_cause::cause_is_write | invalidation_cause::cause_uses_strict_data_bounds,
							{},
							std::forward<Args>(extras)...);
					}

					// All blit targets must be protected, regardless of WCB/RCB settings
					// Optimization: Ignore BG data load and BG erase if we're going to fully overwrite the destination
					if (skip_data_load)
					{
						dst_subres.surface->state_flags &= ~(rsx::surface_state_flags::force_data_load | rsx::surface_state_flags::erase_bkgnd);
					}
					else
					{
						dst_subres.surface->state_flags |= rsx::surface_state_flags::force_data_load | rsx::surface_state_flags::erase_bkgnd;
					}

					if (!dest_section)
					{
						dest_section = lock_memory_region_impl(
							cmd,
							dst_subres.surface,
							dst_subres.surface->get_memory_range(),
							false,
							dst_subres.surface->template get_surface_width<rsx::surface_metrics::pixels>(),
							dst_subres.surface->template get_surface_height<rsx::surface_metrics::pixels>(),
							dst_subres.surface->get_rsx_pitch(),
							dst_subres.surface
						);
					}
					else
					{
						dest_section->reprotect(utils::protection::no);
					}
				}

				// MM flush before commit below. For performance reasons, only flush when writing to CELL memory.
				if (rsx::classify_location(dst.rsx_address) == CELL_GCM_LOCATION_MAIN)
				{
					const auto mm_flush_range = utils::address_range64::start_length(reinterpret_cast<u64>(dst.pixels), dst_payload_length);
					rsx::mm_flush({ mm_flush_range });
				}

				// Commit any pending writes before we do the transfer. Writes will be done on super_ptr so locking beforehand is ok.
				m_rtts.prepare_transfer_target(cmd, dst_subres.surface, rsx::surface_access::transfer_write, std::forward<Args>(extras)...);
			}

			if (src_is_render_target)
			{
				const auto surface_width = src_subres.surface->template get_surface_width<rsx::surface_metrics::pixels>();
				const auto surface_height = src_subres.surface->template get_surface_height<rsx::surface_metrics::pixels>();
				std::tie(src_area.x1, src_area.y1) = rsx::apply_resolution_scale<false>(src_subres.surface->resolution_scaling_config, src_area.x1, src_area.y1, surface_width, surface_height);
				std::tie(src_area.x2, src_area.y2) = rsx::apply_resolution_scale<true>(src_subres.surface->resolution_scaling_config, src_area.x2, src_area.y2, surface_width, surface_height);

				// The resource is of surface type; possibly disabled AA emulation
				src_subres.surface->transform_blit_coordinates(rsx::surface_access::transfer_read, src_area);
			}

			if (dst_is_render_target)
			{
				const auto surface_width = dst_subres.surface->template get_surface_width<rsx::surface_metrics::pixels>();
				const auto surface_height = dst_subres.surface->template get_surface_height<rsx::surface_metrics::pixels>();
				std::tie(dst_area.x1, dst_area.y1) = rsx::apply_resolution_scale<false>(dst_subres.surface->resolution_scaling_config, dst_area.x1, dst_area.y1, surface_width, surface_height);
				std::tie(dst_area.x2, dst_area.y2) = rsx::apply_resolution_scale<true>(dst_subres.surface->resolution_scaling_config, dst_area.x2, dst_area.y2, surface_width, surface_height);

				// The resource is of surface type; possibly disabled AA emulation
				dst_subres.surface->transform_blit_coordinates(rsx::surface_access::transfer_write, dst_area);
			}

			// Normalize the transfer information w.r.t cross-aspect operations
			blit_engine_helpers::reconcile_depth_color_typeless(typeless_info, src_is_argb8, dst_is_argb8);

			if (!use_null_region) [[likely]]
			{
				// Do preliminary analysis
				typeless_info.analyse();

				blitter.scale_image(cmd, vram_texture, dest_texture, src_area, dst_area, interpolate, typeless_info);
			}
			else if (cached_dest)
			{
				cached_dest->dma_transfer(cmd, vram_texture, src_area, dst_range, dst.pitch);
			}

			if (cached_src)
			{
				cached_src->release();
			}

			blit_op_result result = true;

			if (cached_dest)
			{
				result.dst_range = utils::address_range32::start_length(
					cached_dest->get_section_base(),
					cached_dest->get_section_size());
			}
			else
			{
				ensure(dst_is_render_target);
				dst_subres.surface->on_write_copy(rsx::get_shared_tag(), false, raster_type);

				// We use the full surface range here. Blit resources are always locked after writing regardless of WCB/WDB settings.
				result.dst_range = dst_subres.surface->get_memory_range();
			}

			return result;
		}

		void do_update()
		{
			if (m_flush_always_cache.empty())
			{
				return;
			}

			if (m_cache_update_tag.load() == m_flush_always_update_timestamp)
			{
				return;
			}

			vd1_wait_cache_mutex(true);
			std::lock_guard lock(m_cache_mutex);
			bool update_tag = false;

			for (const auto &It : m_flush_always_cache)
			{
				auto& section = *(It.second);
				if (section.get_protection() == utils::protection::no)
				{
					continue;
				}

				// vanillad1: no re-lock (X300.3): VANILLAD1_FAULT_NOREARM: a CPU access flushed this bound target; it stays
				// unlocked until it is bound again (prepare_rtts locks it then)
				if (section.is_flushed() && vd1_fault_norearm_covers(section.get_section_range()))
				{
					continue;
				}

				ensure(section.exists());
				AUDIT(section.get_context() == texture_upload_context::framebuffer_storage);
				AUDIT(section.get_memory_read_flags() == memory_read_flags::flush_always);

				// vanillad1: fault stats (X300.3): a bound target re-locked after something (a CPU fault's flush) unprotected it
				if (vd1_fault_stats_secs()) [[unlikely]]
				{
					g_vd1_fault_rearms++;
					g_vd1_fault_rearm_bases[section.get_section_base()]++;
				}

				section.reprotect(utils::protection::no);
				update_tag = true;
			}

			if (update_tag)
			{
				update_cache_tag(7);
			}

			m_flush_always_update_timestamp = m_cache_update_tag.load();

#ifdef TEXTURE_CACHE_DEBUG
			// Check that the cache has the correct protections
			m_storage.verify_protection();
#endif // TEXTURE_CACHE_DEBUG
		}

		predictor_type& get_predictor()
		{
			return m_predictor;
		}

		bool is_protected(u32 section_base_address, const address_range32& test_range, rsx::texture_upload_context context)
		{
			vd1_wait_cache_mutex(false);
			reader_lock lock(m_cache_mutex);

			const auto& block = m_storage.block_for(section_base_address);
			for (const auto& tex : block)
			{
				if (tex.get_section_base() == section_base_address)
				{
					return tex.get_context() == context &&
						tex.is_locked() &&
						test_range.inside(tex.get_section_range());
				}
			}

			return false;
		}


		/**
		 * The read only texture invalidate flag is set if a read only texture is trampled by framebuffer memory
		 * If set, all cached read only textures are considered invalid and should be re-fetched from the texture cache
		 */
		void clear_ro_tex_invalidate_intr()
		{
			read_only_tex_invalidate = false;
		}

		bool get_ro_tex_invalidate_intr() const
		{
			return read_only_tex_invalidate;
		}


		/**
		 * Per-frame statistics
		 */
		void reset_frame_statistics()
		{
			m_flushes_this_frame.store(0u);
			m_misses_this_frame.store(0u);
			m_speculations_this_frame.store(0u);
			m_unavoidable_hard_faults_this_frame.store(0u);
			m_texture_upload_calls_this_frame.store(0u);
			m_texture_upload_misses_this_frame.store(0u);
			m_texture_copies_ellided_this_frame.store(0u);
		}

		void on_flush()
		{
			m_flushes_this_frame++;
		}

		void on_speculative_flush()
		{
			m_speculations_this_frame++;
		}

		void on_misprediction()
		{
			m_predictor.on_misprediction();
		}

		void on_miss(const section_storage_type& section)
		{
			m_misses_this_frame++;

			if (section.get_memory_read_flags() == memory_read_flags::flush_always)
			{
				m_unavoidable_hard_faults_this_frame++;
			}
		}

		virtual u32 get_unreleased_textures_count() const
		{
			return m_storage.m_unreleased_texture_objects;
		}

		u64 get_texture_memory_in_use() const
		{
			return m_storage.m_texture_memory_in_use;
		}

		u32 get_num_flush_requests() const
		{
			return m_flushes_this_frame;
		}

		u32 get_num_cache_mispredictions() const
		{
			return m_predictor.m_mispredictions_this_frame;
		}

		u32 get_num_cache_speculative_writes() const
		{
			return m_speculations_this_frame;
		}

		u32 get_num_cache_misses() const
		{
			return m_misses_this_frame;
		}

		u32 get_num_unavoidable_hard_faults() const
		{
			return m_unavoidable_hard_faults_this_frame;
		}

		f32 get_cache_miss_ratio() const
		{
			const auto num_flushes = m_flushes_this_frame.load();
			return (num_flushes == 0u) ? 0.f : static_cast<f32>(m_misses_this_frame.load()) / num_flushes;
		}

		u32 get_texture_upload_calls_this_frame() const
		{
			return m_texture_upload_calls_this_frame;
		}

		u32 get_texture_upload_misses_this_frame() const
		{
			return m_texture_upload_misses_this_frame;
		}

		u32 get_texture_upload_miss_percentage() const
		{
			return (m_texture_upload_calls_this_frame)? (m_texture_upload_misses_this_frame * 100 / m_texture_upload_calls_this_frame) : 0;
		}

		u32 get_texture_copies_ellided_this_frame() const
		{
			return m_texture_copies_ellided_this_frame;
		}
	};
}
