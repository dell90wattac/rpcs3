#include "stdafx.h"
#include "VKGSRender.h"
#include "VKCommandStream.h" // vanillad1: X527 C1 (CSUB)
#include "vkutils/buffer_object.h"
#include "vkutils/memory.h"
#include "Emu/RSX/Overlays/overlay_manager.h"
#include "Emu/RSX/Overlays/overlay_debug_overlay.h"
#include "Emu/RSX/NV47/HW/nv0039.h" // vanillad1: G-buffer byte on the GPU (X300.7)
#include "VKRenderPass.h" // vanillad1: X542
#include "VKHelpers.h"    // vanillad1: X542
#include "Emu/RSX/vd1_rsxwait.h" // vanillad1: X548.1 instruments: the flip's waits for the card
#include "Emu/vd1_live.h"        // vanillad1: X548.3 (c) the flip hold (SP81)
#include "Emu/Memory/vm.h"       // vanillad1: X548.3 (c): the pacer's state and the frame ids
#include "Emu/Cell/timers.hpp"   // vanillad1: X548.3 (c): get_guest_system_time (the clock map)
#include "Emu/Cell/Modules/cellVideoOut.h"

#include "upscalers/bilinear_pass.hpp"
#include "upscalers/fsr_pass.h"
#include "upscalers/nearest_pass.hpp"
#include "upscalers/smaa_pass.h" // vanillad1: SMAA (X467.4)
#include "upscalers/vd1_area_shrink.h" // vanillad1: X515.3
#include "util/asm.hpp"
#include "util/video_provider.h"

#include <algorithm> // vanillad1: X548.3 (c)
#include <bit>
#include <cstdlib>
#include <limits>

extern atomic_t<bool> g_user_asked_for_screenshot;
extern atomic_t<recording_mode> g_recording_mode;

namespace
{
	VkFormat RSX_display_format_to_vk_format(u8 format)
	{
		switch (format)
		{
		default:
			rsx_log.error("Unhandled video output format 0x%x", static_cast<s32>(format));
			[[fallthrough]];
		case CELL_VIDEO_OUT_BUFFER_COLOR_FORMAT_X8R8G8B8:
			return VK_FORMAT_B8G8R8A8_UNORM;
		case CELL_VIDEO_OUT_BUFFER_COLOR_FORMAT_X8B8G8R8:
			return VK_FORMAT_R8G8B8A8_UNORM;
		case CELL_VIDEO_OUT_BUFFER_COLOR_FORMAT_R16G16B16X16_FLOAT:
			return VK_FORMAT_R16G16B16A16_SFLOAT;
		}
	}

	// vanillad1: X515.8 p30: VANILLAD1_FLIP_GUARD (read once, logged once; unset / 0 = as before; stats = count, change nothing;
	// anything else = on). The flip takes the NEWEST surface overlapping the display buffer and presents it only if it starts at
	// the buffer and covers it; otherwise it flushes every overlapping section and uploads guest memory, which then holds whatever
	// was flushed last over the picture. Destiny keeps G-buffer B (FP16 512x312, pitch 5120: 80 % of a 1280-wide row) inside display
	// buffer 0; a frame where that surface carries the newer tag (a later write, or a reload at a barrier, which retags) shows a
	// rectangle of normals (fault B). On: such a frame presents the newest surface that does cover the buffer and was written since
	// the last flip; with none, the stock path as before.
	enum class vd1_flip_guard_mode { off, stats, on };

	vd1_flip_guard_mode vd1_flip_guard()
	{
		static const vd1_flip_guard_mode s_mode = []()
		{
			const char* env = std::getenv("VANILLAD1_FLIP_GUARD");
			if (!env || !*env || !std::strcmp(env, "0")) return vd1_flip_guard_mode::off;
			const bool stats = !std::strcmp(env, "stats");
			rsx_log.notice("vanillad1: flip guard %s: a display buffer whose newest surface does not cover it %s (VANILLAD1_FLIP_GUARD=%s)",
				stats ? "stats" : "on", stats ? "is counted, nothing changed" : "is presented from the covering surface written this frame", env);
			return stats ? vd1_flip_guard_mode::stats : vd1_flip_guard_mode::on;
		}();
		return s_mode;
	}

	struct vd1_flip_guard_counters
	{
		u32 rescued = 0;        // frames presented from (on) / that would be presented from (stats) the covering surface
		u32 no_candidate = 0;   // frames whose newest surface does not cover the buffer and no covering surface was written this frame
		u64 last_ms = 0;
		u64 last_flip_tag = 0;  // rsx::g_rsx_shared_tag at the previous flip: a surface tagged after it was written this frame
	} s_vd1_fg;

	void vd1_flip_guard_tick()
	{
		const u64 now = static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(
			std::chrono::steady_clock::now().time_since_epoch()).count());
		auto& c = s_vd1_fg;
		if (!c.last_ms) { c.last_ms = now; return; }
		if (now - c.last_ms < 10000) return;
		if (c.rescued || c.no_candidate)
		{
			rsx_log.notice("vanillad1: flip guard 10s: rescued=%u no_candidate=%u (%s)", c.rescued, c.no_candidate,
				vd1_flip_guard() == vd1_flip_guard_mode::on ? "on" : "stats: nothing changed");
		}
		c.rescued = 0;
		c.no_candidate = 0;
		c.last_ms = now;
	}

	// vanillad1: X548.3 (c) the flip hold (live SP81 = L us, 0 = off): each picture presented at its own frame start + L on the
	// game's clock, the present made by the submit worker (VKCommandStream.cpp vd1_hold_*). The pairing and the clock map:
	// re/notes/X548.3/t2hold_builder.md "Decision 1". Everything here runs on the RSX thread (its submits and its flips): no locks.
	namespace vd1_fh
	{
		// Destiny 01.00 (re/notes/X548.1/pacer.py, re/notes/X527/vblank_handler.md)
		constexpr u32 state_p = 0x018daa7c;    // -> the pacer's state: +0 scaled base, +8 raw base, +0x10 the last frame's start
		                                       //    (scaled us), +0x28 f32 the time scale (now = [0] + (raw - [1]) / scale)
		// vanillad1: X548.3 (f) 3: the period from rsx::vd1_wait::pacer_period() (the field the pacer loads: +0x08 at the disc's 30)
		constexpr u32 id_built_p = 0x019334dc; // u16: the newest frame id gcm_frame_flip handed out (label 0x43's high half)
		constexpr u32 id_flip_p = 0x019334de;  // u16: the id of the frame the vblank handler asked to flip (stable until the flip is done)

		// vanillad1: X548.3 (f) 3: only rendered starts get an ordinal. frame_time_fill 0x0029c750 publishes each start's record in a
		// double buffer (00290000.c 8663-8681): slot k at 0x018e6b3c + k x 0x24, written at k = cur ^ 1, then sync, then cur
		// (u32 0x018e6b84) flips; the game reads the current one as 0x018e6b3c + cur x 0x24. Slot +0x1f = (record +0x40 == 0), "this
		// start is rendered" (re/notes/X548.1/deep_re_skip.md), its last byte written; +0x20 the frame record's handle, written first.
		// The record ("Fiber Frame Time Info", 0x48 bytes) = *0x018daac8 + (handle & 0x1fff) x *0x018daacc, +0 = the start
		// (time_control_frame_start 0x0029d6f4, 00290000.c 9293-9297), the value the pacer also stores at state +0x10.
		constexpr u32 pub_p = 0x018e6b3c, pub_cur_p = 0x018e6b84, pub_stride = 0x24, pub_rendered = 0x1f, pub_handle = 0x20;
		constexpr u32 pool_base_p = 0x018daac8, pool_stride_p = 0x018daacc;

		constexpr s64 ring = 64;
		constexpr s64 s64_max = std::numeric_limits<s64>::max();

		struct pairing_t
		{
			bool init = false;
			s64 last_start = 0;     // the newest start seen in the published records, rendered or not (scaled guest us)
			s64 ord = 0;            // the newest rendered start's ordinal (X548.3 (f) 3: one a rendered start; a tick-only start none)
			s64 starts[ring]{};     // ordinal % ring -> rendered start
			u16 built16 = 0;
			s64 built = 0;          // the newest id, unwrapped
			s64 gmin_cur = s64_max; // the least of ordinal(newest start) - newest id in this bucket (= o0 when the newest is built)
			s64 gmin_prev = s64_max;
			u64 bucket_us = 0;      // 250-ms buckets: o0 = the least of two
			s64 o0_last = s64_max;
			s64 period = 16683;     // the pacer's period as last read (X548.3 (f) 3: the field it loads, read at each flip)
			double host_per_sc = 1.; // host us a scaled guest us, from the last clock map (review H6)
		};

		pairing_t s_pair;

		// What flip() hands its present(): reset at each flip with SP81 on, set at an emu flip; present() clears it when used
		struct plan_t
		{
			bool paired = false;
			u64 target_us = 0;      // host time to present at (<= now: at once)
			u64 own_start_us = 0;   // the own start on the host clock
		};

		plan_t s_next;

		// A present posted to the worker at the last flip (emptied at the next flip's top)
		struct posted_t
		{
			bool on = false;
			u64 own_start_us = 0;
			u64 posted_us = 0;
		};

		posted_t s_posted;

		// A 0.1-ms histogram (the last bin: 51.1 ms and on)
		struct hist_t
		{
			u32 n = 0;
			u32 bins[512]{};
			u64 max = 0;

			void add(u64 us)
			{
				bins[std::min<u64>(us / 100, 511)]++;
				max = std::max(max, us);
				n++;
			}
		};

		struct stats_t
		{
			u32 flips = 0;          // emu flips with SP81 on
			u32 held = 0;           // presents held to their target by the worker
			u32 cut = 0;            //   of them: presented early by the next flip (its target had not come)
			u32 late = 0;           // the target had passed by the present: at once
			u32 no_worker = 0;      // no submit worker (VANILLAD1_CS unset or 0, multithreaded RSX): at once, never held on the RSX thread
			u32 unpaired = 0;       // no own start: sampler not ready, an id off the ring, a map that disagreed, not a WSI swapchain
			u64 wait_sum = 0;       // held: how far the present moved past the moment it was ready (us)
			u64 wait_max = 0;
			hist_t own_flip;        // review H1: own start -> the RSX thread at this picture's flip (VKGSRender::flip's top)
			u32 own_after_flip = 0; //   own starts mapped after the flip (should be 0)
			hist_t newest_flip;     // review H1: the newest start -> the same moment: no pairing in it (P4's start -> flip)
			u32 call_n = 0;         // the worker's vkQueuePresentKHR calls, timed (a blocking driver shows here)
			u64 call_sum = 0;
			u64 call_max = 0;
			u32 newer[4]{};         // the own start was the newest start / 1 / 2 / 3+ older
			u32 o0_moves = 0;
			u32 tick_only = 0;      // X548.3 (f) 3: starts seen whose record is not rendered (a tick-only sub-frame): no ordinal
			u32 rendered = 0;       //   rendered starts given an ordinal
			u32 both_new = 0;       //   samples that found both published records new: more starts may have gone unseen (not filled)
			u32 torn = 0;           //   samples dropped: the current record flipped while read, or a record unreadable
			u32 n = 0;              // start -> present samples
			u32 hist[512]{};        // start -> present in 0.1-ms bins (the last bin: 51.1 ms and on)
			u64 sp_max = 0;
			u32 iv_n = 0;           // present -> present intervals (paired presents in a row), P4's evenness on the present itself
			u32 iv_1ms = 0;         //   within 1 ms of the pacer's period
			u32 iv_2ms = 0;         //   within 2.1 ms
			u32 iv_hist[512]{};     //   in 0.1-ms bins
			u64 last_log = 0;
			u64 last_present = 0;   // the last paired present (host us); 0: the next interval is not counted (kept across logs)
		};

		stats_t s_stats;

		// Every paired present (held, late, or at once with no worker), in present order, at the moment it is made
		void on_present(u64 t, u64 own_start_us)
		{
			auto& s = s_stats;
			const u64 sp = t - std::min(t, own_start_us);
			s.hist[std::min<u64>(sp / 100, 511)]++;
			s.sp_max = std::max(s.sp_max, sp);
			s.n++;

			if (s.last_present && t > s.last_present)
			{
				const u64 iv = t - s.last_present;
				const s64 dev = std::abs(static_cast<s64>(iv) - static_cast<s64>(s_pair.period * s_pair.host_per_sc)); // review H6: host us
				s.iv_hist[std::min<u64>(iv / 100, 511)]++;
				s.iv_1ms += dev <= 1000;
				s.iv_2ms += dev <= 2100;
				s.iv_n++;
			}

			s.last_present = t;
		}

		double percentile_ms(const u32* hist, u32 n, double p)
		{
			if (!n) return 0.;
			const u32 want = std::max<u32>(1, static_cast<u32>(p * n + 0.999));
			u32 seen = 0;
			for (u32 i = 0; i < 512; i++)
			{
				seen += hist[i];
				if (seen >= want) return i * 0.1 + 0.05;
			}
			return 51.15;
		}

		void maybe_log(u32 L, u64 now)
		{
			auto& s = s_stats;
			if (!s.last_log)
			{
				s.last_log = now;
				return;
			}

			if (now - s.last_log < 10'000'000)
			{
				return;
			}

			rsx_log.notice("vanillad1: PRESENT 10s: SP81=%u: held %u (mean %llu / max %llu wait us), late %u (past L), start->present p50 %.1f / p90 %.1f / max %.1f ms; "
				"own start->RSX flip p50 %.1f / p90 %.1f / max %.1f ms (own start after the flip %u), newest start->RSX flip p50 %.1f / p90 %.1f / max %.1f ms; "
				"present intervals %u: within 1 / 2.1 ms of %.3f ms %.1f / %.1f %%, p99 %.1f ms; "
				"worker present call mean %llu / max %llu us (%u); held cut short by the next flip %u, no worker: not held %u, unpaired %u, own start = the newest / 1 / 2 / 3+ older %u / %u / %u / %u, o0 moved %u, flips %u; "
				"starts (by their records): rendered %u, tick-only (no ordinal) %u, both records new at a sample (starts maybe unseen) %u, samples dropped (a record flipped or unreadable) %u",
				L, s.held, s.held ? s.wait_sum / s.held : 0ull, s.wait_max, s.late,
				percentile_ms(s.hist, s.n, 0.5), percentile_ms(s.hist, s.n, 0.9), s.sp_max / 1000.,
				percentile_ms(s.own_flip.bins, s.own_flip.n, 0.5), percentile_ms(s.own_flip.bins, s.own_flip.n, 0.9), s.own_flip.max / 1000., s.own_after_flip,
				percentile_ms(s.newest_flip.bins, s.newest_flip.n, 0.5), percentile_ms(s.newest_flip.bins, s.newest_flip.n, 0.9), s.newest_flip.max / 1000.,
				s.iv_n, s_pair.period * s_pair.host_per_sc / 1000., s.iv_n ? 100. * s.iv_1ms / s.iv_n : 0., s.iv_n ? 100. * s.iv_2ms / s.iv_n : 0.,
				percentile_ms(s.iv_hist, s.iv_n, 0.99),
				s.call_n ? s.call_sum / s.call_n : 0ull, s.call_max, s.call_n, s.cut, s.no_worker, s.unpaired, s.newer[0], s.newer[1], s.newer[2], s.newer[3], s.o0_moves, s.flips,
				s.rendered, s.tick_only, s.both_new, s.torn);

			const u64 last_present = s.last_present;
			s = {};
			s.last_log = now;
			s.last_present = last_present;
		}

		// One sample of the newest starts and the newest id (the RSX thread: its submits and its flips). False: not readable yet, or
		// the published records changed while read (nothing is changed then).
		// X548.3 (f) 3: the starts come from the two published records, not from state +0x10: each new one gets an ordinal only when
		// its record says rendered, so a tick-only start (a two-tick frame's first pass: no frame graph, no id) does not move o0.
		// Both records new = two starts since the last sample (a tick-only start and its rendered sub-frame at once, or a long gap):
		// more may have gone unseen; they are not filled on the grid (at a slow place a start late past 1.5 periods is one start).
		bool sample(u64 now)
		{
			if (!vm::check_addr(id_built_p, vm::page_readable, 4) || !vm::check_addr(pub_p, vm::page_readable, pub_stride * 2) ||
				!vm::check_addr(pub_cur_p, vm::page_readable, 4) || !vm::check_addr(pool_base_p, vm::page_readable, 8))
			{
				return false;
			}

			auto& p = s_pair;
			auto& s = s_stats;
			const u16 b16 = vm::read16(id_built_p); // before the records: no id is counted before its start
			std::atomic_thread_fence(std::memory_order_acquire);

			const u32 pool = vm::read32(pool_base_p), stride = vm::read32(pool_stride_p);
			const u32 cur = vm::read32(pub_cur_p) & 1u;
			std::atomic_thread_fence(std::memory_order_acquire);

			// One published record: its rendered byte first, then its handle (the game writes the handle first, the byte last), so a
			// record being rewritten reads either whole old, or with a new handle (its start newer than the current record's: dropped)
			struct rec_t { bool ok = false; bool rendered = false; s64 start = 0; };
			const auto read_rec = [&](u32 k)
			{
				rec_t r{};
				const u32 slot = pub_p + k * pub_stride;
				r.rendered = vm::read8(slot + pub_rendered) != 0;
				std::atomic_thread_fence(std::memory_order_acquire);
				const u32 h = vm::read32(slot + pub_handle);
				if (h == umax || stride < 8 || stride > 0x10000 || !pool)
				{
					return r;
				}
				const u32 rec = pool + (h & 0x1fffu) * stride;
				if (!vm::check_addr(rec, vm::page_readable, 8))
				{
					return r;
				}
				r.start = static_cast<s64>(static_cast<u64>(vm::read64(rec)));
				r.ok = true;
				return r;
			};

			const rec_t newest = read_rec(cur);
			const rec_t older = read_rec(cur ^ 1u);
			std::atomic_thread_fence(std::memory_order_acquire);
			if ((vm::read32(pub_cur_p) & 1u) != cur || !newest.ok)
			{
				s.torn++;
				return false;
			}

			if (p.init && newest.start < p.last_start)
			{
				p.init = false; // the clock went back (a new session): start over
			}

			if (!p.init)
			{
				p = {};
				p.init = true;
				p.last_start = newest.start;
				p.starts[0] = newest.start;
				p.built16 = b16;
				p.built = b16;
				p.bucket_us = now;
			}
			else
			{
				// The older record first, only when it is older than the newest (else it is being rewritten for the next start)
				const bool older_new = older.ok && older.start < newest.start && older.start > p.last_start;
				const bool newest_new = newest.start > p.last_start;
				s.both_new += older_new && newest_new;
				for (const rec_t* r : { older_new ? &older : nullptr, newest_new ? &newest : nullptr })
				{
					if (!r)
					{
						continue;
					}

					if (r->rendered)
					{
						p.ord++;
						p.starts[p.ord % ring] = r->start;
						s.rendered++;
					}
					else
					{
						s.tick_only++;
					}

					p.last_start = r->start;
				}

				p.built += static_cast<u16>(b16 - p.built16);
				p.built16 = b16;
			}

			if (now - p.bucket_us >= 250'000)
			{
				p.gmin_prev = p.gmin_cur;
				p.gmin_cur = s64_max;
				p.bucket_us = now;
			}

			p.gmin_cur = std::min(p.gmin_cur, p.ord - p.built);
			return true;
		}

		// At an emu flip: this picture's own start, and its target on the host clock (L in scaled guest us, ~ host us)
		plan_t pair_and_map(u32 L)
		{
			plan_t out{};
			auto& s = s_stats;
			const u64 h0 = get_system_time();

			if (!sample(h0) || !vm::check_addr(id_flip_p, vm::page_readable, 2))
			{
				s.unpaired++;
				return out;
			}

			auto& p = s_pair;
			p.period = rsx::vd1_wait::pacer_period().us; // vanillad1: X548.3 (f) 3: the field the pacer loads (the intervals' mark)
			const u16 f16 = vm::read16(id_flip_p);
			const s64 flipped = p.built - static_cast<u16>(p.built16 - f16);
			const s64 o0 = std::min(p.gmin_cur, p.gmin_prev);
			if (o0 != p.o0_last)
			{
				s.o0_moves++;
				p.o0_last = o0;
			}

			const s64 own = flipped + o0;          // <= p.ord: o0 <= ord - built and flipped <= built
			const s64 newer = p.ord - own;
			if (own < 0 || newer < 0 || newer >= ring)
			{
				s.unpaired++;
				return out;
			}

			s.newer[std::min<s64>(newer, 3)]++;
			const s64 own_start = p.starts[own % ring];

			// The clock map at this moment: the game's own "now" (time_control_loop 0x0029e488), the bases re-read once if they move
			const u32 st = vm::check_addr(state_p, vm::page_readable, 4) ? static_cast<u32>(vm::read32(state_p)) : 0u;
			if (!st || !vm::check_addr(st, vm::page_readable, 0x30)) // X548.3 (f) 3: the sampler no longer reads the state
			{
				s.unpaired++;
				return out;
			}
			s64 base_sc = 0, base_raw = 0;
			for (int i = 0; i < 2; i++)
			{
				base_sc = static_cast<s64>(static_cast<u64>(vm::read64(st)));
				base_raw = static_cast<s64>(static_cast<u64>(vm::read64(st + 8)));
				if (static_cast<s64>(static_cast<u64>(vm::read64(st))) == base_sc)
				{
					break;
				}
			}

			const f32 scale = std::bit_cast<f32>(static_cast<u32>(vm::read32(st + 0x28)));
			const s64 clocks = g_cfg.core.clocks_scale;
			if (!(scale > 0.01f && scale < 100.f) || clocks <= 0)
			{
				s.unpaired++;
				return out;
			}

			const s64 raw = static_cast<s64>(get_guest_system_time(h0));
			const double sc_now = static_cast<double>(base_sc) + static_cast<double>(raw - base_raw) / scale;

			// A torn base pair (a rebase between the reads) is ~1 s off; a pause or a load has no start for long: no hold
			if (sc_now < static_cast<double>(p.last_start) - 1000. || sc_now > static_cast<double>(p.last_start) + 250000.)
			{
				s.unpaired++;
				return out;
			}

			const double host_per_sc = static_cast<double>(scale) * 100. / static_cast<double>(clocks);
			p.host_per_sc = host_per_sc;
			const double since_own = std::max(0., (sc_now - static_cast<double>(own_start)) * host_per_sc);
			const double ahead = (static_cast<double>(own_start) + L - sc_now) * host_per_sc;

			// Review H1: start->present reads L whatever start was paired; these two do not come from the target. Own start -> this
			// flip is newest start -> this flip (P4: 3-4 ms light, 8.5-14 slow) plus a whole number of periods, that number being
			// the pairing's claim (the line's "own start = the newest / 1 / ... older")
			const double own_to_flip = (sc_now - static_cast<double>(own_start)) * host_per_sc;
			if (own_to_flip < 0.)
			{
				s.own_after_flip++;
			}
			s.own_flip.add(static_cast<u64>(std::max(0., own_to_flip)));
			s.newest_flip.add(static_cast<u64>(std::max(0., (sc_now - static_cast<double>(p.last_start)) * host_per_sc)));

			out.paired = true;
			out.own_start_us = h0 - std::min<u64>(h0, static_cast<u64>(since_own));
			out.target_us = ahead > 0. ? h0 + static_cast<u64>(ahead) : h0;
			return out;
		}

		VkResult present_thunk(void* swapchain, VkSemaphore wait, u32 image)
		{
			return static_cast<vk::swapchain_base*>(swapchain)->present(wait, image);
		}

		// The slot emptied (VKCommandStream.cpp vd1_hold_flush): the held present's numbers
		void harvest(const vk::vd1_hold_outcome& o)
		{
			auto& h = s_posted;
			if (!h.on)
			{
				return;
			}

			h.on = false;
			if (!o.any)
			{
				s_stats.last_present = 0;
				return; // nothing was presented (not reached since review H4)
			}

			auto& s = s_stats;
			const u64 wait = o.done_us > h.posted_us ? o.done_us - h.posted_us : 0;
			s.held++;
			s.cut += o.cut;
			s.wait_sum += wait;
			s.wait_max = std::max(s.wait_max, wait);
			if (o.by_worker)
			{
				s.call_n++;
				s.call_sum += o.call_us;
				s.call_max = std::max(s.call_max, o.call_us);
			}
			on_present(o.done_us, h.own_start_us);
		}
	}
}

namespace vk
{
	// vanillad1: X548.3 (c): the pairing's sampler at the RSX thread's submits (VKCommandStream.cpp queue_submit, SP81 != 0)
	void vd1_hold_sample_on_submit()
	{
		if (rsx::get_current_renderer()->is_current_thread())
		{
			vd1_fh::sample(get_system_time());
		}
	}
}

bool VKGSRender::reinitialize_swapchain()
{
	if (vd1_fh::s_posted.on) [[unlikely]] // vanillad1: X548.3 (c): a held present goes before the swapchain changes (its result moot)
	{
		vd1_fh::harvest(vk::vd1_hold_flush());
	}

	m_swapchain_dims.width = m_frame->client_width();
	m_swapchain_dims.height = m_frame->client_height();

	// Reject requests to acquire new swapchain if the window is minimized
	// The NVIDIA driver will spam VK_ERROR_OUT_OF_DATE_KHR if you try to acquire an image from the swapchain and the window is minimized
	// However, any attempt to actually renew the swapchain will crash the driver with VK_ERROR_DEVICE_LOST while the window is in this state
	if (m_swapchain_dims.width == 0 || m_swapchain_dims.height == 0)
	{
		swapchain_unavailable = true;
		return false;
	}

	// NOTE: This operation will create a hard sync point
	close_and_submit_command_buffer();
	m_current_command_buffer->reset();
	m_current_command_buffer->begin();

	for (auto &ctx : m_frame_context_storage)
	{
		if (ctx.present_image == umax)
			continue;

		// Release present image by presenting it
		frame_context_cleanup(&ctx);
	}

	// NOTE: frame_context_cleanup alters the queued_frames structure.
	while (!m_queued_frames.empty())
	{
		auto& frame = m_queued_frames.front();
		if (!frame->swap_command_buffer)
		{
			// Drop it
			m_queued_frames.pop_front();
			continue;
		}

		frame_context_cleanup(frame);
	}
	ensure(m_queued_frames.empty());

	// Discard the current upscaling pipeline if any
	m_upscaler.reset();

	// Drain all the queues
	vk::vd1_cs_help_drain(); // vanillad1: X527 C1 (CSUB): nothing left queued on the submit worker
	vkDeviceWaitIdle(*m_device);

	// Clean the FBO caches
	for (u32 i = 0; i < m_swapchain->get_swap_image_count(); ++i)
	{
		vk::remove_framebuffers_with_image(m_swapchain->get_image(i));
	}

	// Reset frame context storage
	for (auto& ctx : m_frame_context_storage)
	{
		ctx.destroy(*m_device);
	}
	m_current_frame = nullptr;
	m_max_async_frames = 0;
	m_current_queue_index = 0;
	m_frame_context_storage.clear();

	// Rebuild swapchain. Old swapchain destruction is handled by the init_swapchain call
	if (!m_swapchain->init(m_swapchain_dims.width, m_swapchain_dims.height))
	{
		rsx_log.warning("Swapchain initialization failed. Request ignored [%dx%d]", m_swapchain_dims.width, m_swapchain_dims.height);
		swapchain_unavailable = true;
		return false;
	}

	// Re-initialize CPU frame contexts
	m_max_async_frames = m_swapchain->get_swap_image_count();
	m_frame_context_storage.resize(m_max_async_frames);
	for (auto& ctx : m_frame_context_storage)
	{
		ctx.init(*m_device);
	}
	m_current_queue_index = 0;
	m_current_frame = &m_frame_context_storage[0];

	// Prepare new swapchain images for use
	for (u32 i = 0; i < m_swapchain->get_swap_image_count(); ++i)
	{
		const auto target_layout = m_swapchain->get_optimal_present_layout();
		const auto target_image = m_swapchain->get_image(i);
		VkClearColorValue clear_color{};
		VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

		vk::change_image_layout(*m_current_command_buffer, target_image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, range);
		vkCmdClearColorImage(*m_current_command_buffer, target_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear_color, 1, &range);
		vk::change_image_layout(*m_current_command_buffer, target_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, target_layout, range);
	}

	// Will have to block until rendering is completed
	vk::fence resize_fence(*m_device);

	// Flush the command buffer
	close_and_submit_command_buffer(&resize_fence);
	vk::wait_for_fence(&resize_fence);

	m_current_command_buffer->reset();
	m_current_command_buffer->begin();

	swapchain_unavailable = false;
	should_reinitialize_swapchain = false;
	m_vsync_mode = g_cfg.video.vsync;
	return true;
}

void VKGSRender::present(vk::frame_context_t *ctx)
{
	ensure(ctx->present_image != umax);

	// Partial CS flush
	ctx->swap_command_buffer->flush();

	if (!swapchain_unavailable)
	{
		// vanillad1: X527 C1 (CSUB): the frame's queued submits reach the queue before the present (only the RSX thread queues,
		// and it is here, so the worker stays idle during it; other threads' inline submits beside a present are stock behaviour)
		vk::vd1_cs_help_drain();

		// vanillad1: X548.3 (c) the flip hold (SP81): this picture at its own start + L. The frame's submit (it signals the present's
		// semaphore) is in the queue now; a target still ahead goes to the submit worker and the RSX thread goes on (the next flip
		// empties the slot before its acquire). Past the target, or no worker: at once, as stock (the RSX thread never waits here:
		// that wait delays the next frame's start, P4)
		if (vd1_fh::s_next.paired) [[unlikely]]
		{
			vd1_fh::s_next.paired = false;
			const u64 vd1_now = get_system_time();
			const u64 vd1_target = vd1_fh::s_next.target_us;
			const u64 vd1_own = vd1_fh::s_next.own_start_us;

			if (vd1_target <= vd1_now)
			{
				vd1_fh::s_stats.late++;
				vd1_fh::on_present(vd1_now, vd1_own);
			}
			else if (!dynamic_cast<vk::swapchain_WSI*>(m_swapchain.get()))
			{
				vd1_fh::s_stats.unpaired++; // a native (CPU-copy) swapchain: not held
				vd1_fh::s_stats.last_present = 0;
			}
			else if (vd1_fh::harvest(vk::vd1_hold_flush()); // the slot is empty here (the flip's top emptied it); kept as the guard
				vk::vd1_hold_post(vd1_fh::present_thunk, m_swapchain.get(), ctx->present_wait_semaphore, ctx->present_image, vd1_target,
					[&]() // the present queue is one vkQueueSubmit also uses: the worker presents under the submit lock (review H3)
					{
						const auto& vd1_dev = m_swapchain->get_device();
						const VkQueue vd1_pq = vd1_dev.get_present_queue();
						return vd1_pq == vd1_dev.get_graphics_queue() || vd1_pq == vd1_dev.get_transfer_queue();
					}()))
			{
				vd1_fh::s_posted = { true, vd1_own, vd1_now };
				ctx->present_image = -1; // as after a present: the slot carries the image and the semaphore by value
				return;
			}
			else
			{
				vd1_fh::s_stats.no_worker++; // VANILLAD1_CS unset or 0, or multithreaded RSX: not held
				vd1_fh::on_present(vd1_now, vd1_own);
			}
		}

		// vanillad1: X548.1 instruments: vkQueuePresentKHR timed as a card wait (inside the driver)
		const auto vd1_present = [&]()
		{
			rsx::vd1_wait::scope vd1_ws(rsx::vd1_wait::k_card, rsx::vd1_wait::cs_present, rsx::vd1_wait::m_driver);
			return m_swapchain->present(ctx->present_wait_semaphore, ctx->present_image);
		};

		switch (VkResult error = vd1_present())
		{
		case VK_SUCCESS:
			break;
		case VK_SUBOPTIMAL_KHR:
#ifndef ANDROID
			should_reinitialize_swapchain = true;
#endif
			break;
		case VK_ERROR_OUT_OF_DATE_KHR:
			swapchain_unavailable = true;
			break;
		default:
			// Other errors not part of rpcs3. This can be caused by 3rd party injectors with bad code, of which we have no control over.
			// Let the application attempt to recover instead of crashing outright.
			rsx_log.error("VkPresent returned unexpected error code %lld. Will attempt to recreate the swapchain. Please disable 3rd party injector tools.", static_cast<s64>(error));
			swapchain_unavailable = true;
			break;
		}
	}

	// Presentation image released; reset value
	ctx->present_image = -1;
}

void VKGSRender::advance_queued_frames()
{
	// Check all other frames for completion and clear resources
	check_present_status();

	// Run video memory balancer
	m_device->rebalance_memory_type_usage();
	vk::vmm_check_memory_usage();

	// m_rtts storage is double buffered and should be safe to tag on frame boundary
	m_rtts.trim(*m_current_command_buffer, vk::vmm_determine_memory_load_severity());

	// Texture cache is also double buffered to prevent use-after-free
	m_texture_cache.on_frame_end();
	m_samplers_dirty.store(true);

	vk::remove_unused_framebuffers();

	m_vertex_cache->purge();
	vd1_purge_upload_caches(); // vanillad1: index and multi-block vertex caches (X302)
	m_current_frame->tag_frame_end();

	m_queued_frames.push_back(m_current_frame);
	ensure(m_queued_frames.size() <= m_max_async_frames);

	m_current_queue_index = (m_current_queue_index + 1) % m_max_async_frames;
	m_current_frame = &m_frame_context_storage[m_current_queue_index];
	m_current_frame->flags |= frame_context_state::dirty;

	vk::advance_frame_counter();
}

void VKGSRender::queue_swap_request()
{
	ensure(!m_current_frame->swap_command_buffer);
	m_current_frame->swap_command_buffer = m_current_command_buffer;

	if (m_swapchain->is_headless())
	{
		m_swapchain->end_frame(*m_current_command_buffer, m_current_frame->present_image);
		close_and_submit_command_buffer();
	}
	else
	{
		close_and_submit_command_buffer(nullptr,
			m_current_frame->acquire_signal_semaphore,
			m_current_frame->present_wait_semaphore,
			VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
	}

	// Set up a present request for this frame as well
	present(m_current_frame);

	// Grab next cb in line and make it usable
	m_current_command_buffer = m_primary_cb_list.next();
	m_current_command_buffer->reset();
	m_current_command_buffer->begin();

	// vanillad1: X542 (VANILLAD1_ZPASS_FLIP): as flush_command_queue does, a ZPASS query still active is begun again by the
	// next draw (stock: the submit cleared the armed flag, so a bracket the flip cut into wrote its report as 0)
	if (m_occlusion_query_active && (rsx::reports::vd1_zpass_flip() & 1))
	{
		m_current_command_buffer->flags |= vk::command_buffer::cb_load_occluson_task;
		m_vd1_zflip_rearmed++;
	}

	// Set up new pointers for the next frame
	advance_queued_frames();
}

void VKGSRender::frame_context_cleanup(vk::frame_context_t *ctx)
{
	ensure(ctx->swap_command_buffer);

	// Perform hard swap here
	rsx::vd1_wait::tag vd1_tag(rsx::vd1_wait::cs_frame_cleanup); // vanillad1: X548.1 instruments: a queued frame still on the card
	if (ctx->swap_command_buffer->wait(FRAME_PRESENT_TIMEOUT) != VK_SUCCESS)
	{
		// Lost surface/device, release swapchain
		swapchain_unavailable = true;
	}

	// Resource cleanup.
	{
		if (m_overlay_manager && m_overlay_manager->has_dirty())
		{
			auto ui_renderer = vk::get_overlay_pass<vk::ui_overlay_renderer>();
			m_overlay_manager->lock_shared();

			std::vector<u32> uids_to_dispose;
			uids_to_dispose.reserve(m_overlay_manager->get_dirty().size());

			for (const auto& view : m_overlay_manager->get_dirty())
			{
				ui_renderer->remove_temp_resources(view->uid);
				uids_to_dispose.push_back(view->uid);
			}

			m_overlay_manager->unlock_shared();
			m_overlay_manager->dispose(uids_to_dispose);
		}

		vk::get_resource_manager()->trim();

		vk::reset_global_resources();

		if (ctx->last_frame_sync_time > m_last_heap_sync_time)
		{
			m_last_heap_sync_time = ctx->last_frame_sync_time;

			// Heap cleanup; deallocates memory consumed by the frame if it is still held
			vk::data_heap_manager::restore_snapshot(ctx->heap_snapshot);
		}
	}

	ctx->swap_command_buffer = nullptr;

	// Remove from queued list
	while (!m_queued_frames.empty())
	{
		auto frame = m_queued_frames.front();
		m_queued_frames.pop_front();

		if (frame == ctx)
		{
			break;
		}
	}

	vk::advance_completed_frame_counter();
}

vk::viewable_image* VKGSRender::get_present_source(/* inout */ vk::present_surface_info* info, const rsx::avconf& avconfig)
{
	vk::viewable_image* image_to_flip = nullptr;

	// @FIXME: This entire function needs to be rewritten to go through the texture cache's "upload_texture" routine.
	// That method is not a 1:1 replacement due to handling of insets that is done differently here.

	// Check the surface store first
	const auto format_bpp = rsx::get_format_block_size_in_bytes(info->format);
	const auto overlap_info = m_rtts.get_merged_texture_memory_region(*m_current_command_buffer,
		info->address, info->width, info->height, info->pitch, format_bpp, rsx::surface_access::transfer_read);

	if (!overlap_info.empty())
	{
		const auto& section = overlap_info.back();
		auto surface = vk::as_rtt(section.surface);
		bool viable = false;

		if (section.base_address >= info->address)
		{
			const auto surface_width = surface->get_surface_width<rsx::surface_metrics::samples>();
			const auto surface_height = surface->get_surface_height<rsx::surface_metrics::samples>();

			if (section.base_address == info->address)
			{
				// Check for fit or crop
				viable = (surface_width >= info->width && surface_height >= info->height);
			}
			else
			{
				// Check for borders and letterboxing
				const u32 inset_offset = section.base_address - info->address;
				const u32 inset_y = inset_offset / info->pitch;
				const u32 inset_x = (inset_offset % info->pitch) / format_bpp;

				const u32 full_width = surface_width + inset_x + inset_x;
				const u32 full_height = surface_height + inset_y + inset_y;

				viable = (full_width == info->width && full_height == info->height);
			}

			if (viable)
			{
				image_to_flip = section.surface->get_surface(rsx::surface_access::transfer_read);

				std::tie(info->width, info->height) = rsx::apply_resolution_scale<true>(
					resolution_scaling_config,
					std::min(surface_width, info->width),
					std::min(surface_height, info->height));
			}
		}

		// vanillad1: X515.8 p30: VANILLAD1_FLIP_GUARD: the newest surface does not cover the buffer (the stock path below uploads guest
		// memory): the newest one that starts at the buffer, covers it (the stock fit test) and was written since the last flip
		if (!viable && info->eye == 0 && vd1_flip_guard() != vd1_flip_guard_mode::off)
		{
			vk::render_target* vd1_cover = nullptr;
			for (u32 i = overlap_info.size(); i-- > 0;)
			{
				const auto& s = overlap_info[i];
				auto rtt = vk::as_rtt(s.surface);
				if (s.base_address == info->address && rtt->last_use_tag >= s_vd1_fg.last_flip_tag &&
					rtt->get_surface_width<rsx::surface_metrics::samples>() >= info->width &&
					rtt->get_surface_height<rsx::surface_metrics::samples>() >= info->height)
				{
					vd1_cover = rtt;
					break;
				}
			}

			if (!vd1_cover)
			{
				s_vd1_fg.no_candidate++;
			}
			else
			{
				s_vd1_fg.rescued++;
				static u32 s_logs = 0;
				if (s_logs++ < 8)
				{
					rsx_log.notice("vanillad1: flip guard: 0x%x %ux%u: the newest surface 0x%x %ux%u (format %d) does not cover it; %s the %ux%u surface written this frame (%s)",
						info->address, info->width, info->height, section.base_address,
						surface->get_surface_width<rsx::surface_metrics::pixels>(), surface->get_surface_height<rsx::surface_metrics::pixels>(),
						static_cast<int>(surface->format()), vd1_flip_guard() == vd1_flip_guard_mode::on ? "presenting" : "would present",
						vd1_cover->get_surface_width<rsx::surface_metrics::pixels>(), vd1_cover->get_surface_height<rsx::surface_metrics::pixels>(),
						vd1_flip_guard() == vd1_flip_guard_mode::on ? "on" : "stats");
				}

				if (vd1_flip_guard() == vd1_flip_guard_mode::on)
				{
					image_to_flip = vd1_cover->get_surface(rsx::surface_access::transfer_read);

					std::tie(info->width, info->height) = rsx::apply_resolution_scale<true>(
						resolution_scaling_config,
						std::min(vd1_cover->get_surface_width<rsx::surface_metrics::samples>(), info->width),
						std::min(vd1_cover->get_surface_height<rsx::surface_metrics::samples>(), info->height));
				}
			}
		}
	}
	else if (auto surface = m_texture_cache.find_texture_from_dimensions<true>(info->address, info->format);
			 surface && surface->get_width() >= info->width && surface->get_height() >= info->height)
	{
		// Hack - this should be the first location to check for output
		// The render might have been done offscreen or in software and a blit used to display
		image_to_flip = dynamic_cast<vk::viewable_image*>(surface->get_raw_texture());
	}

	// The correct output format is determined by the AV configuration set in CellVideoOutConfigure by the game.
	// 99.9% of the time, this will match the backbuffer fbo format used in rendering/compositing the output.
	// But in some cases, let's just say some devs are creative.
	const auto expected_format = RSX_display_format_to_vk_format(avconfig.format);

	if (!image_to_flip) [[ unlikely ]]
	{
		// Read from cell
		const auto range = utils::address_range32::start_length(info->address, info->pitch * info->height);
		const u32  lookup_mask = rsx::texture_upload_context::blit_engine_dst | rsx::texture_upload_context::framebuffer_storage;
		const auto overlap = m_texture_cache.find_texture_from_range<true>(range, 0, lookup_mask);

		for (const auto & section : overlap)
		{
			if (!section->is_synchronized())
			{
				section->copy_texture(*m_current_command_buffer, true);
			}
		}

		if (m_current_command_buffer->flags & vk::command_buffer::cb_has_dma_transfer)
		{
			// Submit for processing to lower hard fault penalty
			flush_command_queue();
		}

		m_texture_cache.invalidate_range(*m_current_command_buffer, range, rsx::invalidation_cause::read);
		image_to_flip = m_texture_cache.upload_image_simple(*m_current_command_buffer, expected_format, info->address, info->width, info->height, info->pitch);
	}
	else if (image_to_flip->format() != expected_format)
	{
		// Devs are being creative. Force-cast this to the proper pixel layout.
		auto dst_img = m_texture_cache.create_temporary_subresource_storage(
			RSX_FORMAT_CLASS_COLOR, expected_format, info->width, info->height, 1, 1, 1,
			VK_IMAGE_TYPE_2D, 0, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

		if (dst_img)
		{
			const areai src_rect = { 0, 0, static_cast<int>(info->width), static_cast<int>(info->height) };
			const areai dst_rect = src_rect;

			dst_img->change_layout(*m_current_command_buffer, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

			if (vk::formats_are_bitcast_compatible(dst_img.get(), image_to_flip))
			{
				vk::copy_image(*m_current_command_buffer, image_to_flip, dst_img.get(), src_rect, dst_rect);
			}
			else
			{
				vk::copy_image_typeless(*m_current_command_buffer, image_to_flip, dst_img.get(), src_rect, dst_rect);
			}

			image_to_flip = dst_img.get();
			m_texture_cache.dispose_reusable_image(dst_img);
		}
	}

	// vanillad1: X515.8 p30: VANILLAD1_FLIP_GUARD: this flip's tag mark and the 10 s line (only when a counter is non-zero)
	if (info->eye == 0 && vd1_flip_guard() != vd1_flip_guard_mode::off)
	{
		s_vd1_fg.last_flip_tag = rsx::g_rsx_shared_tag.load();
		vd1_flip_guard_tick();
	}

	return image_to_flip;
}

void VKGSRender::flip(const rsx::display_flip_info_t& info)
{
	// vanillad1: X548.3 (f) 2: the late-read check's texture cache probe (vd1_rsxwait.h vd1_tcq), set once per renderer. A lambda
	// in this member reaches m_texture_cache; called on the RSX thread (B) under the cache's reader lock, as upload_texture's
	// lookup is (find_texture_from_range: the sections in the range, not dirty)
	if (rsx::vd1_tcq::g_owner.load(std::memory_order_relaxed) != static_cast<rsx::thread*>(this)) [[unlikely]]
	{
		rsx::vd1_tcq::g_probe.store(static_cast<rsx::vd1_tcq::probe_t>([](rsx::thread* renderer, u32 ea, u32 len) -> u32
		{
			auto& tc = static_cast<VKGSRender*>(renderer)->m_texture_cache;
			u32 out = rsx::vd1_tcq::r_ran;
			if (!len)
			{
				return out;
			}
			const auto range = utils::address_range32::start_length(ea, len);
			tc.vd1_vx_locked([&]()
			{
				for (const auto* sec : tc.find_texture_from_range<false>(range, 0, 0xFF))
				{
					out |= static_cast<u32>(sec->get_context()) & rsx::vd1_tcq::r_ctx_mask;
					out |= sec->is_locked() ? u32{rsx::vd1_tcq::r_locked} : 0u;
					out |= sec->is_flushable() ? u32{rsx::vd1_tcq::r_flushable} : 0u;
					out |= range.inside(sec->get_section_range()) ? u32{rsx::vd1_tcq::r_inside} : 0u;
				}
			});
			return out;
		}), std::memory_order_relaxed);
		rsx::vd1_tcq::g_owner.store(static_cast<rsx::thread*>(this), std::memory_order_release);
	}

	// vanillad1: X548.3 (c) the flip hold (SP81). First: a present still held from the last flip is made now (cut short) or was
	// made by the worker; its result counts here, before the swapchain checks and this flip's acquire (acquire and present
	// never overlap). Then this picture's own start and target, for present()
	if (vd1_fh::s_posted.on) [[unlikely]]
	{
		const vk::vd1_hold_outcome vd1_o = vk::vd1_hold_flush();
		vd1_fh::harvest(vd1_o);

		switch (vd1_o.any ? vd1_o.result : VK_SUCCESS)
		{
		case VK_SUCCESS:
			break;
		case VK_SUBOPTIMAL_KHR:
#ifndef ANDROID
			should_reinitialize_swapchain = true;
#endif
			break;
		case VK_ERROR_OUT_OF_DATE_KHR:
			swapchain_unavailable = true;
			break;
		default:
			rsx_log.error("VkPresent (held, SP81) returned unexpected error code %lld. Will attempt to recreate the swapchain.", static_cast<s64>(vd1_o.result));
			swapchain_unavailable = true;
			break;
		}
	}

	if (const u32 vd1_L = vd1::live(vd1::lf::SP81)) [[unlikely]]
	{
		vd1_fh::s_next = {};
		if (info.emu_flip)
		{
			vd1_fh::s_stats.flips++;
			vd1_fh::s_next = vd1_fh::pair_and_map(std::min<u32>(vd1_L, 200'000));
			if (!vd1_fh::s_next.paired)
			{
				vd1_fh::s_stats.last_present = 0; // an unpaired present breaks the run of intervals
			}
			vd1_fh::maybe_log(vd1_L, get_system_time());
		}
	}
	else
	{
		vd1_fh::s_next.paired = false; // review H5: a plan left by a flip that returned before its present is not used (a store, no load)
	}

	// vanillad1: X542: the game's flip is asynchronous (cellGcmSetFlipImmediate from its vblank handler) and is serviced
	// wherever the RSX thread is, also inside a ZPASS bracket. Counted always (10 s, logged when any): flips that found the
	// bracket's host query open (the present pass would be counted into it) or armed and not begun (the swap drops the arm).
	// VANILLAD1_ZPASS_FLIP=1: the open query is ended here, before anything of the flip is recorded, and the bracket re-armed
	// (here for a flip that keeps this command buffer, in queue_swap_request for the next one)
	{
		const bool open = (m_current_command_buffer->flags & vk::command_buffer::cb_has_open_query) != 0;
		const bool armed = !open && m_occlusion_query_active && (m_current_command_buffer->flags & vk::command_buffer::cb_load_occluson_task);
		m_vd1_zflip_flips++;
		if (open) m_vd1_zflip_open++;
		if (armed) m_vd1_zflip_armed++;
		if (open && m_active_query_info && (rsx::reports::vd1_zpass_flip() & 1))
		{
			if (vk::use_strict_query_scopes() && vk::is_renderpass_open(*m_current_command_buffer))
			{
				vk::end_renderpass(*m_current_command_buffer);
			}
			emergency_query_cleanup(m_current_command_buffer);
			m_current_command_buffer->flags |= vk::command_buffer::cb_load_occluson_task;
			m_vd1_zflip_closed++;
		}
		const u64 now = get_system_time();
		if (!m_vd1_zflip_last) m_vd1_zflip_last = now;
		else if (now - m_vd1_zflip_last >= 10'000'000)
		{
			if (m_vd1_zflip_open || m_vd1_zflip_armed || m_vd1_zflip_closed || m_vd1_zflip_rearmed)
				rsx_log.notice("vanillad1: zpass flip 10s: flips=%u inside a ZPASS bracket: query open=%u, armed not begun=%u; VANILLAD1_ZPASS_FLIP: closed=%u re-armed=%u",
					m_vd1_zflip_flips, m_vd1_zflip_open, m_vd1_zflip_armed, m_vd1_zflip_closed, m_vd1_zflip_rearmed);
			m_vd1_zflip_last = now;
			m_vd1_zflip_flips = m_vd1_zflip_open = m_vd1_zflip_armed = m_vd1_zflip_closed = m_vd1_zflip_rearmed = 0;
		}
	}

	rsx::nv0039::vd1_release_held(this); // vanillad1: G-buffer byte on the GPU (X300.7): a held copy never outlives its frame

	// Check swapchain condition/status
	if (!m_swapchain->supports_automatic_wm_reports())
	{
		if (m_swapchain_dims.width != m_frame->client_width() + 0u ||
			m_swapchain_dims.height != m_frame->client_height() + 0u)
		{
			swapchain_unavailable = true;
		}
	}

	if (m_vsync_mode != g_cfg.video.vsync)
	{
		swapchain_unavailable = true;
	}

	if (swapchain_unavailable || should_reinitialize_swapchain)
	{
		// Reinitializing the swapchain is a failable operation. However, not all failures are fatal (e.g minimized window).
		// In the worst case, we can have the driver refuse to create the swapchain while we already deleted the previous one.
		// In such scenarios, we have to retry a few times before giving up as we cannot proceed without a swapchain.
		for (int i = 0; i < 10; ++i)
		{
			if (reinitialize_swapchain() || m_current_frame)
			{
				// If m_current_frame exists, then the initialization failure is non-fatal. Proceed as usual.
				break;
			}

			if (Emu.IsStopped())
			{
				m_frame->flip(m_context);
				rsx::thread::flip(info);
				return;
			}

			std::this_thread::sleep_for(100ms);
		}
	}

	m_profiler.start();

	ensure(m_current_frame, "Invalid swapchain setup. Resizing the game window failed.");

	if (m_current_frame == &m_aux_frame_context)
	{
		m_current_frame = &m_frame_context_storage[m_current_queue_index];
		if (m_current_frame->swap_command_buffer)
		{
			// Its possible this flip request is triggered by overlays and the flip queue is in undefined state
			frame_context_cleanup(m_current_frame);
		}

		// Swap aux storage and current frame; aux storage should always be ready for use at all times
		m_current_frame->grab_resources(m_aux_frame_context);
	}
	else if (m_current_frame->swap_command_buffer)
	{
		if (info.stats.draw_calls > 0)
		{
			// This can be 'legal' if the window was being resized and no polling happened because of swapchain_unavailable flag
			rsx_log.error("Possible data corruption on frame context storage detected");
		}

		// There were no draws and back-to-back flips happened
		frame_context_cleanup(m_current_frame);
	}

	if (info.skip_frame || swapchain_unavailable)
	{
		if (!info.skip_frame)
		{
			ensure(swapchain_unavailable);

			// Perform a mini-flip here without invoking present code
			m_current_frame->swap_command_buffer = m_current_command_buffer;
			flush_command_queue(true);
			vk::advance_frame_counter();
			frame_context_cleanup(m_current_frame);
		}

		m_frame->flip(m_context);
		rsx::thread::flip(info);
		return;
	}

	u32 buffer_width = display_buffers[info.buffer].width;
	u32 buffer_height = display_buffers[info.buffer].height;
	u32 buffer_pitch = display_buffers[info.buffer].pitch;

	u32 av_format;
	const auto& avconfig = g_fxo->get<rsx::avconf>();

	if (!buffer_width)
	{
		buffer_width = avconfig.resolution_x;
		buffer_height = avconfig.resolution_y;
	}

	if (avconfig.state)
	{
		av_format = avconfig.get_compatible_gcm_format();
		if (!buffer_pitch)
			buffer_pitch = buffer_width * avconfig.get_bpp();

		const size2u video_frame_size = avconfig.video_frame_size();
		buffer_width = std::min(buffer_width, video_frame_size.width);
		buffer_height = std::min(buffer_height, video_frame_size.height);
	}
	else
	{
		av_format = CELL_GCM_TEXTURE_A8R8G8B8;
		if (!buffer_pitch)
			buffer_pitch = buffer_width * 4;
	}

	// Scan memory for required data. This is done early to optimize waiting for the driver image acquire below.
	vk::viewable_image* image_to_flip = nullptr;
	vk::viewable_image* image_to_flip2 = nullptr;

	if (info.buffer < display_buffers_count && buffer_width && buffer_height)
	{
		vk::present_surface_info present_info
		{
			.address = rsx::get_address(display_buffers[info.buffer].offset, CELL_GCM_LOCATION_LOCAL),
			.format = av_format,
			.width = buffer_width,
			.height = buffer_height,
			.pitch = buffer_pitch,
			.eye = 0
		};
		image_to_flip = get_present_source(&present_info, avconfig);

		if (avconfig.stereo_enabled) [[unlikely]]
		{
			const auto [unused, min_expected_height] = rsx::apply_resolution_scale<true>(resolution_scaling_config, RSX_SURFACE_DIMENSION_IGNORED, buffer_height + 30);
			if (image_to_flip->height() < min_expected_height)
			{
				// Get image for second eye
				const u32 image_offset = (buffer_height + 30) * buffer_pitch + display_buffers[info.buffer].offset;
				present_info.width = buffer_width;
				present_info.height = buffer_height;
				present_info.address = rsx::get_address(image_offset, CELL_GCM_LOCATION_LOCAL);
				present_info.eye = 1;

				image_to_flip2 = get_present_source(&present_info, avconfig);
			}
			else
			{
				// Account for possible insets
				const auto [unused2, scaled_buffer_height] = rsx::apply_resolution_scale<true>(resolution_scaling_config, RSX_SURFACE_DIMENSION_IGNORED, buffer_height);
				buffer_height = std::min<u32>(image_to_flip->height() - min_expected_height, scaled_buffer_height);
			}
		}

		buffer_width = present_info.width;
		buffer_height = present_info.height;
	}

	if (info.emu_flip)
	{
		evaluate_cpu_usage_reduction_limits();
	}

	// Prepare surface for new frame. Set no timeout here so that we wait for the next image if need be
	ensure(m_current_frame->present_image == umax);
	ensure(m_current_frame->swap_command_buffer == nullptr);

	u64 timeout = m_swapchain->get_swap_image_count() <= 2? 0ull: 100000000ull;

	// vanillad1: X548.1 instruments: vkAcquireNextImageKHR timed as a card wait (inside the driver)
	const auto vd1_acquire = [&]()
	{
		rsx::vd1_wait::scope vd1_ws(rsx::vd1_wait::k_card, rsx::vd1_wait::cs_acquire, rsx::vd1_wait::m_driver);
		return m_swapchain->acquire_next_swapchain_image(m_current_frame->acquire_signal_semaphore, timeout, &m_current_frame->present_image);
	};

	while (VkResult status = vd1_acquire())
	{
		switch (status)
		{
		case VK_TIMEOUT:
		case VK_NOT_READY:
		{
			// In some cases, after a fullscreen switch, the driver only allows N-1 images to be acquirable, where N = number of available swap images.
			// This means that any acquired images have to be released
			// before acquireNextImage can return successfully. This is despite the driver reporting 2 swap chain images available
			// This makes fullscreen performance slower than windowed performance as throughput is lowered due to losing one presentable image
			// Found on AMD Crimson 17.7.2


			// Whatever returned from status, this is now a spin
			timeout = 0ull;
			check_present_status();
			continue;
		}
		case VK_SUBOPTIMAL_KHR:
			should_reinitialize_swapchain = true;
			break;
		case VK_ERROR_OUT_OF_DATE_KHR:
			rsx_log.warning("vkAcquireNextImageKHR failed with VK_ERROR_OUT_OF_DATE_KHR. Flip request ignored until surface is recreated.");
			swapchain_unavailable = true;
			reinitialize_swapchain();
			ensure(m_current_frame, "Could not reinitialize swapchain after VK_ERROR_OUT_OF_DATE_KHR signal!");
			continue;
		default:
			vk::die_with_error(status);
		}

		if (should_reinitialize_swapchain)
		{
			// Image is valid, new swapchain will be generated later
			break;
		}
	}

	// Confirm that the driver did not silently fail
	ensure(m_current_frame->present_image != umax);

	// Calculate output dimensions. Done after swapchain acquisition in case it was recreated.
	areai aspect_ratio;
	if (!g_cfg.video.stretch_to_display_area)
	{
		const auto converted = avconfig.aspect_convert_region({ buffer_width, buffer_height }, m_swapchain_dims);
		aspect_ratio = static_cast<areai>(converted);
	}
	else
	{
		aspect_ratio = { 0, 0, s32(m_swapchain_dims.width), s32(m_swapchain_dims.height) };
	}

	// Blit contents to screen..
	VkImage target_image = m_swapchain->get_image(m_current_frame->present_image);
	const auto present_layout = m_swapchain->get_optimal_present_layout();

	const VkImageSubresourceRange subresource_range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	VkImageLayout target_layout = present_layout;

	VkRenderPass single_target_pass = VK_NULL_HANDLE;
	vk::framebuffer_holder* direct_fbo = nullptr;
	rsx::simple_array<vk::viewable_image*> calibration_src;

	const bool has_overlay = (m_overlay_manager && m_overlay_manager->has_visible());
	const bool user_asked_for_screenshot = g_user_asked_for_screenshot.exchange(false);
	const bool user_is_recording = (g_recording_mode != recording_mode::stopped && m_frame->can_consume_frame());
	const bool need_media_capture = user_asked_for_screenshot || user_is_recording;

	const auto render_overlays = [&](vk::framebuffer_holder* fbo, const areau& area)
	{
		if (!has_overlay) return;

		// Lock to avoid modification during run-update chain
		auto ui_renderer = vk::get_overlay_pass<vk::ui_overlay_renderer>();
		std::lock_guard lock(*m_overlay_manager);

		const areau display_area = {0, 0, static_cast<u32>(m_swapchain_dims.width), static_cast<u32>(m_swapchain_dims.height)};
		for (const auto& view : m_overlay_manager->get_views())
		{
			const areau render_area = view->use_window_space ? display_area : area;
			ui_renderer->run(*m_current_command_buffer, render_area, fbo, single_target_pass, m_texture_upload_buffer_ring_info, *view.get());
		}
	};

	// vanillad1: SMAA (X467.4 p28): the upscaler is picked here, ahead of the screenshot copy (was after the clear below;
	// it records nothing), so that VANILLAD1_SMAA can replace the frame by its anti-aliased copy for everything after:
	// the F12 / recording copy, the calibration pass and the upscaler. SMAA's targets live in the upscaler's wrapper.
	const output_scaling_mode output_scaling = g_cfg.video.output_scaling.get();

	if (!m_upscaler || m_output_scaling != output_scaling)
	{
		m_output_scaling = output_scaling;

		if (m_output_scaling == output_scaling_mode::nearest)
		{
			m_upscaler = std::make_unique<vk::nearest_upscale_pass>();
		}
		else if (m_output_scaling == output_scaling_mode::fsr)
		{
			m_upscaler = std::make_unique<vk::fsr_upscale_pass>();
		}
		else
		{
			m_upscaler = std::make_unique<vk::bilinear_upscale_pass>();
		}

		if (vk::vd1_area_shrink_on()) // vanillad1: X515.3: 0 / unset = the upscaler alone, as before
		{
			m_upscaler = std::make_unique<vk::vd1_area_shrink_pass>(std::move(m_upscaler));
		}

		if (vk::vd1_smaa_level()) // vanillad1: SMAA (X467.4): 0 / unset = the upscaler alone, as before
		{
			m_upscaler = std::make_unique<vk::smaa_upscale_pass>(std::move(m_upscaler));
		}
	}

	// vanillad1: SMAA (X467.4 p28): VANILLAD1_SMAA=1 / 2: SMAA 1x on the frame at its own size, before the output scaling.
	// Not for 3D (two eyes); a frame SMAA can't take (not 8-bit RGBA, out of memory) goes out as it is.
	if (image_to_flip && !image_to_flip2 && !avconfig.stereo_enabled && vk::vd1_smaa_level())
	{
		if (auto smaa = dynamic_cast<vk::smaa_upscale_pass*>(m_upscaler.get()))
		{
			image_to_flip = smaa->antialias(*m_current_command_buffer, image_to_flip);
		}
	}

	// vanillad1: X515.3: VANILLAD1_AREA_SHRINK: a frame bigger than the output area is shrunk to exactly that area by an
	// area average, after SMAA and before the screenshot copy and the output pass (which then copy it 1:1). Not for 3D.
	if (image_to_flip && !image_to_flip2 && !avconfig.stereo_enabled && vk::vd1_area_shrink_on())
	{
		vk::upscaler* vd1_chain = m_upscaler.get();
		if (auto smaa = dynamic_cast<vk::smaa_upscale_pass*>(vd1_chain))
		{
			vd1_chain = smaa->inner();
		}

		const u32 out_w = static_cast<u32>(aspect_ratio.width());
		const u32 out_h = static_cast<u32>(aspect_ratio.height());
		auto area = dynamic_cast<vk::vd1_area_shrink_pass*>(vd1_chain);

		if (area && out_w && out_h && out_w <= buffer_width && out_h <= buffer_height && (out_w < buffer_width || out_h < buffer_height))
		{
			if (auto shrunk = area->shrink(*m_current_command_buffer, image_to_flip, buffer_width, buffer_height, out_w, out_h);
				shrunk != image_to_flip)
			{
				image_to_flip = shrunk;
				buffer_width = out_w;
				buffer_height = out_h;
			}
		}
	}

	// WARNING: We have to do this here. We cannot touch the acquired image on the CB and then do a hard sync on it before it is submitted to the presentation engine.
	// That introduces a WRITE_AFTER_PRESENT (from the previous present) when we later try to present on a different CB
	if (image_to_flip && need_media_capture)
	{
		const usz sshot_size = buffer_height * buffer_width * 4;

		vk::buffer sshot_vkbuf(*m_device, utils::align(sshot_size, 0x100000), m_device->get_memory_mapping().host_visible_coherent,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0, VMM_ALLOCATION_POOL_UNDEFINED);

		VkBufferImageCopy copy_info{};
		copy_info.bufferOffset = 0;
		copy_info.bufferRowLength = 0;
		copy_info.bufferImageHeight = 0;
		copy_info.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		copy_info.imageSubresource.baseArrayLayer = 0;
		copy_info.imageSubresource.layerCount = 1;
		copy_info.imageSubresource.mipLevel = 0;
		copy_info.imageOffset.x = 0;
		copy_info.imageOffset.y = 0;
		copy_info.imageOffset.z = 0;
		copy_info.imageExtent.width = buffer_width;
		copy_info.imageExtent.height = buffer_height;
		copy_info.imageExtent.depth = 1;

		vk::image* image_to_copy = image_to_flip;

		if (g_cfg.video.record_with_overlays && has_overlay)
		{
			const auto key = vk::get_renderpass_key(m_swapchain->get_surface_format());
			single_target_pass = vk::get_renderpass(*m_device, key);
			ensure(single_target_pass != VK_NULL_HANDLE);

			if (m_overlay_recording_img)
			{
				// Validate
				if (m_overlay_recording_img->format() != image_to_flip->format() ||
					m_overlay_recording_img->width() != image_to_flip->width() ||
					m_overlay_recording_img->height() != image_to_flip->height())
				{
					// Dispose correctly
					vk::remove_framebuffers_with_image(m_overlay_recording_img.get());
					vk::get_resource_manager()->dispose(m_overlay_recording_img);
				}
			}

			if (!m_overlay_recording_img)
			{
				m_overlay_recording_img = std::make_unique<vk::image>(*m_device, m_device->get_memory_mapping().device_local, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
					VK_IMAGE_TYPE_2D, image_to_flip->format(), image_to_flip->width(), image_to_flip->height(), 1, 1, 1, VK_SAMPLE_COUNT_1_BIT,
					VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
					0, VMM_ALLOCATION_POOL_SYSTEM);
			}

			m_overlay_recording_img->change_layout(*m_current_command_buffer, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
			image_to_flip->push_layout(*m_current_command_buffer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

			const areai rect = areai(0, 0, buffer_width, buffer_height);
			vk::copy_image(*m_current_command_buffer, image_to_flip, m_overlay_recording_img.get(), rect, rect);

			image_to_flip->pop_layout(*m_current_command_buffer);
			m_overlay_recording_img->change_layout(*m_current_command_buffer, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

			vk::framebuffer_holder* sshot_fbo = vk::get_framebuffer(*m_device, buffer_width, buffer_height, VK_FALSE, single_target_pass, { m_overlay_recording_img.get() });
			sshot_fbo->add_ref();
			render_overlays(sshot_fbo, areau(rect));
			sshot_fbo->release();

			image_to_copy = m_overlay_recording_img.get();
		}

		image_to_copy->push_layout(*m_current_command_buffer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		vk::copy_image_to_buffer(*m_current_command_buffer, image_to_copy, &sshot_vkbuf, copy_info);
		image_to_copy->pop_layout(*m_current_command_buffer);

		flush_command_queue(true);
		const auto src = sshot_vkbuf.map(0, sshot_size);
		std::vector<u8> sshot_frame(sshot_size);
		memcpy(sshot_frame.data(), src, sshot_size);
		sshot_vkbuf.unmap();

		const bool is_bgra = image_to_copy->format() == VK_FORMAT_B8G8R8A8_UNORM;

		if (user_asked_for_screenshot)
		{
			m_frame->take_screenshot(std::move(sshot_frame), buffer_width, buffer_height, is_bgra);
		}
		else
		{
			m_frame->present_frame(std::move(sshot_frame), buffer_width * 4, buffer_width, buffer_height, is_bgra);
		}
	}

	if (!image_to_flip || aspect_ratio.x1 || aspect_ratio.y1)
	{
		// Clear the window background to black
		target_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		VkClearColorValue clear_black {};

		vk::change_image_layout(*m_current_command_buffer, target_image, present_layout, target_layout, subresource_range);
		vkCmdClearColorImage(*m_current_command_buffer, target_image, target_layout, &clear_black, 1, &subresource_range);

		// Prevent WAW on transfer writes
		vk::insert_image_memory_barrier(
			*m_current_command_buffer,
			target_image,
			target_layout,
			target_layout,
			VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_TRANSFER_WRITE_BIT,
			VK_ACCESS_TRANSFER_WRITE_BIT,
			subresource_range
		);
	}

	if (image_to_flip)
	{
		const bool use_full_rgb_range_output = g_cfg.video.full_rgb_range_output.get();

		if (!use_full_rgb_range_output || !rsx::fcmp(avconfig.gamma, 1.f) || avconfig.stereo_enabled) [[unlikely]]
		{
			if (image_to_flip) calibration_src.push_back(image_to_flip);
			if (image_to_flip2) calibration_src.push_back(image_to_flip2);

			if (m_output_scaling == output_scaling_mode::fsr && !avconfig.stereo_enabled) // 3D will be implemented later
			{
				// Run upscaling pass before the rest of the output effects pipeline
				// This can be done with all upscalers but we already get bilinear upscaling for free if we just out the filters directly
				VkImageBlit request = {};
				request.srcSubresource = { image_to_flip->aspect(), 0, 0, 1 };
				request.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
				request.srcOffsets[0] = { 0, 0, 0 };
				request.srcOffsets[1] = { s32(buffer_width), s32(buffer_height), 1 };
				request.dstOffsets[0] = { 0, 0, 0 };
				request.dstOffsets[1] = { aspect_ratio.width(), aspect_ratio.height(), 1 };

				for (unsigned i = 0; i < calibration_src.size(); ++i)
				{
					const rsx::flags32_t mode = (i == 0) ? UPSCALE_LEFT_VIEW : UPSCALE_RIGHT_VIEW;
					calibration_src[i] = m_upscaler->scale_output(*m_current_command_buffer, image_to_flip, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, request, mode);
				}
			}

			vk::change_image_layout(*m_current_command_buffer, target_image, target_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, subresource_range);
			target_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

			const auto key = vk::get_renderpass_key(m_swapchain->get_surface_format());
			single_target_pass = vk::get_renderpass(*m_device, key);
			ensure(single_target_pass != VK_NULL_HANDLE);

			direct_fbo = vk::get_framebuffer(*m_device, m_swapchain_dims.width, m_swapchain_dims.height, VK_FALSE, single_target_pass, m_swapchain->get_surface_format(), target_image);
			direct_fbo->add_ref();

			vk::get_overlay_pass<vk::video_out_calibration_pass>()->run(
				*m_current_command_buffer, areau(aspect_ratio), direct_fbo, calibration_src,
				avconfig.gamma, !use_full_rgb_range_output, avconfig.stereo_enabled, single_target_pass);

			direct_fbo->release();
		}
		else
		{
			// Do raw transfer here as there is no image object associated with textures owned by the driver (TODO)
			VkImageBlit rgn = {};
			rgn.srcSubresource = { image_to_flip->aspect(), 0, 0, 1 };
			rgn.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
			rgn.srcOffsets[0] = { 0, 0, 0 };
			rgn.srcOffsets[1] = { s32(buffer_width), s32(buffer_height), 1 };
			rgn.dstOffsets[0] = { aspect_ratio.x1, aspect_ratio.y1, 0 };
			rgn.dstOffsets[1] = { aspect_ratio.x2, aspect_ratio.y2, 1 };

			if (target_layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
			{
				vk::change_image_layout(*m_current_command_buffer, target_image, target_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, subresource_range);
				target_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			}

			m_upscaler->scale_output(*m_current_command_buffer, image_to_flip, target_image, target_layout, rgn, UPSCALE_AND_COMMIT | UPSCALE_DEFAULT_VIEW);
		}
	}

	if (g_cfg.video.debug_overlay || has_overlay)
	{
		if (target_layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
		{
			// Change the image layout whilst setting up a dependency on waiting for the blit op to finish before we start writing
			VkImageMemoryBarrier barrier = {};
			barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
			barrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
			barrier.oldLayout = target_layout;
			barrier.image = target_image;
			barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
			barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
			barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.subresourceRange = subresource_range;
			vkCmdPipelineBarrier(*m_current_command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_DEPENDENCY_BY_REGION_BIT, 0, nullptr, 0, nullptr, 1, &barrier);

			target_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		}

		if (!direct_fbo)
		{
			const auto key = vk::get_renderpass_key(m_swapchain->get_surface_format());
			single_target_pass = vk::get_renderpass(*m_device, key);
			ensure(single_target_pass != VK_NULL_HANDLE);

			direct_fbo = vk::get_framebuffer(*m_device, m_swapchain_dims.width, m_swapchain_dims.height, VK_FALSE, single_target_pass, m_swapchain->get_surface_format(), target_image);
		}

		direct_fbo->add_ref();

		render_overlays(direct_fbo, areau(aspect_ratio));

		if (g_cfg.video.debug_overlay)
		{
			const auto num_dirty_textures = m_texture_cache.get_unreleased_textures_count();
			const auto texture_memory_size = m_texture_cache.get_texture_memory_in_use() / (1024 * 1024);
			const auto tmp_texture_memory_size = m_texture_cache.get_temporary_memory_in_use() / (1024 * 1024);
			const auto num_flushes = m_texture_cache.get_num_flush_requests();
			const auto num_mispredict = m_texture_cache.get_num_cache_mispredictions();
			const auto num_speculate = m_texture_cache.get_num_cache_speculative_writes();
			const auto num_misses = m_texture_cache.get_num_cache_misses();
			const auto num_unavoidable = m_texture_cache.get_num_unavoidable_hard_faults();
			const auto cache_miss_ratio = static_cast<u32>(ceil(m_texture_cache.get_cache_miss_ratio() * 100));
			const auto num_texture_upload = m_texture_cache.get_texture_upload_calls_this_frame();
			const auto num_texture_upload_miss = m_texture_cache.get_texture_upload_misses_this_frame();
			const auto texture_upload_miss_ratio = m_texture_cache.get_texture_upload_miss_percentage();
			const auto texture_copies_ellided = m_texture_cache.get_texture_copies_ellided_this_frame();
			const auto vertex_cache_hit_count = (info.stats.vertex_cache_request_count - info.stats.vertex_cache_miss_count);
			const auto vertex_cache_hit_ratio = info.stats.vertex_cache_request_count
				? (vertex_cache_hit_count * 100) / info.stats.vertex_cache_request_count
				: 0;
			const auto program_cache_lookups = info.stats.program_cache_lookups_total;
			const auto program_cache_ellided = info.stats.program_cache_lookups_ellided;
			const auto program_cache_ellision_rate = program_cache_lookups
				? (program_cache_ellided * 100) / program_cache_lookups
				: 0;

			rsx::overlays::set_debug_overlay_text(fmt::format(
				"Internal Resolution:      %s\n"
				"RSX Load:                 %3d%%\n"
				"draw calls: %17d\n"
				"submits: %20d\n"
				"draw call setup: %12dus\n"
				"vertex upload time: %9dus\n"
				"texture upload time: %8dus\n"
				"draw call execution: %8dus\n"
				"submit and flip: %12dus\n"
				"Unreleased textures: %8d\n"
				"Texture cache memory: %7dM\n"
				"Temporary texture memory: %3dM\n"
				"Flush requests: %13d  = %2d (%3d%%) hard faults, %2d unavoidable, %2d misprediction(s), %2d speculation(s)\n"
				"Texture uploads: %12u (%u from CPU - %02u%%, %u copies avoided)\n"
				"Vertex cache hits: %10u/%u (%u%%)\n"
				"Program cache lookup ellision: %u/%u (%u%%)\n"
				// vanillad1: RSX timers (P3)
				"vd1 frame %dus idle %dus fifo %dus methods %dus local %dus\n"
				"vd1 rtts %dus flush svc %dus drain %dus label submit %dus\n"
				"vd1 cache wait %dus sync %dus",
				info.stats.framebuffer_stats.to_string(resolution_scaling_config, !backend_config.supports_hw_msaa),
				get_load(), info.stats.draw_calls, info.stats.submit_count, info.stats.setup_time, info.stats.vertex_upload_time,
				info.stats.textures_upload_time, info.stats.draw_exec_time, info.stats.flip_time,
				num_dirty_textures, texture_memory_size, tmp_texture_memory_size,
				num_flushes, num_misses, cache_miss_ratio, num_unavoidable, num_mispredict, num_speculate,
				num_texture_upload, num_texture_upload_miss, texture_upload_miss_ratio, texture_copies_ellided,
				vertex_cache_hit_count, info.stats.vertex_cache_request_count, vertex_cache_hit_ratio,
				program_cache_ellided, program_cache_lookups, program_cache_ellision_rate,
				info.stats.vd1_frame, info.stats.vd1_idle, info.stats.vd1_fifo, info.stats.vd1_methods, info.stats.vd1_local,
				info.stats.vd1_rtts, info.stats.vd1_flushsvc, info.stats.vd1_drain, info.stats.vd1_lsubmit,
				info.stats.vd1_cachewait, info.stats.vd1_sync)
			);

			// vanillad1: RSX timers (P3): the same numbers in RPCS3.log, at most one line a second
			static u64 s_vd1_last_log = 0;
			if (const u64 vd1_now = get_system_time(); vd1_now - s_vd1_last_log >= 1'000'000)
			{
				s_vd1_last_log = vd1_now;
				const auto& s = info.stats;
				rsx_log.notice("vanillad1 frame: frame=%d idle=%d fifo=%d methods=%d local=%d rtts=%d flushsvc=%d drain=%d "
					"lsubmit=%d cachewait=%d sync=%d setup=%d vtx=%d tex=%d exec=%d flip=%d draws=%u submits=%u labels=%u lbatches=%u "
					"flushes=%u hard=%u unavoidable=%u mispredict=%u speculate=%u load=%u collapsed=%u inst=%u",
					s.vd1_frame, s.vd1_idle, s.vd1_fifo, s.vd1_methods, s.vd1_local, s.vd1_rtts, s.vd1_flushsvc, s.vd1_drain,
					s.vd1_lsubmit, s.vd1_cachewait, s.vd1_sync, s.setup_time, s.vertex_upload_time, s.textures_upload_time,
					s.draw_exec_time, s.flip_time, s.draw_calls, s.submit_count, s.vd1_labels, s.vd1_lbatches, // vanillad1: label batching (P9)
					num_flushes, num_misses, num_unavoidable, num_mispredict, num_speculate, get_load(),
					s.vd1_collapsed, s.vd1_inst); // vanillad1: flatten repeat draws (P8)
			}
		}

		direct_fbo->release();
	}

	if (target_layout != present_layout)
	{
		vk::change_image_layout(*m_current_command_buffer, target_image, target_layout, present_layout, subresource_range);
	}

	queue_swap_request();

	m_frame_stats.flip_time = m_profiler.duration();

	m_frame->flip(m_context);
	rsx::thread::flip(info);

	// Data sync
	const rsx::surface_scaling_config_t active_res_scaling_config =
	{
		.scale_percent = static_cast<u16>(g_cfg.video.resolution_scale_percent),
		.min_scalable_dimension = static_cast<u16>(g_cfg.video.min_scalable_dimension),
	};

	if (active_res_scaling_config != this->resolution_scaling_config)
	{
		// First, try to reclaim any memory since the res scale upgrade is so memory intensive
		if (const auto severity = vk::vmm_determine_memory_load_severity();
			severity > rsx::problem_severity::low && m_rtts.handle_memory_pressure(*m_current_command_buffer, severity))
		{
			flush_command_queue(true);
		}

		// Then apply the change
		m_rtts.sync_scaling_config(*m_current_command_buffer, active_res_scaling_config);
		this->resolution_scaling_config = active_res_scaling_config;

		// Finally reclaim any unused resources
		if (const auto severity = vk::vmm_determine_memory_load_severity();
			severity > rsx::problem_severity::low && m_rtts.handle_memory_pressure(*m_current_command_buffer, severity))
		{
			flush_command_queue(true);
		}
	}
}
