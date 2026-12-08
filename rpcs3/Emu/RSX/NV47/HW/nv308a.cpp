#include "stdafx.h"
#include "nv308a.h"
#include "nv0039.h" // vanillad1: G-buffer byte on the GPU (X300.7)

#include "Emu/RSX/RSXThread.h"
#include "Emu/RSX/Core/RSXReservationLock.hpp"
#include "Emu/vd1_live.h" // vanillad1 (X531): SP55
#include "Emu/Cell/timers.hpp" // vanillad1: X548.3 NV308A 10s
#include "util/sysinfo.hpp"
#include "util/tsc.hpp"
#include "Emu/RSX/vd1_split.h" // vanillad1: X548.3 S2.1: the sync points (vd1_s2::sync: one branch with SP80=0)

// vanillad1 (X531, SP55): an inline word has landed in main memory: SPUs asleep on a held job look again (SPUThread.cpp)
void vd1_jq_wake();

// vanillad1: X548.3 (the lead's item 7; METHODTIME showed NV308A_COLOR at 50-80 ms a second in fights, 188-220 at the
// empty Dock 13, ~60-70 us a call): where a call's time goes, with SP59 on (METHODTIME's switch). Every call timed in
// parts: our lighting ready hook, our sdsm label hook, the reservation lock, the copy, the fragment-program invalidate,
// our SPU wake; the rest is stock's own setup. One line every 10 s: "vanillad1: NV308A 10s".
namespace
{
	struct vd1_c308a_t
	{
		u64 calls = 0, words = 0, singles = 0, light = 0, sdsm = 0, other_fmt = 0;
		u64 t_all = 0, t_light = 0, t_sdsm = 0, t_lock = 0, t_copy = 0, t_inval = 0, t_wake = 0, t_max = 0;
		u64 faults = 0, t_fault = 0; // the lead's split: access-violation faults taken inside the copy (the handler's time)
		u64 last_us = 0;
	};
	vd1_c308a_t s_vd1_c308a;
}

namespace rsx::nv308a
{
	// vanillad1: X548.3: set around color::impl's copy while SP59 is on; RSXThread.cpp's access-violation handler reports
	// a fault taken there (a write into a page the texture cache protects) with the handler's time
	thread_local bool vd1_in_copy = false;

	void vd1_fault(u64 tsc)
	{
		s_vd1_c308a.faults++;
		s_vd1_c308a.t_fault += tsc;
	}
}

namespace
{

	void vd1_c308a_log()
	{
		auto& c = s_vd1_c308a;
		const u64 now = get_system_time();
		if (!c.last_us) { c.last_us = now; return; }
		if (now - c.last_us < 10'000'000) return;
		const f64 secs = static_cast<f64>(now - c.last_us) / 1e6;
		const f64 ms_per_tick = 1000. / static_cast<f64>(utils::get_tsc_freq());
		const auto ms = [&](u64 t) { return static_cast<f64>(t) * ms_per_tick / secs; };
		rsx_log.notice("vanillad1: NV308A 10s: SP59=%u calls %llu (%.0f a second), words %llu, single words %llu (lighting ready %llu, sdsm label %llu), "
			"other formats %llu; ms a second: all %.2f = our lighting hook %.2f + our sdsm hook %.2f + reservation lock %.2f + copy %.2f "
			"(of it faults inside the copy %llu, their handler %.2f; the OS trap stays in the copy) + fragment-program invalidate %.2f + "
			"our SPU wake %.2f + the rest %.2f; worst call %.1f us",
			vd1::live(vd1::lf::SP59), c.calls, static_cast<f64>(c.calls) / secs, c.words, c.singles, c.light, c.sdsm, c.other_fmt,
			ms(c.t_all), ms(c.t_light), ms(c.t_sdsm), ms(c.t_lock), ms(c.t_copy), c.faults, ms(c.t_fault), ms(c.t_inval), ms(c.t_wake),
			ms(c.t_all) - ms(c.t_light) - ms(c.t_sdsm) - ms(c.t_lock) - ms(c.t_copy) - ms(c.t_inval) - ms(c.t_wake),
			static_cast<f64>(c.t_max) * ms_per_tick * 1000.);
		c = {};
		c.last_us = now;
	}

	// The whole call: started at the top of impl, ended by the guard on every return
	struct vd1_c308a_call
	{
		bool on;
		u64 t0;
		explicit vd1_c308a_call(bool o) : on(o), t0(o ? utils::get_tsc() : 0) {}
		~vd1_c308a_call()
		{
			if (!on) return;
			auto& c = s_vd1_c308a;
			const u64 d = utils::get_tsc() - t0;
			c.calls++;
			c.t_all += d;
			c.t_max = std::max(c.t_max, d);
			vd1_c308a_log();
		}
	};
}

#include "context_accessors.define.h"

namespace rsx
{
	namespace nv308a
	{
		// vanillad1: X548.3 T1 (vd1_events.h): color::impl split in two, its code unchanged and in its order. The front (A): the
		// FIFO words, the destination's registers and address, recovery. The back (B): our lighting and sdsm hooks, the copy,
		// the SPU wake, the fragment-program invalidate. impl runs both (modes 0 and 1: words = the FIFO's own words); mode 2's
		// handler posts the front's result with the words copied after it, and the executor runs the back
		// (vd1_ev::exec_inline_308a). t1: stock's strict-mode sync becomes the back's (a flag), or an event before a recovery.
		static bool vd1_color_front(context* ctx, u32 reg, bool vd1_t, bool t1, vd1_ev::inline_308a_t& p, std::span<const u32>& fifo_span)
		{
			const u32 out_x_max = REGS(ctx)->nv308a_size_out_x();
			const u32 index = reg - NV308A_COLOR;

			if (index >= out_x_max)
			{
				// Skip
				return false;
			}

			// Get position of the current command arg
			[[maybe_unused]] const u32 src_offset = RSX(ctx)->fifo_ctrl->get_pos();

			// FIFO args count including this one
			const u32 fifo_args_cnt = RSX(ctx)->fifo_ctrl->get_remaining_args_count() + 1;

			// The range of methods this function resposible to
			const u32 method_range = std::min<u32>(0x700 - index, out_x_max - index);

			// Get limit imposed by FIFO PUT (if put is behind get it will result in a number ignored by min)
			const u32 fifo_read_limit = static_cast<u32>(((RSX(ctx)->ctrl->put & ~3ull) - (RSX(ctx)->fifo_ctrl->get_pos())) / 4);

			u32 count = std::min<u32>({ fifo_args_cnt, fifo_read_limit, method_range });

			if (!count)
			{
				rsx_log.error("nv308a::color - No data to read/write.");
				RSX(ctx)->fifo_ctrl->skip_methods(fifo_args_cnt - 1);
				return false;
			}

			const u32 dst_dma = REGS(ctx)->blit_engine_output_location_nv3062();
			const u32 dst_offset = REGS(ctx)->blit_engine_output_offset_nv3062();
			const u32 out_pitch = REGS(ctx)->blit_engine_output_pitch_nv3062();

			const u32 x = REGS(ctx)->nv308a_x() + index;
			const u32 y = REGS(ctx)->nv308a_y();

			fifo_span = RSX(ctx)->fifo_ctrl->get_current_arg_ptr(count);

			if (fifo_span.size() < count)
			{
				count = ::size32(fifo_span);
			}

			// Skip "handled methods"
			RSX(ctx)->fifo_ctrl->skip_methods(count - 1);
			if (vd1_t) { s_vd1_c308a.words += count; s_vd1_c308a.singles += count == 1; } // vanillad1: X548.3

			// 308A::COLOR can be used to create custom sync primitives.
			// Hide this behind strict mode due to the potential performance implications.
			bool strict_sync = false;
			if (count == 1 && g_cfg.video.strict_rendering_mode && !g_cfg.video.relaxed_zcull_sync)
			{
				if (t1)
				{
					strict_sync = true; // vanillad1: X548.3 T1: B syncs first (nothing between: the address is a translation)
				}
				else
				{
					RSX(ctx)->sync();
				}
			}

			u32 dst_address = 0;
			switch (*REGS(ctx)->blit_engine_nv3062_color_format())
			{
			case blit_engine::transfer_destination_format::a8r8g8b8:
			case blit_engine::transfer_destination_format::y32:
			{
				// Bit cast - optimize to mem copy

				const u32 data_length = count * 4;

				dst_address = get_address(dst_offset + (x * 4) + (out_pitch * y), dst_dma, data_length);

				if (!dst_address)
				{
					if (strict_sync) vd1_s2::post(vd1_ticket::event::sync, vd1_ev::sync_t{ 0 }); // vanillad1: X548.3 T1: stock synced first
					RSX(ctx)->recover_fifo();
					return false;
				}

				p.format = 0;
				break;
			}
			case blit_engine::transfer_destination_format::r5g6b5:
			{
				if (vd1_t) s_vd1_c308a.other_fmt++; // vanillad1: X548.3 NV308A 10s (timed in "the rest")
				const auto data_length = count * 2;

				dst_address = get_address(dst_offset + (x * 2) + (y * out_pitch), dst_dma, data_length);

				if (!dst_address)
				{
					if (strict_sync) vd1_s2::post(vd1_ticket::event::sync, vd1_ev::sync_t{ 0 }); // vanillad1: X548.3 T1: stock synced first
					RSX(ctx)->recover_fifo();
					return false;
				}

				p.format = 1;
				break;
			}
			default:
			{
				fmt::throw_exception("Unreachable");
			}
			}

			p.dst_address = dst_address;
			p.dst_dma = dst_dma;
			p.dst_offset = dst_offset;
			p.count = count;
			p.flags = ((RSX(ctx)->fifo_ctrl->last_cmd() & RSX_METHOD_NON_INCREMENT_CMD_MASK) ? vd1_ev::inline_non_inc : 0u) |
				(strict_sync ? vd1_ev::inline_strict_sync : 0u) | (vd1_t ? vd1_ev::inline_timed : 0u);
			return true;
		}

		// vanillad1: X548.3 T2 (e) the I-cut's check (B, mode 3; re/notes/X548.3/icut_builder.md): the hooks are about to run on a
		// word A posted without its stop. The backend's rule read now (the hooks' own moment and reads) and B's held NV0039 copy
		// must lie inside the ranges A registered; anything else is counted (STREAM: "B's hooks outside A's ranges", must be 0)
		// and the first three named: A may have read there early (EARLYREAD's records say whether it did)
		static void vd1_icut_miss(u32 ea, u64 lo, u64 hi)
		{
			auto& sc = vd1_stream::g_ctr;
			if (sc.icut_miss < 3)
			{
				sc.icut_miss_ea[sc.icut_miss] = ea;
				sc.icut_miss_lo[sc.icut_miss] = lo;
				sc.icut_miss_hi[sc.icut_miss] = hi;
			}
			sc.icut_miss++;
		}

		// false: a miss was counted
		static bool vd1_icut_check(context* ctx, const vd1_ev::inline_308a_t& p, u32 word)
		{
			auto& sc = vd1_stream::g_ctr;
			sc.icut_checked++;

			const auto inside = [](u64 lo, u64 hi, bool has, u32 a_lo, u32 a_last) { return has && lo >= a_lo && hi - 1 <= a_last; };
			thread::vd1_hook_writes_t w{};
			bool ok = RSX(ctx)->vd1_hook_writes(p.dst_address, word, w); // false: sdsm's label now, which A took for another word
			u64 out_lo = 0, out_hi = 0;
			if (ok && w.lo < w.hi && !inside(w.lo, w.hi, (p.flags & vd1_ev::inline_hook_range) != 0, p.hook_lo, p.hook_last))
			{
				ok = false;
				out_lo = w.lo;
				out_hi = w.hi;
			}
			if (ok && w.held)
			{
				// nv0039.cpp holds a copy only with positive pitches (vd1_buffer_notify_back); its rows as vd1_at::start takes them
				const auto& h = RSX(ctx)->m_vd1_nv0039_held;
				if (h.state == vd1_nv0039_args::held && h.out_pitch > 0 && h.line_count)
				{
					const u64 lo = h.dst, hi = u64{h.dst} + u64(h.out_pitch) * (h.line_count - 1) + u64{h.line_length} * h.out_format;
					if (hi > lo && !inside(lo, hi, (p.flags & vd1_ev::inline_hook_held) != 0, p.held_lo, p.held_last))
					{
						ok = false;
						out_lo = lo;
						out_hi = hi;
					}
				}
			}

			if (!ok)
			{
				vd1_icut_miss(p.dst_address, out_lo, out_hi);
			}
			return ok;
		}

		// vanillad1: X548.3 T2 review I2: the hooks' real writes (RSXThread.h vd1_hook_cut_t): armed with A's ranges before the
		// hooks, booked after them (a write outside counts as a miss unless the check above counted this word already)
		static void vd1_icut_arm(const vd1_ev::inline_308a_t& p)
		{
			auto& c = thread::tl_vd1_hook_cut();
			c = {};
			c.on = true;
			if (p.flags & vd1_ev::inline_hook_range)
			{
				c.lo[0] = p.hook_lo;
				c.hi[0] = u64{p.hook_last} + 1;
			}
			if (p.flags & vd1_ev::inline_hook_held)
			{
				c.lo[1] = p.held_lo;
				c.hi[1] = u64{p.held_last} + 1;
			}
		}

		static void vd1_icut_book(const vd1_ev::inline_308a_t& p, bool counted)
		{
			auto& c = thread::tl_vd1_hook_cut();
			c.on = false;
			vd1_stream::g_ctr.icut_writes += c.writes;
			if (c.outside && !counted)
			{
				vd1_icut_miss(p.dst_address, c.out_lo, c.out_hi);
			}
		}

		static void vd1_color_back(context* ctx, const vd1_ev::inline_308a_t& p, const u32* words)
		{
			const bool vd1_t = (p.flags & vd1_ev::inline_timed) != 0; // vanillad1: X548.3 NV308A 10s (SP59 at the handler)
			auto vd1_mark = [&](u64& acc, u64 t0) { if (vd1_t) acc += utils::get_tsc() - t0; };

			const u32 count = p.count;
			const u32 dst_dma = p.dst_dma;
			const u32 dst_offset = p.dst_offset;
			const u32 dst_address = p.dst_address;

			if (p.flags & vd1_ev::inline_strict_sync)
			{
				RSX(ctx)->sync(); // mode 2 only: the front synced inline in modes 0 and 1
			}

			if (p.format == 0) // a8r8g8b8 / y32
			{
				const u32 data_length = count * 4;

				const bool vd1_cut = (p.flags & vd1_ev::inline_hook_cut) != 0; // vanillad1: X548.3 T2 (e): only A sets it (mode 3, lazy, one word)
				bool vd1_cut_counted = false;
				if (vd1_cut) [[unlikely]]
				{
					vd1_cut_counted = !vd1_icut_check(ctx, p, words[0]);
					vd1_icut_arm(p); // vanillad1: X548.3 T2 review I2
				}

				// vanillad1: GPU lighting (X300.2): Destiny's "G-buffer ready" word (one inline word 0x60606060 into main
				// memory): the backend may light the frame on the GPU and retire the SPU job before the word lands
				if (count == 1 && words[0] == 0x60606060u) // the backend checks the address (a slot's ready word)
				{
					const u64 vd1_t0 = vd1_t ? utils::get_tsc() : 0; // vanillad1: X548.3 NV308A 10s
					RSX(ctx)->vd1_gpu_light_ready(dst_address);
					nv0039::vd1_release_held(RSX(ctx)); // vanillad1: G-buffer byte on the GPU (X300.7): not taken: the copy runs before the word lands
					vd1_mark(s_vd1_c308a.t_light, vd1_t0);
					if (vd1_t) s_vd1_c308a.light++;
				}
				// vanillad1: sdsm on the GPU (X301.2): sdsm's start label is one inline word (the frame's sequence) into its sync
				// word; the backend checks the address and may run the job on the GPU and retire the SPU instances before it lands
				else if (count == 1 && RSX(ctx)->m_vd1_sdsm_on)
				{
					const u64 vd1_t0 = vd1_t ? utils::get_tsc() : 0; // vanillad1: X548.3 NV308A 10s
					RSX(ctx)->vd1_sdsm_label(dst_address, *reinterpret_cast<const be_t<u32>*>(words));
					vd1_mark(s_vd1_c308a.t_sdsm, vd1_t0);
					if (vd1_t) s_vd1_c308a.sdsm++;
				}

				if (vd1_cut) [[unlikely]]
				{
					vd1_icut_book(p, vd1_cut_counted); // vanillad1: X548.3 T2 review I2: the hooks are done (the copy below is the word's own)
				}

				const auto dst = vm::_ptr<u8>(dst_address);
				const auto src = reinterpret_cast<const u8*>(words);

				const u64 vd1_tl = vd1_t ? utils::get_tsc() : 0; // vanillad1: X548.3 NV308A 10s
				rsx::reservation_lock<true> rsx_lock(dst_address, data_length);
				vd1_mark(s_vd1_c308a.t_lock, vd1_tl);

				if (p.flags & vd1_ev::inline_non_inc) [[unlikely]] // stock: fifo_ctrl->last_cmd() & RSX_METHOD_NON_INCREMENT_CMD_MASK
				{
					// Move last 32 bits
					reinterpret_cast<u32*>(dst)[0] = reinterpret_cast<const u32*>(src)[count - 1];
					RSX(ctx)->invalidate_fragment_program(dst_dma, dst_offset, 4);
					return;
				}

				const u64 vd1_tc = vd1_t ? utils::get_tsc() : 0; // vanillad1: X548.3 NV308A 10s
				if (dst_dma & CELL_GCM_LOCATION_MAIN)
				{
					// May overlap
					if (vd1_t) vd1_in_copy = true; // vanillad1: X548.3
					std::memmove(dst, src, data_length);
					vd1_in_copy = false;
					vd1_mark(s_vd1_c308a.t_copy, vd1_tc);

					// vanillad1 (X531, SP55): the lighting ready word and sdsm's label are such single words: the SPU jobs
					// that wait for them are held on the host, and the SPUs asleep there look again now that it has landed
					if (count == 1 && vd1::live(vd1::lf::SP55)) [[unlikely]]
					{
						const u64 vd1_tw = vd1_t ? utils::get_tsc() : 0;
						vd1_jq_wake();
						vd1_mark(s_vd1_c308a.t_wake, vd1_tw);
					}
				}
				else
				{
					// Never overlaps
					if (vd1_t) vd1_in_copy = true; // vanillad1: X548.3
					std::memcpy(dst, src, data_length);
					vd1_in_copy = false;
					vd1_mark(s_vd1_c308a.t_copy, vd1_tc);
				}

				const u64 vd1_ti = vd1_t ? utils::get_tsc() : 0; // vanillad1: X548.3 NV308A 10s
				RSX(ctx)->invalidate_fragment_program(dst_dma, dst_offset, count * 4);
				vd1_mark(s_vd1_c308a.t_inval, vd1_ti);
			}
			else // r5g6b5
			{
				const auto data_length = count * 2;

				const auto dst = vm::_ptr<u16>(dst_address);
				const auto src = utils::bless<const be_t<u32>>(words);

				rsx::reservation_lock<true> rsx_lock(dst_address, data_length);

				auto convert = [](u32 input) -> u16
				{
					// Input is considered to be ARGB8
					u32 r = (input >> 16) & 0xFF;
					u32 g = (input >> 8) & 0xFF;
					u32 b = input & 0xFF;

					r = (r * 32) / 255;
					g = (g * 64) / 255;
					b = (b * 32) / 255;
					return static_cast<u16>((r << 11) | (g << 5) | b);
				};

				if (p.flags & vd1_ev::inline_non_inc) [[unlikely]] // stock: fifo_ctrl->last_cmd() & RSX_METHOD_NON_INCREMENT_CMD_MASK
				{
					// Move last 16 bits
					dst[0] = convert(src[count - 1]);
					RSX(ctx)->invalidate_fragment_program(dst_dma, dst_offset, 2);
					return;
				}

				for (u32 i = 0; i < count; i++)
				{
					dst[i] = convert(src[i]);
				}

				RSX(ctx)->invalidate_fragment_program(dst_dma, dst_offset, count * 2);
			}
		}

		void color::impl(context* ctx, u32 reg, u32)
		{
			vd1_s2::sync(vd1_ticket::event::inline_308a); // vanillad1: X548.3 S2.1: a sync point (our lighting / sdsm hooks and the copy are B's)
			const bool vd1_t = vd1::live(vd1::lf::SP59) != 0; // vanillad1: X548.3 NV308A 10s
			vd1_c308a_call vd1_call(vd1_t);

			// vanillad1: X548.3 T1: the front, then the back with the FIFO's own words
			vd1_ev::inline_308a_t p{};
			std::span<const u32> fifo_span;
			if (!vd1_color_front(ctx, reg, vd1_t, false, p, fifo_span))
			{
				return;
			}

			vd1_color_back(ctx, p, fifo_span.data());
		}

		// vanillad1: X548.3 T1 (SP80=2, vd1_events.h): mode 2's handler, bound by vd1_ev::bind_t1 in place of color::impl: the
		// front, then the event with the words copied behind it (B: vd1_ev::exec_inline_308a, the back)
		namespace vd1_t1
		{
			void color(context* ctx, u32 reg, u32)
			{
				const bool vd1_t = vd1::live(vd1::lf::SP59) != 0; // vanillad1: X548.3 NV308A 10s (the call timed as in stock, the event in it)
				vd1_c308a_call vd1_call(vd1_t);

				vd1_ev::inline_308a_t p{};
				std::span<const u32> fifo_span;
				if (!vd1_color_front(ctx, reg, vd1_t, true, p, fifo_span))
				{
					return;
				}

				ensure(p.count <= vd1_ev::inline_308a_max_words); // vanillad1: X548.3 T2 cut: the payload's bound (vd1_ev::max_payload_words)

				// vanillad1: X548.3 T2 (e) the I-cut (mode 3, lazy; vd1_athread.h icut_plan; re/notes/X548.3/icut_builder.md step 1):
				// a hooked word (vd1_color_back's test: one 32-bit word, the lighting word 0x60606060 or any word with sdsm's GPU
				// path on) whose hooks' writes the backend names now (rsx::thread::vd1_hook_writes: the lighting word's tile counter
				// and the held NV0039 copy; nothing for a word that is not sdsm's label) goes lazy like any other word: the ranges
				// ride the event (B checks them at the hooks' moment) and become pending entries 'G' after the post. sdsm's label
				// (its write-backs are B's to decide) keeps the stop at once. Planned before the post: the event carries the plan.
				const bool vd1_t2 = vd1_ev::t2();
				const bool hooked = vd1_t2 && p.format == 0 && p.count == 1 && (fifo_span[0] == 0x60606060u || RSX(ctx)->m_vd1_sdsm_on);
				vd1_at::icut_t plan{};
				const bool cut = vd1_t2 && hooked && vd1_at::g_lz_on && vd1_at::icut_plan(RSX(ctx), p.dst_address, fifo_span[0], plan);
				if (cut) [[unlikely]]
				{
					p.flags |= vd1_ev::inline_hook_cut;
					if (plan.lo < plan.hi)
					{
						p.flags |= vd1_ev::inline_hook_range;
						p.hook_lo = static_cast<u32>(plan.lo);
						p.hook_last = static_cast<u32>(plan.hi - 1);
					}
					if (plan.held_lo < plan.held_hi)
					{
						p.flags |= vd1_ev::inline_hook_held;
						p.held_lo = static_cast<u32>(plan.held_lo);
						p.held_last = static_cast<u32>(plan.held_hi - 1);
					}
				}

				vd1_s2::post(vd1_ticket::event::inline_308a, p, fifo_span.data(), p.count);

				// vanillad1: X548.3 T2 (mode 3): B writes the words into guest memory A could read next (the SPU jobs' start words,
				// command memory): A's stop at each, the conservative form (s2_plan.md decision 5)
				// vanillad1: X548.3 T2 lazy (vd1_athread.h): with VD1_LAZY on (the default) the words' range goes on A's pending
				// list, unless vd1_color_back's hooks may run with writes nobody can name before they do (above: sdsm's label, or
				// VD1_ICUT=0): the stop at once
				if (vd1_t2) [[unlikely]]
				{
					if (!vd1_at::g_lz_on)
					{
						vd1_at::fence('I', false);
					}
					else if (hooked && !cut)
					{
						vd1_at::lz_fence_now('I');
					}
					else
					{
						vd1_at::lz_add('I', p.dst_address, u64{p.dst_address} + u64{p.count} * (p.format == 0 ? 4u : 2u));
						if (cut)
						{
							vd1_at::icut_post(plan);
						}
					}
				}
			}
		}
	}

	void vd1_ev::exec_inline_308a(context* ctx, const inline_308a_t& p, const u32* words)
	{
		nv308a::vd1_color_back(ctx, p, words);
	}
}
