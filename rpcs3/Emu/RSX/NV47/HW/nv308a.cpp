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
#include "Emu/RSX/vd1_build.h" // vanillad1: X548.3 V1: VD1_NOINSTR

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
		void color::impl(context* ctx, u32 reg, u32)
		{
			vd1_s2::sync(vd1_ticket::event::inline_308a); // vanillad1: X548.3 S2.1: a sync point (our lighting / sdsm hooks and the copy are B's)
			// vanillad1: X548.3 NV308A 10s; V1: VD1_NOINSTR makes it the constant false (no live read; every timer below folds away)
			const bool vd1_t = !VD1_NOINSTR && vd1::live(vd1::lf::SP59) != 0;
			vd1_c308a_call vd1_call(vd1_t);
			auto vd1_mark = [&](u64& acc, u64 t0) { if (vd1_t) acc += utils::get_tsc() - t0; };

			const u32 out_x_max = REGS(ctx)->nv308a_size_out_x();
			const u32 index = reg - NV308A_COLOR;

			if (index >= out_x_max)
			{
				// Skip
				return;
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
				return;
			}

			const u32 dst_dma = REGS(ctx)->blit_engine_output_location_nv3062();
			const u32 dst_offset = REGS(ctx)->blit_engine_output_offset_nv3062();
			const u32 out_pitch = REGS(ctx)->blit_engine_output_pitch_nv3062();

			const u32 x = REGS(ctx)->nv308a_x() + index;
			const u32 y = REGS(ctx)->nv308a_y();

			const auto fifo_span = RSX(ctx)->fifo_ctrl->get_current_arg_ptr(count);

			if (fifo_span.size() < count)
			{
				count = ::size32(fifo_span);
			}

			// Skip "handled methods"
			RSX(ctx)->fifo_ctrl->skip_methods(count - 1);
			if (vd1_t) { s_vd1_c308a.words += count; s_vd1_c308a.singles += count == 1; } // vanillad1: X548.3

			// 308A::COLOR can be used to create custom sync primitives.
			// Hide this behind strict mode due to the potential performance implications.
			if (count == 1 && g_cfg.video.strict_rendering_mode && !g_cfg.video.relaxed_zcull_sync)
			{
				RSX(ctx)->sync();
			}

			switch (*REGS(ctx)->blit_engine_nv3062_color_format())
			{
			case blit_engine::transfer_destination_format::a8r8g8b8:
			case blit_engine::transfer_destination_format::y32:
			{
				// Bit cast - optimize to mem copy

				const u32 data_length = count * 4;

				const auto dst_address = get_address(dst_offset + (x * 4) + (out_pitch * y), dst_dma, data_length);

				if (!dst_address)
				{
					RSX(ctx)->recover_fifo();
					return;
				}

				// vanillad1: GPU lighting (X300.2): Destiny's "G-buffer ready" word (one inline word 0x60606060 into main
				// memory): the backend may light the frame on the GPU and retire the SPU job before the word lands
				if (count == 1 && fifo_span[0] == 0x60606060u) // the backend checks the address (a slot's ready word)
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
					RSX(ctx)->vd1_sdsm_label(dst_address, *reinterpret_cast<const be_t<u32>*>(fifo_span.data()));
					vd1_mark(s_vd1_c308a.t_sdsm, vd1_t0);
					if (vd1_t) s_vd1_c308a.sdsm++;
				}

				const auto dst = vm::_ptr<u8>(dst_address);
				const auto src = reinterpret_cast<const u8*>(fifo_span.data());

				const u64 vd1_tl = vd1_t ? utils::get_tsc() : 0; // vanillad1: X548.3 NV308A 10s
				rsx::reservation_lock<true> rsx_lock(dst_address, data_length);
				vd1_mark(s_vd1_c308a.t_lock, vd1_tl);

				if (RSX(ctx)->fifo_ctrl->last_cmd() & RSX_METHOD_NON_INCREMENT_CMD_MASK) [[unlikely]]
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
#if !VD1_NOINSTR // vanillad1: X548.3 V1: NV308A 10s compiled out
					vd1_in_copy = false;
#endif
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
#if !VD1_NOINSTR // vanillad1: X548.3 V1: NV308A 10s compiled out
					vd1_in_copy = false;
#endif
					vd1_mark(s_vd1_c308a.t_copy, vd1_tc);
				}

				const u64 vd1_ti = vd1_t ? utils::get_tsc() : 0; // vanillad1: X548.3 NV308A 10s
				RSX(ctx)->invalidate_fragment_program(dst_dma, dst_offset, count * 4);
				vd1_mark(s_vd1_c308a.t_inval, vd1_ti);
				break;
			}
			case blit_engine::transfer_destination_format::r5g6b5:
			{
				if (vd1_t) s_vd1_c308a.other_fmt++; // vanillad1: X548.3 NV308A 10s (timed in "the rest")
				const auto data_length = count * 2;

				const auto dst_address = get_address(dst_offset + (x * 2) + (y * out_pitch), dst_dma, data_length);
				const auto dst = vm::_ptr<u16>(dst_address);
				const auto src = utils::bless<const be_t<u32>>(fifo_span.data());

				if (!dst_address)
				{
					RSX(ctx)->recover_fifo();
					return;
				}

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

				if (RSX(ctx)->fifo_ctrl->last_cmd() & RSX_METHOD_NON_INCREMENT_CMD_MASK) [[unlikely]]
				{
					// Move last 16 bits
					dst[0] = convert(src[count - 1]);
					RSX(ctx)->invalidate_fragment_program(dst_dma, dst_offset, 2);
					break;
				}

				for (u32 i = 0; i < count; i++)
				{
					dst[i] = convert(src[i]);
				}

				RSX(ctx)->invalidate_fragment_program(dst_dma, dst_offset, count * 2);
				break;
			}
			default:
			{
				fmt::throw_exception("Unreachable");
			}
			}
		}
	}
}
