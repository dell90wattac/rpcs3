#pragma once

// vanillad1: X548.3 S1 (docs/plans/windows_frame/split.md; re/notes/X548.3/q1_net_change.md): the draw ticket's first part,
// on one thread. The command side marks every part of the register state it writes; at each back-half event (a draw's
// begin and end, a flip) the marks are the event's NET CHANGE: the words, constant slots, program words and vertex
// attributes written since the last event. Live switches (both 0 = no work but one branch a FIFO run):
//   SP66 (check): 1 = the marks applied to a shadow copy at every event, the whole state compared once a frame (the
//        flip); 2 = compared at every event too. A difference = a write the marks missed (logged, the shadow resynced).
//   SP67 (count): the ticket's size and makeup, barriers replayed by type, words inside begin/end.
//   One line every 10 s: "vanillad1: TICKET 10s".
// RSX thread only. Inline mode keeps today's behaviour: nothing here changes the state.

#include "Emu/RSX/rsx_methods.h"
#include "Emu/Cell/timers.hpp"
#include "Emu/vd1_live.h"
#include "util/logs.hpp"
#include "util/types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>

namespace rsx::vd1_ticket
{
	inline constexpr u32 reg_count = 0x10000 / 4;

	struct marks_t
	{
		std::array<u64, reg_count / 64> words{};
		std::array<u64, 512 / 64> slots{};
		u32 prog_lo = umax, prog_hi = 0; // transform_program words [lo, hi)
		u32 vinfo = 0;                   // register_vertex_info attributes
		bool full = false;               // reset / init / load: the whole state
	};

	struct counters_t
	{
		u64 events = 0, ev_begin = 0, ev_end = 0, ev_flip = 0;
		u64 words = 0, slots = 0, progw = 0, vinfo = 0, bytes = 0, bytes_max = 0, full = 0;
		u64 barriers[8]{};   // replayed by type (rsx::command_barrier_type, vd1's index barrier last)
		u64 inside_words = 0; // register words written inside begin/end that are not the draw's own
		u64 compares = 0, diff_events = 0, diff_words = 0;
		u32 first_diff[4]{};
		u32 first_diff_n = 0;
		u64 t_last = 0;
	};

	struct shadow_t
	{
		std::array<u32, reg_count> registers{};
		std::array<u32, max_vertex_program_instructions * 4> transform_program{};
		std::array<u32[4], 512> transform_constants{};
		std::array<register_vertex_data_info, 16> register_vertex_info{};
		bool valid = false;
	};

	inline marks_t g_marks;
	inline counters_t g_ctr;
	inline shadow_t g_shadow;
	inline u32 g_on = 0; // SP66 | SP67, read once a FIFO run (RSXFIFO.cpp), so the hot mark is one branch

	inline u32 check_mode() { return vd1::live(vd1::lf::SP66); }
	inline u32 count_mode() { return vd1::live(vd1::lf::SP67); }
	inline bool on_now() { return (check_mode() | count_mode()) != 0; }

	inline void mark_word(u32 reg)
	{
		g_marks.words[(reg >> 6) & (reg_count / 64 - 1)] |= 1ull << (reg & 63);
	}

	inline void mark_slots(u32 first, u32 count)
	{
		for (u32 s = first, e = std::min<u32>(first + count, 512); s < e; ++s)
		{
			g_marks.slots[s >> 6] |= 1ull << (s & 63);
		}
	}

	inline void mark_prog(u32 lo, u32 hi)
	{
		g_marks.prog_lo = std::min(g_marks.prog_lo, lo);
		g_marks.prog_hi = std::max(g_marks.prog_hi, std::min<u32>(hi, max_vertex_program_instructions * 4));
	}

	inline void mark_vinfo(u32 attrib) { g_marks.vinfo |= 1u << (attrib & 15); }
	inline void mark_full() { g_marks.full = true; }

	inline void resync(const rsx_state& live)
	{
		g_shadow.registers = live.registers;
		g_shadow.transform_program = live.transform_program;
		g_shadow.transform_constants = live.transform_constants;
		g_shadow.register_vertex_info = live.register_vertex_info;
		g_shadow.valid = true;
	}

	// The whole state against the shadow: the words that differ (registers) or 1 for any other part
	inline u64 compare(const rsx_state& live)
	{
		u64 n = 0;
		if (std::memcmp(g_shadow.registers.data(), live.registers.data(), sizeof(u32) * reg_count) != 0)
		{
			for (u32 r = 0; r < reg_count; ++r)
			{
				if (g_shadow.registers[r] != live.registers[r])
				{
					if (g_ctr.first_diff_n < 4) g_ctr.first_diff[g_ctr.first_diff_n++] = r;
					n++;
				}
			}
		}
		if (std::memcmp(g_shadow.transform_constants.data(), live.transform_constants.data(), sizeof(g_shadow.transform_constants)) != 0)
		{
			if (g_ctr.first_diff_n < 4) g_ctr.first_diff[g_ctr.first_diff_n++] = 0x10000; // constants
			n++;
		}
		if (std::memcmp(g_shadow.transform_program.data(), live.transform_program.data(), sizeof(g_shadow.transform_program)) != 0)
		{
			if (g_ctr.first_diff_n < 4) g_ctr.first_diff[g_ctr.first_diff_n++] = 0x10001; // program
			n++;
		}
		if (std::memcmp(g_shadow.register_vertex_info.data(), live.register_vertex_info.data(), sizeof(g_shadow.register_vertex_info)) != 0)
		{
			if (g_ctr.first_diff_n < 4) g_ctr.first_diff[g_ctr.first_diff_n++] = 0x10002; // vertex info
			n++;
		}
		return n;
	}

	inline void log_10s()
	{
		auto& c = g_ctr;
		const u64 ev = c.events ? c.events : 1;
		rsx_log.notice("vanillad1: TICKET 10s: SP66=%u SP67=%u events %llu (begin %llu end %llu flip %llu); a ticket: %.1f words, %.2f slots, "
			"%.1f program words, %.3f attributes, %.0f B (max %llu B), full %llu; barriers replayed (restart, index base, vertex base, array "
			"offset, constant load, constants, -, vd1 index) %llu %llu %llu %llu %llu %llu %llu %llu; words inside begin/end %llu; compares %llu, "
			"differences %llu words in %llu events (first 0x%x 0x%x 0x%x 0x%x; 0x10000 constants, 0x10001 program, 0x10002 vertex info)",
			check_mode(), count_mode(), c.events, c.ev_begin, c.ev_end, c.ev_flip, c.words * 1.0 / ev, c.slots * 1.0 / ev, c.progw * 1.0 / ev,
			c.vinfo * 1.0 / ev, c.bytes * 1.0 / ev, c.bytes_max, c.full, c.barriers[0], c.barriers[1], c.barriers[2], c.barriers[3], c.barriers[4],
			c.barriers[5], c.barriers[6], c.barriers[7], c.inside_words, c.compares, c.diff_words, c.diff_events,
			c.first_diff[0], c.first_diff[1], c.first_diff[2], c.first_diff[3]);
		const u64 t = c.t_last;
		c = {};
		c.t_last = t;
	}

	enum class event : u32 { begin, end, flip };

	// A back-half event: the marks since the last one are its ticket. Counted (SP67) and, under SP66, applied to the shadow
	// and checked. The marks are cleared either way.
	// Callers test g_on first (one branch when both switches are off)
	inline void on_event(const rsx_state& live, event kind)
	{
		const u32 chk = check_mode(), cnt = count_mode();
		if (!(chk | cnt))
		{
			g_shadow.valid = false; // switched off inside a run: the next on starts from a full copy
			g_marks = {};
			return;
		}
		if (!chk)
		{
			g_shadow.valid = false;
		}

		auto& m = g_marks;
		auto& c = g_ctr;
		c.events++;
		(kind == event::begin ? c.ev_begin : kind == event::end ? c.ev_end : c.ev_flip)++;

		u64 words = 0, slots = 0;
		for (u64 w : m.words) words += std::popcount(w);
		for (u64 s : m.slots) slots += std::popcount(s);
		const u64 progw = m.prog_hi > m.prog_lo ? m.prog_hi - m.prog_lo : 0;
		const u64 vinfo = std::popcount(m.vinfo);
		const u64 bytes = m.full ? sizeof(shadow_t) : 24 + words * 8 + slots * 16 + progw * 4 + vinfo * sizeof(register_vertex_data_info);
		c.words += words; c.slots += slots; c.progw += progw; c.vinfo += vinfo; c.bytes += bytes; c.full += m.full;
		c.bytes_max = std::max(c.bytes_max, bytes);

		if (chk)
		{
			if (!g_shadow.valid || m.full)
			{
				resync(live);
			}
			else
			{
				// The ticket applied: only what the marks name moves from the live state into the shadow
				for (u32 i = 0; i < reg_count / 64; ++i)
				{
					for (u64 w = m.words[i]; w; w &= w - 1)
					{
						const u32 r = i * 64 + std::countr_zero(w);
						g_shadow.registers[r] = live.registers[r];
					}
				}
				for (u32 i = 0; i < 512 / 64; ++i)
				{
					for (u64 w = m.slots[i]; w; w &= w - 1)
					{
						const u32 s = i * 64 + std::countr_zero(w);
						std::memcpy(g_shadow.transform_constants[s], live.transform_constants[s], 16);
					}
				}
				if (progw)
				{
					std::memcpy(&g_shadow.transform_program[m.prog_lo], &live.transform_program[m.prog_lo], progw * 4);
				}
				for (u32 v = m.vinfo; v; v &= v - 1)
				{
					const u32 a = std::countr_zero(v);
					g_shadow.register_vertex_info[a] = live.register_vertex_info[a];
				}

				if (chk >= 2 || kind == event::flip)
				{
					c.compares++;
					if (const u64 d = compare(live))
					{
						c.diff_events++;
						c.diff_words += d;
						resync(live);
					}
				}
			}
		}

		m = {};

		if (kind == event::flip)
		{
			const u64 t = get_system_time();
			if (!c.t_last) c.t_last = t;
			else if (t - c.t_last >= 10'000'000)
			{
				c.t_last = t;
				log_10s();
			}
		}
	}
}
