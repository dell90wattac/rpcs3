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
//
// vanillad1: X548.3 S2.1 (re/notes/X548.3/s2a_brief.md): with SP80=1 (vd1_split.h, mode 1 "copy on one thread") the marks
// become real tickets: at each sync point build() writes the marked parts' VALUES (register / value pairs, 16-byte constant
// slots, the program word range, the vertex-info entries, or the whole file for a full copy; the draw clause for the draw's
// end, the begin's fresh clause as two words since s2b) into the stream (vd1_stream.h), and apply() writes them into B's
// own file. SP66 then compares B's file (not
// a shadow) with the live global: 2 at every ticket, 1 at the flip. S1's on_event (the shadow) runs in mode 0 only.

#include "Emu/RSX/rsx_methods.h"
#include "Emu/RSX/vd1_halves.h"
#include "Emu/RSX/vd1_events.h" // vanillad1: X548.3 T1: the event kinds (and mode 2's payloads) live there now
#include "Emu/Cell/timers.hpp"
#include "Emu/vd1_live.h"
#include "util/logs.hpp"
#include "util/tsc.hpp"
#include "util/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <iterator>
#include <type_traits>

namespace rsx::vd1_ticket
{
	inline constexpr u32 reg_count = 0x10000 / 4;

	// vanillad1: X548.3 s2b: the marked registers and constant slots are also kept as lists in marking order (each once: the
	// bitmaps are the "already listed" test), so a ticket walks what was marked, never the 256-word bitmap; clearing resets
	// only the bitmap words the lists name. Every bit set in words / slots is in word_list / slot_list.
	struct marks_t
	{
		std::array<u64, reg_count / 64> words{};
		std::array<u64, 512 / 64> slots{};
		std::array<u16, reg_count> word_list{}; // the marked registers, first mark first
		std::array<u16, 512> slot_list{};       // the marked constant slots, first mark first
		u32 word_n = 0, slot_n = 0;
		u32 prog_lo = umax, prog_hi = 0; // transform_program words [lo, hi)
		u32 vinfo = 0;                   // register_vertex_info attributes
		bool full = false;               // reset / init / load: the whole state
	};

	// vanillad1: X548.3 T1: the event kinds (enum event, event_names) moved to vd1_events.h (this namespace, same names)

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

		// vanillad1: X548.3 S2.1 (mode 1): back-half reads with marks pending (the safety net, vd1_halves.h)
		u64 missed = 0;
		const char* missed_file[4]{};
		u32 missed_line[4]{};
		u32 missed_reg[4]{};
		u32 missed_n = 0;

		// vanillad1: X548.3 T1 (mode 2): back-half reads on the RSX thread outside B (outside the executor and B's own work:
		// vd1_halves::g_in_b), i.e. command-side code still calling the back half directly (vd1_halves::outside_b)
		u64 outside = 0;
		const char* outside_file[4]{};
		u32 outside_line[4]{};
		u32 outside_n = 0;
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
#if VD1_NOSPLIT
	inline constexpr u32 g_on = 0; // vanillad1: X548.3 s2b part c: compiled out: every mark site's test folds away
#else
	inline u32 g_on = 0; // SP66 | SP67 | the split's mode (bit 2), read once a FIFO run (RSXFIFO.cpp), so the hot mark is one branch
#endif

	// vanillad1: X548.3 s2b: g_on's writer (vd1_split.h: once a FIFO run, the switch; nothing with VD1_NOSPLIT)
	inline void set_on([[maybe_unused]] u32 v)
	{
#if !VD1_NOSPLIT
		g_on = v;
#endif
	}
	inline u64 g_missed_total = 0; // vanillad1: X548.3 S2.1: missed syncs since boot (never reset)
	inline std::atomic<u64> g_missed_foreign{ 0 }; // vanillad1: X548.3 S2.1: missed syncs on other threads (not repaired)
	inline u64 g_outside_total = 0; // vanillad1: X548.3 T1: mode 2's back-half reads outside B since boot (never reset)
	inline std::atomic<u64> g_outside_foreign{ 0 }; // vanillad1: X548.3 T1: mode 2's back-half reads on other threads

	inline u32 check_mode() { return vd1::live(vd1::lf::SP66); }
	inline u32 count_mode() { return vd1::live(vd1::lf::SP67); }
	inline bool on_now() { return (check_mode() | count_mode()) != 0; }

	// vanillad1: X548.3 S2.1: every mark also raises the safety net's flag (vd1_halves.h; read in mode 1 only)
	inline void note_pending()
	{
		vd1_halves::g_pending.store(true, std::memory_order_relaxed);
	}

	// vanillad1: X548.3 s2b: only the bitmap words the lists name are reset (a whole bitmap word: all its set bits are listed)
	inline void clear_marks()
	{
		auto& m = g_marks;
		for (u32 i = 0; i < m.word_n; ++i)
		{
			m.words[m.word_list[i] >> 6] = 0;
		}
		for (u32 i = 0; i < m.slot_n; ++i)
		{
			m.slots[m.slot_list[i] >> 6] = 0;
		}
		m.word_n = 0;
		m.slot_n = 0;
		m.prog_lo = umax;
		m.prog_hi = 0;
		m.vinfo = 0;
		m.full = false;
		vd1_halves::g_pending.store(false, std::memory_order_relaxed);
	}

	inline void mark_word(u32 reg)
	{
		auto& m = g_marks;
		const u32 r = reg & (reg_count - 1); // the same word and bit as S1's (reg >> 6) & 255, reg & 63
		u64& w = m.words[r >> 6];
		const u64 bit = 1ull << (r & 63);
		if (!(w & bit))
		{
			w |= bit;
			m.word_list[m.word_n++] = static_cast<u16>(r);
		}
		note_pending();
	}

	inline void mark_slots(u32 first, u32 count)
	{
		auto& m = g_marks;
		for (u32 s = first, e = std::min<u32>(first + count, 512); s < e; ++s)
		{
			u64& w = m.slots[s >> 6];
			const u64 bit = 1ull << (s & 63);
			if (!(w & bit))
			{
				w |= bit;
				m.slot_list[m.slot_n++] = static_cast<u16>(s);
			}
		}
		note_pending();
	}

	inline void mark_prog(u32 lo, u32 hi)
	{
		g_marks.prog_lo = std::min(g_marks.prog_lo, lo);
		g_marks.prog_hi = std::max(g_marks.prog_hi, std::min<u32>(hi, max_vertex_program_instructions * 4));
		note_pending();
	}

	inline void mark_vinfo(u32 attrib) { g_marks.vinfo |= 1u << (attrib & 15); note_pending(); }
	inline void mark_full() { g_marks.full = true; note_pending(); }

	// The first marked register word (for the safety net's report), or umax
	inline u32 first_marked_word()
	{
		for (u32 i = 0; i < reg_count / 64; ++i)
		{
			if (g_marks.words[i])
			{
				return i * 64 + std::countr_zero(g_marks.words[i]);
			}
		}
		return umax;
	}

	inline void resync(const rsx_state& live)
	{
		g_shadow.registers = live.registers;
		g_shadow.transform_program = live.transform_program;
		g_shadow.transform_constants = live.transform_constants;
		g_shadow.register_vertex_info = live.register_vertex_info;
		g_shadow.valid = true;
	}

	// The whole state against a copy (S1: the shadow; S2.1 mode 1: B's file): the words that differ (registers) or 1 for any
	// other part
	template <typename S>
	inline u64 compare(const S& copy, const rsx_state& live)
	{
		u64 n = 0;
		if (std::memcmp(copy.registers.data(), live.registers.data(), sizeof(u32) * reg_count) != 0)
		{
			for (u32 r = 0; r < reg_count; ++r)
			{
				if (copy.registers[r] != live.registers[r])
				{
					if (g_ctr.first_diff_n < 4) g_ctr.first_diff[g_ctr.first_diff_n++] = r;
					n++;
				}
			}
		}
		if (std::memcmp(copy.transform_constants.data(), live.transform_constants.data(), sizeof(live.transform_constants)) != 0)
		{
			if (g_ctr.first_diff_n < 4) g_ctr.first_diff[g_ctr.first_diff_n++] = 0x10000; // constants
			n++;
		}
		if (std::memcmp(copy.transform_program.data(), live.transform_program.data(), sizeof(live.transform_program)) != 0)
		{
			if (g_ctr.first_diff_n < 4) g_ctr.first_diff[g_ctr.first_diff_n++] = 0x10001; // program
			n++;
		}
		if (std::memcmp(copy.register_vertex_info.data(), live.register_vertex_info.data(), sizeof(live.register_vertex_info)) != 0)
		{
			if (g_ctr.first_diff_n < 4) g_ctr.first_diff[g_ctr.first_diff_n++] = 0x10002; // vertex info
			n++;
		}
		return n;
	}

	inline u64 compare(const rsx_state& live)
	{
		return compare(g_shadow, live);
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

		// vanillad1: X548.3 S2.1: the split's mode and its safety net (mode 1; 0 missed with SP66=2 at 0 different = exact)
		if (const u64 foreign = g_missed_foreign.exchange(0); vd1_halves::g_mode || c.missed || foreign)
		{
			auto f = [&](u32 i) { return c.missed_file[i] ? c.missed_file[i] : "-"; };
			rsx_log.notice("vanillad1: TICKET 10s: SP80 mode %u; missed syncs %llu (modes 1 and 2 repaired, mode 0 SP66's net named only; on other threads, not repaired, %llu; since boot %llu); "
				"first at %s:%u (reg 0x%x), %s:%u (0x%x), %s:%u (0x%x), %s:%u (0x%x)",
				vd1_halves::g_mode, c.missed, foreign, g_missed_total, f(0), c.missed_line[0], c.missed_reg[0], f(1), c.missed_line[1],
				c.missed_reg[1], f(2), c.missed_line[2], c.missed_reg[2], f(3), c.missed_line[3], c.missed_reg[3]);
		}

		// vanillad1: X548.3 T1: mode 2's second net: back-half reads on the RSX thread outside B (0 = every back-half call of the
		// command side goes through the executor)
		// vanillad1: X548.3 T2: modes 3-4 too (with SP66 on: "on other threads" = reads of B's file on A's thread or a game's)
		if (const u64 foreign = g_outside_foreign.exchange(0); vd1_halves::g_mode >= 2 || c.outside || foreign)
		{
			auto f = [&](u32 i) { return c.outside_file[i] ? c.outside_file[i] : "-"; };
			rsx_log.notice("vanillad1: TICKET 10s: SP80 mode %u; back-half reads outside the executor %llu (since boot %llu; on other threads %llu); first at %s:%u, %s:%u, "
				"%s:%u, %s:%u",
				vd1_halves::g_mode, c.outside, g_outside_total, foreign, f(0), c.outside_line[0], f(1), c.outside_line[1], f(2), c.outside_line[2],
				f(3), c.outside_line[3]);
		}

		const u64 t = c.t_last;
		c = {};
		c.t_last = t;
	}

	// One line every 10 s, from the flip (S1's on_event in mode 0, vd1_s2::on_flip in mode 1)
	inline void tick_10s()
	{
		auto& c = g_ctr;
		const u64 t = get_system_time();
		if (!c.t_last) c.t_last = t;
		else if (t - c.t_last >= 10'000'000)
		{
			c.t_last = t;
			log_10s();
		}
	}

	// A back-half event: the marks since the last one are its ticket. Counted (SP67) and, under SP66, applied to the shadow
	// and checked. The marks are cleared either way.
	// Callers test g_on first (one branch when both switches are off)
	// vanillad1: X548.3 S2.1: in mode 1 the tickets are vd1_split.h's (built at each sync point); nothing here
	inline void on_event(const rsx_state& live, event kind)
	{
		if (vd1_halves::g_mode) [[unlikely]]
		{
			return;
		}

		const u32 chk = check_mode(), cnt = count_mode();
		if (!(chk | cnt))
		{
			g_shadow.valid = false; // switched off inside a run: the next on starts from a full copy
			clear_marks();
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

		const u64 words = m.word_n, slots = m.slot_n; // vanillad1: X548.3 s2b: the lists (S1 counted the bitmaps' bits: the same)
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
				for (u32 i = 0; i < m.word_n; ++i)
				{
					const u32 r = m.word_list[i];
					g_shadow.registers[r] = live.registers[r];
				}
				for (u32 i = 0; i < m.slot_n; ++i)
				{
					const u32 s = m.slot_list[i];
					std::memcpy(g_shadow.transform_constants[s], live.transform_constants[s], 16);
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

		clear_marks();

		if (kind == event::flip)
		{
			tick_10s();
		}
	}

	// ---- vanillad1: X548.3 S2.1: the ticket with values (mode 1) ----
	// Layout (u32 words): 8 header words, then either the whole file (a full copy) or the marked parts, then the clause.
	//   [0] total words  [1] kind | flags << 16 (1 full, 2 clause)  [2] register pairs  [3] constant slots  [4] program word
	//   offset  [5] program words  [6] vertex-info attribute mask  [7] clause words
	//   full: registers (16,384 words), transform_program (2,176), transform_constants (2,048), 16 vertex-info entries
	//   marked: (register, value) pairs, (slot, 4 words) per slot, the program words [offset, offset + n), the vertex-info
	//   entries in attribute order; the clause: draw_clause::vd1_pack.
	// vanillad1: X548.3 s2b: the pairs and slots in marking order (the lists; each once, so the order changes nothing). The
	// begin ticket's clause is the fresh one reset() left (flag 4: two words, draw_clause::vd1_pack_fresh: the primitive and
	// the two flags reset() keeps; B runs the same reset()); the whole clause only rides the end, abort and full-copy tickets
	// (or a begin whose clause is not fresh, never seen: vd1_fresh() decides).
	// vanillad1: X548.3 T1 (mode 2, SP80=2): two optional sections after the clause, each named by a header flag (so a mode 1
	// ticket is word for word what it was): the A-side carry (flag 8: vd1_ev::carry_t, 5 words) and the event's payload (flag 16:
	// the payload struct's words, then the tail words; its length = the ticket's end minus its start). Flag 32: an event of B's
	// own (abort_draw from recover_fifo) the executor runs from the ticket (vd1_s2::exec_b).
	inline constexpr u32 hdr_words = 8;
	inline constexpr u32 vinfo_words = static_cast<u32>((sizeof(register_vertex_data_info) + 3) / 4);
	inline constexpr u32 prog_words = max_vertex_program_instructions * 4;
	inline constexpr u32 flag_full = 1, flag_clause = 2, flag_fresh = 4;
	inline constexpr u32 flag_carry = 8, flag_payload = 16, flag_b = 32; // vanillad1: X548.3 T1
	inline constexpr u32 carry_words = static_cast<u32>(sizeof(vd1_ev::carry_t) / 4);
	static_assert(sizeof(vd1_ev::carry_t) % 4 == 0 && std::is_trivially_copyable_v<vd1_ev::carry_t>);

	// vanillad1: X548.3 T2 cut (mode 2): an event record (vd1_events.h rec_*; vd1_split.h post_record / take_rec) is not a
	// ticket: two header words, then the carry and the payload, never applied. Its flags share the ticket's bits for the carry
	// and the payload (the executor reads both alike); rec_flag is a bit no ticket sets. A ticket's 8-word header and a
	// record's 2-word one both start with the size and the kind | flags << 16.
	static_assert(vd1_ev::rec_carry == flag_carry && vd1_ev::rec_payload == flag_payload);
	static_assert((vd1_ev::rec_flag & (flag_full | flag_clause | flag_fresh | flag_carry | flag_payload | flag_b)) == 0);
	static_assert(vd1_ev::rec_hdr_words < hdr_words);

	// vanillad1: X548.3 T2 cut: the header word 1 marks a record (vd1_split.h drain)
	inline bool is_record(const u32* t) { return ((t[1] >> 16) & vd1_ev::rec_flag) != 0; }

	// vanillad1: X548.3 T2 (modes 3-4): an oversize ticket (more than half the ring: only a huge inline-array clause) cannot be
	// applied by A to B's file as on one thread; A builds it on the heap and posts a record with this bit (and rec_flag) whose
	// payload is the vector's address (two words); B takes the ticket from there and frees it (vd1_split.h)
	inline constexpr u32 rec_indirect = 128;
	static_assert((rec_indirect & (vd1_ev::rec_flag | flag_full | flag_clause | flag_fresh | flag_carry | flag_payload | flag_b)) == 0);
	inline constexpr u32 indirect_words = 4; // [0] 4, [1] kind | (rec_flag | rec_indirect) << 16, [2] [3] the pointer

	// vanillad1: X548.3 T1: what a mode 2 ticket carries besides the marks and the clause (null = nothing: mode 1's ticket)
	struct extra_t
	{
		const vd1_ev::carry_t* carry = nullptr; // A's carry (vd1_ev::g_carry copied when carry_due())
		const void* payload = nullptr;          // the event's payload struct (null: no payload section)
		u32 payload_words = 0;                  // its size in words
		const u32* tail = nullptr;              // words after the struct (NV308A's FIFO words)
		u32 tail_words = 0;
		bool b_case = false;                    // an event of B's own for the executor (flag_b)
	};

	struct shape_t
	{
		u32 regs = 0, slots = 0, prog_lo = 0, prog_n = 0, vinfo_mask = 0, vinfo = 0, clause = 0, total = 0;
		bool full = false;
		bool fresh = false; // the clause section is the begin's two words
		u32 payload = 0;    // vanillad1: X548.3 T1: the payload section's words (struct + tail)
		bool carry = false; // vanillad1: X548.3 T1: the carry section is there
	};

	// vanillad1: X548.3 T1: a taken ticket's mode 2 sections (pointers into the ticket; null when absent)
	struct parts_t
	{
		const u32* carry = nullptr;
		const u32* payload = nullptr;
		u32 payload_words = 0;
		u32 flags = 0;
	};

	// vanillad1: X548.3 s2c: the measure pass folded into build (one pass). Every count is known before a word is written (the
	// lists' lengths: registers 2 words each, slots 5; the program range; the vertex-info mask; the clause's vd1_pack_words(),
	// or the fresh clause's two), so the size is a few additions with no walk, the space is reserved exact by reserve(n) (the
	// ring's begin_write, or a vector for an oversize ticket; vd1_split.h), the header goes first with its final values (no
	// patch needed) and the parts follow, read from the live file now (the ticket never reads the live file again). Returns
	// what it wrote (the counters' numbers). stamps (null = none, else 6 words): the TSC after the sizing, after the
	// reservation, after the registers, the constants, the program and vertex info, and the clause (vd1_split.h times one
	// ticket in 16 by parts).
	// vanillad1: X548.3 T1: x (null in mode 1) adds the carry and the payload sections; stamps[5] then also covers them.
	template <typename Reserve>
	inline shape_t build(Reserve&& reserve, const rsx_state& live, bool with_clause, event kind, u64* stamps = nullptr, const extra_t* x = nullptr)
	{
		const auto& m = g_marks;
		shape_t s{};
		s.full = m.full;
		if (m.full)
		{
			s.vinfo_mask = 0xffff;
			s.vinfo = 16;
			s.total = hdr_words + reg_count + prog_words + 512 * 4 + 16 * vinfo_words;
		}
		else
		{
			s.regs = m.word_n;
			s.slots = m.slot_n;
			if (m.prog_hi > m.prog_lo)
			{
				s.prog_lo = m.prog_lo;
				s.prog_n = m.prog_hi - m.prog_lo;
			}
			s.vinfo_mask = m.vinfo;
			s.vinfo = static_cast<u32>(std::popcount(m.vinfo));
			s.total = hdr_words + s.regs * 2 + s.slots * 5 + s.prog_n + s.vinfo * vinfo_words;
		}
		if (with_clause)
		{
			s.fresh = kind == event::begin && live.current_draw_clause.vd1_fresh();
			s.clause = s.fresh ? draw_clause::vd1_fresh_words : live.current_draw_clause.vd1_pack_words();
			s.total += s.clause;
		}
		u32 xflags = 0; // vanillad1: X548.3 T1: mode 2's sections
		if (x)
		{
			if (x->carry)
			{
				s.carry = true;
				s.total += carry_words;
				xflags |= flag_carry;
			}
			if (x->payload)
			{
				s.payload = x->payload_words + x->tail_words;
				s.total += s.payload;
				xflags |= flag_payload;
			}
			if (x->b_case)
			{
				xflags |= flag_b;
			}
		}
		if (stamps) stamps[0] = utils::get_tsc();

		u32* const out = reserve(s.total);
		if (stamps) stamps[1] = utils::get_tsc();

		out[0] = s.total;
		out[1] = static_cast<u32>(kind) | (((s.full ? flag_full : 0u) | (s.clause ? flag_clause : 0u) | (s.fresh ? flag_fresh : 0u) | xflags) << 16);
		out[2] = s.regs;
		out[3] = s.slots;
		out[4] = s.prog_lo;
		out[5] = s.prog_n;
		out[6] = s.vinfo_mask;
		out[7] = s.clause;
		u32* p = out + hdr_words;

		if (s.full)
		{
			std::memcpy(p, live.registers.data(), reg_count * 4);
			p += reg_count;
			if (stamps) stamps[2] = utils::get_tsc();
			std::memcpy(p, live.transform_program.data(), prog_words * 4);
			p += prog_words;
			std::memcpy(p, live.transform_constants.data(), 512 * 16);
			p += 512 * 4;
			for (u32 a = 0; a < 16; ++a)
			{
				std::memcpy(p, &live.register_vertex_info[a], sizeof(register_vertex_data_info));
				p += vinfo_words;
			}
			if (stamps) stamps[3] = stamps[4] = utils::get_tsc(); // a full copy (the switch only): the rest booked as constants
		}
		else
		{
			const u16* const wl = m.word_list.data();
			for (u32 i = 0; i < s.regs; ++i)
			{
				const u32 r = wl[i];
				p[0] = r;
				p[1] = live.registers[r];
				p += 2;
			}
			if (stamps) stamps[2] = utils::get_tsc();
			const u16* const sll = m.slot_list.data();
			for (u32 i = 0; i < s.slots; ++i)
			{
				const u32 sl = sll[i];
				*p++ = sl;
				std::memcpy(p, live.transform_constants[sl], 16);
				p += 4;
			}
			if (stamps) stamps[3] = utils::get_tsc();
			if (s.prog_n)
			{
				std::memcpy(p, &live.transform_program[s.prog_lo], s.prog_n * 4);
				p += s.prog_n;
			}
			for (u32 v = s.vinfo_mask; v; v &= v - 1)
			{
				std::memcpy(p, &live.register_vertex_info[std::countr_zero(v)], sizeof(register_vertex_data_info));
				p += vinfo_words;
			}
			if (stamps) stamps[4] = utils::get_tsc();
		}

		if (s.clause)
		{
			p = s.fresh ? live.current_draw_clause.vd1_pack_fresh(p) : live.current_draw_clause.vd1_pack(p);
		}
		if (xflags) // vanillad1: X548.3 T1: the carry, then the payload struct and its tail
		{
			if (s.carry)
			{
				std::memcpy(p, x->carry, carry_words * 4);
				p += carry_words;
			}
			if (s.payload)
			{
				if (x->payload_words)
				{
					std::memcpy(p, x->payload, x->payload_words * 4);
					p += x->payload_words;
				}
				if (x->tail_words)
				{
					std::memcpy(p, x->tail, x->tail_words * 4);
					p += x->tail_words;
				}
			}
		}
		if (stamps) stamps[5] = utils::get_tsc();

		ensure(p == out + s.total);
		return s;
	}

	// B: a ticket's values into B's file (never the live file); vanillad1: X548.3 T1: returns mode 2's sections
	// vanillad1: X548.3 T2 cut: tickets only (a record is never applied: vd1_split.h take_rec)
	inline parts_t apply_ex(const u32* t, rsx_state& dst)
	{
		const u32 flags = t[1] >> 16;
		const u32 n_regs = t[2], n_slots = t[3], prog_lo = t[4], prog_n = t[5], vinfo_mask = t[6];
		const u32* p = t + hdr_words;

		if (flags & flag_full)
		{
			std::memcpy(dst.registers.data(), p, reg_count * 4);
			p += reg_count;
			std::memcpy(dst.transform_program.data(), p, prog_words * 4);
			p += prog_words;
			std::memcpy(dst.transform_constants.data(), p, 512 * 16);
			p += 512 * 4;
			for (u32 a = 0; a < 16; ++a)
			{
				std::memcpy(&dst.register_vertex_info[a], p, sizeof(register_vertex_data_info));
				p += vinfo_words;
			}
		}
		else
		{
			for (u32 i = 0; i < n_regs; ++i, p += 2)
			{
				dst.registers[p[0]] = p[1];
			}
			for (u32 i = 0; i < n_slots; ++i, p += 5)
			{
				std::memcpy(dst.transform_constants[p[0]], p + 1, 16);
			}
			if (prog_n)
			{
				std::memcpy(&dst.transform_program[prog_lo], p, prog_n * 4);
				p += prog_n;
			}
			for (u32 v = vinfo_mask; v; v &= v - 1)
			{
				std::memcpy(&dst.register_vertex_info[std::countr_zero(v)], p, sizeof(register_vertex_data_info));
				p += vinfo_words;
			}
		}

		if (flags & flag_clause)
		{
			p = (flags & flag_fresh) ? dst.current_draw_clause.vd1_unpack_fresh(p) : dst.current_draw_clause.vd1_unpack(p);
		}

		parts_t r{};
		r.flags = flags;
		if (flags & flag_carry) [[unlikely]] // vanillad1: X548.3 T1: mode 2's sections (never in mode 1)
		{
			r.carry = p;
			p += carry_words;
		}
		if (flags & flag_payload) [[unlikely]]
		{
			r.payload = p;
			r.payload_words = static_cast<u32>((t + t[0]) - p);
			p += r.payload_words;
		}

		ensure(p == t + t[0]);
		return r;
	}

	// B: a ticket's values into B's file (mode 1)
	inline void apply(const u32* t, rsx_state& dst)
	{
		apply_ex(t, dst);
	}
}
