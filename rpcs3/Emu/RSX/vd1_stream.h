#pragma once

// vanillad1: X548.3 S2.2 (re/notes/X548.3/s2a_brief.md, s2_plan.md "S2.2"): the stream between the split's two halves. A ring
// of variable-size tickets (vd1_ticket.h's layout; the recorder arena's model), one producer (A, the command side) and one
// consumer (B). Sized for a frame's worth (1 MB; q1: ~0.8-1 MB a frame at ~3,700-4,800 draws). A ticket never splits at the
// ring's end: a wrap word sends the reader back to the start. Back-pressure: a ticket that does not fit waits for the
// consumer (on one thread, mode 1, the producer drains the ring first; the stop is counted).
// The positions are word counts that only grow (the ring index is the count modulo the size), published with release /
// acquire so the threaded build (S2.3 / S2.4) can keep this as it is. Its counters make the "STREAM 10s" line (vd1_split.h).
// vanillad1: X548.3 T2 cut: the ring also carries mode 2's event records (vd1_events.h rec_*: two header words, no register
// state); their word 0 is their size as a ticket's is, so the ring does not tell them apart (vd1_s2::drain does, by rec_flag).

#include "util/types.hpp"
#include "util/tsc.hpp"

#include <atomic>
#include <memory>

namespace rsx::vd1_stream
{
	inline constexpr u32 ring_words = 256 * 1024;   // 1 MB
	inline constexpr u32 wrap_word = 0xffffffffu;   // never a ticket's size (a ticket is at most ring_words / 2)

	struct ring_t
	{
		std::unique_ptr<u32[]> data;
		alignas(64) std::atomic<u64> head{ 0 }; // words written (the producer's)
		alignas(64) std::atomic<u64> tail{ 0 }; // words consumed (the consumer's)
		u64 reserve_at = 0;                     // the producer's reservation: where begin_write put the ticket
		u32 reserve_words = 0;

		void init()
		{
			if (!data)
			{
				data = std::make_unique<u32[]>(ring_words);
			}
		}

		// The producer: room for n words in one piece, or nullptr (the ring holds too much: the consumer must run first)
		u32* begin_write(u32 n)
		{
			const u64 h = head.load(std::memory_order_relaxed);
			const u64 t = tail.load(std::memory_order_acquire);
			const u32 pos = static_cast<u32>(h % ring_words);
			const u32 skip = (pos + n > ring_words) ? ring_words - pos : 0; // the end's piece is left behind a wrap word
			if (h - t + skip + n > ring_words)
			{
				return nullptr;
			}

			if (skip)
			{
				data[pos] = wrap_word;
			}

			reserve_at = h + skip;
			reserve_words = n;
			return &data[static_cast<u32>(reserve_at % ring_words)];
		}

		// The producer: the ticket written by begin_write is the consumer's now
		void commit()
		{
			head.store(reserve_at + reserve_words, std::memory_order_release);
		}

		// The consumer: the next ticket (its word 0 is its size), or nullptr when the ring is empty
		const u32* peek()
		{
			u64 t = tail.load(std::memory_order_relaxed);
			const u64 h = head.load(std::memory_order_acquire);
			if (t == h)
			{
				return nullptr;
			}

			u32 pos = static_cast<u32>(t % ring_words);
			if (data[pos] == wrap_word)
			{
				t += ring_words - pos;
				tail.store(t, std::memory_order_release);
				if (t == h)
				{
					return nullptr;
				}
				pos = 0;
			}

			return &data[pos];
		}

		// The consumer: the ticket peek gave is done
		void pop(u32 n)
		{
			tail.store(tail.load(std::memory_order_relaxed) + n, std::memory_order_release);
		}

		u64 used() const
		{
			return head.load(std::memory_order_relaxed) - tail.load(std::memory_order_relaxed);
		}
	};

	// What the stream did (one window; the STREAM 10s line)
	struct counters_t
	{
		u64 tickets = 0, words = 0, words_max = 0, clauses = 0, fulls = 0;
		u64 tsc_build = 0;     // A: measuring and writing the tickets
		u64 tsc_apply = 0;     // B: applying them to B's file
		u64 tsc_compare = 0;   // the check (SP66) inside the syncs
		u64 high_water = 0;    // the ring's most words in use (after a ticket was written)
		u64 stop_full = 0;     // back-pressure: a ticket waited for the consumer
		u64 oversize = 0;      // tickets over half the ring, applied outside it
		u64 empty_syncs = 0;   // sync points with nothing to carry (no marks, no clause): no ticket
		u64 replays = 0;       // A's replays of a drawn clause's barriers into its own file (vd1_s2::after_draw)
		u64 tsc_replay = 0;
		u64 by_kind[32]{};     // tickets by vd1_ticket::event
		u64 t_last_us = 0;

		// vanillad1: X548.3 s2b: A's building by parts, one ticket in 16 timed (scaled by tickets / timed in the line): the
		// measure, the ring's reservation (with a back-pressure drain), the registers, the constants, the program and vertex
		// info, the clause, the marks' clearing and the commit
		enum part : u32 { pt_measure, pt_reserve, pt_regs, pt_consts, pt_prog, pt_clause, pt_clear, pt_count };
		u64 sample = 0;        // tickets seen by the sampler (every 16th timed)
		u64 timed = 0;         // tickets timed by parts
		u64 tsc_part[pt_count]{};
		u64 fresh = 0;         // begin tickets whose clause went as the two fresh words

		// vanillad1: X548.3 T1 (mode 2, SP80=2): the executor (vd1_s2::execute; s2t_brief.md "Builder B" 5)
		u64 payloads = 0;      // tickets with a payload section (posted events)
		u64 payload_words = 0; // their payload words (struct + tail)
		u64 carries = 0;       // tickets with A's carry (GET and the texture dirty marks)
		u64 execs = 0;         // events B ran from a payload (vd1_ev::dispatch)
		u64 exec_b = 0;        // events of B's own run from the ticket (abort_draw)
		u64 exec_none = 0;     // a payload whose kind dispatch() does not know (a contract break: logged)
		u64 tsc_exec = 0;      // the executor's time (outermost only: a nested ticket's time is inside its outer one)
		u64 flag_checks = 0;   // B's own draw flag (vd1_s2::g_b) against A's in_begin_end at the FIFO loop's point
		u64 flag_diffs = 0;

		// vanillad1: X548.3 T2 cut (mode 2): the event records (vd1_events.h "the event record": no register state, never
		// applied) and what waited (s2t_brief.md "T2, first piece")
		u64 records = 0;       // records written (posts that needed no register state)
		u64 rec_words = 0;     // their words (header, carry, payload)
		u64 folded = 0;        // records left in the stream for the next post or B's next sync (not drained at their post)
		u64 carry_waits = 0;   // B's own syncs that built nothing with A's carry due (it rides A's next post)
		u64 tsc_rec_build = 0; // A: writing the records (also in tsc_build)
		u64 rec_by_kind[32]{}; // records by vd1_ticket::event

		// vanillad1: X548.3 T2 step 0 (s2t_brief.md "T2, the threads", builder B's timers): B's side split. Applying = a
		// ticket's words into B's file (vd1_ticket::apply_ex in take_t1), one take in 16 timed and scaled by takes / timed;
		// taking = the rest of tsc_apply (records, carries, the drain itself). B's own syncs with only a carry waiting
		// (carry_waits): their time, one in 16 timed and scaled, and their count by the sync's kind (the next fold candidate).
		u64 takes = 0;          // tickets B applied in mode 2 (take_t1)
		u64 take_sample = 0;
		u64 take_timed = 0;
		u64 tsc_apply_regs = 0; // the timed takes' apply_ex
		u64 cw_sample = 0;
		u64 cw_timed = 0;
		u64 tsc_carry_wait = 0; // the timed carry-only syncs, from sync_slow's start to its return
		u64 cw_by_kind[32]{};   // carry_waits by the sync's vd1_ticket::event
	};

	inline ring_t g_ring;
	inline counters_t g_ctr;
}
