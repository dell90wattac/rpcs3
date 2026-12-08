#pragma once

// vanillad1: X548.3 T2 early-read (s2t_brief.md "T2's next pieces" (d); t2_review.md L1; re/notes/X548.3/t2early_builder.md): the
// early-read check, SP80=4 (beside the late-read check, vd1_lateread.h). The late-read check looks at what B's back halves read
// (late); this one looks the other way: at what A reads of guest memory (the command words, the look-aheads, the acquire's
// word), and whether A read it EARLY, i.e. before a write of B's that stock would already have made (the risk of the lazy
// fences, vd1_athread.h lz_*, and of any fence too few).
//
// A side (A's thread, mode 4 only): every guest word A reads for a decision is copied, with the stream position at the read
// (the ring's head: everything A posted before the read), into a record of at most rec_words contiguous words of one kind
// ("site"). A read's stream position is stock's read moment: stock reads a word after every event before it has run, and
// A's head at the read is exactly the end of those events. A record closes when A posts (lr_note_a calls a_close before the
// post, so the record is in the queue before B can run the post), when the next word is not contiguous, of another site or
// at another position, or when it is full. Sites:
//   words      the packets' headers (read() and the FIFO chains) and argument words as A dispatched them (run_FIFO's loop,
//              Fast mode: the value A used, not a re-read), the flow commands' headers too;
//   span       a handler's argument span (get_current_arg_ptr, Fast mode: copied from memory when A hands it out);
//   cache      Accurate mode's refill (A's snapshot, its words served later from the cache);
//   look-ahead the flattener's look-ahead (VANILLAD1_FLATTEN: the BEGIN's draw words beyond get);
//   RET look   the RET's look at the word at the return address;
//   self-jump header (a pointer, not a gate): a jump-to-self header, the word the game rewrites at GET to let the RSX go on;
//   acquire    (a pointer, not a gate): the semaphore word at the read the acquire passed on (the value it waited for).
// B side (B's loop, vd1_split.h b_take_some): when B stands at a record's position (before running the entry that starts
// there, or idle with nothing after it), every event before it has run, which is stock's moment for that read. B reads the
// same words again and compares. Command words below PUT that GET has not passed cannot be rewritten by the game in between
// (B publishes GET in stream order, before the entry's carry), so a difference there is a read A made too early. Classes:
//   early      B was behind at A's read and a write of an event B ran in between (B's write log, vd1_lateread.h, by its named
//              range and stream position) lies over every differing word: A read before a write it should have waited for;
//   clean      B had run everything before at A's read (another thread wrote, or B's work outside the stream);
//   behind     B was behind, but no write of its own in between lies over the differing words (another thread, or a B write
//              outside the stream or outside the log).
// The gate: 0 differences of any class for words / span / cache / look-ahead / RET look; for the pointers, "early" must be 0 (A
// passed on a value B was about to change). vanillad1: X548.3 T2 review E1: the acquire's "behind" gates too: A read while B
// had not run everything before, and the word differs at stock's moment with no LOGGED write of B's over it; a stream write the
// log does not know (a hook's, a kind not logged) would look exactly like that, so only "clean" (B had run everything before
// A's read: no stream write could still be due) is the game's own for the acquire. A game change to a semaphore between A's
// read and stock's moment while B is behind needs a writer that does not wait on the RSX: rare, and read one by one in the
// first-differences list. The self-jump header keeps "clean" / "behind" as the game's own (the game rewrites that word at
// GET without waiting for the RSX, by design).
// Self-test (VD1_ERTEST=N, off by default; read at each switch into mode 4): A spoils its copy of the first word of every Nth
// record (numbered as closed, dropped ones counted), a read A made "before" a write that changed it: B must report exactly
// those (seen = forced, missed 0, differences off the spacing 0).

#include "Emu/RSX/vd1_split.h" // the ring's head (A's position) and B's retired, the mode
#include "Emu/Memory/vm.h"
#include "util/types.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <memory>

namespace rsx::vd1_er
{
	inline constexpr u32 rec_words = 32;        // words a record (the differing words are named exactly)
	inline constexpr u32 queue_size = 1u << 16; // records (a power of two; ~10 MB, made at the first switch into mode 4)

	enum : u8 { s_words, s_span, s_cache, s_peek, s_ret, s_selfjump, s_acquire, s_count };
	inline constexpr const char* site_names[s_count] = { "words", "span", "cache", "look-ahead", "RET look", "self-jump header", "acquire" };
	inline constexpr bool is_pointer(u32 site) { return site >= s_selfjump; }
	// vanillad1: X548.3 T2 review E1: a difference of this class at this site counts in the gate (cls: 0 early, 1 clean, 2 behind)
	inline constexpr bool gated(u32 site, u32 cls) { return !is_pointer(site) || cls == 0 || (site == s_acquire && cls == 2); }

	struct rec_t
	{
		u64 key;     // the stream position at A's read (the ring's head: B's retired when B stands there)
		u64 b_at_a;  // B's retired at A's first read in the record (< key: B behind)
		u64 a_seq;   // A's number for the record (the self-test's spacing)
		u32 ea;      // the first word's address
		u8 n;        // words
		u8 site;
		u8 forced;   // the self-test spoiled v[0]
		u8 pad;
		u32 v[rec_words]; // the values A read (host order, as vm::read32 gives them)
	};
	inline constexpr usz rec_head_bytes = offsetof(rec_t, v);

	struct queue_t
	{
		std::unique_ptr<rec_t[]> data;
		alignas(64) std::atomic<u64> w{ 0 }; // A
		alignas(64) std::atomic<u64> r{ 0 }; // B
	};
	inline queue_t g_q;

	// A's state (A's thread; set by er_init on the RSX thread at the switch into mode 4, A parked or not started)
	struct a_state_t
	{
		rec_t cur{};
		bool open = false;
		u64 seq = 0;     // records closed (dropped ones too)
		u32 test_n = 0;  // VD1_ERTEST
		// Fast mode: the packet whose words A dispatches (read() / the chains set it, modes 3-4): its first argument's address
		// and io position, so the word's address is pkt_ea + (get - pkt_io) as A's linear m_args_ptr is (the lazy net uses it too)
		u32 pkt_ea = 0;
		u32 pkt_io = 0;
	};
	inline a_state_t g_a;

	// A's counters (A's thread; never reset while in mode 4: B diffs them against its copy at the last line)
	struct alignas(64) a_ctr_t
	{
		u64 recs[s_count]{};
		u64 words[s_count]{};
		u64 dropped = 0;  // the queue had no room: not compared
		u64 forced = 0;   // the self-test's spoiled records
		u64 unmapped = 0; // a span or refill A could not read through the super mapping (not recorded)
	};
	inline a_ctr_t g_ca;
	inline a_ctr_t g_ca_last; // B's copy at the last line

	// B's counters (B's thread; reset at each line)
	struct b_ctr_t
	{
		u64 compared[s_count]{};
		u64 early[s_count]{};   // different; B behind at A's read; B's own writes in between over every differing word
		u64 clean[s_count]{};   // different; B had run everything before at A's read
		u64 behind[s_count]{};  // different; B behind; no write of its own in between over the differing words
		u64 late = 0;           // a record B had already passed when it arrived (not compared): a post without a_close first
		u64 unmapped = 0;       // not mapped at B's moment (not compared)
		u64 wlog_short = 0;     // B's write log no longer reached back to A's read (a "behind" one may be early)
		u64 forced_seen = 0;
		u64 forced_missed = 0;
		u64 off_spacing = 0;
		u64 tsc = 0;
	};
	inline b_ctr_t g_cb;

	// The first three differences since the switch into mode 4 (B's, every class; the self-test's marked)
	struct first_t
	{
		u64 key, b_at_a, a_head, a_seq;
		u64 w_pos;    // early: the newest write of B's own over the first differing word (its stream position), else 0
		u32 ea;       // the first differing word
		u32 rec_ea;   // the record
		u32 a_val, b_val;
		u32 w_kind;   // its event kind
		u8 site, n, cls, forced;
	};
	inline first_t g_first[3]{};
	inline u32 g_first_n = 0;

	inline bool on()
	{
		return vd1_halves::g_mode == vd1_halves::mode_lateread;
	}

	// ---- A ----

	// The open record into the queue (A: before every post, and when the next word does not belong to it)
	inline void a_close()
	{
		auto& a = g_a;
		if (!a.open)
		{
			return;
		}
		a.open = false;

		rec_t& r = a.cur;
		r.a_seq = ++a.seq;
		r.forced = a.test_n && r.a_seq % a.test_n == 0;
		if (r.forced)
		{
			r.v[0] ^= 0x5e1f7e57u; // the self-test: as if A had read the word before a write that changed it
		}

		auto& c = g_ca;
		c.recs[r.site]++;
		c.words[r.site] += r.n;
		c.forced += r.forced;

		auto& q = g_q;
		const u64 w = q.w.load(std::memory_order_relaxed);
		if (w - q.r.load(std::memory_order_acquire) >= queue_size)
		{
			c.dropped++;
			return;
		}
		std::memcpy(&q.data[w % queue_size], &r, rec_head_bytes + usz{r.n} * 4);
		q.w.store(w + 1, std::memory_order_release);
	}

	// A read the word `value` at ea (mode 4)
	inline void a_word(u32 ea, u32 value, u8 site)
	{
		auto& a = g_a;
		rec_t& r = a.cur;
		const u64 head = vd1_stream::g_ring.head.load(std::memory_order_relaxed); // A is the ring's only writer
		if (a.open && (r.key != head || r.site != site || r.n == rec_words || ea != r.ea + 4u * r.n))
		{
			a_close();
		}
		if (!a.open)
		{
			a.open = true;
			r.key = head;
			r.b_at_a = vd1_s2::g_thr.retired.load(std::memory_order_acquire);
			r.ea = ea;
			r.site = site;
			r.n = 0;
		}
		r.v[r.n++] = value;
	}

	inline u32 be_word(const u8* p)
	{
		return (u32{p[0]} << 24) | (u32{p[1]} << 16) | (u32{p[2]} << 8) | u32{p[3]};
	}

	// A read `bytes` bytes at ea into p (its own snapshot, big-endian words): each word recorded
	inline void a_bytes(u32 ea, const u8* p, u32 bytes, u8 site)
	{
		for (u32 i = 0; i + 4 <= bytes; i += 4)
		{
			a_word(ea + i, be_word(p + i), site);
		}
	}

	// A hands a span of guest memory to a handler, which reads it right after (Fast mode's get_current_arg_ptr): copied now
	inline void a_span(u32 ea, u32 bytes, u8 site)
	{
		if (!bytes || !vm::check_addr(ea, 0, bytes))
		{
			g_ca.unmapped++;
			return;
		}
		a_bytes(ea, vm::get_super_ptr<u8>(ea), bytes, site);
	}

	// Fast mode: a packet's first argument at ea, io position io (read() / the chains, modes 3-4)
	inline void a_packet(u32 ea, u32 io)
	{
		g_a.pkt_ea = ea;
		g_a.pkt_io = io;
	}

	// Fast mode: the address of the dispatched word at io position io (A's linear argument pointer)
	inline u32 a_arg_ea(u32 io)
	{
		return g_a.pkt_ea + (io - g_a.pkt_io);
	}

	// ---- B (RSXThread.cpp: vd1_s2::er_init / er_check_b / er_log, declared in vd1_split.h) ----

	inline void reset(u32 test_n)
	{
		auto& q = g_q;
		if (!q.data)
		{
			q.data = std::make_unique<rec_t[]>(queue_size);
		}
		q.w.store(0);
		q.r.store(0);
		g_a.open = false;
		g_a.seq = 0;
		g_a.test_n = test_n;
		g_ca = {};
		g_ca_last = {};
		g_cb = {};
		g_first_n = 0;
	}

	inline u32 test_knob()
	{
		const char* t = std::getenv("VD1_ERTEST");
		return t && *t ? static_cast<u32>(std::strtoul(t, nullptr, 10)) : 0u;
	}
}
