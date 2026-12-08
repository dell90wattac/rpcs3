#pragma once

// vanillad1: X548.3 T2 (s2t_brief.md "T2, the threads", "Checks to build in"; s2_plan.md S2.5): the late-read check, SP80=4
// (mode 4 = mode 3, the two threads, plus this). With two threads B reads guest memory later than stock did: stock read it
// at the method (A's moment, in mode 3 the post), B reads it when it runs the event. A write by another thread in between
// (an SPU job, a PPU) would give B other bytes than stock saw. The check: at the post A hashes the guest memory the event's
// back half will read (below); B hashes the same at its moment, just before the back half, and compares.
// 0 different over hours, loads and fights is S2's mark (split.md).
//
// vanillad1: X548.3 T2 late-read (s2t_brief.md "T2's next pieces" (a); re/notes/X548.3/t2lr_builder.md): widened to the whole
// ranges B reads, as a budget allows, and made a gate (per-kind counts, the first three clean differences, a self-test).
//
// What is hashed, slot by slot (a slot = one thing the back half reads: its own hash, its first address and span, so a
// difference names what and where). Read through the unprotected mapping vm::get_super_ptr, so the check never faults and
// never moves the texture cache; a range not wholly mapped is hashed as "not mapped" by both sides alike. Each side derives
// the ranges itself (A from the global at its post, B from its own file at its run: equal by construction at the end event,
// the ticket carries the marks and the clause), so a difference in the ranges themselves shows too ("ranges differ").
//   end (a draw):
//     program: the fragment program over the length the analyser reads (the start scan up to its cap of 1024 slots, then up
//       to the END bit, constants' slots included), at most cap_program.
//     index (indexed draws, not immediate): each of the clause's ranges (first, count) of the index array, the address
//       aligned down to the index size as stock reads it; and the min / max index over those indices (restart skipped).
//     vertex array N (each enabled array, not for inlined arrays): non-indexed: each of the clause's ranges, element first
//       to first + count - 1; indexed: min..max from the index scan plus the base index; a frequency divider (modulo /
//       divide) as stock's vertex range treats it; stride 0: one 16-byte element.
//     texture N / vertex texture N (each enabled unit): the level-0 surface (pitch x height when linear with a pitch, else
//       width x height x texel bytes or the DXT blocks; cube faces and depth counted), at most cap_texture.
//   transfer_3089: the source, from src_address over in_offset + data_length (stock's read barrier covers [src, +data_length),
//     its pixels start at src + in_offset, data_length counting from the row start: the union).
//   transfer_0039: the source lines, line_length x in_format bytes each at in_pitch (one span when contiguous).
// Whole or windows: A decides per entry (the budget, VD1_LRFULL: MB a second of whole ranges, default 2048; "all" = every
// entry; 0 = windows only) and B follows A's choice. Windows: each span's first and last `win` bytes, only the clause's first
// range, the vertex arrays of an indexed draw at their base (no index scan), textures at their start and 4 KB on.
// Not covered: the hooks' own guest reads (VKGSRender.cpp lighting / sdsm: their addresses come out of the hooks' decode
// at B's draw); the report and label words B reads (B's own: the zcull reports it wrote, conditional rendering's own
// queries); a clause's base-modifier barriers within the draw (the end's registers are used for every range); push-buffer
// vertex and index data (host memory: an immediate draw's arrays are hashed as a non-indexed draw's, an over-cover).
//
// The queue: A pushes one entry per hashed event (SPSC, A producer, B consumer), keyed by the event's stream position: the
// ring's head before A's post, which is B's `retired` (vd1_split.h g_thr: the ring position after the last entry B ran) when
// B runs that event (one post = one ring entry; a wrap word sits after the previous entry's end, so the two agree across a
// wrap). An entry A could not push (queue full: dropped) shows as missing at B, never as a misaligned compare; an entry whose
// event never reached B (A's post thrown away while the RSX thread stops) has a key below B's and is skipped ("stale").
// An entry also says whether B had run everything A posted before it at A's moment, sampled BEFORE A hashes ("behind": B's
// own guest writes still to come, a transfer or a label, may then explain a difference; "clean": B had run everything
// before, so only another thread, or B's own work outside the stream (a flush request it served, a deferred report), can).
//
// The self-test (VD1_LRTEST=N, off by default): A spoils its hash of every Nth hashed event (its number counted over all
// three kinds) on purpose; B must then see exactly those as different ("forced: seen"), none missed.
//
// vanillad1: X548.3 T2 review L8 (s2t_brief.md (d) 4): "B's own writes" tightened. Each slot's bytes read are hashed in 16 parts
// as well (whole: cap / 16 bytes a part; windows: a window a part; by the bytes read in order, so both sides cut alike when
// their ranges agree), and a fingerprint of each part travels with the slot. A difference B was behind for counts as B's own
// only when the writes of events B ran in between (the log below: each with its named range and stream position) lie over
// every byte B read in every differing part (B's second pass over the slot's ranges with the writes merged), not when one
// write merely overlaps the slot: a game write elsewhere in the same slot is now "unexplained". A slot whose ranges differ
// (not localizable): its whole span, A's and B's, must lie under those writes, or (an indexed draw's vertex array) its
// index slot must have been B's own. The parts' fingerprints are 16 bits: a part that differs with equal fingerprints (one in
// 65536) only makes the difference unexplained.

#include "Emu/RSX/RSXThread.h" // the thread's io map and local memory size (only RSXThread.cpp includes this file)
#include "Emu/RSX/vd1_events.h"
#include "Emu/RSX/rsx_methods.h"
#include "Emu/RSX/Program/ProgramStateCache.h" // the fragment program's length as the analyser reads it
#include "Emu/Memory/vm.h"
#include "util/types.hpp"
#include "util/sysinfo.hpp" // utils::get_tsc_freq (the budget)
#include "util/v128.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace rsx::vd1_lr
{
	using vd1_ticket::event;

	inline constexpr u32 win = 128;             // bytes a window
	inline constexpr u32 queue_size = 1u << 14; // entries (a power of two; ~11 MB, made at the first switch into mode 4)
	inline constexpr u32 max_slots = 38;        // program, index, 16 vertex arrays, 16 textures, 4 vertex textures
	inline constexpr u32 parts = 16;            // vanillad1: X548.3 T2 review L8: a slot's bytes read in parts, a fingerprint each

	// Whole ranges: the most bytes read a slot (the rest of its ranges hashed by address and length only)
	inline constexpr u32 cap_program = 64 * 1024;
	inline constexpr u32 cap_index = 256 * 1024;
	inline constexpr u32 cap_vertex = 1024 * 1024;
	inline constexpr u32 cap_texture = 256 * 1024;
	inline constexpr u32 cap_source = 1024 * 1024;
	inline constexpr u64 default_rate = 2048ull << 20; // VD1_LRFULL unset: 2048 MB a second

	// The kinds hashed, as the counters index them
	enum : u32 { k_end, k_3089, k_0039, k_count };
	inline constexpr const char* kind_names[k_count] = { "end", "3089", "0039" };

	inline u32 kind_index(event k)
	{
		return k == event::end ? k_end : k == event::transfer_3089 ? k_3089 : k == event::transfer_0039 ? k_0039 : k_count;
	}

	inline bool hashed(event k)
	{
		return kind_index(k) != k_count;
	}

	// A slot's id: what (high four bits) and the unit (low four)
	enum : u8 { s_program, s_index, s_vertex, s_ftex, s_vtex, s_source, s_count };
	inline constexpr const char* slot_names[s_count] = { "program", "index", "vertex array", "texture", "vertex texture", "source" };

	inline constexpr u8 slot_id(u8 what, u32 unit)
	{
		return static_cast<u8>((what << 4) | (unit & 15));
	}

	struct slot_t
	{
		u64 h;   // the hash of the slot's ranges (addresses, lengths, bytes)
		u32 ea;  // the lowest address of its ranges (0: none mapped / not translated)
		u32 len; // from ea to the end of its highest range
	};

	struct entry_t
	{
		u64 key;     // the event's stream position: the ring's head before A's post (= B's retired when B runs it)
		u64 a_seq;   // A's number for the hashed event (1, 2, ...; the self-test's spacing)
		u64 b_at_a;  // B's retired at A's moment (the report's "where B was")
		u32 kind;    // k_end / k_3089 / k_0039
		u32 bytes;   // bytes A read
		u16 n;       // slots
		u8 behind;   // 1: B had not run everything A posted before this event at A's moment
		u8 whole;    // 1: whole ranges (B hashes the same way), 0: windows
		u8 forced;   // 1: the self-test spoiled A's hash
		u8 pad[3];
		u8 ids[max_slots];
		slot_t s[max_slots];
		u16 fp[max_slots][parts]; // vanillad1: X548.3 T2 review L8: each slot's parts' fingerprints (which bytes differ)
	};

	struct queue_t
	{
		std::unique_ptr<entry_t[]> data;
		alignas(64) std::atomic<u64> w{ 0 }; // A
		alignas(64) std::atomic<u64> r{ 0 }; // B

		// A's (set by init on the RSX thread while A is parked or not yet started)
		alignas(64) u64 a_seq = 0;
		u64 rate = 0;       // bytes a second of whole ranges (0: windows only; umax: every entry)
		f64 tokens = 0.;    // the budget's bytes in hand
		u64 last_tsc = 0;
		u32 test_n = 0;     // VD1_LRTEST: every Nth hashed event spoiled on purpose (0: off)

		// A, per entry: whole ranges or windows (a token bucket: rate a second, at most a quarter second's worth saved)
		bool take_whole(u64 now)
		{
			if (rate == umax)
			{
				return true;
			}
			if (!rate)
			{
				return false;
			}
			if (last_tsc)
			{
				const f64 per_s = static_cast<f64>(rate);
				tokens = std::min(tokens + static_cast<f64>(now - last_tsc) * per_s / static_cast<f64>(utils::get_tsc_freq()), per_s / 4.);
			}
			last_tsc = now;
			return tokens > 0.;
		}

		void spend(u64 bytes)
		{
			if (rate != umax)
			{
				tokens -= static_cast<f64>(bytes);
			}
		}

		void init()
		{
			if (!data)
			{
				data = std::make_unique<entry_t[]>(queue_size);
			}
			w.store(0);
			r.store(0);
			a_seq = 0;
			tokens = 0.;
			last_tsc = 0;

			const char* f = std::getenv("VD1_LRFULL");
			rate = !f || !*f ? default_rate : !std::strcmp(f, "all") ? u64{umax} : std::strtoull(f, nullptr, 10) << 20;
			const char* t = std::getenv("VD1_LRTEST");
			test_n = t && *t ? static_cast<u32>(std::strtoul(t, nullptr, 10)) : 0u;
		}
	};

	inline queue_t g_q;

	// A's counters (A's thread; never reset while in mode 4: B diffs them against its copy at the last line)
	struct alignas(64) a_ctr_t
	{
		u64 noted[k_count]{};   // entries pushed
		u64 whole[k_count]{};   // of them with whole ranges
		u64 bytes[k_count]{};   // bytes read
		u64 dropped[k_count]{}; // the queue had no room: not hashed, B finds no entry ("missing")
		u64 forced[k_count]{};  // the self-test's spoiled entries
		u64 capped[k_count]{};  // slots whose whole ranges passed their cap
		u64 tsc = 0;
	};
	static_assert(sizeof(a_ctr_t) % 8 == 0 && std::is_trivially_copyable_v<a_ctr_t>);

	// B's counters (B's thread; reset at each line)
	struct b_ctr_t
	{
		u64 compared[k_count]{};
		u64 bytes[k_count]{};
		u64 clean[k_count]{};      // different, B had run everything before at A's moment
		u64 behind[k_count]{};     // different, B behind at A's moment
		u64 behind_own[k_count]{}; // of those: every differing slot holds a write of B's own from an event it ran in between
		u64 ranges[k_count]{};     // of the differences: B's own ranges were not A's (B's file, or the index data, other)
		u64 missing[k_count]{};    // no entry from A (A dropped it)
		u64 stale = 0;             // entries skipped: their event never reached B
		u64 wlog_short = 0;        // B's write log no longer reached back to A's moment (a "behind" one then counted as not B's)
		u64 forced_seen = 0;       // self-test: spoiled entries B found different
		u64 forced_missed = 0;     // self-test: spoiled entries B found equal (the check is blind)
		u64 off_spacing = 0;       // self-test on: differences on entries A did not spoil (real ones)
		u64 tsc = 0;
		// vanillad1: X548.3 (f) 2: the unexplained differences (clean, or behind with no write of B's own there; the self-test's
		// left out) by the type of the slot the line names (the first one no write of B's own covers), every kind together
		u64 unexpl_slot[s_count]{};
		// ... and the texture cache over that slot's range (B's, else A's) at B's moment (vd1_tcq, VKPresent.cpp's probe: the
		// sections in the range, not dirty, under the cache's reader lock): none; over part of it; the whole range inside one; of
		// those a render target or blit destination (framebuffer_storage / blit_engine_dst), flushable (GPU-written, not yet
		// written back), locked; not asked (no probe yet, another renderer, or no range)
		u64 tc_none = 0, tc_overlap = 0, tc_inside = 0, tc_target = 0, tc_flushable = 0, tc_locked = 0, tc_unasked = 0;
	};

	inline a_ctr_t g_ca;      // A's
	inline a_ctr_t g_ca_last; // B's copy at the last line
	inline b_ctr_t g_cb;      // B's

	// The first three unexplained differences since the switch into mode 4 (B's), named in every line: clean ones, and behind
	// ones with a slot no write of B's own covers
	struct first_t
	{
		u64 key;     // the stream position A posted at and B ran it at
		u64 b_at_a;  // B's position at A's moment (= key: B caught up)
		u64 a_head;  // A's head when B ran it
		u64 a_seq;
		u32 kind;
		u32 a_ea, a_len, b_ea, b_len;
		u8 id;
		u8 a_has, b_has; // A / B had the slot (the slot lists can differ in length)
		u8 forced;
		u8 ranges;
	};
	inline first_t g_first[3]{};
	inline u32 g_first_n = 0;

	// vanillad1: X548.3 (f) 2: a window's tally of differences by key (B's thread only; cleared at each line). Open addressing,
	// key 0 = empty (the keys below always set bit 0); a full table counts the rest as untallied. Each cell keeps the first
	// values seen (a, b, c) and how often a later one brought another pair (varied).
	struct tally_t
	{
		static constexpr u32 size = 512; // a power of two
		struct cell_t
		{
			u64 key;
			u32 count;
			u32 varied;
			u32 a, b, c;
		};
		cell_t cells[size]{};
		u32 used = 0;
		u64 untallied = 0;

		void add(u64 key, u32 a, u32 b, u32 c)
		{
			u32 i = static_cast<u32>((key * 0x9e3779b97f4a7c15ull) >> 55) & (size - 1);
			for (u32 n = 0; n < size; ++n, i = (i + 1) & (size - 1))
			{
				cell_t& x = cells[i];
				if (x.key == key)
				{
					x.count++;
					x.varied += x.a != a || x.b != b;
					return;
				}
				if (!x.key)
				{
					if (used >= size - size / 8) // kept below 7/8 full: the probe stays short
					{
						break;
					}
					x = { key, 1, 0, a, b, c };
					used++;
					return;
				}
			}
			untallied++;
		}

		// The n cells with the highest counts among those `pick` accepts, highest first, into out (returns how many)
		template <typename Pick>
		u32 top(u32 n, const cell_t** out, Pick&& pick) const
		{
			u32 k = 0;
			for (const cell_t& x : cells)
			{
				if (!x.key || !pick(x))
				{
					continue;
				}
				u32 j = k < n ? k++ : n;
				if (j == n && x.count <= out[n - 1]->count)
				{
					continue;
				}
				j = std::min(j, n - 1);
				while (j > 0 && out[j - 1]->count < x.count)
				{
					out[j] = out[j - 1];
					--j;
				}
				out[j] = &x;
			}
			return k;
		}

		void clear()
		{
			if (used)
			{
				std::memset(cells, 0, sizeof(cells));
			}
			used = 0;
			untallied = 0;
		}
	};

	// The late-read check's: key = B's address (else A's) << 32 | slot id << 8 | kind << 4 | 1; a = the range's length, b = the
	// texture cache's answer (vd1_tcq bits), c = 1 when B was behind
	inline tally_t g_lr_tally;
	// The early-read check's (its B side is in RSXThread.cpp beside lr_*; kept here, the one file only RSXThread.cpp includes):
	// key = the first differing word's address << 32 | site << 8 | 2 when gated | 1; a = A's value, b = B's value, c = the class
	inline tally_t g_er_tally;

	// B's own guest writes from the events it runs in mode 4 (lr_check_b sees every payload event), by the event's stream
	// position: a difference B was behind for is B's own when a write of an event B ran between A's moment and its own
	// ([b_at_a, key)) covers the slot. Writes outside the stream (a flush request served, a deferred zcull report, the
	// flip's own words) are not here.
	struct b_write_t
	{
		u64 pos;
		u32 ea;
		u32 len;
		u32 kind; // vanillad1: X548.3 T2 review L8: the event (its named range: what wrote there)
	};
	inline constexpr u32 wlog_size = 1u << 16; // vanillad1: X548.3 T2 early-read: A runs far ahead (8192 was short)
	inline b_write_t g_wlog[wlog_size]{};
	inline u64 g_wlog_n = 0;

	inline void reset_counters()
	{
		g_ca = {};
		g_ca_last = {};
		g_cb = {};
		g_first_n = 0;
		g_wlog_n = 0;
		g_lr_tally.clear(); // vanillad1: X548.3 (f) 2
		g_er_tally.clear();
	}

	// vanillad1: X548.3 T2 review L8: the writes of the events B ran at stream positions in [from, to), merged into sorted ranges
	// (B's, built once per difference); `known` is false when the log (the last wlog_size writes) no longer reaches back to from
	struct cover_t
	{
		std::vector<std::pair<u64, u64>> iv; // [lo, hi), sorted, disjoint
		bool known = true;

		void build(u64 from, u64 to)
		{
			iv.clear();
			const u64 n = g_wlog_n, oldest = n > wlog_size ? n - wlog_size : 0;
			bool reached = oldest == 0;
			for (u64 i = n; i > oldest; --i)
			{
				const b_write_t& w = g_wlog[(i - 1) % wlog_size];
				if (w.pos < from)
				{
					reached = true; // B runs in stream order: everything older is before A's moment
					break;
				}
				if (w.pos < to)
				{
					iv.emplace_back(w.ea, u64{w.ea} + w.len);
				}
			}
			known = reached;

			std::sort(iv.begin(), iv.end());
			usz m = 0;
			for (usz i = 0; i < iv.size(); ++i)
			{
				if (m && iv[i].first <= iv[m - 1].second)
				{
					iv[m - 1].second = std::max(iv[m - 1].second, iv[i].second);
				}
				else
				{
					iv[m++] = iv[i];
				}
			}
			iv.resize(m);
		}

		// [lo, hi) wholly under the writes
		bool covers(u64 lo, u64 hi) const
		{
			auto it = std::upper_bound(iv.begin(), iv.end(), lo, [](u64 v, const std::pair<u64, u64>& p) { return v < p.first; });
			if (it == iv.begin())
			{
				return false;
			}
			--it;
			return it->second >= hi;
		}
	};

	// The newest write of an event B ran in [from, to) over [lo, hi) (the early-read check names it), nullptr if none
	inline const b_write_t* b_write_over(u64 from, u64 to, u64 lo, u64 hi)
	{
		const u64 n = g_wlog_n, oldest = n > wlog_size ? n - wlog_size : 0;
		for (u64 i = n; i > oldest; --i)
		{
			const b_write_t& w = g_wlog[(i - 1) % wlog_size];
			if (w.pos < from)
			{
				break;
			}
			if (w.pos < to && w.ea <= lo && hi <= u64{w.ea} + w.len)
			{
				return &w;
			}
		}
		return nullptr;
	}

	// ---- the hash ----

	inline constexpr u64 k_mul = 0x9E3779B97F4A7C15ull;

	inline u64 mix(u64 h, u64 v)
	{
		h = (h ^ v) * k_mul;
		return h ^ (h >> 29);
	}

	// n bytes at p: four lanes of 8 bytes (no chain through every word), then the tail
	inline u64 bulk(const u8* p, u32 n, u64 seed)
	{
		u64 a = seed, b = seed ^ 0x6a09e667f3bcc908ull, c = seed ^ 0xbb67ae8584caa73bull, d = seed ^ 0x3c6ef372fe94f82bull;
		u32 i = 0;
		for (; i + 32 <= n; i += 32)
		{
			u64 v[4];
			std::memcpy(v, p + i, 32);
			a = std::rotl((a ^ v[0]) * k_mul, 31);
			b = std::rotl((b ^ v[1]) * k_mul, 31);
			c = std::rotl((c ^ v[2]) * k_mul, 31);
			d = std::rotl((d ^ v[3]) * k_mul, 31);
		}
		u64 h = mix(mix(mix(a, b), c), d);
		for (; i + 8 <= n; i += 8)
		{
			u64 v;
			std::memcpy(&v, p + i, 8);
			h = mix(h, v);
		}
		if (i < n)
		{
			u64 v = 0;
			std::memcpy(&v, p + i, n - i);
			h = mix(h, v);
		}
		return mix(h, n);
	}

	// One entry's slots, built in place (A: in the queue's entry; B: in its own)
	// vanillad1: X548.3 T2 review L8: the bytes go into the slot's parts (part = cap / parts bytes whole, a window windowed; the
	// last part takes the rest), each with its own hash; the slot's hash folds the parts in. With `cover` (B's second pass, only
	// for a difference B was behind for) nothing is hashed: per slot, the parts holding a byte the merged writes do not lie over
	struct builder_t
	{
		entry_t& e;
		const bool whole;
		const cover_t* const cover;
		u64 bytes = 0;   // bytes read (whole and windows)
		u32 capped = 0;  // slots whose whole ranges passed their cap
		u16 uncovered[max_slots]{}; // the cover pass: per slot (in slot order), the parts with a byte no write lies over

		// the open slot
		u8 id = 0;
		u32 left = 0;    // whole: bytes the slot may still read
		u64 h = 0, lo = 0, hi = 0;
		bool any = false, over = false;
		u32 part = win;  // bytes a part
		u64 off = 0;     // bytes read so far in the slot
		u64 ph[parts]{}; // the parts' hashes
		u16 unc = 0;

		builder_t(entry_t& out, bool w, const cover_t* cv = nullptr) : e(out), whole(w), cover(cv)
		{
			e.n = 0;
		}

		void open(u8 slot, u32 cap)
		{
			id = slot;
			left = cap;
			h = mix(0xcbf29ce484222325ull, slot);
			lo = hi = 0;
			any = over = false;
			part = whole ? std::max<u32>(cap / parts, 1) : win;
			off = 0;
			unc = 0;
			for (u32 k = 0; k < parts; ++k)
			{
				ph[k] = mix(h, k);
			}
		}

		// n mapped bytes at ea (the caller checked them) into the slot's parts, in the order read
		void feed(u32 ea, u32 n)
		{
			const u8* const p = cover ? nullptr : vm::get_super_ptr<u8>(ea);
			for (u32 done = 0; done < n;)
			{
				const u32 k = static_cast<u32>(std::min<u64>(off / part, parts - 1));
				const u32 take = k == parts - 1 ? n - done : static_cast<u32>(std::min<u64>(n - done, (u64{k} + 1) * part - off));
				if (cover)
				{
					if (!cover->covers(u64{ea} + done, u64{ea} + done + take))
					{
						unc |= static_cast<u16>(1u << k);
					}
				}
				else
				{
					ph[k] = bulk(p + done, take, ph[k]);
				}
				done += take;
				off += take;
			}
			bytes += n;
		}

		void window(u32 ea, u32 n)
		{
			if (vm::check_addr(ea, 0, n))
			{
				feed(ea, n);
			}
			else
			{
				h = mix(h, 0xdead);
			}
		}

		// A range of the open slot: [at, at + len). Whole: its bytes up to what the slot may still read (returns that many, 0
		// if not mapped or the cap is spent); windows: its first and last window (returns 0)
		u32 span(u64 at, u64 len)
		{
			h = mix(h, at);
			h = mix(h, len);
			if (!at || !len || at + len > 0x1'0000'0000ull)
			{
				h = mix(h, 0xdead);
				return 0;
			}

			const u32 ea = static_cast<u32>(at);
			lo = any ? std::min(lo, at) : at;
			hi = any ? std::max(hi, at + len) : at + len;
			any = true;

			if (whole)
			{
				const u32 n = static_cast<u32>(std::min<u64>(len, left));
				over |= n < len;
				if (!n)
				{
					return 0;
				}
				if (!vm::check_addr(ea, 0, n))
				{
					h = mix(h, 0xdead);
					return 0;
				}
				feed(ea, n);
				left -= n;
				return n;
			}

			window(ea, static_cast<u32>(std::min<u64>(len, win)));
			if (len > win)
			{
				window(static_cast<u32>(at + len - win), win);
			}
			return 0;
		}

		void close()
		{
			if (e.n >= max_slots) [[unlikely]]
			{
				return; // never: max_slots counts every slot an entry can have
			}
			for (u32 k = 0; k < parts; ++k)
			{
				h = mix(h, ph[k]);
				e.fp[e.n][k] = static_cast<u16>(ph[k] >> 48);
			}
			uncovered[e.n] = unc;
			e.ids[e.n] = id;
			e.s[e.n] = { h, static_cast<u32>(lo), static_cast<u32>(std::min<u64>(hi - lo, u32{umax})) };
			e.n++;
			capped += over;
		}
	};

	// ---- what the back half reads ----

	// A quiet translation (rsx::get_address logs an error on a bad offset; this side must never log): local memory and the
	// main memory's io map only, else 0 (not hashed, by both sides alike)
	template <typename T>
	inline u32 quiet_address(T* thr, u32 offset, u32 location)
	{
		switch (location)
		{
		case CELL_GCM_LOCATION_LOCAL:
		case CELL_GCM_CONTEXT_DMA_MEMORY_FRAME_BUFFER:
			return offset < thr->local_mem_size ? rsx::constants::local_mem_base + offset : 0;
		case CELL_GCM_LOCATION_MAIN:
		case CELL_GCM_CONTEXT_DMA_MEMORY_HOST_BUFFER:
		{
			const u32 ea = thr->iomap_table.get_addr(offset);
			return ea == umax ? 0 : ea;
		}
		default:
			return 0;
		}
	}

	// The fragment program's bytes from ea as analyse_fragment_program reads them (ProgramStateCache.cpp): the start scan
	// (slots with no opcode; a NOP with END is the whole program; vd1_fp_scan_cap slots without a start end the scan, as the
	// capped scan stops), then the instructions up to the one with END, a constant's slot after an instruction that reads one.
	// Bounded by cap_program and by the mapping (each 16-byte slot checked): where it stops, both sides stop alike.
	inline u32 fp_length(u32 ea)
	{
		using fpu = program_hash_util::fragment_program_utils;
		if (!ea)
		{
			return 0;
		}

		const auto load = [ea](u32 slot, v128& out)
		{
			const u64 a = u64{ea} + u64{slot} * 16;
			if (!vm::check_addr(a, 0, 16))
			{
				return false;
			}
			std::memcpy(&out, vm::get_super_ptr<u8>(static_cast<u32>(a)), 16);
			return true;
		};

		constexpr u32 max_slots_fp = cap_program / 16;
		constexpr u32 start_cap = static_cast<u32>(fpu::vd1_fp_scan_cap);
		v128 inst;
		u32 i = 0;
		for (;; ++i)
		{
			if (i == start_cap || !load(i, inst))
			{
				return i * 16;
			}
			if ((inst._u32[0] >> 16) & 0x3f)
			{
				break; // the program starts here
			}
			if ((inst._u32[0] >> 8) & 0x1)
			{
				return (i + 1) * 16; // the NOP program
			}
		}

		while (i < max_slots_fp)
		{
			if (!load(i, inst))
			{
				return i * 16;
			}
			const bool end = (inst._u32[0] >> 8) & 0x1;
			i += fpu::is_any_src_constant(inst) ? 2 : 1;
			if (end)
			{
				break;
			}
		}
		return std::min(i, max_slots_fp) * 16;
	}

	// The clause's ranges with a count (through its ticket form, draw_clause::vd1_pack: ten header words, [0] the number of
	// ranges, then the ranges as draw_range_t {command_data_offset, first, count}); the side's own thread-local list
	struct range_t
	{
		u32 first, count;
	};

	inline const std::vector<range_t>& clause_ranges(const rsx::draw_clause& c)
	{
		static_assert(sizeof(rsx::draw_range_t) == 12);
		thread_local std::vector<u32> words;
		thread_local std::vector<range_t> out;
		words.resize(c.vd1_pack_words());
		c.vd1_pack(words.data());
		out.clear();
		const u32 n = words[0];
		for (u32 i = 0; i < n; ++i)
		{
			const u32* r = &words[10 + i * 3];
			if (r[2])
			{
				out.push_back({ r[1], r[2] });
			}
		}
		return out;
	}

	// The min and max index of `bytes` big-endian indices of ts bytes at p (the restart index skipped when enabled)
	inline void index_minmax(const u8* p, u32 bytes, u32 ts, bool restart, u32 restart_index, u32& mn, u32& mx)
	{
		for (u32 i = 0; i + ts <= bytes; i += ts)
		{
			const u32 v = ts == 4 ? (u32{p[i]} << 24 | u32{p[i + 1]} << 16 | u32{p[i + 2]} << 8 | u32{p[i + 3]}) : (u32{p[i]} << 8 | u32{p[i + 1]});
			if (restart && v == restart_index)
			{
				continue;
			}
			mn = std::min(mn, v);
			mx = std::max(mx, v);
		}
	}

	// A texture's level-0 bytes (every cube face and depth slice), worked out quietly: rsx::get_texture_size logs a bad pitch,
	// throws on an unknown format and ensure()s a mip count, and an enabled unit the program never samples may hold anything
	template <typename Tex>
	inline u64 level0_bytes(const Tex& t)
	{
		const u32 fmt = t.format();
		const u32 base = fmt & ~(CELL_GCM_TEXTURE_LN | CELL_GCM_TEXTURE_UN);
		const u64 w = std::max<u32>(t.width(), 1), h = std::max<u32>(t.height(), 1);
		const u64 layers = u64{t.cubemap() ? 6u : 1u} * std::max<u32>(t.depth(), 1);
		const bool dxt = base == CELL_GCM_TEXTURE_COMPRESSED_DXT1 || base == CELL_GCM_TEXTURE_COMPRESSED_DXT23 ||
			base == CELL_GCM_TEXTURE_COMPRESSED_DXT45;

		if ((fmt & CELL_GCM_TEXTURE_LN) && t.pitch())
		{
			return u64{t.pitch()} * (dxt ? (h + 3) / 4 : h) * layers;
		}
		if (dxt)
		{
			return ((w + 3) / 4) * ((h + 3) / 4) * (base == CELL_GCM_TEXTURE_COMPRESSED_DXT1 ? 8 : 16) * layers;
		}

		u64 texel = 4;
		switch (base)
		{
		case CELL_GCM_TEXTURE_B8:
			texel = 1;
			break;
		case CELL_GCM_TEXTURE_A1R5G5B5:
		case CELL_GCM_TEXTURE_A4R4G4B4:
		case CELL_GCM_TEXTURE_R5G6B5:
		case CELL_GCM_TEXTURE_G8B8:
		case CELL_GCM_TEXTURE_COMPRESSED_B8R8_G8R8:
		case CELL_GCM_TEXTURE_COMPRESSED_R8B8_R8G8:
		case CELL_GCM_TEXTURE_R6G5B5:
		case CELL_GCM_TEXTURE_DEPTH16:
		case CELL_GCM_TEXTURE_DEPTH16_FLOAT:
		case CELL_GCM_TEXTURE_X16:
		case CELL_GCM_TEXTURE_R5G5B5A1:
		case CELL_GCM_TEXTURE_COMPRESSED_HILO8:
		case CELL_GCM_TEXTURE_COMPRESSED_HILO_S8:
		case CELL_GCM_TEXTURE_D1R5G5B5:
			texel = 2;
			break;
		case CELL_GCM_TEXTURE_W16_Z16_Y16_X16_FLOAT:
			texel = 8;
			break;
		case CELL_GCM_TEXTURE_W32_Z32_Y32_X32_FLOAT:
			texel = 16;
			break;
		default:
			break; // 4 bytes: A8R8G8B8, the 24-bit depths, Y16_X16 (and float), X32_FLOAT, D8R8G8B8, anything unknown
		}
		return w * h * texel * layers;
	}

	// What a draw reads (the end event), from a register file
	template <typename T>
	inline void hash_draw(builder_t& b, T* thr, const rsx_state& r)
	{
		{
			const auto [off, loc] = r.shader_program_address();
			const u32 ea = quiet_address(thr, off, loc);
			b.open(slot_id(s_program, 0), cap_program);
			b.span(ea, b.whole ? fp_length(ea) : 2 * win);
			b.close();
		}

		const auto& cl = r.current_draw_clause;
		const auto& rg = clause_ranges(cl);
		const usz nr = b.whole ? rg.size() : std::min<usz>(rg.size(), 1);
		const bool indexed = cl.command == rsx::draw_command::indexed && !cl.is_immediate_draw;

		// Indexed: the index ranges, and (whole) the min / max index over them
		u32 vmin = umax, vmax = 0;
		if (indexed)
		{
			const u32 ts = r.index_type() == rsx::index_array_type::u32 ? 4u : 2u;
			const u32 base = quiet_address(thr, r.index_array_address(), r.index_array_location()) & (0u - ts);
			const bool restart = r.restart_index_enabled();
			const u32 restart_index = r.restart_index();
			b.open(slot_id(s_index, 0), cap_index);
			for (usz i = 0; i < nr; ++i)
			{
				const u64 at = base ? u64{base} + u64{rg[i].first} * ts : 0;
				if (const u32 got = b.span(at, u64{rg[i].count} * ts))
				{
					index_minmax(vm::get_super_ptr<u8>(static_cast<u32>(at)), got, ts, restart, restart_index, vmin, vmax);
				}
			}
			b.close();
		}

		if (cl.command != rsx::draw_command::inlined_array)
		{
			const u32 inputs = r.vertex_attrib_input_mask();
			const u32 modulo_mask = r.frequency_divider_operation_mask();
			const u32 base_index = r.vertex_data_base_index();
			for (u32 i = 0; i < 16; ++i)
			{
				const auto& info = r.vertex_arrays_info[i];
				if (!(inputs & (1u << i)) || !info.size())
				{
					continue;
				}

				const u32 ea = quiet_address(thr, rsx::get_vertex_offset_from_base(r.vertex_data_base_offset(), info.offset() & 0x7fffffff), info.offset() >> 31);
				const u32 stride = info.stride();
				const u32 freq = info.frequency();
				const bool modulo = (modulo_mask >> i) & 1;

				// Elements lo..hi (inclusive) of this array, the frequency divider applied as stock's vertex range does
				const auto elements = [&](u64 lo, u64 hi)
				{
					if (freq > 1)
					{
						if (modulo)
						{
							if (hi >= freq)
							{
								lo = 0;
								hi = freq - 1;
							}
						}
						else
						{
							lo /= freq;
							hi = (hi + freq - 1) / freq;
						}
					}
					b.span(ea ? u64{ea} + lo * stride : 0, stride ? (hi - lo + 1) * stride : 16);
				};

				b.open(slot_id(s_vertex, i), cap_vertex);
				if (!indexed)
				{
					for (usz k = 0; k < nr; ++k)
					{
						elements(rg[k].first, u64{rg[k].first} + rg[k].count - 1);
					}
				}
				else if (vmin <= vmax && rsx::get_index_from_base(vmin, base_index) <= rsx::get_index_from_base(vmax, base_index))
				{
					elements(rsx::get_index_from_base(vmin, base_index), rsx::get_index_from_base(vmax, base_index));
				}
				else
				{
					b.span(ea, win); // windows (no index scan), or no index read: the array's first window at its base
				}
				b.close();
			}
		}

		for (u32 i = 0; i < 16; ++i)
		{
			const auto& tex = r.fragment_textures[i];
			if (!tex.enabled())
			{
				continue;
			}
			const u32 ea = quiet_address(thr, tex.offset(), tex.location());
			b.open(slot_id(s_ftex, i), cap_texture);
			if (b.whole)
			{
				b.span(ea, level0_bytes(tex));
			}
			else
			{
				b.span(ea, win); // texture data the SPUs write is written whole: its start and 4 KB on
				b.span(ea ? u64{ea} + 4096 : 0, win);
			}
			b.close();
		}

		for (u32 i = 0; i < 4; ++i)
		{
			const auto& tex = r.vertex_textures[i];
			if (!tex.enabled())
			{
				continue;
			}
			const u32 ea = quiet_address(thr, tex.offset(), tex.location());
			b.open(slot_id(s_vtex, i), cap_texture);
			b.span(ea, b.whole ? level0_bytes(tex) : u64{win});
			b.close();
		}
	}

	// What a transfer reads (from its payload: A's translations, the same words on both sides)
	template <typename T>
	inline void hash_payload(builder_t& b, T* thr, event kind, const u32* payload, u32 words)
	{
		b.open(slot_id(s_source, 0), cap_source);
		if (kind == event::transfer_3089)
		{
			const auto p = vd1_ev::read_payload<vd1_ev::transfer_3089_t>(payload, words);
			b.span(p.src_address, u64{p.in_offset} + p.data_length);
		}
		else if (kind == event::transfer_0039)
		{
			const auto p = vd1_ev::read_payload<vd1_ev::transfer_0039_t>(payload, words);
			const u32 ea = quiet_address(thr, p.src_offset, p.src_dma);
			const u64 line = u64{p.line_length} * std::max<u32>(p.in_format, 1); // nv0039.cpp: in_width_in_bytes
			if (!p.line_count || !line)
			{
				b.span(0, 0);
			}
			else if (p.line_count == 1 || static_cast<s64>(p.in_pitch) == static_cast<s64>(line))
			{
				b.span(ea, u64{p.line_count} * line);
			}
			else
			{
				// line by line (B's read is the span of the lines; their gaps are not read); windows: the first and the last
				const u32 count = b.whole ? p.line_count : 2u;
				for (u32 k = 0; k < count; ++k)
				{
					const u32 l = b.whole || k == 0 ? k : p.line_count - 1;
					const s64 at = static_cast<s64>(ea) + static_cast<s64>(l) * p.in_pitch;
					b.span(ea && at > 0 ? static_cast<u64>(at) : 0, line);
				}
			}
		}
		b.close();
	}

	// B, every payload event it runs in mode 4: the guest range the event's back half writes, if it writes one, logged under
	// the event's stream position (over-covered where the exact extent takes the back half's own decode: a blit's rows, a
	// swizzled destination). Labels, reports and notifies: 16 bytes at their address; NV308A: its words; the transfers: their
	// destination.
	// vanillad1: X548.3 T2 review E1: also what the lazy fences register for the acquire to wait on (vd1_athread.h 'C' / 'H'):
	// the RSX context area (driver info, the flip label, reports) for the FIFO's flips, the driver queue and a user command;
	// GET and REF for the reference; and the held NV0039 copy (nv0039.cpp vd1_release_held) at every event whose back half
	// may release it (a flip, the next NV0039, an NV308A word: the lighting word's hook), logged while B still holds it. B's
	// own struct on B's thread: no race. Not logged: the hooks' other writes (sdsm's SPU-job retire), the async flip's.
	template <typename T>
	inline void note_b_write(T* thr, event kind, const u32* payload, u32 words, u64 pos)
	{
		const auto log = [&](u64 at, u64 n)
		{
			if (at && n && at < 0x1'0000'0000ull)
			{
				g_wlog[g_wlog_n++ % wlog_size] = { pos, static_cast<u32>(at), static_cast<u32>(std::min<u64>(n, u32{umax})), static_cast<u32>(kind) };
			}
		};

		if (kind == event::flip_in_list || kind == event::flip_command || kind == event::transfer_0039 || kind == event::inline_308a)
		{
			if (const auto& h = thr->m_vd1_nv0039_held; h.state == vd1_nv0039_args::held && h.out_pitch > 0 && h.line_count)
			{
				log(h.dst, u64(h.out_pitch) * (h.line_count - 1) + u64{h.line_length} * h.out_format);
			}
		}

		u64 ea = 0, len = 0;
		switch (kind)
		{
		case event::flip_in_list:
		case event::flip_command:
		case event::queue_event:
		case event::user_command:
			ea = thr->dma_address; // vanillad1: X548.3 T2 review E1: as vd1_at::lz_add_context
			len = 0x300000;
			break;
		case event::reference:
			ea = u64{thr->dma_address} + ::offset32(&RsxDmaControl::get); // vanillad1: X548.3 T2 review E1: GET and REF
			len = 8;
			break;
		case event::label_406e:
		case event::label_backend:
		case event::label_texread:
		{
			const auto p = vd1_ev::read_payload<vd1_ev::label_t>(payload, words);
			if (p.flags & vd1_ev::label_write)
			{
				ea = p.addr;
				len = 16;
			}
			break;
		}
		case event::report_get:
			ea = vd1_ev::read_payload<vd1_ev::report_get_t>(payload, words).address;
			len = 16;
			break;
		case event::notify:
			ea = vd1_ev::read_payload<vd1_ev::notify_t>(payload, words).addr;
			len = 16;
			break;
		case event::inline_308a:
		{
			const auto p = vd1_ev::read_payload<vd1_ev::inline_308a_t>(payload, words);
			ea = p.dst_address;
			len = u64{p.count} * 4;

			// vanillad1: X548.3 T2 review I3: the hooks' own range (the lighting swap's tile counter: rsx::thread::vd1_hook_writes,
			// the rule the I-cut registers as 'G'), read from guest memory now, at B's moment before the back half; the held copy is
			// logged above
			constexpr u32 head = sizeof(vd1_ev::inline_308a_t) / 4;
			if (p.format == 0 && p.count == 1 && words > head)
			{
				typename T::vd1_hook_writes_t hw{};
				if (thr->vd1_hook_writes(p.dst_address, payload[head], hw) && hw.lo < hw.hi)
				{
					log(hw.lo, hw.hi - hw.lo);
				}
			}
			break;
		}
		case event::transfer_3089:
		{
			const auto p = vd1_ev::read_payload<vd1_ev::transfer_3089_t>(payload, words);
			ea = p.dst_address;
			len = u64{p.out_offset} + u64{p.out_pitch} * std::max(p.out_h, p.clip_y + p.clip_h) + u64{p.out_w} * p.out_bpp;
			break;
		}
		case event::transfer_0039:
		{
			const auto p = vd1_ev::read_payload<vd1_ev::transfer_0039_t>(payload, words);
			const u64 line = u64{p.line_length} * std::max<u32>(p.out_format, 1);
			const u64 rows = p.line_count ? p.line_count - 1 : 0;
			const s64 start = static_cast<s64>(quiet_address(thr, p.dst_offset, p.dst_dma)) + (p.out_pitch < 0 ? static_cast<s64>(rows) * p.out_pitch : 0);
			ea = start > 0 ? static_cast<u64>(start) : 0;
			len = rows * static_cast<u64>(p.out_pitch < 0 ? -static_cast<s64>(p.out_pitch) : p.out_pitch) + line;
			break;
		}
		default:
			return;
		}

		log(ea, len);
	}
}
