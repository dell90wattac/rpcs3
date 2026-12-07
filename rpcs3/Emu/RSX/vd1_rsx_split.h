#pragma once

// vanillad1: X527.18 SPLIT (live SP41), stage 1 of splitting the RSX thread (re/notes/X527.18/rsx_split.md): counters that
// price each candidate cut on the running game, and the ordered queue a later stage hands work through. No work moves yet.
//   SP41=1  counters: run_FIFO's busy time against the time inside method handlers (the draw's end() always, every other
//           handler one word in 8, scaled), so fetch-and-parse = the rest (candidate a); the descriptor flush the RSX thread
//           still does per submit (b); the index scans and vertex copies (c); and how often a split thread would have to stop
//           and wait (semaphore acquires and releases, references, reports, transfers, flips).
//   SP41=2  as 1, and every method word also goes through the queue (pushed and popped on the RSX thread itself, compared):
//           the format and the per-word cost a decode thread's consumer would pay, with nothing reordered.
//   SP41=0  nothing (one flag load per run_FIFO call and per counted site).
// One line every 10 s: "vanillad1: SPLIT 10s".

#include "util/types.hpp"
#include "util/tsc.hpp"
#include "Emu/vd1_live.h"

#include <array>
#include <atomic>

namespace rsx::vd1_split
{
	struct counters
	{
		// RSX thread only (run_FIFO, the vertex upload): plain fields
		u64 fifo_tsc = 0;            // run_FIFO calls that dispatched methods: entry to exit
		u64 end_tsc = 0;             // inside NV4097_SET_BEGIN_END handlers (the draw's end(), begin)
		u64 other_tsc_sampled = 0;   // inside every other handler, one word in 8
		u64 b_other_tsc_sampled = 0; // vanillad1: X548.3 SPLIT AB: the part of other_tsc_sampled in the back half's handlers
		u64 words = 0;               // method words dispatched
		u64 sampled_words = 0;
		u64 index_tsc = 0;           // write_index_array_data_to_buffer
		u64 vertex_tsc = 0;          // write_vertex_data_to_memory
		u64 acquires = 0;            // NV406E_SEMAPHORE_ACQUIRE: a decode thread must stop here
		u64 releases = 0;            // NV406E / NV4097 semaphore releases: guest memory written
		u64 references = 0;          // NV406E_SET_REFERENCE
		u64 reports = 0;             // NV4097_GET_REPORT
		u64 transfers = 0;           // NV0039 buffer notify, NV3089 image in
		u64 flips = 0;               // GCM_FLIP_COMMAND
		u64 queue_words = 0;         // SP41=2: words through the queue
		u64 queue_differ = 0;        // SP41=2: a word that came back different (must stay 0)
		u64 last_log_us = 0;
		u32 sample_tick = 0;

		// Any thread (queue_submit may run on the submit worker): atomics
		std::atomic<u64> flush_tsc_rsx{0};   // descriptors::flush() inside queue_submit on the RSX thread
		std::atomic<u64> flush_calls_rsx{0};
	};

	inline counters& ctr()
	{
		static counters s;
		return s;
	}

	// The field to add a timed scope to while SP41 is on, else null (nothing timed)
	inline u64* field_if_on(u64& field)
	{
		return vd1::live(vd1::lf::SP41) ? &field : nullptr;
	}

	// Adds its scope's cycles to *acc (when acc is not null)
	struct scoped_tsc
	{
		u64* acc;
		u64 t0;

		explicit scoped_tsc(u64* a) : acc(a), t0(a ? utils::get_tsc() : 0) {}
		~scoped_tsc() { if (acc) *acc += utils::get_tsc() - t0; }
		scoped_tsc(const scoped_tsc&) = delete;
		scoped_tsc& operator=(const scoped_tsc&) = delete;
	};

	// The ordered queue between two threads: one producer, one consumer, fixed capacity (a power of two). push() fails when
	// full and pop() when empty; neither blocks. Stage 1 runs both ends on the RSX thread (SP41=2).
	template <typename T, u32 Capacity>
	struct spsc_ring
	{
		static_assert(Capacity && (Capacity & (Capacity - 1)) == 0);

		alignas(64) std::atomic<u32> head{0}; // written by the producer
		alignas(64) std::atomic<u32> tail{0}; // written by the consumer
		alignas(64) std::array<T, Capacity> items{};

		bool push(const T& v)
		{
			const u32 h = head.load(std::memory_order_relaxed);
			if (h - tail.load(std::memory_order_acquire) == Capacity)
			{
				return false;
			}
			items[h & (Capacity - 1)] = v;
			head.store(h + 1, std::memory_order_release);
			return true;
		}

		bool pop(T& out)
		{
			const u32 t = tail.load(std::memory_order_relaxed);
			if (t == head.load(std::memory_order_acquire))
			{
				return false;
			}
			out = items[t & (Capacity - 1)];
			tail.store(t + 1, std::memory_order_release);
			return true;
		}
	};

	// One method word as a decode thread would hand it on
	struct method_word
	{
		u32 reg;
		u32 value;
	};

	inline spsc_ring<method_word, 4096>& word_queue()
	{
		static spsc_ring<method_word, 4096> s;
		return s;
	}
}
