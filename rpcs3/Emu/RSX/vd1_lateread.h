#pragma once

// vanillad1: X548.3 T2 (s2t_brief.md "T2, the threads", "Checks to build in"; s2_plan.md S2.5): the late-read check, SP80=4
// (mode 4 = mode 3, the two threads, plus this). With two threads B reads guest memory later than stock did: stock read it
// at the method (A's moment, in mode 3 the post), B reads it when it runs the event. A write by another thread in between
// (an SPU job, a PPU) would give B other bytes than stock saw. The check: at the post A hashes the guest memory the event's
// back half will read (windows of it, below); B hashes the same at its moment, just before the back half, and compares.
// 0 different over hours, loads and fights is S2's mark (split.md).
//
// What is hashed (windows of `win` bytes, read through the unprotected mapping vm::get_super_ptr, so the check never faults
// and never moves the texture cache; a range not mapped is skipped by both sides alike):
//   end (a draw): the fragment program (its first two windows), the index array's first window (indexed draws), each enabled
//     vertex array's first window at its base, each enabled fragment and vertex texture's first window and the window 4 KB on
//     (texture data the SPUs write is written whole). Read from the register file at the moment (A: the global, B: B's file:
//     equal by construction at the end event, the ticket carries the marks and the clause).
//   transfer_3089: the source (first and last window of src_address + data_length).
//   transfer_0039: the source (first and last window of the input lines).
// Not covered (named in t2tb_builder.md): vertex data beyond the first window, index data beyond it, the hooks' own guest
// reads (VKGSRender.cpp lighting / sdsm), the report and label words B reads.
//
// The queue: A pushes one entry per hashed event (SPSC, A producer, B consumer), keyed by the event's stream position: the
// ring's head before A's post, which is B's `retired` (vd1_split.h g_thr: the ring position after the last entry B ran) when
// B runs that event (one post = one ring entry; a wrap word sits after the previous entry's end, so the two agree across a
// wrap). An entry A could not push (queue full: dropped) shows as missing at B, never as a misaligned compare; an entry whose
// event never reached B (A's post thrown away while the RSX thread stops) has a key below B's and is skipped ("stale").
// An entry also says whether B had run everything A posted before it at A's moment, sampled BEFORE A hashes ("behind": B's
// own guest writes still to come, a transfer or a label, may then explain a difference; "clean": B ran nothing between A's
// look and the post, so only another thread, or B's own work outside the stream, can).

#include "Emu/RSX/RSXThread.h" // the thread's io map and local memory size (only RSXThread.cpp includes this file)
#include "Emu/RSX/vd1_events.h"
#include "Emu/RSX/rsx_methods.h"
#include "Emu/Memory/vm.h"
#include "util/types.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace rsx::vd1_lr
{
	using vd1_ticket::event;

	inline constexpr u32 win = 128;           // bytes a window
	inline constexpr u32 queue_size = 1u << 16; // entries (a power of two)

	inline bool hashed(event k)
	{
		return k == event::end || k == event::transfer_3089 || k == event::transfer_0039;
	}

	struct entry_t
	{
		u64 key;     // the event's stream position: the ring's head before A's post (= B's retired when B runs it)
		u64 hash;
		u32 bytes;   // bytes hashed (0: nothing mapped)
		u32 behind;  // 1: B had not run everything A posted before this event at A's moment
	};

	struct queue_t
	{
		std::unique_ptr<entry_t[]> data;
		alignas(64) std::atomic<u64> w{ 0 }; // A
		alignas(64) std::atomic<u64> r{ 0 }; // B

		void init()
		{
			if (!data)
			{
				data = std::make_unique<entry_t[]>(queue_size);
			}
			w.store(0);
			r.store(0);
		}
	};

	inline queue_t g_q;

	struct hasher_t
	{
		u64 h = 0xcbf29ce484222325ull;
		u32 bytes = 0;

		void word(u64 v)
		{
			h = (h ^ v) * 0x100000001b3ull;
			h ^= h >> 29;
		}

		// One window of guest memory at ea (n bytes, n <= win), if every byte of it is mapped; the address is hashed too, so
		// two sides that translated differently never agree by chance
		void window(u32 ea, u32 n)
		{
			word(ea);
			if (!ea || !n || !vm::check_addr(ea, 0, n))
			{
				word(0xdead);
				return;
			}

			const u8* p = vm::get_super_ptr<u8>(ea);
			u32 i = 0;
			for (; i + 8 <= n; i += 8)
			{
				u64 v;
				std::memcpy(&v, p + i, 8);
				word(v);
			}
			for (; i < n; ++i)
			{
				word(p[i]);
			}
			bytes += n;
		}

		// The first window of [ea, ea + len) and, when the range is longer than a window, its last
		void range(u32 ea, u32 len)
		{
			if (!len)
			{
				return;
			}
			window(ea, std::min(len, win));
			if (len > win)
			{
				window(ea + len - win, win);
			}
		}
	};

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

	// What a draw reads (the end event), from a register file
	template <typename T>
	inline void hash_draw(hasher_t& hs, T* thr, const rsx_state& r)
	{
		{
			const auto [off, loc] = r.shader_program_address();
			hs.window(quiet_address(thr, off, loc), win);
			hs.window(quiet_address(thr, off + win, loc), win);
		}

		if (r.current_draw_clause.command == rsx::draw_command::indexed)
		{
			// aligned down to the index size, as stock's get_raw_index_array reads it
			const u32 ts = r.index_type() == rsx::index_array_type::u32 ? 4u : 2u;
			hs.window(quiet_address(thr, r.index_array_address(), r.index_array_location()) & (0u - ts), win);
		}

		const u32 inputs = r.vertex_attrib_input_mask();
		for (u32 i = 0; i < 16; ++i)
		{
			const auto& info = r.vertex_arrays_info[i];
			if (!(inputs & (1u << i)) || !info.size())
			{
				continue;
			}
			const u32 base = rsx::get_vertex_offset_from_base(r.vertex_data_base_offset(), info.offset() & 0x7fffffff);
			hs.window(quiet_address(thr, base, info.offset() >> 31), win);
		}

		for (const auto& tex : r.fragment_textures)
		{
			if (tex.enabled())
			{
				const u32 ea = quiet_address(thr, tex.offset(), tex.location());
				hs.window(ea, win);
				hs.window(ea ? ea + 4096 : 0, win);
			}
		}
		for (const auto& tex : r.vertex_textures)
		{
			if (tex.enabled())
			{
				hs.window(quiet_address(thr, tex.offset(), tex.location()), win);
			}
		}
	}

	// What a transfer reads (from its payload: A's translations, the same words on both sides)
	template <typename T>
	inline void hash_payload(hasher_t& hs, T* thr, event kind, const u32* payload, u32 words)
	{
		if (kind == event::transfer_3089)
		{
			const auto p = vd1_ev::read_payload<vd1_ev::transfer_3089_t>(payload, words);
			hs.range(p.src_address, p.data_length);
		}
		else if (kind == event::transfer_0039)
		{
			const auto p = vd1_ev::read_payload<vd1_ev::transfer_0039_t>(payload, words);
			const u32 ea = quiet_address(thr, p.src_offset, p.src_dma);
			const u64 span = p.line_count ? u64{p.line_count - 1} * static_cast<u32>(std::abs(p.in_pitch)) + p.line_length : 0;
			if (p.in_pitch >= 0 && span <= 0x10000000)
			{
				hs.range(ea, static_cast<u32>(span));
			}
			else
			{
				hs.window(ea, std::min<u32>(p.line_length, win));
			}
		}
	}
}
