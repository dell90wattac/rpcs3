#pragma once

// vanillad1: X536 build 2 geometry (live SP63; re/notes/X536/build2_geometry.md): the draw record of update_vertex_env.
// Every draw writes one 168-byte record into the vertex layout ring (a Re-BAR heap on this PC: write-combined memory across
// PCIe) that the vertex shader finds by the draw id it is pushed. SP63:
//   0  stock
//   1  use: the record is built in cached memory and written into the ring with one contiguous copy; a single-pass draw
//      whose record is byte for byte the last one written in this frame (same heap) takes that record's index instead
//      (no ring allocation, no write)
//   2  check: stock writes the ring; the use mode's record and its repeat decision are made alongside; a would-be repeat reads
//      the kept slot back from the ring and compares it with stock's record now (review G1); records compared, over
//      every byte stock writes, with the record stock builds; counters of what changes from draw to draw
//   3  write: as 1 without the repeat (every record built in cached memory, one contiguous copy) to tell the two apart
//   4  measure: stock, with the counters and tsc ticks for each piece between ladder rungs 62 and 63
// The state is the RSX thread's alone (emit_geometry and update_vertex_env run only there). emit_geometry reads the switch
// once per pass into draw_mode, so a flip of the flag between the two functions cannot split a pass between two modes.

#include "util/types.hpp"
#include "util/tsc.hpp"

namespace vd1_vxenv
{
	inline constexpr u32 c_record_bytes = 168;
	inline constexpr u32 c_header_words = 9; // the words stock writes; the tenth ("reserved") is never written
	inline constexpr u32 c_recent = 8;
	inline constexpr u32 c_layout_slots = 256;

	enum mode : u32
	{
		mode_off = 0,
		mode_use = 1,
		mode_check = 2,
		mode_write = 3,
		mode_measure = 4,
	};

	// The tsc pieces timed in mode 4, in the order they run
	enum tick_piece : u32
	{
		tk_occlusion,  // the occlusion query begin block (rarely taken)
		tk_alloc,      // the two view copies and the clause's ring allocation
		tk_header,     // map + the nine header words
		tk_push,       // the draw id push constant (and the blend push when programmable blending)
		tk_fill,       // fill_vertex_layout_state (the 16 attribute pairs) + unmap
		tk_binds,      // the DMERGE test and the two view binds
		tk_count
	};

	struct record_t
	{
		u8 b[c_record_bytes];
	};

	struct stats_t
	{
		u32 mode = 0;                 // the mode these counts belong to (a change of mode starts them again, unprinted)
		u64 records = 0;              // update_vertex_env runs in a counted mode
		u64 immediate = 0;            // of which immediate or inlined-array draws (their attributes come from the push buffers)
		u64 multi_pass = 0;           // of which in a clause of several passes (or a DMERGE clause): never deferred
		// modes 1 and 3
		u64 written = 0, reused = 0;
		u64 miss_none = 0, miss_frame = 0, miss_heap = 0, miss_bytes = 0; // mode 1, deferred draws that wrote: why not reused
		// mode 2
		u64 compared = 0, different = 0, repeats = 0, repeats_ring_different = 0; // ring: the kept slot read back (X536 review G1)
		// modes 2 and 4: what changed from the draw before (both records built the use mode's way)
		u64 counted = 0;
		u64 chg_base = 0, chg_draw_id = 0, chg_xform = 0, chg_vsctx = 0, chg_fsconst = 0, chg_fsctx = 0, chg_texbase = 0,
			chg_stipple = 0, chg_mask = 0, chg_attr_fixed = 0, chg_attr_offset = 0;
		u64 same_record = 0, same_recent = 0, same_layout = 0;
		u64 layout_hits = 0, layout_new = 0, layout_evicted = 0;
		// mode 4
		u64 timed = 0;
		u64 tk[tk_count] = {};
		u64 bind_changed[2] = {};     // the persistent / volatile view bind changed the program's slot
		u64 program_changed = 0;      // m_program differs from the draw before's
		u64 occlusion_begun = 0;
		u64 blend_push = 0;
		u64 last_us = 0;
	};

	struct layout_slot_t
	{
		u64 key = 0;
		u64 draws = 0;
	};

	struct state_t
	{
		// Set by emit_geometry for the pass, read by update_vertex_env
		u32 draw_mode = 0;
		bool single_pass = false;     // the clause has one pass and is not a DMERGE clause: its record may be a repeat
		bool deferred = false;        // mode 1 and single_pass: no ring allocation made; update_vertex_env reuses or allocates
		u64 t_mark = 0;               // mode 4: the last tick taken

		// The last record the use / write mode wrote into the ring (mode 2: the one it would have written)
		record_t last{};
		u64 last_frame = 0;
		const void* last_heap = nullptr;
		const void* last_buffer = nullptr; // the heap's VkBuffer (a grown heap is a new buffer)
		u32 last_index = 0;
		bool last_valid = false;

		// Counters: the draw before's record and the last few of this frame
		record_t prev{};
		u64 prev_frame = 0;
		u16 prev_mask = 0;
		bool prev_valid = false;
		u64 prev_layout = 0;
		const void* prev_program = nullptr;
		record_t recent[c_recent]{};
		u64 recent_frame[c_recent]{};
		u32 recent_next = 0;
		layout_slot_t layouts[c_layout_slots]{};

		stats_t s{};
	};

	inline state_t g_state{};

	// Mode 4: the ticks since the last mark go to piece k
	inline void tick(u32 k)
	{
		const u64 now = utils::get_tsc();
		g_state.s.tk[k] += now - g_state.t_mark;
		g_state.t_mark = now;
	}
}
