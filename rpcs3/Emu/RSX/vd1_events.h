#pragma once

// vanillad1: X548.3 T1 (re/notes/X548.3/s2t_brief.md): the split's mode 2 (SP80=2), the executor on one thread. The event
// kinds and their payloads, settled here for both builders (vd1_ticket.h includes this file; the kinds used to live there).
//
// Mode 2 in one paragraph: a command-side handler (A) does its own part (it reads A's file, the global, translates addresses,
// reads the FIFO, decides what only A can decide: recovery, its FIFO position, its own in_begin_end) and then POSTS an event:
// vd1_s2::post(kind, payload) (declared below, defined by builder B in vd1_split.h) builds one ticket (the marks since the
// last ticket, the clause for the kinds carries_clause() names, the A-side carry block below, then the payload as the ticket's
// last section) and B takes it: apply() into B's file, apply_carry(), then the event's back half through dispatch() below,
// which calls the exec_* function next to the handler it came from (NV47/HW/*.cpp, rsx_methods.cpp, RSXFIFO.cpp). Still
// one thread in T1: post() returns after B ran the event. The handler then goes on with its A part (if any).
// Modes 0 and 1 never reach any of this: mode 2's handlers are separate functions swapped into rsx::methods by bind_t1()
// (rsx_methods.cpp) at the switch, so the stock handlers keep their text and their one branch; the non-handler sites
// (RSXFIFO.cpp) test t1().
//
// For builder B (the contract):
// - post_raw (vd1_split.h): mode 2 only, on A. A ticket is built even when no mark is pending (the payload is the reason).
//   Kinds carrying the clause: carries_clause(kind) (begin: the fresh clause; end and abort_draw: the whole clause).
// - Every ticket in mode 2, post's AND sync_slow's (a builder-B sync point, the flip, a missed sync), carries g_carry when
//   carry_due() (and a sync point with nothing marked but carry_due() still builds a ticket), then clears it (g_carry = {}).
//   B: apply(ticket) -> apply_carry(ctx, carry) -> dispatch(ctx, kind, payload, words). B publishes GET only through the
//   carry (and exec_reference): the guest-visible acts are all B's, in stream order.
// - The payload: trivially copyable, a whole number of u32 (static_asserts below), copied as words after the ticket's other
//   sections; inline_308a adds its FIFO words (p.count of them) right after the struct. dispatch() reads it with memcpy.
// - The switch into mode 2 (from 0, at the flip as 0 <-> 1): the full copy as for mode 1, then enter_t1(ctrl->get) and
//   bind_t1(true); out of mode 2: drain, apply a leftover carry (apply_carry with g_carry if carry_due()), leave_t1(),
//   bind_t1(false). 1 <-> 2 through 0.
// - g_on (vd1_ticket.h) must stay nonzero in mode 2 (the marks; RSXFIFO.cpp's mode-2 label check sits in its block).
// - ctx passed to every exec_* / apply_carry: B's context (g_b_ctx: the thread and B's file). exec_* read only REGS(ctx) (B's
//   file), the payload and B's own members; never A's FIFO (fifo_ctrl) or the global file.
//
// vanillad1: X548.3 T2, first piece: the ticket cut (s2t_brief.md "T2, first piece"; re/notes/X548.3/t2a_builder.md). The
// lead's rule: a ticket only when the event needs register state; an event that needs none goes as an EVENT RECORD (no
// register sections, never applied) or is folded into the next ticket; carry-only updates ride the next post, never one of
// their own. This changes the first two points above (the rest stand). For builder B (the contract, T2):
// - post_raw picks the form per post (one branch on wants_ticket below):
//   * a TICKET when wants_ticket(kind, pending): the kind carries the clause, or marks are pending (vd1_halves::g_pending) and
//     the kind's back half reads B's register file (reads_regs). T1's layout (vd1_ticket.h): marks, clause, carry, payload.
//   * else an EVENT RECORD (rec_* below): rec_hdr_words header words, the carry when one is taken, the payload:
//       [0] total words (header included; a record is never the ring's wrap word)
//       [1] kind | (rec_flag | rec_carry (a carry follows) | rec_payload (a payload follows)) << 16
//     B: no apply, no SP66 check (with marks pending B's file lags the global by them, by design: the next ticket brings
//     them), apply_carry if rec_carry, then dispatch. The marks stay pending (a record clears nothing but what it took).
//   * the carry a post takes: take_carry(ticket, pending) (it clears what it takes): a ticket all of g_carry; a record GET
//     always, the texture marks only with no marks pending (they are decided with B's sampler and program state, which only
//     a ticket brings up to date; they stay due for the next ticket).
//   * may_fold(kind, payload, bytes): a record B may run later (one thread: committed to the stream, not drained; the next
//     drain takes it, i.e. the next ticket or the next record that is not foldable, in stream order). B may instead pack it
//     into the next post as a section of its own, run before that post's carry and event (and its apply). Never a ticket.
//     Positions with position_stop (A stops or idles: GET and the label batch must reach the guest now) never fold.
// - B's own syncs (sync_slow without a payload: cpu_wait's and loop_point's positions, the flip, a missed sync): a ticket only
//   with marks pending or a clause; a carry alone builds nothing (A posts its stops' GET itself: position_stop records).
//   Even when they build nothing they drain the stream first (folded records run before B's own work, as stock ordered
//   them: a label batch flushed before a local task's submit).
// - The payload's size is bounded (max_payload_words): a fixed buffer of that many words holds any payload (NV308A's burst
//   included), no heap.
// - New kind draw_flag (A changes in_begin_end with no begin / end post: the empty END, the invalid BEGIN): B sets its own
//   draw flag from it (exec_draw_flag, nv4097.cpp, writes vd1_s2::g_b.in_draw), so B's flag follows A's at every word.

#include "Emu/RSX/vd1_build.h"
#include "Emu/RSX/vd1_halves.h"
#include "Emu/RSX/vd1_stream.h" // vanillad1: X548.3 T2 step 0: B's counters, read around A's timed posts on one thread
#include "Emu/RSX/vd1_athread.h" // vanillad1: X548.3 T2: mode 3's A thread (is_a, the fence)
#include "Emu/RSX/Common/bitfield.hpp" // vanillad1: X548.3 T2: A's graphics-state flags (bitmask_t)
#include "Emu/RSX/Core/RSXDriverState.h" // vanillad1: X548.3 T2: pipeline_state
#include "util/types.hpp"
#include "util/tsc.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <type_traits>

namespace rsx
{
	class thread;
	struct context;
}

namespace rsx::vd1_ticket
{
	// vanillad1: X548.3 S2.1: the event kinds (S1 had begin, end, flip; q2_waits.md section 4 lists the rest); T1 adds
	// fb_options and flip_command (at most 32: vd1_stream's by_kind)
	enum class event : u32
	{
		begin, end, flip,
		clear, label_406e, label_backend, label_texread, reference, report_get, report_clear, render_mode, zcull_state,
		notify, sync, transfer_0039, transfer_3089, inline_308a, queue_event, flip_in_list, user_command, abort_draw,
		selfjump, position, full_copy, acquire, missed,
		fb_options, flip_command, // vanillad1: X548.3 T1
		draw_flag, // vanillad1: X548.3 T2 cut
		fence, // vanillad1: X548.3 T2 (mode 3): A's stop, a record B runs in order (vd1_athread.h fence)
		count
	};

	inline constexpr const char* event_names[] =
	{
		"begin", "end", "flip",
		"clear", "label406e", "label_backend", "label_texread", "reference", "report_get", "report_clear", "render_mode", "zcull",
		"notify", "sync", "nv0039", "nv3089", "nv308a", "queue", "flip_in_list", "user_cmd", "abort_draw",
		"selfjump", "position", "full_copy", "acquire", "missed",
		"fb_options", "flip_command",
		"draw_flag",
		"fence",
	};
	static_assert(std::size(event_names) == static_cast<usz>(event::count));
	static_assert(static_cast<u32>(event::count) <= 32);
}

namespace rsx::vd1_ev
{
	using vd1_ticket::event;

	inline constexpr u32 mode_t1 = 2; // SP80's value for T1
	inline constexpr u32 mode_t2 = 3; // vanillad1: X548.3 T2: SP80's value for the two threads (4: the same with the late-read check)

	// Mode 2 is on (one load and compare; constant false with VD1_NOSPLIT, where g_mode is the constant 0)
	// vanillad1: X548.3 T2: the posting side, modes 2, 3 and 4 (A's handlers post events; the A-side sites test this). A site that
	// must tell one thread from two tests t2().
	inline bool t1() { return vd1_halves::g_mode >= mode_t1; }

	// vanillad1: X548.3 T2: A runs on its own thread (modes 3 and 4; vd1_athread.h). The mode changes only while A is parked.
	inline bool t2() { return vd1_halves::g_mode >= mode_t2; }

	// The kinds whose ticket carries the draw clause (begin: the fresh clause reset() left; the rest: the whole clause)
	inline constexpr bool carries_clause(event k)
	{
		return k == event::begin || k == event::end || k == event::abort_draw || k == event::full_copy;
	}

	// ---- the payloads (one per posted kind; every field a u32 / s32 / f32; "A:" = where the handler takes it) ----

	struct begin_t       // nv4097.cpp set_begin_end (a primitive): B runs thread::begin() (the virtual one)
	{
		u32 primitive;   // A: the primitive byte of the argument (B's fresh clause holds it too; for logs and checks only)
	};

	struct end_t         // nv4097.cpp set_begin_end (0) with a clause: B decides the instancing mark, then end() or the nop draw
	{
		u32 none;        // nothing: the compiled clause rides the ticket; the instanced test reads B's own vertex program
	};

	struct clear_t       // nv4097.cpp clear: B runs clear_surface(arg) and the capture event
	{
		u32 arg;         // A: the method's argument (the clear mask)
	};

	// label_406e (nv406e.cpp semaphore_release), label_backend (nv4097.cpp back_end_write_semaphore_release),
	// label_texread (nv4097.cpp texture_read_semaphore_release): B writes the label (write_gcm_label, by kind)
	struct label_t
	{
		u32 reg;         // A: the method register (the label's type for release_GCM_label)
		u32 addr;        // A: the label's address, translated by A (get_address of the semaphore offset and context DMA)
		u32 value;       // A: the value to write (406e: arg, 1 for the device's flip word; backend: arg's bytes swapped; texread: arg)
		u32 flags;       // A: label_write, label_request_sync (406e: not the flip semaphore), label_strict (texread: strict mode)
	};
	inline constexpr u32 label_write = 1;        // write the label (else only the sync request: the 406e recovery path)
	inline constexpr u32 label_request_sync = 2; // sync_point_request.release(true) first (406e, every label but the flip one)
	inline constexpr u32 label_strict = 4;       // texread: g_cfg.video.strict_rendering_mode (FlushPipe = true)

	struct reference_t   // nv406e.cpp set_reference: B syncs, then writes GET and REF
	{
		u32 arg;         // A: the reference value
		u32 get;         // A: fifo_ctrl->get_pos() (A's position at the method), published as GET with it
	};

	struct acquire_t     // nv406e.cpp semaphore_acquire: B's two acts before A reads the word (A then waits on its own)
	{
		u32 addr;        // A: the semaphore's address (get_address of offset and context DMA); B: sync request + rehash mark
		// vanillad1: X548.3 T2 Q-pass (mode 3; re/notes/X548.3/icut_builder.md "'Q'"): with acquire_known, A passed without its
		// stop (the newest write A posted over the word is a label of this very value): B waits for the value here, as stock's
		// handler waits (GET published first when it must wait). Zero in modes 0-2 (acquire_t{ addr }).
		u32 arg = 0;     // A: the value waited for
		u32 get = 0;     // A: its FIFO position at the handler (stock's flush_fifo publishes it before the spin)
		u32 flags = 0;   // A: acquire_known
	};
	inline constexpr u32 acquire_known = 1;

	struct report_get_t  // nv4097.cpp get_report: B reads the zcull stats into the report (or the bad type's timer)
	{
		u32 type;        // A: arg >> 24
		u32 address;     // A: util::get_report_data_impl(ctx, arg & 0xffffff) (A translates; never 0: A logs and posts nothing)
	};

	struct report_clear_t // nv4097.cpp clear_report_value: B logs a bad type and clears the zcull stats
	{
		u32 arg;         // A: the method's argument (the report type)
	};

	struct render_mode_t // nv4097.cpp set_render_mode: B ends or starts conditional rendering
	{
		u32 mode;        // A: arg >> 24, only 1 (disable) or 2 (enable; unknown modes are logged by A and post nothing)
		u32 address;     // A: mode 2: the report's address (get_report_data_impl of arg & 0xffffff; 0: A logs, no post)
	};

	struct zcull_state_t // nv4097.cpp the three zcull enables: B runs notify_zcull_info_changed()
	{
		u32 reg;         // A: the method register (which enable; for logs only)
	};

	struct notify_t      // nv4097.cpp set_notify: B syncs and writes the notify (timestamp, 0)
	{
		u32 addr;        // A: iomap_table.get_addr(0xf100000 + index * 0x40) (A translates; invalid contexts post nothing)
	};

	struct sync_t        // nv4097.cpp sync (WAIT_FOR_IDLE): B runs thread::sync()
	{
		u32 none;
	};

	struct fb_options_t  // nv4097.cpp the surface option handlers (arg != latch): B runs on_framebuffer_options_changed(reg)
	{                    // and marks pipeline_config_dirty (both read and write B's state; the ticket gives B the word)
		u32 reg;         // A: the method register
	};

	struct transfer_0039_t // nv0039.cpp buffer_notify: B (the G-buffer hold, then do_buffer_notify: invalidate, barriers, copy)
	{
		u32 in_format;   // A: nv0039_input_format()  (column stride, bytes)
		u32 out_format;  // A: nv0039_output_format()
		s32 in_pitch;    // A: nv0039_input_pitch()
		s32 out_pitch;   // A: nv0039_output_pitch()
		u32 line_length; // A: nv0039_line_length()
		u32 line_count;  // A: nv0039_line_count()  (validated by A: an invalid notify posts nothing)
		u32 src_offset;  // A: nv0039_input_offset()
		u32 src_dma;     // A: nv0039_input_location()
		u32 dst_offset;  // A: nv0039_output_offset()
		u32 dst_dma;     // A: nv0039_output_location()
	};

	struct transfer_3089_t // nv3089.cpp image_in: A decodes and validates (recovery is A's); B: invalidate, barriers, the blit
	{
		u32 src_format;  // A: blit_engine_src_color_format() (transfer_source_format)
		u32 dst_format;  // A: the NV3062 or NV309E destination format (transfer_destination_format)
		u32 in_origin;   // A: blit_engine_input_origin()
		u32 in_inter;    // A: blit_engine_input_inter()
		u32 swizzled;    // A: blit_engine_context_surface() == swizzle2d
		u32 out_x, out_y, out_w, out_h; // A: blit_engine_output_x / _y / _width / _height()
		u32 in_w, in_h;  // A: blit_engine_input_width / _height()
		u32 clip_x, clip_y, clip_w, clip_h; // A: the clip, fitted onto the destination as decode does
		u32 in_pitch;    // A: blit_engine_input_pitch(), or in_bpp * in_w when 0
		u32 out_pitch;   // A: the NV3062 output pitch, or out_bpp * out_w when 0
		u32 in_bpp, out_bpp; // A: 2 or 4
		u32 in_x, in_y;  // A: the source origin in pixels (centre origin and subpixel addressing applied)
		f32 scale_x, scale_y; // A: blit_engine_ds_dx() / dt_dy()
		u32 src_offset, src_dma, dst_offset, dst_dma; // A: the registers' offsets and locations
		u32 src_address; // A: get_address(src_offset, src_dma, data_length) (A translates; unmapped: A recovers, no post)
		u32 dst_address; // A: get_address(dst_offset, dst_dma, 1)
		u32 data_length; // A: the length decode reads (block: lines * line length; else pitch * (rows - 1) + line length)
		u32 in_offset;   // A: in_x * in_bpp + in_pitch * in_y
		u32 out_offset;  // A: out_x * out_bpp + out_pitch * out_y
		u32 block;       // A: 1 = the block-transfer branch (read barrier without the zcull flag test skipped), 0 = the other
	};

	struct inline_308a_t // nv308a.cpp color::impl: A reads the FIFO words (they follow this struct); B: hooks, copy, invalidate
	{
		u32 format;      // A: 0 = a8r8g8b8 / y32 (32-bit words), 1 = r5g6b5 (converted to 16 bits)
		u32 dst_address; // A: get_address(dst_offset + x * bpp + out_pitch * y, dst_dma, data_length) (unmapped: A recovers)
		u32 dst_dma;     // A: blit_engine_output_location_nv3062()
		u32 dst_offset;  // A: blit_engine_output_offset_nv3062() (for invalidate_fragment_program)
		u32 count;       // A: the words taken from the FIFO (the tail's length)
		u32 flags;       // A: inline_non_inc, inline_strict_sync, inline_timed; X548.3 T2 I-cut: inline_hook_*
		// vanillad1: X548.3 T2 I-cut (mode 3; re/notes/X548.3/icut_builder.md): a hooked word A posted without its fence: the
		// ranges A registered for the hooks (inclusive ends), for B's check at the hooks' moment. Zero in modes 0-2.
		u32 hook_lo;     // A: the range a hook may write (rsx::thread::vd1_hook_writes), with inline_hook_range
		u32 hook_last;
		u32 held_lo;     // A: the held NV0039 copy's range (the previous NV0039's), with inline_hook_held
		u32 held_last;
	};
	inline constexpr u32 inline_non_inc = 1;     // fifo_ctrl->last_cmd() has the non-increment bit: only the last word moves
	inline constexpr u32 inline_strict_sync = 2; // one word in strict mode without relaxed zcull sync: B syncs first
	inline constexpr u32 inline_timed = 4;       // SP59 was on at the handler (NV308A 10s parts timed by B)
	inline constexpr u32 inline_hook_cut = 8;    // vanillad1: X548.3 T2 I-cut: a hooked word A did not fence for (B checks)
	inline constexpr u32 inline_hook_range = 16; // ... hook_lo / hook_last hold a registered range
	inline constexpr u32 inline_hook_held = 32;  // ... held_lo / held_last hold the registered held-copy range
	// vanillad1: X548.3 T2 cut: the most words one COLOR call takes (the front's method range: min(0x700 - index, out_x_max -
	// index) <= 0x700; the handler ensure()s it), so the largest payload is known (max_payload_words below)
	inline constexpr u32 inline_308a_max_words = 0x700;

	struct queue_event_t // rsx_methods.cpp gcm::queue_flip<index> (GCM_DRIVER_QUEUE): B counts the flip notification, then
	{                    // sys_rsx_context_attribute(0x103)
		u32 index;       // A: the method's index (template)
		u32 arg;         // A: the argument
	};

	struct flip_in_list_t // rsx_methods.cpp gcm::driver_flip<index> (what 0: sys_rsx_context_attribute(0x102)), flip_command's
	{                     // first half (what 1, HLE: the flip notification count and the queue handler's call)
		u32 what;        // A: 0 GCM_FLIP_HEAD, 1 flip_command (before A's reset())
		u32 index;       // A: GCM_FLIP_HEAD's index
		u32 arg;         // A: the argument (the buffer)
	};

	struct user_command_t // rsx_methods.cpp user_command: B syncs, then the user command (lv1 call or the HLE handler)
	{
		u32 arg;         // A: the argument
	};

	struct flip_command_t // rsx_methods.cpp flip_command's second half (HLE): after A's reset() (the ticket is a full copy):
	{                     // B runs on_frame_end(arg), request_emu_flip(arg) and clears the flip label
		u32 arg;         // A: the argument (the buffer)
	};

	struct selfjump_t    // RSXFIFO.cpp FIFO_control::read at a watched jump-to-self: B decides (m_vd1_sdsm_on) and calls the
	{                    // sdsm self-jump hook with the word compared at B's moment
		u32 ea;          // A: the self-jump's effective address (iomap_table.get_addr of the watched io address)
		u32 cmp;         // A: the jump command A spins on (m_memwatch_cmp)
	};

	struct position_t    // RSXFIFO.cpp / nv406e.cpp: a position marker (A stops, idles, or a label-batch flush point)
	{
		u32 flags;       // A: position_label = B flushes its open label batch (if one is open: B's m_vd1_label_open);
		                 // position_stop (T2 cut) = A stops or idles here (B runs it now: never folded)
		u32 why;         // A: the flush's reason character (m_vd1_flush_why: 'E' empty, 'J' flow control, 'A' acquire, 'R', '1';
		                 // T2 cut: 'F' the acquire's flush_fifo, 'W' the wait for a packet's argument, both without a label flush)
	};
	inline constexpr u32 position_label = 1;
	inline constexpr u32 position_stop = 2; // vanillad1: X548.3 T2 cut

	struct draw_flag_t   // vanillad1: X548.3 T2 cut. nv4097.cpp set_begin_end where A changes in_begin_end with no begin / end
	{                    // post (the empty END: no clause to draw; the invalid primitive's BEGIN): B sets its own draw flag
		u32 in_draw;     // A: the value A gives in_begin_end there (0 the empty END, 1 the invalid BEGIN)
	};

	struct fence_t       // vanillad1: X548.3 T2 (mode 3). vd1_athread.cpp fence: A waits until B has run this record (and so
	{                    // every event before it); B (RSXFIFO.cpp exec_fence) flushes the label batch if asked, then stores seq
		u32 seq_lo;      // A: the fence's number (A's count, never reset)
		u32 seq_hi;
		u32 flags;       // A: position_label = B flushes its open label batch first (the acquire's stop)
		u32 why;         // A: the stop's letter (vd1_athread.h fence)
	};

	// ---- the A-side carry: A's own deferred state, carried by the next ticket (any kind) in mode 2 ----
	// GET: A records its position where stock published GET (sync_get, a jump, an empty packet, the 2-s break, a FIFO reset's
	// set_get); B publishes it at the next ticket, before the ticket's event. The texture dirty marks: the handlers' test
	// "dirty if the value changed, or if the unit is volatile" reads B's sampler state, so A records which units were
	// written and B decides at the next ticket (B's state cannot change between: no B work runs between two tickets).
	struct carry_t
	{
		u32 flags;       // carry_get, carry_tex
		u32 get;         // A: the last position A published (FIFO_control's m_internal_get then)
		u32 tex_changed; // A: fragment units (bits 0-15) written with a new value (latch != arg): dirty for sure
		u32 tex_same;    // A: fragment units written with the value they held: dirty only if volatile on B (is_volatile_TIU)
		u32 vtex;        // A: vertex texture units (bits 0-3) written: always dirty; B adds its vertex-program state mark
		u32 gs_set;      // vanillad1: X548.3 T2 (mode 3): graphics-state bits A's handlers set since the last carry (g_a_gs)
		u32 gs_clear;    // vanillad1: X548.3 T2 (mode 3): bits they cleared (g_a_gs_clear); B: clear, then set, before the event
	};
	inline constexpr u32 carry_get = 1, carry_tex = 2;
	inline constexpr u32 carry_gs = 4; // vanillad1: X548.3 T2

	inline carry_t g_carry{}; // A writes; the ticket builder copies it and clears it

	inline bool carry_due() { return g_carry.flags != 0; }

	// vanillad1: X548.3 T2 (mode 3): the thread's graphics-state flags (m_graphics_state) are B's: B reads and clears them at its
	// draws while A runs ahead. A's handlers write theirs here instead (VD1_GS below), and the next post that takes the texture
	// marks (a ticket, or a record with no marks pending: take_carry_now) carries them; B clears then sets them before that
	// post's event (apply_carry). Every flag a handler sets reaches B at the same stream position as in stock: before every B
	// draw after its word, after every B draw before it. A's own tests of a flag (the two compare skips, nv4097.cpp) read the
	// bits A set since the last carry: a bit set there is set on B at this word too, so skipping the compare is exact; a bit not
	// set there may still be set on B, and A then compares and sets it if the data changed (the same flag after: idempotent).
	inline rsx::bitmask_t<rsx::pipeline_state> g_a_gs; // A only
	inline u32 g_a_gs_clear = 0;                       // A only

	// The graphics-state flags a handler on A writes: A's own above in mode 3, else the thread's (one load and test there)
	inline bool a_gs_here() { return t2() && vd1_at::is_a(); }

	// A clears a flag (set_surface_dirty_bit's rtt_config_contested, mode 3)
	inline void a_gs_clear(u32 bits)
	{
		g_a_gs.clear(bits);
		g_a_gs_clear |= bits;
	}

	// vanillad1: X548.3 T2 cut: a GET is waiting for B (A's stops post a record for it; the texture marks alone never do)
	inline bool get_due() { return (g_carry.flags & carry_get) != 0; }

	// A's own state in mode 2 (never read by B)
	struct a_state_t
	{
		u32 get = 0;              // the last GET A published or asked B to publish (q2 trap :225: A's own position, not ctrl->get)
		bool label_maybe = false; // a label event was posted since A's last label-flush marker: B may have a batch open
		// vanillad1: X548.3 T2 (mode 3): A appended to the draw processor's push buffers since its last drawn END post (the first
		// append of a clause fences: B has cleared them at that END and reads them only at the next; nv4097.cpp, common.cpp)
		bool push_used = false;
		// vanillad1: X548.3 T2 cut (t1_review.md finding 6): the watched self-jump A last posted (RSXFIFO.cpp): A posts it at a
		// watch's first spin and when the compared word changes, not at every spin (sj_ea 0 = none posted for this watch)
		u32 sj_ea = 0;
		u32 sj_cmp = 0;
		bool sj_spinning = false;
	};
	inline a_state_t g_a{};

	// vanillad1: X548.3 T2 step 0 (s2t_brief.md "T2, the threads": builder A's timers): A's posting split into the payload
	// build, the carry and the post's own work. A's own counters, written by A only and printed by A (RSXFIFO.cpp: the line
	// "STREAM 10s: ... A's posting", A's own 10-s window, checked every 256th FIFO run in modes 2-4). A post made while B runs
	// (vd1_halves::g_in_b: B's own posts, stop_get's and recover_fifo's) is not A's and is not counted. vanillad1: X548.3 T2: in
	// modes 3-4 A is its own thread (a_posting: vd1_at::is_a; g_in_b is B's then).
	//   the payload build: a posting handler's own time (one handler call in 16 timed, the whole time of the posts inside it
	//                      taken out; scaled by the handler calls that posted)
	//   the carry:         take_carry inside A's timed posts (a_publish is one store: counted only)
	//   the post's own:    post_raw's time on A less the carry and, on one thread (mode 2), less B's part inside it (applying /
	//                      taking, the check, the executor: vd1_stream's tsc_apply, tsc_compare, tsc_exec deltas); with A's
	//                      frame-end part and a held flip's work when they run at the post's end (once a frame)
	struct a_timers_t
	{
		u64 posts = 0;               // A's posts
		u64 post_sample = 0;         // the posts' own 1-in-16 sampler (posts outside a timed handler call)
		u64 post_timed = 0;          // posts timed
		u64 tsc_post_own = 0;        // their own work
		u64 tsc_carry = 0;           // their take_carry
		u64 publishes = 0;           // a_publish calls (GET recorded)
		u64 calls = 0;               // handler calls in run_FIFO's dispatch (mode 2)
		u64 calls_posting = 0;       // of them with a post inside
		u64 call_sample = 0;
		u64 calls_timed_posting = 0; // timed calls with a post inside
		u64 tsc_payload = 0;         // their time less their posts' whole time
		u64 runs = 0;                // run_FIFO calls in mode 2 (the window's clock read every 256th)
		u64 t_last_us = 0;

		// scratch (one call or one post at a time; A only)
		u64 tsc_in_posts = 0;        // the whole time of the posts inside the timed handler call
		u64 tsc_carry_now = 0;       // take_carry's time inside the timed post
		bool time_posts = false;     // a timed handler call runs: every post inside it is timed
		bool timing = false;         // a timed post runs: take_carry times itself
	};
	inline a_timers_t g_at{};

	// vanillad1: X548.3 T2: a post is A's: mode 2 outside B (one thread), modes 3-4 on A's thread
	inline bool a_posting() { return t2() ? vd1_at::is_a() : vd1_halves::g_in_b == 0; }

	// A publishes its position (mode 2): recorded for the next ticket's carry and for A's own self-jump test
	inline void a_publish(u32 get)
	{
		g_at.publishes++; // vanillad1: X548.3 T2 step 0
		g_a.get = get;
		g_carry.get = get;
		g_carry.flags |= carry_get;
	}

	// The switch (builder B): into mode 2 after the full copy (published_get = ctrl->get then); out of mode 2 after the drain
	inline void enter_t1(u32 published_get)
	{
		g_carry = {};
		g_a_gs.clear(); // vanillad1: X548.3 T2
		g_a_gs_clear = 0;
		g_a = {};
		g_a.get = published_get;
		g_a.label_maybe = true; // B may hold a batch from the mode before
	}

	inline void leave_t1()
	{
		g_carry = {};
		g_a_gs.clear(); // vanillad1: X548.3 T2 (A moved them into g_carry when it parked; B applied that before this)
		g_a_gs_clear = 0;
		g_a.label_maybe = false;
		g_a.sj_ea = 0; // vanillad1: X548.3 T2 cut
	}

	// ---- vanillad1: X548.3 T2 cut: the event record (the contract at the top) ----
	inline constexpr u32 rec_hdr_words = 2;
	inline constexpr u32 rec_carry = 8;    // the same bit as vd1_ticket.h's flag_carry (a carry section follows the header)
	inline constexpr u32 rec_payload = 16; // the same bit as vd1_ticket.h's flag_payload (the payload follows, to the end)
	inline constexpr u32 rec_flag = 64;    // a record, not a ticket (vd1_ticket.h's flags 1-32 never set with it)

	// The kinds whose back half reads no register (neither B's file through REGS(ctx) / back_regs() nor the global): they go as
	// a record even with marks pending. Every other kind is a ticket when marks are pending (the default: a kind joins this
	// list only once its back half is read through; the net counts a wrong entry as a missed sync).
	//   position:  vd1_label_flush (VKGSRender.cpp: B's label batch, the submit; reads no register) or nothing (GET is the carry's)
	//   draw_flag: B's own flag
	// Not here (read, and left as tickets): acquire (the wait after it runs B's local tasks through on_semaphore_acquire_wait
	// with no sync of its own: the acquire's ticket is what brings B's file up to date first), selfjump (the sdsm retire may
	// flush the command queue), the labels (release_GCM_label, sync()), the rest (they read registers).
	//   fence:     vanillad1: X548.3 T2: the label flush (as position) and a store; it orders, it reads nothing
	inline constexpr bool reads_regs(event k)
	{
		return !(k == event::position || k == event::draw_flag || k == event::fence);
	}

	// A post's form: a ticket, or (false) a record. pending = vd1_halves::g_pending (marks since the last ticket).
	inline constexpr bool wants_ticket(event k, bool pending)
	{
		return carries_clause(k) || (pending && reads_regs(k));
	}

	// The carry a post takes; what it takes is cleared from g_carry (flags 0 in the result = no carry section)
	// vanillad1: X548.3 T2 (mode 3): A's graphics-state bits into g_carry, after any already there (those first, then A's newer
	// ones: a bit A cleared since drops from the older set). A, before a post takes the carry, and when A parks for the switch
	// (B's switch out applies a leftover carry). Mode 2: two loads (nothing is ever accumulated there).
	inline void a_gs_to_carry()
	{
		const u32 set = g_a_gs.load(), clr = g_a_gs_clear;
		if (!(set | clr)) [[likely]]
		{
			return;
		}

		g_carry.gs_set = (g_carry.gs_set & ~clr) | set;
		g_carry.gs_clear |= clr;
		g_carry.flags |= carry_gs;
		g_a_gs.clear();
		g_a_gs_clear = 0;
	}

	inline carry_t take_carry_now(bool ticket, bool pending)
	{
		if (ticket || !pending)
		{
			a_gs_to_carry(); // vanillad1: X548.3 T2: the graphics-state bits ride as the texture marks do
			const carry_t c = g_carry;
			g_carry = {};
			return c;
		}

		// A record with marks pending: GET only (the texture marks wait for the ticket that brings B's sampler state; T2: the
		// graphics-state bits too, they stay with A until then)
		carry_t c = g_carry;
		c.flags &= carry_get;
		c.tex_changed = c.tex_same = c.vtex = 0;
		c.gs_set = c.gs_clear = 0;
		g_carry.flags &= ~carry_get;
		return c;
	}

	// vanillad1: X548.3 T2 step 0: take_carry_now, timed inside A's timed post (g_at.timing; not while B runs)
	inline carry_t take_carry(bool ticket, bool pending)
	{
		if (!g_at.timing || !a_posting()) [[likely]]
		{
			return take_carry_now(ticket, pending);
		}

		const u64 t0 = utils::get_tsc();
		const carry_t c = take_carry_now(ticket, pending);
		g_at.tsc_carry_now += utils::get_tsc() - t0;
		return c;
	}

	// A record B may leave in the stream for the next drain (one thread) or pack into the next post: B-only work that no A
	// step waits for (the draw flag; a label-batch flush point that is not a stop: 'J', '1', and 'A' / 'R', whose acquire /
	// reference post follows at once and is never folded)
	inline bool may_fold(event k, const void* payload, u32 bytes)
	{
		if (k == event::draw_flag)
		{
			return true;
		}

		if (k == event::position && payload && bytes >= sizeof(position_t))
		{
			position_t p;
			std::memcpy(&p, payload, sizeof(p));
			return !(p.flags & position_stop);
		}

		return false;
	}

	// ---- the back halves (each defined next to its handler; ctx = B's context) ----
	void exec_begin(context* ctx, const begin_t& p);                 // NV47/HW/nv4097.cpp
	void exec_end(context* ctx, const end_t& p);                     // NV47/HW/nv4097.cpp
	void exec_clear(context* ctx, const clear_t& p);                 // NV47/HW/nv4097.cpp
	void exec_report_get(context* ctx, const report_get_t& p);       // NV47/HW/nv4097.cpp
	void exec_report_clear(context* ctx, const report_clear_t& p);   // NV47/HW/nv4097.cpp
	void exec_render_mode(context* ctx, const render_mode_t& p);     // NV47/HW/nv4097.cpp
	void exec_zcull_state(context* ctx, const zcull_state_t& p);     // NV47/HW/nv4097.cpp
	void exec_notify(context* ctx, const notify_t& p);               // NV47/HW/nv4097.cpp
	void exec_sync(context* ctx, const sync_t& p);                   // NV47/HW/nv4097.cpp
	void exec_fb_options(context* ctx, const fb_options_t& p);       // NV47/HW/nv4097.cpp
	void exec_label(context* ctx, event kind, const label_t& p);     // NV47/HW/nv406e.cpp (the three label kinds)
	void exec_reference(context* ctx, const reference_t& p);         // NV47/HW/nv406e.cpp
	void exec_acquire(context* ctx, const acquire_t& p);             // NV47/HW/nv406e.cpp
	void exec_transfer_0039(context* ctx, const transfer_0039_t& p); // NV47/HW/nv0039.cpp
	void exec_transfer_3089(context* ctx, const transfer_3089_t& p); // NV47/HW/nv3089.cpp
	void exec_inline_308a(context* ctx, const inline_308a_t& p, const u32* words); // NV47/HW/nv308a.cpp (p.count words)
	void exec_queue_event(context* ctx, const queue_event_t& p);     // rsx_methods.cpp
	void exec_flip_in_list(context* ctx, const flip_in_list_t& p);   // rsx_methods.cpp
	void exec_user_command(context* ctx, const user_command_t& p);   // rsx_methods.cpp
	void exec_flip_command(context* ctx, const flip_command_t& p);   // rsx_methods.cpp
	void exec_selfjump(context* ctx, const selfjump_t& p);           // RSXFIFO.cpp
	void exec_position(context* ctx, const position_t& p);           // RSXFIFO.cpp
	void exec_draw_flag(context* ctx, const draw_flag_t& p);         // NV47/HW/nv4097.cpp (vanillad1: X548.3 T2 cut)
	void exec_fence(context* ctx, const fence_t& p);                 // RSXFIFO.cpp (vanillad1: X548.3 T2)

	// vanillad1: X548.3 T2 cut: the largest payload section in words (NV308A's struct and its most words; every other payload
	// is smaller): a fixed buffer of this size takes any payload off the ring
	inline constexpr u32 max_payload_words = static_cast<u32>(sizeof(inline_308a_t) / 4) + inline_308a_max_words;
	static_assert(sizeof(transfer_3089_t) / 4 <= max_payload_words && sizeof(transfer_0039_t) / 4 <= max_payload_words);

	// B: the carry (GET published, then the texture dirty marks decided with B's sampler and program state); common.cpp
	void apply_carry(context* ctx, const carry_t& c);

	// The switch: mode 2's handlers into rsx::methods (on) or the stock table back (off); rsx_methods.cpp. Called only at the
	// switch (a quiet point: no handler running).
	void bind_t1(bool on);

	// The stock method table: rsx::methods, or the copy bind_t1 keeps while mode 2's table is bound (rsx_methods.cpp; for
	// readers that classify handlers by address, RSXFIFO.cpp's SP42 table)
	const std::array<rsx_method_t, 0x10000 / 4>& stock_methods();

	// B: a posted ticket's payload (words = its length in u32) to its exec_* function. Kinds without a payload (flip,
	// full_copy, missed, abort_draw from builder B's own sync points) return false: nothing to run here.
	template <typename P>
	inline P read_payload(const u32* payload, u32 words)
	{
		static_assert(std::is_trivially_copyable_v<P> && sizeof(P) % 4 == 0);
		ensure(words >= sizeof(P) / 4);
		P p;
		std::memcpy(&p, payload, sizeof(P));
		return p;
	}

	inline bool dispatch(context* ctx, event kind, const u32* payload, u32 words)
	{
		switch (kind)
		{
		case event::begin: exec_begin(ctx, read_payload<begin_t>(payload, words)); return true;
		case event::end: exec_end(ctx, read_payload<end_t>(payload, words)); return true;
		case event::clear: exec_clear(ctx, read_payload<clear_t>(payload, words)); return true;
		case event::label_406e:
		case event::label_backend:
		case event::label_texread: exec_label(ctx, kind, read_payload<label_t>(payload, words)); return true;
		case event::reference: exec_reference(ctx, read_payload<reference_t>(payload, words)); return true;
		case event::report_get: exec_report_get(ctx, read_payload<report_get_t>(payload, words)); return true;
		case event::report_clear: exec_report_clear(ctx, read_payload<report_clear_t>(payload, words)); return true;
		case event::render_mode: exec_render_mode(ctx, read_payload<render_mode_t>(payload, words)); return true;
		case event::zcull_state: exec_zcull_state(ctx, read_payload<zcull_state_t>(payload, words)); return true;
		case event::notify: exec_notify(ctx, read_payload<notify_t>(payload, words)); return true;
		case event::sync: exec_sync(ctx, read_payload<sync_t>(payload, words)); return true;
		case event::transfer_0039: exec_transfer_0039(ctx, read_payload<transfer_0039_t>(payload, words)); return true;
		case event::transfer_3089: exec_transfer_3089(ctx, read_payload<transfer_3089_t>(payload, words)); return true;
		case event::inline_308a:
		{
			const auto p = read_payload<inline_308a_t>(payload, words);
			constexpr u32 head = sizeof(inline_308a_t) / 4;
			ensure(words >= head + p.count);
			exec_inline_308a(ctx, p, payload + head);
			return true;
		}
		case event::queue_event: exec_queue_event(ctx, read_payload<queue_event_t>(payload, words)); return true;
		case event::flip_in_list: exec_flip_in_list(ctx, read_payload<flip_in_list_t>(payload, words)); return true;
		case event::user_command: exec_user_command(ctx, read_payload<user_command_t>(payload, words)); return true;
		case event::selfjump: exec_selfjump(ctx, read_payload<selfjump_t>(payload, words)); return true;
		case event::position: exec_position(ctx, read_payload<position_t>(payload, words)); return true;
		case event::acquire: exec_acquire(ctx, read_payload<acquire_t>(payload, words)); return true;
		case event::fb_options: exec_fb_options(ctx, read_payload<fb_options_t>(payload, words)); return true;
		case event::flip_command: exec_flip_command(ctx, read_payload<flip_command_t>(payload, words)); return true;
		case event::draw_flag: exec_draw_flag(ctx, read_payload<draw_flag_t>(payload, words)); return true; // vanillad1: X548.3 T2 cut
		case event::fence: exec_fence(ctx, read_payload<fence_t>(payload, words)); return true; // vanillad1: X548.3 T2
		default: return false;
		}
	}
}

namespace rsx::vd1_s2
{
	// vanillad1: X548.3 T1: the post (declared here, defined by builder B in vd1_split.h; every caller includes vd1_split.h).
	// Mode 2, on A: one ticket of kind `kind` with the payload's `bytes` (a multiple of 4) and `tail_words` more words (the
	// NV308A words; tail may be null when tail_words is 0); B runs it before post returns (T1).
	// vanillad1: X548.3 T2 cut: a ticket or a record by vd1_ev::wants_ticket, the carry by take_carry; a record may_fold()
	// names may still wait in the stream when this returns (the contract at the top). The signature is T1's.
	inline void post_raw(vd1_ticket::event kind, const void* payload, u32 bytes, const u32* tail, u32 tail_words);

	template <typename P>
	inline void post(vd1_ticket::event kind, const P& p, const u32* tail = nullptr, u32 tail_words = 0)
	{
		static_assert(std::is_trivially_copyable_v<P> && sizeof(P) % 4 == 0 && alignof(P) <= 4);

		// vanillad1: X548.3 T2 step 0: A's posts counted, one in 16 timed (every one inside a timed handler call); B's own
		// posts (made while B runs) go straight through
		auto& at = vd1_ev::g_at;
		if (!vd1_ev::a_posting()) [[unlikely]]
		{
			post_raw(kind, &p, static_cast<u32>(sizeof(P)), tail, tail_words);
			return;
		}

		at.posts++;
		if (!at.time_posts && (at.post_sample++ & 15) != 0) [[likely]]
		{
			post_raw(kind, &p, static_cast<u32>(sizeof(P)), tail, tail_words);
			return;
		}

		// On one thread B's part runs inside the post: its counters' deltas come off (a flip's 10-s line inside resets them:
		// that sample is not booked; t_last_us tells)
		auto& sc = vd1_stream::g_ctr;
		const bool one = vd1_halves::g_mode == vd1_ev::mode_t1;
		const u64 w0 = sc.t_last_us;
		const u64 b0 = one ? sc.tsc_apply + sc.tsc_compare + sc.tsc_exec : 0;
		at.tsc_carry_now = 0;
		at.timing = true;
		const u64 t0 = utils::get_tsc();
		post_raw(kind, &p, static_cast<u32>(sizeof(P)), tail, tail_words);
		const u64 d = utils::get_tsc() - t0;
		at.timing = false;

		if (at.time_posts)
		{
			at.tsc_in_posts += d;
		}

		if (one && sc.t_last_us != w0) [[unlikely]]
		{
			return;
		}

		const u64 b = one ? (sc.tsc_apply + sc.tsc_compare + sc.tsc_exec) - b0 : 0;
		const u64 carry = std::min(at.tsc_carry_now, d);
		at.post_timed++;
		at.tsc_carry += carry;
		at.tsc_post_own += d - std::min(d, b + carry);
	}
}

// vanillad1: X548.3 T2 (mode 3): the graphics-state flags a handler writes or tests: A's own (vd1_ev::g_a_gs, carried to B in
// stream order) on A's thread in mode 3, else the thread's member as before (one load and test of the mode). Write-only uses:
// VD1_GS(ctx) |= bits / .set(bits); A's tests: & / .test; a clear: vd1_ev::a_gs_clear in mode 3 (nv4097.cpp).
#define VD1_GS(ctx) (::rsx::vd1_ev::a_gs_here() ? ::rsx::vd1_ev::g_a_gs : (ctx)->rsxthr->m_graphics_state)
