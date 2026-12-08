#pragma once

#include "util/types.hpp"
#include "Emu/RSX/gcm_enums.h"

#include <span>
#include <utility>

struct RsxDmaControl;

namespace rsx
{
	class thread;
	struct rsx_iomap_table;

	namespace FIFO
	{
		enum internal_commands : u32
		{
			FIFO_NOP = 0xBABEF1F4,
			FIFO_EMPTY = 0xDEADF1F0,
			FIFO_BUSY = 0xBABEF1F0,
			FIFO_ERROR = 0xDEADBEEF,
			FIFO_PACKET_BEGIN = 0xF1F0,
			FIFO_DISABLED_COMMAND = 0xF1F4,
			FIFO_DRAW_BARRIER = 0xF1F8,
		};

		enum flatten_op : u32
		{
			NOTHING = 0,
			EMIT_END = 1,
			EMIT_BARRIER = 2
		};

		enum class state : u8
		{
			running = 0,
			empty = 1,    // PUT == GET
			spinning = 2, // Puller continuously jumps to self addr (synchronization technique)
			nop = 3,      // Puller is processing a NOP command
			lock_wait = 4,// Puller is processing a lock acquire
			paused = 5,   // Puller is paused externallly
		};

		enum class interrupt_hint : u8
		{
			conditional_render_eval = 1,
			zcull_sync = 2
		};

		struct register_pair
		{
			u32 reg;
			u32 value;

			void set(u32 reg, u32 val)
			{
				this->reg = reg;
				this->value = val;
			}
		};

		// vanillad1: flatten repeat draws (P8): VANILLAD1_FLATTEN=1 (read once, logged once); =2 also logs the first instanced draws;
		// VANILLAD1_FLATTEN_MAX=<n> closes a run after n draws (0 / unset: no limit)
		bool vd1_flatten_enabled();
		bool vd1_flatten_log();
		u32 vd1_flatten_max();
		// VANILLAD1_FLATTEN_OFF=<letters> turns pieces off for a bisection: t = constant data passthrough,
		// d = dropping unchanged registers, c = chaining of repeat blocks
		bool vd1_flatten_off(char what);

		// vanillad1: X527.17h DMERGE (live SP40): 0 = stock; 1 = runs of draws that differ only in transform constants, a
		// changed constant load, vertex data offsets / bases chained into one clause (each draw its own subdraw, the changes
		// as barriers between them); 3 = constants only (a changed load or vertex offset ends the run); 2 = count only
		// (vd1m_observe: what 1 would chain, nothing changed); 4 = 1 + index array address / DMA changes (X527.17k: barriers
		// replayed per subdraw, nv4097 vd1_set_index_array). RSXFIFO.cpp has the rules and the 10-s line.
		u32 vd1m_mode();
		void vd1m_observe(u32 reg, u32 value, const u32* regs, u32 pos);
		void vd1m_log();

		class flattening_helper
		{
			enum register_props : u8
			{
				none = 0,
				skip_on_match = 1,
				always_ignore = 2
			};

			enum optimization_hint : u8
			{
				unknown,
				load_low,
				load_unoptimizable,
				application_not_compatible
			};

			// Workaround for MSVC, C2248
			static constexpr u8 register_props_always_ignore = register_props::always_ignore;

			static constexpr std::array<u8, 0x10000 / 4> m_register_properties = []
			{
				constexpr std::array<std::pair<u32, u32>, 4> ignorable_ranges =
				{{
					// General
					{ NV4097_INVALIDATE_VERTEX_FILE, 3 }, // PSLight clears VERTEX_FILE[0-2]
					{ NV4097_INVALIDATE_VERTEX_CACHE_FILE, 1 },
					{ NV4097_INVALIDATE_L2, 1 },
					{ NV4097_INVALIDATE_ZCULL, 1 }
				}};

				std::array<u8, 0x10000 / 4> register_properties{};

				for (const auto& method : ignorable_ranges)
				{
					for (u32 i = 0; i < method.second; ++i)
					{
						register_properties[method.first + i] |= register_props_always_ignore;
					}
				}

				return register_properties;
			}();

			u32 deferred_primitive = 0;
			u32 draw_count = 0;
			bool in_begin_end = false;
			bool vd1_constants_seen = false; // vanillad1: flatten repeat draws (P8): constant data came since the last END
			u64 vd1_last_range = 0;          // the last block's one index range (first << 32 | count), 0 = unknown
			u32 vd1_pstat[16] = {};           // VANILLAD1_FLATTEN=2: look-ahead failures by reason (vd1_peek_fail)
			u32 vd1_pfail_logged = 0;
			u32 vd1_stat[8] = {};            // VANILLAD1_FLATTEN=2: chained, no constants, no range, other range, prim change, breaker register, other

			bool enabled = false;
			u32  num_collapsed = 0;
			optimization_hint fifo_hint = unknown;

			// vanillad1: X527.17h DMERGE (live SP40, RSXFIFO.cpp vd1m_*): the run of draws the flattener holds open under SP40
			bool vd1m_barrier = false;     // an execution barrier (constants, a changed constant load or vertex offset) since the END
			bool vd1m_needs_full = false;  // of them a changed constant load or vertex offset (SP40=1 only)
			u32 vd1m_run = 0;              // draws in the open run
			u32 vd1m_run_pos = 0;          // FIFO position of the run's first BEGIN
			bool vd1m_touched = false;     // SP40 deferred an END or chained a BEGIN: run_FIFO marks the open clause
			// X527.17j review (agent 20) 3: a constant load / vertex offset / base change was deferred in the open clause, so those
			// registers hold their old values until it is drawn (push_draw_parameter_change's rollback): never "same, drop"
			bool vd1m_held = false;
			bool vd1m_load_held = false;   // of them the constant load, its pending value:
			u32 vd1m_load_value = 0;
			u32 vd1m_draw_reg = 0;         // review 4: the open clause's DRAW_ARRAYS / DRAW_INDEX_ARRAY (0: none yet)
			bool vd1m_index_held = false;  // X527.17k SP40=4: an index array change was deferred in the open clause

			void vd1m_clear_clause() { vd1m_held = vd1m_load_held = vd1m_index_held = false; vd1m_draw_reg = 0; }

			void reset(bool _enabled);

		public:
			flattening_helper() = default;
			~flattening_helper() = default;

			u32 get_primitive() const { return deferred_primitive; }
			bool is_enabled() const { return enabled; }
			u32 get_collapsed() const { return num_collapsed; } // vanillad1: flatten repeat draws (P8)
			// vanillad1: X548.3 T2 review R1: the state is final: off, and stock's evaluation keeps it off (unoptimizable: only a
			// frame of <= 2000 draws moves the hint to load_low, which turns nothing on; not compatible: never again). SP40's DMERGE
			// modes 1 / 3 / 4 force it on whatever this says: the caller tests vd1m_mode() too.
			bool vd1_settled() const { return !enabled && (fifo_hint == load_unoptimizable || fifo_hint == application_not_compatible); }

			void force_disable();
			void evaluate_performance(u32 total_draw_count);
			void vd1_peek_fail(u32 why, u32 a, u32 b, u32 c);
			inline flatten_op test(register_pair& command, const u32* regs = nullptr, u64 vd1_range = 0);

			u32 vd1m_pos = 0;              // vanillad1: X527.17h DMERGE: the FIFO position of the command test() looks at (run_FIFO sets it)
			bool vd1m_open_barrier = false; // X527.17j review 5: at a BEGIN, the open clause ends in a barrier's empty range (run_FIFO sets it)
			bool vd1m_take_touched() { return std::exchange(vd1m_touched, false); }
		};

		class FIFO_control
		{
		private:
			mutable rsx::thread* m_thread;
			RsxDmaControl* m_ctrl = nullptr;
			const rsx::rsx_iomap_table* m_iotable;
			u32 m_internal_get = 0;

			u32 m_memwatch_addr = 0;
			u32 m_memwatch_cmp = 0;
			u32 m_vd1_spin_ea = 0; // vanillad1: X548.1 instruments: the self-jump's address while read() spins on it

			u32 m_command_reg = 0;
			u32 m_command_inc = 0;
			u32 m_remaining_commands = 0;
			u32 m_args_ptr = 0;
			u32 m_cmd = ~0u;

			u32 m_cache_addr = 0;
			u32 m_cache_size = 0;
			alignas(64) std::byte m_cache[8][128];

		public:
			FIFO_control(rsx::thread* pctrl);
			~FIFO_control() = default;

			u32 translate_address(u32 addr) const;

			std::pair<bool, u32> fetch_u32(u32 addr);
			void invalidate_cache() { m_cache_size = 0; }

			u32 get_pos() const { return m_internal_get; }
			u32 last_cmd() const { return m_cmd; }
			// vanillad1: X548.1 instruments: after read() gave FIFO_EMPTY, the address (ea) of the jump-to-self it spins on, else 0
			u32 vd1_spin_ea() const { return m_memwatch_addr ? m_vd1_spin_ea : 0; }
			void sync_get() const;
			std::span<const u32> get_current_arg_ptr(u32 length_in_words) const;
			u32 get_remaining_args_count() const { return m_remaining_commands; }
			void restore_state(u32 cmd, u32 count);
			void inc_get(bool wait);

			void set_get(u32 get, u32 spin_cmd = 0);
			void abort();

			template <bool = true>
			u32 read_put() const;

			void read(register_pair& data);
			inline bool read_unsafe(register_pair& data);
			bool skip_methods(u32 count);

			// vanillad1: X527.17 FCHAIN (live SP18): the next packet's header read the way read() reads a plain method packet,
			// only when it is one (no flow control, no NOP, no memwatch) and every word of it lies before put. 0 = taken (commit:
			// the state read() leaves; else only data and *count, nothing changed), else the reason it is left to read()
			enum vd1_chain_reason : u32
			{
				vd1_chain_ok = 0,
				vd1_chain_memwatch,
				vd1_chain_empty,
				vd1_chain_unmapped,
				vd1_chain_flow,
				vd1_chain_nop,
				vd1_chain_bounds,
				vd1_chain_reasons
			};
			u32 vd1_chain(register_pair& data, bool commit, u32& count);
			// vanillad1: X527.17e TIGHT (live SP30): vd1_chain with put read once and kept while it bounds the packets
			// (`put` is the caller's copy; read again only when a packet would reach it; rereads counts those reads)
			u32 vd1_chain_cached(register_pair& data, bool commit, u32& count, u32& put, u64& rereads);
		};
	}
}
