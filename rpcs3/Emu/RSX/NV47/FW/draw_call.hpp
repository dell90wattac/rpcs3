#pragma once

#include "draw_call.inc.h"

#include "Emu/RSX/Common/simple_array.hpp"
#include "Emu/RSX/gcm_enums.h"
#include "util/logs.hpp"

#include <span>

namespace rsx
{
	struct instanced_draw_config_t
	{
		bool transform_constants_data_changed;

		u32 patch_load_offset;
		u32 patch_load_count;
	};

	class draw_clause
	{
		// Stores the first and count argument from draw/draw indexed parameters between begin/end clauses.
		rsx::simple_array<draw_range_t> draw_command_ranges{};

		// Stores rasterization barriers for primitive types sensitive to adjacency
		rsx::simple_array<barrier_t> draw_command_barriers{};

		// Counter used to parse the commands in order
		u32 current_range_index{};

		// Location of last execution barrier
		u32 last_execution_barrier_index{};

		// Mask of all active barriers
		u32 draw_command_barrier_mask = 0;

		// Draw-time iterator to the draw_command_barriers struct
		mutable rsx::simple_array<barrier_t>::iterator current_barrier_it {};

		// Subranges memory cache
		mutable rsx::simple_array<draw_range_t> subranges_store;

		// Helper functions
		// Add a new draw command
		void append_draw_command(const draw_range_t& range)
		{
			current_range_index = draw_command_ranges.size();
			draw_command_ranges.push_back(range);
		}

		// Insert a new draw command within the others
		void insert_draw_command(u32 index, const draw_range_t& range)
		{
			auto range_It = draw_command_ranges.begin();
			std::advance(range_It, index);

			current_range_index = index;
			draw_command_ranges.insert(range_It, range);

			// Update all barrier draw ids after this one
			for (auto& barrier : draw_command_barriers)
			{
				if (barrier.draw_id >= index)
				{
					barrier.draw_id++;
				}
			}
		}

		bool check_trivially_instanced() const;

	public:
		primitive_type primitive{};
		draw_command command{};

		bool is_immediate_draw{};          // Set if part of the draw is submitted via push registers
		bool is_disjoint_primitive{};      // Set if primitive type does not rely on adjacency information
		bool primitive_barrier_enable{};   // Set once to signal that a primitive restart barrier can be inserted
		bool is_rendering{};               // Set while we're actually pushing the draw calls to host GPU
		bool is_trivial_instanced_draw{};  // Set if the draw call can be executed on the host GPU as a single instanced draw.
		bool vd1_dmerge{};                 // vanillad1: X527.17h DMERGE (SP40): this clause was built by SP40's chaining (reset() clears it)

		// vanillad1: X527.17j DMERGE review (agent 20) 2: an SP40 clause's constant barriers own a copy of their words (the FIFO
		// they came from may be reused by the producer before the clause is drawn); arg0 = vd1_copied_bit | offset in here
		static constexpr u32 vd1_copied_bit = 0x80000000u;
		rsx::simple_array<u32> vd1_constant_store{};
		void vd1_insert_constants_copy(std::span<const u32> words, u32 count, u32 register_index);

		// X527.17j review 5: the open clause ends in the empty range an execution barrier opens (the next draw starts its own pass)
		bool vd1_ends_with_barrier() const { return !draw_command_ranges.empty() && draw_command_ranges.back().count == 0; }

		// vanillad1: X527.21 OFFSCREEN (SP48): the clause's only subdraw (one range, at most the empty range of a dangling
		// execution barrier after it: the registers at end() are then that subdraw's), else null
		const draw_range_t* vd1_only_range() const
		{
			const usz n = draw_command_ranges.size();
			if ((n == 1 || (n == 2 && draw_command_ranges[1].count == 0)) && draw_command_ranges[0].count != 0)
			{
				return &draw_command_ranges[0];
			}
			return nullptr;
		}

		rsx::simple_array<u32> inline_vertex_array{};

		void operator()(utils::serial& ar);

		void insert_command_barrier(command_barrier_type type, u32 arg0, u32 arg1 = 0, u32 register_index = 0);

		/**
		 * Optimize commands for rendering
		 */
		void compile()
		{
			// End draw call append mode
			current_range_index = ~0u;
			// Check if we can instance on host
			is_trivial_instanced_draw = check_trivially_instanced();
		}

		/**
		 * Insert one command range
		 */

		void append(u32 first, u32 count)
		{
			const bool barrier_enable_flag = primitive_barrier_enable;
			primitive_barrier_enable = false;

			if (!draw_command_ranges.empty())
			{
				auto& last = draw_command_ranges[current_range_index];

				if (last.count == 0)
				{
					// Special case, usually indicates an execution barrier
					last.first = first;
					last.count = count;
					return;
				}

				if (last.first + last.count == first)
				{
					if (!is_disjoint_primitive && barrier_enable_flag)
					{
						// Insert barrier
						insert_command_barrier(primitive_restart_barrier, 0);
					}

					last.count += count;
					return;
				}

				for (auto index = last_execution_barrier_index; index < draw_command_ranges.size(); ++index)
				{
					if (draw_command_ranges[index].first == first &&
						draw_command_ranges[index].count == count)
					{
						// Duplicate entry. Usually this indicates a botched instancing setup.
						rsx_log.error("Duplicate draw request. Start=%u, Count=%u", first, count);
						return;
					}

					if (draw_command_ranges[index].first > first)
					{
						insert_draw_command(index, { 0, first, count });
						return;
					}
				}
			}

			append_draw_command({ 0, first, count });
		}

		/**
		 * Returns how many vertex or index will be consumed by the draw clause.
		 */
		u32 get_elements_count() const
		{
			if (draw_command_ranges.empty())
			{
				ensure(command == rsx::draw_command::inlined_array);
				return 0;
			}

			return get_range().count;
		}

		u32 min_index() const
		{
			if (draw_command_ranges.empty())
			{
				ensure(command == rsx::draw_command::inlined_array);
				return 0;
			}

			return get_range().first;
		}

		bool is_single_draw() const
		{
			if (is_disjoint_primitive)
				return true;

			if (draw_command_ranges.empty())
			{
				ensure(!inline_vertex_array.empty());
				return true;
			}

			ensure(current_range_index != ~0u);
			for (const auto& barrier : draw_command_barriers)
			{
				if (barrier.draw_id != current_range_index)
					continue;

				if (barrier.type == primitive_restart_barrier)
					return false;
			}

			return true;
		}

		bool empty() const
		{
			return (command == rsx::draw_command::inlined_array) ? inline_vertex_array.empty() : draw_command_ranges.empty();
		}

		u32 pass_count() const
		{
			if (draw_command_ranges.empty())
			{
				ensure(!inline_vertex_array.empty());
				return 1u;
			}

			u32 count = ::size32(draw_command_ranges);
			if (draw_command_ranges.back().count == 0)
			{
				// Dangling barrier
				ensure(count > 1);
				count--;
			}

			return count;
		}

		primitive_class classify_mode() const
		{
			return primitive >= rsx::primitive_type::triangles
				? primitive_class::polygon
				: primitive_class::non_polygon;
		}

		void reset(rsx::primitive_type type);

		void begin()
		{
			current_range_index = 0;
			current_barrier_it = draw_command_barriers.begin();
			is_rendering = true;
		}

		void end()
		{
			current_range_index = draw_command_ranges.size() - 1;
		}

		bool next()
		{
			current_range_index++;
			if (current_range_index >= draw_command_ranges.size())
			{
				current_range_index = 0;
				is_rendering = false;
				return false;
			}

			// Advance barrier iterator so it always points to the current draw
			for (;
				current_barrier_it != draw_command_barriers.end() &&
				current_barrier_it->draw_id < current_range_index;
				++current_barrier_it);

			if (draw_command_ranges[current_range_index].count == 0)
			{
				// Dangling execution barrier
				ensure(current_range_index > 0 && (current_range_index + 1) == draw_command_ranges.size());
				current_range_index = 0;
				is_rendering = false;
				return false;
			}

			return true;
		}

		/**
		 * Only call this once after the draw clause has been fully consumed to reconcile any conflicts
		 */
		void post_execute_cleanup(struct context* ctx)
		{
			ensure(current_range_index == 0);

			if (draw_command_ranges.size() > 1)
			{
				if (draw_command_ranges.back().count == 0)
				{
					// Dangling execution barrier
					current_range_index = draw_command_ranges.size() - 1;
					vd1_execute_dangling(ctx); // vanillad1: flatten repeat draws (P8)
					current_range_index = 0;
				}
			}
		}

		/**
		 * Executes commands reqiured to make the current draw state valid
		 */
		u32 execute_pipeline_dependencies(struct context* ctx, instanced_draw_config_t* instance_config = nullptr) const;
		// vanillad1: flatten repeat draws (P8): the dangling barrier at the end of a run: with VANILLAD1_FLATTEN the constants only go to the register file
		// and the next draw uploads them once (stock uploads the whole constants block for every update)
		void vd1_execute_dangling(struct context* ctx) const;

		// vanillad1: X548.3 S2.1 (SP80=1, vd1_split.h): the clause travels in a ticket as its values (B's clause is rebuilt from
		// them; the barrier iterator and the subrange cache are B's own). vd1_pack writes vd1_pack_words() words.
		u32 vd1_pack_words() const;
		u32* vd1_pack(u32* out) const;
		const u32* vd1_unpack(const u32* in);

		// vanillad1: X548.3 s2b: the begin ticket's clause. vd1_fresh(): the clause is as reset() just left it (no range, barrier,
		// inline word or constant copy; every field reset() sets at its reset value); then two words carry it: the primitive and
		// the two flags reset() leaves alone (is_immediate_draw, is_rendering). vd1_unpack_fresh runs the same reset() on B's
		// clause, sets those two flags and B's barrier iterator, as vd1_unpack did with the whole (empty) clause.
		static constexpr u32 vd1_fresh_words = 2;
		bool vd1_fresh() const;
		u32* vd1_pack_fresh(u32* out) const;
		const u32* vd1_unpack_fresh(const u32* in);

		// vanillad1: X548.3 S2.1: the command side's own file after B drew this clause on its copy (q1's "one rule": the next
		// handlers read the replayed values). Stock's walk (execute_nop_draw's begin / execute / next, then post_execute_cleanup's
		// dangling barrier) with the register writes only: no constant upload (a B act), and the clause left as stock's draw
		// leaves it (range index 0, not rendering).
		void vd1_replay_registers(struct context* ctx);

		/**
		 * Returns the first-count data for the current subdraw
		 */
		const draw_range_t& get_range() const
		{
			ensure(current_range_index < draw_command_ranges.size());
			return draw_command_ranges[current_range_index];
		}

		/*
		 * Returns a compiled list of all subdraws.
		 * NOTE: This is a non-trivial operation as it takes disjoint primitive boundaries into account.
		 */
		const rsx::simple_array<draw_range_t>& get_subranges() const;
	};
}
