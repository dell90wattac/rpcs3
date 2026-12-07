#include "stdafx.h"
#include "draw_call.hpp"

#include "Emu/RSX/rsx_methods.h" // FIXME
#include "Emu/RSX/Utils/rsx_utils.h"
#include "Emu/RSX/RSXThread.h"
#include "Emu/RSX/Common/BufferUtils.h"
#include "Emu/RSX/NV47/HW/context.h"
#include "Emu/RSX/NV47/HW/nv4097.h"

// Always import this after other HW definitions
#include "Emu/RSX/NV47/HW/context_accessors.define.h"

#include <util/serialization.hpp>
#include "Emu/vd1_live.h" // vanillad1: X527.17h DMERGE (SP40)
#include "Emu/RSX/vd1_ticket.h" // vanillad1: X548.3 S1

namespace rsx
{
	void draw_clause::operator()(utils::serial& ar)
	{
		ar(draw_command_ranges, draw_command_barriers, current_range_index, primitive, command, is_immediate_draw, is_disjoint_primitive, primitive_barrier_enable, inline_vertex_array);
	}

	void draw_clause::insert_command_barrier(command_barrier_type type, u32 arg0, u32 arg1, u32 index)
	{
		ensure(!draw_command_ranges.empty());

		auto _do_barrier_insert = [this](barrier_t&& val)
		{
			if (draw_command_barriers.empty() || draw_command_barriers.back() < val)
			{
				draw_command_barriers.push_back(val);
				return;
			}

			for (auto it = draw_command_barriers.begin(); it != draw_command_barriers.end(); it++)
			{
				if (*it < val)
				{
					continue;
				}

				draw_command_barriers.insert(it, val);
				break;
			}
		};

		draw_command_barrier_mask |= (1u << type);

		if (type == primitive_restart_barrier)
		{
			// Rasterization flow barrier
			const auto& last = draw_command_ranges[current_range_index];
			const auto address = last.first + last.count;

			_do_barrier_insert({
				.draw_id = current_range_index,
				.timestamp = 0,
				.address = address,
				.index = index,
				.arg0 = arg0,
				.arg1 = arg1,
				.flags = 0,
				.type = type
			});
		}
		else
		{
			// Execution dependency barrier. Requires breaking the current draw call sequence and start another.
			if (draw_command_ranges.back().count > 0)
			{
				append_draw_command({});
			}
			else
			{
				// In case of back-to-back modifiers, do not add duplicates
				current_range_index = draw_command_ranges.size() - 1;
			}

			_do_barrier_insert({
				.draw_id = current_range_index,
				.timestamp = rsx::get_shared_tag(),
				.address = ~0u,
				.index = index,
				.arg0 = arg0,
				.arg1 = arg1,
				.flags = 0,
				.type = type
			});

			last_execution_barrier_index = current_range_index;
		}
	}

	// vanillad1: X527.17j DMERGE review 2: the constant words copied into the clause, the barrier pointing at the copy
	void draw_clause::vd1_insert_constants_copy(std::span<const u32> words, u32 count, u32 register_index)
	{
		const u32 at = vd1_constant_store.size();
		ensure(at < vd1_copied_bit);
		for (u32 i = 0; i < count; ++i)
		{
			vd1_constant_store.push_back(i < words.size() ? words[i] : 0u);
		}
		insert_command_barrier(transform_constant_update_barrier, vd1_copied_bit | at, count, register_index);
	}

	bool draw_clause::check_trivially_instanced() const
	{
		if (pass_count() <= 1)
		{
			// Cannot instance one draw call or less
			return false;
		}

		if (draw_command_barriers.empty())
		{
			return false;
		}

		// Barriers must exist, but can only involve updating transform constants (for now)
		// vanillad1: X527.17j DMERGE review 7: an SP40 clause with constant-load changes is not instanced (a path P8 never ran)
		const u32 compatible_barrier_mask =
			(vd1_dmerge ? 0u : (1u << rsx::transform_constant_load_modifier_barrier)) |
			(1u << rsx::transform_constant_update_barrier);

		if (draw_command_barrier_mask & ~compatible_barrier_mask)
		{
			return false;
		}

		// For instancing all draw calls must be identical
		// FIXME: This requirement can be easily lifted by chunking contiguous chunks.
		const auto& ref = draw_command_ranges.front();
		// vanillad1: flatten repeat draws (P8): with VANILLAD1_FLATTEN=1 a dangling trailing barrier (count 0) is no draw
		const u32 vd1_n = (rsx::FIFO::vd1_flatten_enabled() || vd1_dmerge) ? pass_count() : ::size32(draw_command_ranges); // X527.17h: SP40's too
		for (u32 i = 1; i < vd1_n; ++i)
		{
			if (draw_command_ranges[i].first != ref.first || draw_command_ranges[i].count != ref.count)
			{
				return false;
			}
		}
		return true;
	}

	void draw_clause::reset(primitive_type type)
	{
		current_range_index = ~0u;
		last_execution_barrier_index = 0;
		draw_command_barrier_mask = 0;

		command = draw_command::none;
		primitive = type;
		primitive_barrier_enable = false;
		is_trivial_instanced_draw = false;
		vd1_dmerge = false; // vanillad1: X527.17h DMERGE
		vd1_constant_store.clear();

		draw_command_ranges.clear();
		draw_command_barriers.clear();
		inline_vertex_array.clear();

		is_disjoint_primitive = is_primitive_disjointed(primitive);
	}

	const rsx::simple_array<draw_range_t>& draw_clause::get_subranges() const
	{
		ensure(!is_single_draw());

		const auto range = get_range();
		const auto limit = range.first + range.count;
		const auto _pass_count = pass_count();

		auto &ret = subranges_store;
		ret.clear();
		ret.reserve(_pass_count);

		u32 previous_barrier = range.first;
		u32 vertex_counter = 0;

		for (auto it = current_barrier_it;
			it != draw_command_barriers.end() && it->draw_id == current_range_index;
			it++)
		{
			const auto& barrier = *it;
			if (barrier.type != primitive_restart_barrier)
				continue;

			if (barrier.address <= range.first)
				continue;

			if (barrier.address >= limit)
				break;

			const u32 count = barrier.address - previous_barrier;
			ret.push_back({ 0, vertex_counter, count });
			previous_barrier = barrier.address;
			vertex_counter += count;
		}

		ensure(!ret.empty());
		ensure(previous_barrier < limit);
		ret.push_back({ 0, vertex_counter, limit - previous_barrier });

		return ret;
	}

	// vanillad1: flatten repeat draws (P8)
	void draw_clause::vd1_execute_dangling(context* ctx) const
	{
		if (!rsx::FIFO::vd1_flatten_enabled() && !vd1_dmerge) // X527.17h: a clause SP40 built takes P8's replay too
		{
			execute_pipeline_dependencies(ctx);
			return;
		}

		// An instance config makes the replay copy the constants into the register file and skip the upload
		instanced_draw_config_t config{};
		execute_pipeline_dependencies(ctx, &config);
		if (config.transform_constants_data_changed)
		{
			RSX(ctx)->m_graphics_state |= rsx::pipeline_state::transform_constants_dirty;
		}
	}

	u32 draw_clause::execute_pipeline_dependencies(context* ctx, instanced_draw_config_t* instance_config) const
	{
		u32 result = 0u;
		u32 vd1_patch_first = umax, vd1_patch_end = 0; // vanillad1: X527.17j DMERGE review 9 (an SP40 clause only)
		for (auto it = current_barrier_it;
			it != draw_command_barriers.end() && it->draw_id == current_range_index;
			it++)
		{
			const auto& barrier = *it;
			if (vd1_ticket::g_on) [[unlikely]] // vanillad1: X548.3 S1: the replay's writes are part of the next ticket
			{
				vd1_ticket::g_ctr.barriers[std::min<u32>(static_cast<u32>(barrier.type), 7)]++;
				switch (barrier.type)
				{
				case index_base_modifier_barrier: vd1_ticket::mark_word(NV4097_SET_VERTEX_DATA_BASE_INDEX); break;
				case vertex_base_modifier_barrier: vd1_ticket::mark_word(NV4097_SET_VERTEX_DATA_BASE_OFFSET); break;
				case vertex_array_offset_modifier_barrier: vd1_ticket::mark_word(NV4097_SET_VERTEX_DATA_ARRAY_OFFSET + barrier.index); break;
				case transform_constant_load_modifier_barrier: vd1_ticket::mark_word(NV4097_SET_TRANSFORM_CONSTANT_LOAD); vd1_ticket::mark_word(NV4097_SET_TRANSFORM_PROGRAM_LOAD); break;
				case vd1_index_array_barrier: vd1_ticket::mark_word(NV4097_SET_INDEX_ARRAY_DMA); vd1_ticket::mark_word(NV4097_SET_INDEX_ARRAY_ADDRESS); break;
				default: break; // constants: batch_decode marks its slots
				}
			}
			switch (barrier.type)
			{
			case primitive_restart_barrier:
			{
				break;
			}
			case index_base_modifier_barrier:
			{
				// Change index base offset
				REGS(ctx)->decode(NV4097_SET_VERTEX_DATA_BASE_INDEX, barrier.arg0);
				result |= index_base_changed;
				break;
			}
			case vertex_base_modifier_barrier:
			{
				// Change vertex base offset
				REGS(ctx)->decode(NV4097_SET_VERTEX_DATA_BASE_OFFSET, barrier.arg0);
				result |= vertex_base_changed;
				break;
			}
			case vertex_array_offset_modifier_barrier:
			{
				// Change vertex array offset
				REGS(ctx)->decode(NV4097_SET_VERTEX_DATA_ARRAY_OFFSET + barrier.index, barrier.arg0);
				result |= vertex_arrays_changed;
				break;
			}
			case transform_constant_load_modifier_barrier:
			{
				// Change the transform load target. Does not change result mask.
				// vanillad1: flatten repeat draws (P8): stock writes the program load register; with VANILLAD1_FLATTEN=1 the constant load.
				// X527.17h DMERGE: also with SP40 on (any value) or in a clause SP40 built: the barrier is the constant load's
				// own (set_transform_constant_load pushes it), so its value goes back to that register
				REGS(ctx)->decode((rsx::FIFO::vd1_flatten_enabled() || vd1_dmerge) ? // X527.17j review 6: only SP40's own clauses
					NV4097_SET_TRANSFORM_CONSTANT_LOAD : NV4097_SET_TRANSFORM_PROGRAM_LOAD, barrier.arg0);
				break;
			}
			case transform_constant_update_barrier:
			{
				// Update transform constants
				// vanillad1: X527.17j DMERGE review 2: an SP40 clause's words come from its own copy, never the FIFO again
				// vanillad1: X548.3 S1 step 0: every clause's constant barrier carries its own copy now (nv4097.cpp)
				const bool vd1_copied = (barrier.arg0 & vd1_copied_bit) != 0;
				const u32 vd1_at = barrier.arg0 & ~vd1_copied_bit;
				auto buffer = vd1_copied ?
					std::span<const u32>(vd1_constant_store.data() + vd1_at, std::min<u32>(barrier.arg1, vd1_constant_store.size() - std::min<u32>(vd1_at, vd1_constant_store.size()))) :
					std::span<const u32>(static_cast<const u32*>(vm::base(RSX(ctx)->fifo_ctrl->translate_address(barrier.arg0))), barrier.arg1);
				auto notify = [&](rsx::context*, u32 load, u32 count)
				{
					if (!instance_config)
					{
						// vanillad1: X527.17j DMERGE review 9: in an SP40 clause the subdraw's constant packets are uploaded
						// once, after the last of them (each upload is the whole block; only the last one reaches the draw)
						if (vd1_dmerge)
						{
							vd1_patch_first = std::min(vd1_patch_first, load);
							vd1_patch_end = std::max(vd1_patch_end, load + count);
							return true;
						}
						return false;
					}

					instance_config->transform_constants_data_changed = true;
					instance_config->patch_load_offset = load;
					instance_config->patch_load_count = count;
					return true;
				};

				nv4097::set_transform_constant::batch_decode(ctx, NV4097_SET_TRANSFORM_CONSTANT + barrier.index, buffer, notify);
				result |= transform_constants_changed;
				break;
			}
			case vd1_index_array_barrier:
			{
				// vanillad1: X527.17k DMERGE SP40=4: this subdraw's index array; upload_vertex_data reads the registers per
				// subdraw (get_raw_index_array), as for separate draws. No vertex state flag: the ranges are rescanned anyway
				REGS(ctx)->decode(barrier.index ? NV4097_SET_INDEX_ARRAY_DMA : NV4097_SET_INDEX_ARRAY_ADDRESS, barrier.arg0);
				break;
			}
			default:
				fmt::throw_exception("Unreachable");
			}
		}

		// vanillad1: X527.17j DMERGE review 9: the one upload of this subdraw's constant changes (the union of their ranges)
		if (vd1_patch_end > vd1_patch_first)
		{
			RSX(ctx)->patch_transform_constants(ctx, vd1_patch_first, vd1_patch_end - vd1_patch_first);
		}

		return result;
	}
}

