#include "stdafx.h"
#include "Emu/vd1_live.h"
#include "Emu/Cell/timers.hpp" // vanillad1: X301: get_system_time for the 10-s lines
#include "VKGSRender.h"
#include "../Common/BufferUtils.h"
#include "../rsx_methods.h"
#include "../vd1_rsx_split.h" // vanillad1: X527.18 SPLIT (SP41)
#include "../vd1_offscreen.h" // vanillad1: X527.21 OFFSCREEN (SP48)
#include "vkutils/buffer_object.h"
#include "util/asm.hpp" // vanillad1: X527.15 SP22: utils::get_tsc, get_tsc_freq
#include "Emu/system_config.h" // vanillad1: X527.15 SP23: g_cfg.video.multithreaded_rsx (the check mode)

#include <span>
#include <map> // vanillad1: X527.15 SP24: the slot free list
#include <bit> // vanillad1: X301 p24: std::rotl
#include <limits> // vanillad1: X527.21 OFFSCREEN
#include <algorithm>
#include <cstring>

namespace vk
{
	std::pair<VkPrimitiveTopology, bool> get_appropriate_topology(rsx::primitive_type mode)
	{
		switch (mode)
		{
		case rsx::primitive_type::lines:
			return { VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false };
		case rsx::primitive_type::line_loop:
			return { VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, true };
		case rsx::primitive_type::line_strip:
			return { VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, false };
		case rsx::primitive_type::points:
			return { VK_PRIMITIVE_TOPOLOGY_POINT_LIST, false };
		case rsx::primitive_type::triangles:
			return { VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false };
		case rsx::primitive_type::triangle_strip:
		case rsx::primitive_type::quad_strip:
			return { VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false };
		case rsx::primitive_type::triangle_fan:
#ifndef __APPLE__
			return { VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, false };
#endif
		case rsx::primitive_type::quads:
		case rsx::primitive_type::polygon:
			return { VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true };
		default:
			fmt::throw_exception("Unsupported primitive topology 0x%x", static_cast<u8>(mode));
		}
	}

	bool is_primitive_native(rsx::primitive_type mode)
	{
		return !get_appropriate_topology(mode).second;
	}

	VkIndexType get_index_type(rsx::index_array_type type)
	{
		switch (type)
		{
		case rsx::index_array_type::u32:
			return VK_INDEX_TYPE_UINT32;
		case rsx::index_array_type::u16:
			return VK_INDEX_TYPE_UINT16;
		}
		fmt::throw_exception("Invalid index array type (%u)", static_cast<u8>(type));
	}
}

namespace
{
	// vanillad1: X301: EIDX (live): an emulated primitive's index list depends only on the primitive and the vertex count, so
	// this frame's earlier list is drawn again instead of generated and uploaded again. Its ring offset lasts the frame, as
	// X302's caches' do (purged with them at the flip: vd1_purge_upload_caches).
	void vd1_idx_advance(u64 offset, u64 length, u64 ring); // vanillad1: X301 p24: IXC's ring age (defined below)

	// vanillad1: X301 p25: the cross-frame caches' safety, live: an entry is used again only within ring / VXCW of its writing
	// (0 = 8), and only while the last frame's allocation times VXCK (0 = 4: two frames in flight and two spare) stays under
	// the rest of the ring, so the allocator needs VXCK such frames to come back over a reused entry. p24's guard (a frame
	// under 1/8 ring) never opened at the plaza (9.5-10.9 MB a frame on a 64 MB ring) and VXC lost 2.9 %.
	inline u64 vd1_xc_window(u64 ring) { const u32 d = vd1::live(vd1::lf::VXCW); return ring / (d ? d : 8); }
	inline bool vd1_xc_guard(u64 frame_alloc, u64 ring) { const u32 k = vd1::live(vd1::lf::VXCK); return ring && frame_alloc * (k ? k : 4) < ring - vd1_xc_window(ring); }

	rsx::unordered_map<u64, VkDeviceSize> g_vd1_emu_index_cache;
	u32 g_vd1_emu_index_hits = 0;
	u32 g_vd1_emu_index_made = 0;

	// vanillad1: X527.15 SP22 (live, counters only): what the vertex and index upload does a frame, by path, logged every 10 s
	// ("vanillad1: vxstats 10s"). 1 = counts and bytes; 2 = also the time of each copy (two TSC reads around it). RSX thread.
	struct vd1_vx_stats_t
	{
		u64 draws = 0, vx_none = 0;
		u64 stock_hits = 0, stock_misses = 0, multi_hits = 0, multi_misses = 0, uncached = 0;
		u64 persistent_bytes = 0, volatile_bytes = 0, copies = 0, copy_ticks = 0;
		u64 idx_draws = 0, idx_hits = 0, idx_uploads = 0, idx_bytes = 0, idx_ticks = 0, idx_restart = 0;
		u64 emu_draws = 0, emu_made = 0, emu_reused = 0, emu_bytes = 0, emu_prefix = 0;
		u64 emu_compared = 0, emu_different = 0; // X527.15 SP23=2
		u64 blocks[5] = {}; // draws by interleaved block count 0, 1, 2, 3, 4+
	};
	vd1_vx_stats_t g_vd1_vx{};

	inline u64 vd1_vx_tsc(u32 mode)
	{
		return mode >= 2 ? utils::get_tsc() : 0;
	}

	std::tuple<u32, std::tuple<VkDeviceSize, VkIndexType>> generate_emulating_index_buffer(
		const rsx::draw_clause& clause, u32 vertex_count,
		vk::data_heap& m_index_buffer_ring_info)
	{
		u32 index_count = get_index_count(clause.primitive, vertex_count);
		u32 upload_size = index_count * sizeof(u16);

		const bool vd1_eidx = vd1::live(vd1::lf::EIDX) != 0;
		const u64 vd1_key = (u64{static_cast<u32>(clause.primitive)} << 32) | vertex_count;
		const u32 vd1_cnt = vd1::live(vd1::lf::SP22);
		if (vd1_cnt) g_vd1_vx.emu_draws++;

		// vanillad1: X527.15 SP23 (live): quads, triangle fans and polygons expand to lists in which the list for n vertices is the
		// first entries of the list for any larger count (quad k: 4k 4k+1 4k+2 4k+2 4k+3 4k; fan triangle i: 0 i+1 i+2), so one
		// list per primitive and frame, made for the next power of two of the largest count seen, serves every draw of that
		// primitive: the same index values, drawn from its first index_count entries. A line loop (its closing 0 is last) keeps
		// EIDX's per-count rule. The list lives in the index ring for the frame, purged with EIDX's (vd1_purge_upload_caches).
		// Quads only in whole quads (stock writes count/4 quads but draws 6*count/4 indices: a partial quad's tail is not written).
		// =2 check mode: every draw gets its own list as without SP23 (EIDX's rule applies); the shared list is still kept and its
		// first entries are compared with that draw's list (a CPU copy), counted in "vxstats 10s" as SP23 compared / different.
		const u32 vd1_sp23_raw = vd1::live(vd1::lf::SP23); // 3 = the prefix lists + the index reuse, 4 = both checked
		const u32 vd1_sp23 = (vd1_sp23_raw == 2 || vd1_sp23_raw == 4) ? 2u : (vd1_sp23_raw ? 1u : 0u);
		const bool vd1_prefix = vd1_sp23 && vertex_count >= 3 && vertex_count <= 0x10000 &&
			((clause.primitive == rsx::primitive_type::quads && (vertex_count % 4) == 0) ||
			 clause.primitive == rsx::primitive_type::triangle_fan || clause.primitive == rsx::primitive_type::polygon);
		const u32 vd1_gen_count = vertex_count; // the per-draw list's count (SP23 makes its shared list separately)
		if (vd1_prefix)
		{
			const auto vd1_prim = clause.primitive == rsx::primitive_type::quads ? rsx::primitive_type::quads : rsx::primitive_type::triangle_fan;
			const u64 vd1_pkey = (u64{static_cast<u32>(vd1_prim)} << 32) | (1ull << 63); // one entry a primitive (fan and polygon share it)
			const u32 vd1_pcount = std::max<u32>(std::bit_ceil(vertex_count), 4u);
			VkDeviceSize vd1_poffset = umax;

			if (const auto found = g_vd1_emu_index_cache.find(vd1_pkey); found != g_vd1_emu_index_cache.end() &&
				(found->second >> 48) >= (vd1_pcount >> 2))
			{
				vd1_poffset = found->second & 0xffff'ffff'ffffull;
				if (vd1_sp23 == 1)
				{
					g_vd1_emu_index_hits++;
					if (vd1_cnt) g_vd1_vx.emu_reused++, g_vd1_vx.emu_prefix++;
					return std::make_tuple(index_count, std::make_tuple(vd1_poffset, VK_INDEX_TYPE_UINT16));
				}
			}
			else
			{
				// The shared list, made at the next power of two of this count
				const u32 vd1_psize = get_index_count(vd1_prim, vd1_pcount) * sizeof(u16);
				vd1_poffset = m_index_buffer_ring_info.alloc<256>(vd1_psize);
				vd1_idx_advance(vd1_poffset, vd1_psize, m_index_buffer_ring_info.size());
				void* pbuf = m_index_buffer_ring_info.map(vd1_poffset, vd1_psize);
				g_fxo->get<rsx::dma_manager>().emulate_as_indexed(pbuf, vd1_prim, vd1_pcount);
				m_index_buffer_ring_info.unmap();
				g_vd1_emu_index_made++;
				if (vd1_cnt) g_vd1_vx.emu_made++, g_vd1_vx.emu_bytes += vd1_psize;
				// the offset (under 2^48) and the count it was made for, over 4 (at most 2^14, in the bits above 48)
				g_vd1_emu_index_cache[vd1_pkey] = vd1_poffset | (u64{vd1_pcount >> 2} << 48);

				if (vd1_sp23 == 1)
				{
					return std::make_tuple(index_count, std::make_tuple(vd1_poffset, VK_INDEX_TYPE_UINT16));
				}
			}

			// =2: this draw's own list, compared with the shared list's first entries
			if (!g_cfg.video.multithreaded_rsx)
			{
				std::vector<u16> vd1_own(index_count + 1);
				write_index_array_for_non_indexed_non_native_primitive_to_buffer(reinterpret_cast<char*>(vd1_own.data()), clause.primitive, vertex_count);
				const void* shared = m_index_buffer_ring_info.map(vd1_poffset, upload_size);
				g_vd1_vx.emu_compared++;
				if (std::memcmp(shared, vd1_own.data(), upload_size) != 0) g_vd1_vx.emu_different++;
				m_index_buffer_ring_info.unmap();
			}
		}

		if (vd1_eidx)
		{
			if (const auto found = g_vd1_emu_index_cache.find(vd1_key); found != g_vd1_emu_index_cache.end())
			{
				g_vd1_emu_index_hits++;
				if (vd1_cnt) g_vd1_vx.emu_reused++;
				return std::make_tuple(index_count, std::make_tuple(found->second, VK_INDEX_TYPE_UINT16));
			}
		}

		VkDeviceSize offset_in_index_buffer = m_index_buffer_ring_info.alloc<256>(upload_size);
		vd1_idx_advance(offset_in_index_buffer, upload_size, m_index_buffer_ring_info.size()); // X301 p24: IXC's ring age
		void* buf = m_index_buffer_ring_info.map(offset_in_index_buffer, upload_size);

		const u64 vd1_t0 = vd1_vx_tsc(vd1_cnt);
		g_fxo->get<rsx::dma_manager>().emulate_as_indexed(buf, clause.primitive, vd1_gen_count);
		if (vd1_cnt) g_vd1_vx.idx_ticks += vd1_vx_tsc(vd1_cnt) - vd1_t0, g_vd1_vx.emu_made++, g_vd1_vx.emu_bytes += upload_size;

		m_index_buffer_ring_info.unmap();
		g_vd1_emu_index_made++;

		if (vd1_eidx)
		{
			g_vd1_emu_index_cache[vd1_key] = offset_in_index_buffer;
		}

		return std::make_tuple(
			index_count, std::make_tuple(offset_in_index_buffer, VK_INDEX_TYPE_UINT16));
	}

	struct vertex_input_state
	{
		VkPrimitiveTopology native_primitive_type;
		bool index_rebase;
		u32 min_index;
		u32 max_index;
		u32 vertex_draw_count;
		u32 vertex_index_offset;
		std::optional<std::tuple<VkDeviceSize, VkIndexType>> index_info;
	};

	// vanillad1: index cache (X302): this frame's uploads by source range and how they were expanded. The key is checked in
	// full and the data by its first and last 8 bytes, the same weak validation as the vertex cache, with the same
	// per-frame purge; the game's index buffers are static mesh data.
	struct vd1_index_entry
	{
		const std::byte* src;
		usz size;
		u32 upload_size;
		u32 restart_index;
		u32 key_bits;
		u64 first8, last8;
		VkDeviceSize offset;
		u32 min_index, max_index, index_count;
		u64 hash;           // X301 p24: IXC: every byte of the game's index list
		u64 total_end;      // the index ring's running byte count at this entry's end
		u32 frame;          // the frame that stored it (without IXC only this frame's entries count)
	};

	rsx::unordered_map<u64, vd1_index_entry> g_vd1_index_cache;

	// vanillad1: X301 p24: the index ring's age, as the attribute ring's for VXC (two allocation sites, both in this file)
	u64 g_vd1_idx_total = 0;
	u64 g_vd1_idx_last_end = 0;
	u64 g_vd1_idx_frame_start = 0;
	u64 g_vd1_idx_ring_size = 0;
	bool g_vd1_ixc_guard_ok = true;
	u32 g_vd1_ixc_old_hits = 0;
	u32 g_vd1_ixc_misses = 0;
	u32 g_vd1_idx_frame = 0;

	void vd1_idx_advance(u64 offset, u64 length, u64 ring)
	{
		g_vd1_idx_ring_size = ring;
		const u64 advance = offset >= g_vd1_idx_last_end ? offset + length - g_vd1_idx_last_end : ring - g_vd1_idx_last_end + offset + length;
		g_vd1_idx_total += advance;
		g_vd1_idx_last_end = offset + length;
	}

	u64 vd1_vxc_hash(u32 address, u32 bytes);
	u64 vd1_bytes_hash(const u8* p, usz bytes);

	// vanillad1: multi-block vertex cache (X302): the same for draws with 2-4 interleaved blocks (the stock cache takes one)
	struct vd1_vertex_entry
	{
		u32 count;
		u32 length;
		u32 vertex_count;
		u32 offset_in_heap;
		u32 address[4];
		u32 stride[4];
		u64 fingerprint[4];
		u64 vxc_fp[4];      // X301: VXC: the middle and last 8 bytes of each block, mixed
		u64 total_end;      // X301: VXC: the attribute ring's running byte count at this entry's end
		u32 frame;          // X301: the frame that stored it (without VXC only this frame's entries count)
	};

	rsx::unordered_map<u64, vd1_vertex_entry> g_vd1_vertex_cache;

	// vanillad1: X301: VXC (live, an experiment): X302's multi-block vertex cache across frames. An entry is used again while the
	// attribute ring has moved on less than a quarter of its size since it was written (so its bytes are still there and
	// stay there for several frames more), and its addresses, strides and three 8-byte samples a block match. The samples
	// are a weak check: this measures what a cross-frame cache could give, it is not a fix to ship as it is.
	u64 g_vd1_attr_total = 0;
	u64 g_vd1_attr_last_end = 0;
	u32 g_vd1_frame = 0;
	u32 g_vd1_vxc_old_hits = 0;
	u32 g_vd1_vxc_new_hits = 0;
	u32 g_vd1_vxc_misses = 0;
	u64 g_vd1_attr_ring_size = 0;       // X301 p24: the attribute ring's size, for the frame-end guard
	u64 g_vd1_attr_frame_start = 0;     // the running count at this frame's start
	bool g_vd1_vxc_guard_ok = true;     // p25: vd1_xc_guard of the last frame's allocation (VXC=1 reuses only then)
	u64 g_vd1_attr_frame_max = 0;       // the largest frame's allocation in the 10-s window
	u64 g_vd1_attr_frame_sum = 0;

	void vd1_attr_advance(u64 offset, u64 length, u64 ring)
	{
		const u64 advance = offset >= g_vd1_attr_last_end ? offset + length - g_vd1_attr_last_end : ring - g_vd1_attr_last_end + offset + length;
		g_vd1_attr_total += advance;
		g_vd1_attr_last_end = offset + length;
	}

	// X301 p24: VXC=1's check: every byte of the block, four independent 64-bit lanes (multiply, xor, rotate) and a final mix.
	// Not cryptographic; an accidental match of changed data is ~2^-64 a draw.
	u64 vd1_vxc_hash(u32 address, u32 bytes)
	{
		return vd1_bytes_hash(vm::get_super_ptr<u8>(address), bytes);
	}

	u64 vd1_bytes_hash(const u8* p, usz bytes)
	{
		u64 h0 = 0x9E3779B97F4A7C15ull ^ bytes, h1 = 0xC2B2AE3D27D4EB4Full, h2 = 0x165667B19E3779F9ull, h3 = 0x27D4EB2F165667C5ull;
		usz i = 0;
		for (; i + 32 <= bytes; i += 32)
		{
			u64 w[4];
			std::memcpy(w, p + i, 32);
			h0 = std::rotl((h0 ^ w[0]) * 0x9E3779B97F4A7C15ull, 31);
			h1 = std::rotl((h1 ^ w[1]) * 0xC2B2AE3D27D4EB4Full, 29);
			h2 = std::rotl((h2 ^ w[2]) * 0x165667B19E3779F9ull, 27);
			h3 = std::rotl((h3 ^ w[3]) * 0x27D4EB2F165667C5ull, 33);
		}
		for (; i + 8 <= bytes; i += 8)
		{
			u64 w;
			std::memcpy(&w, p + i, 8);
			h0 = std::rotl((h0 ^ w) * 0x9E3779B97F4A7C15ull, 31);
		}
		for (; i < bytes; i++)
		{
			h1 = (h1 ^ p[i]) * 0x100000001B3ull;
		}
		u64 h = h0 ^ std::rotl(h1, 17) ^ std::rotl(h2, 41) ^ std::rotl(h3, 7);
		h ^= h >> 33;
		h *= 0xFF51AFD7ED558CCDull;
		h ^= h >> 33;
		return h;
	}

	u64 vd1_vxc_sample(u32 address, u32 bytes)
	{
		if (bytes < 16)
		{
			return 0;
		}
		const u64 mid = *utils::bless<u64>(vm::get_super_ptr<char>(address + ((bytes / 2) & ~7u)));
		const u64 last = *utils::bless<u64>(vm::get_super_ptr<char>(address + bytes - 8));
		return mid * 0x9E3779B97F4A7C15ull ^ last;
	}

	// vanillad1: X527.15 SP23=3/4: the index lists' exact reuse (defined with SP24 below): one indexed draw's state
	struct vd1_ix_state
	{
		u32 mode = 0;        // 0 off, 1 reuse, 2 check
		u64 row = 0;         // the entry's key: a valid entry (=2: to compare) or the one being made; 0 = none
		bool made = false;   // =1: the row was made for this draw and its slot is to be filled
		u32 type_size = 0;
		u32 any_now = 0;     // SP36: the dirty epoch read before this draw's validation
	};
	bool vd1_ix_begin(vd1_ix_state& s, const std::span<const std::byte>& src, rsx::index_array_type type, rsx::primitive_type prim,
		bool restart, bool emulate_restart, u32 restart_index, u64& offset, u32& min_index, u32& max_index, u32& index_count);
	void* vd1_ix_make_slot(vd1_ix_state& s, u32 bytes);
	u64 vd1_ix_finish(vd1_ix_state& s, u32 min_index, u32 max_index, u32 index_count);
	void vd1_ix_abort(vd1_ix_state& s);
	void vd1_ix_after_stock(vd1_ix_state& s, const void* stock_bytes, u32 bytes, u32 min_index, u32 max_index, u32 index_count);
	// vanillad1: X527.21 OFFSCREEN (SP48): an indexed draw's min / max index, for the draw test's index ranges (defined below)
	void vd1_off_index_note(const std::span<const std::byte>& src, u32 first_index, u32 last_index);

	struct draw_command_visitor
	{
		draw_command_visitor(vk::data_heap& index_buffer_ring_info, rsx::vertex_input_layout& layout)
			: m_index_buffer_ring_info(index_buffer_ring_info)
			, m_vertex_layout(layout)
		{
		}

		vertex_input_state operator()(const rsx::draw_array_command& /*command*/)
		{
			const auto [prims, primitives_emulated] = vk::get_appropriate_topology(rsx::method_registers.current_draw_clause.primitive);
			const u32 vertex_count = rsx::method_registers.current_draw_clause.get_elements_count();
			const u32 min_index = rsx::method_registers.current_draw_clause.min_index();
			const u32 max_index = (min_index + vertex_count) - 1;

			if (primitives_emulated)
			{
				u32 index_count;
				std::optional<std::tuple<VkDeviceSize, VkIndexType>> index_info;

				std::tie(index_count, index_info) =
					generate_emulating_index_buffer(rsx::method_registers.current_draw_clause,
						vertex_count, m_index_buffer_ring_info);

				return{ prims, false, min_index, max_index, index_count, 0, index_info };
			}

			return{ prims, false, min_index, max_index, vertex_count, 0, {} };
		}

		vertex_input_state operator()(const rsx::draw_indexed_array_command& command)
		{
			auto primitive = rsx::method_registers.current_draw_clause.primitive;
			const auto [prims, primitives_emulated] = vk::get_appropriate_topology(primitive);
			const bool emulate_restart = rsx::method_registers.restart_index_enabled() && vk::emulate_primitive_restart(primitive);

			rsx::index_array_type index_type = rsx::method_registers.current_draw_clause.is_immediate_draw ?
				rsx::index_array_type::u32 :
				rsx::method_registers.index_type();

			u32 type_size = get_index_type_size(index_type);

			u32 index_count = rsx::method_registers.current_draw_clause.get_elements_count();
			if (primitives_emulated)
				index_count = get_index_count(rsx::method_registers.current_draw_clause.primitive, index_count);
			u32 upload_size = index_count * type_size;

			if (emulate_restart) upload_size *= 2;

			// vanillad1: X527.15 SP23=3/4: an unchanged index array's converted list from the slot buffer (=3), or the check (=4)
			vd1_ix_state vd1_ix{};
			if (!rsx::method_registers.current_draw_clause.is_immediate_draw && command.raw_index_buffer.size() >= 8)
			{
				u64 vd1_off = 0;
				u32 vd1_min = 0, vd1_max = 0, vd1_count = 0;
				vd1_ix.type_size = type_size;
				if (vd1_ix_begin(vd1_ix, command.raw_index_buffer, index_type, primitive, rsx::method_registers.restart_index_enabled(), emulate_restart,
					rsx::method_registers.restart_index(), vd1_off, vd1_min, vd1_max, vd1_count))
				{
					vd1_off_index_note(command.raw_index_buffer, vd1_min, vd1_max); // vanillad1: X527.21 OFFSCREEN
					return {prims, true, vd1_min, vd1_max, vd1_count, rsx::method_registers.vertex_data_base_index(),
						std::make_tuple(VkDeviceSize{vd1_off}, vk::get_index_type(index_type))};
				}

				if (vd1_ix.mode == 1)
				{
					// a new entry: the stock conversion, into the slot instead of the ring
					if (void* vd1_slot = vd1_ix_make_slot(vd1_ix, upload_size))
					{
						std::span<std::byte> vd1_dst;
						stx::single_ptr<std::byte[]> vd1_tmp;
						if (emulate_restart)
						{
							vd1_tmp = stx::make_single<std::byte[], false, 64>(upload_size);
							vd1_dst = std::span<std::byte>(vd1_tmp.get(), upload_size);
						}
						else
						{
							vd1_dst = std::span<std::byte>(static_cast<std::byte*>(vd1_slot), upload_size);
						}

						u32 mn, mx, cnt;
						{
							const rsx::vd1_split::scoped_tsc vd1_split_t(rsx::vd1_split::field_if_on(rsx::vd1_split::ctr().index_tsc)); // vanillad1: X527.18 SPLIT
							std::tie(mn, mx, cnt) = write_index_array_data_to_buffer(vd1_dst, command.raw_index_buffer, index_type, primitive,
								rsx::method_registers.restart_index_enabled(), rsx::method_registers.restart_index(),
								[](auto prim) { return !vk::is_primitive_native(prim); });
						}

						if (mn >= mx)
						{
							vd1_ix_abort(vd1_ix);
							return{ prims, false, 0, 0, 0, 0, {} }; // empty set, as stock
						}

						if (emulate_restart)
						{
							cnt = index_type == rsx::index_array_type::u16 ?
								rsx::remove_restart_index(static_cast<u16*>(vd1_slot), reinterpret_cast<u16*>(vd1_tmp.get()), cnt, u16{umax}) :
								rsx::remove_restart_index(static_cast<u32*>(vd1_slot), reinterpret_cast<u32*>(vd1_tmp.get()), cnt, u32{umax});
						}

						vd1_off_index_note(command.raw_index_buffer, mn, mx); // vanillad1: X527.21 OFFSCREEN
						const u64 off = vd1_ix_finish(vd1_ix, mn, mx, cnt);
						return {prims, true, mn, mx, cnt, rsx::method_registers.vertex_data_base_index(),
							std::make_tuple(VkDeviceSize{off}, vk::get_index_type(index_type))};
					}
				}
			}

			// vanillad1: index cache (X302)
			const auto& vd1_src = command.raw_index_buffer;
			const bool vd1_ixc = vd1::live(vd1::lf::IXC) != 0; // X301 p24
			const bool vd1_cacheable = (vd1::live(vd1::lf::E9) || vd1_ixc) && vd1_src.size() >= 8 && !rsx::method_registers.current_draw_clause.is_immediate_draw;
			u64 vd1_hash = 0;
			const u32 vd1_key_bits = static_cast<u32>(index_type) | (static_cast<u32>(primitive) << 8) |
				(rsx::method_registers.restart_index_enabled() ? (1u << 16) : 0u) | (emulate_restart ? (1u << 17) : 0u);
			const u32 vd1_restart_index = rsx::method_registers.restart_index();
			const u64 vd1_key = (reinterpret_cast<u64>(vd1_src.data()) * 0x9E3779B97F4A7C15ull) ^ (u64{upload_size} << 32) ^ vd1_key_bits;
			u64 vd1_first8 = 0, vd1_last8 = 0;

			if (vd1_cacheable)
			{
				std::memcpy(&vd1_first8, vd1_src.data(), 8);
				std::memcpy(&vd1_last8, vd1_src.data() + vd1_src.size() - 8, 8);
				if (vd1_ixc)
				{
					vd1_hash = vd1_bytes_hash(reinterpret_cast<const u8*>(vd1_src.data()), vd1_src.size());
				}

				if (const auto found = g_vd1_index_cache.find(vd1_key); found != g_vd1_index_cache.end())
				{
					const auto& e = found->second;
					// X301 p24: an entry of an earlier frame only under IXC: its full hash, within 1/8 of the index ring, guard on
					const bool vd1_this_frame = e.frame == g_vd1_idx_frame;
					const bool vd1_old_ok = vd1_ixc && !vd1_this_frame && g_vd1_ixc_guard_ok && e.hash == vd1_hash &&
						g_vd1_idx_total - e.total_end < vd1_xc_window(m_index_buffer_ring_info.size());
					if (e.src == vd1_src.data() && e.size == vd1_src.size() && e.upload_size == upload_size && e.key_bits == vd1_key_bits &&
						e.restart_index == vd1_restart_index && e.first8 == vd1_first8 && e.last8 == vd1_last8 && (vd1_this_frame || vd1_old_ok))
					{
						if (!vd1_this_frame) g_vd1_ixc_old_hits++;
						if (vd1::live(vd1::lf::SP22)) g_vd1_vx.idx_draws++, g_vd1_vx.idx_hits++; // vanillad1: X527.15 SP22
						std::optional<std::tuple<VkDeviceSize, VkIndexType>> index_info =
							std::make_tuple(e.offset, vk::get_index_type(index_type));
						return {prims, true, e.min_index, e.max_index, e.index_count, rsx::method_registers.vertex_data_base_index(), index_info};
					}
				}
			}

			VkDeviceSize offset_in_index_buffer = m_index_buffer_ring_info.alloc<64>(upload_size);
			vd1_idx_advance(offset_in_index_buffer, upload_size, m_index_buffer_ring_info.size()); // X301 p24: IXC's ring age
			if (vd1_ixc) g_vd1_ixc_misses++;
			void* buf = m_index_buffer_ring_info.map(offset_in_index_buffer, upload_size);

			std::span<std::byte> dst;
			stx::single_ptr<std::byte[]> tmp;
			if (emulate_restart)
			{
				tmp = stx::make_single<std::byte[], false, 64>(upload_size);
				dst = std::span<std::byte>(tmp.get(), upload_size);
			}
			else
			{
				dst = std::span<std::byte>(static_cast<std::byte*>(buf), upload_size);
			}

			/**
			* Upload index (and expands it if primitive type is not natively supported).
			*/
			u32 min_index, max_index;
			const u32 vd1_cnt = vd1::live(vd1::lf::SP22); // vanillad1: X527.15 SP22
			const u64 vd1_t0 = vd1_vx_tsc(vd1_cnt);
			{
			const rsx::vd1_split::scoped_tsc vd1_split_t(rsx::vd1_split::field_if_on(rsx::vd1_split::ctr().index_tsc)); // vanillad1: X527.18 SPLIT
			std::tie(min_index, max_index, index_count) = write_index_array_data_to_buffer(
				dst,
				command.raw_index_buffer, index_type,
				rsx::method_registers.current_draw_clause.primitive,
				rsx::method_registers.restart_index_enabled(),
				rsx::method_registers.restart_index(),
				[](auto prim) { return !vk::is_primitive_native(prim); });
			}
			if (vd1_cnt)
			{
				g_vd1_vx.idx_ticks += vd1_vx_tsc(vd1_cnt) - vd1_t0;
				g_vd1_vx.idx_draws++;
				g_vd1_vx.idx_uploads++;
				g_vd1_vx.idx_bytes += upload_size;
				if (emulate_restart) g_vd1_vx.idx_restart++;
			}

			if (min_index >= max_index)
			{
				//empty set, do not draw
				m_index_buffer_ring_info.unmap();
				return{ prims, false, 0, 0, 0, 0, {} };
			}

			if (emulate_restart)
			{
				if (index_type == rsx::index_array_type::u16)
				{
					index_count = rsx::remove_restart_index(static_cast<u16*>(buf), reinterpret_cast<u16*>(tmp.get()), index_count, u16{umax});
				}
				else
				{
					index_count = rsx::remove_restart_index(static_cast<u32*>(buf), reinterpret_cast<u32*>(tmp.get()), index_count, u32{umax});
				}
			}

			if (vd1_ix.mode == 2) // vanillad1: X527.15 SP23=4: the reuse's list against stock's (or a new entry from stock's bytes)
			{
				vd1_ix_after_stock(vd1_ix, buf, index_count * type_size, min_index, max_index, index_count);
			}

			m_index_buffer_ring_info.unmap();

			if (vd1_cacheable) // vanillad1: index cache (X302)
			{
				g_vd1_index_cache[vd1_key] = { vd1_src.data(), vd1_src.size(), upload_size, vd1_restart_index, vd1_key_bits, vd1_first8, vd1_last8,
					offset_in_index_buffer, min_index, max_index, index_count, vd1_hash, g_vd1_idx_total, g_vd1_idx_frame };
			}

			std::optional<std::tuple<VkDeviceSize, VkIndexType>> index_info =
				std::make_tuple(offset_in_index_buffer, vk::get_index_type(index_type));

			if (!rsx::method_registers.current_draw_clause.is_immediate_draw)
			{
				vd1_off_index_note(command.raw_index_buffer, min_index, max_index); // vanillad1: X527.21 OFFSCREEN
			}

			const auto index_offset = rsx::method_registers.vertex_data_base_index();
			return {prims, true, min_index, max_index, index_count, index_offset, index_info};
		}

		vertex_input_state operator()(const rsx::draw_inlined_array& /*command*/)
		{
			auto &draw_clause = rsx::method_registers.current_draw_clause;
			const auto [prims, primitives_emulated] = vk::get_appropriate_topology(draw_clause.primitive);

			const auto stream_length = rsx::method_registers.current_draw_clause.inline_vertex_array.size();
			const u32 vertex_count = u32(stream_length * sizeof(u32)) / m_vertex_layout.interleaved_blocks[0]->attribute_stride;

			if (!primitives_emulated)
			{
				return{ prims, false, 0, vertex_count - 1, vertex_count, 0, {} };
			}

			u32 index_count;
			std::optional<std::tuple<VkDeviceSize, VkIndexType>> index_info;
			std::tie(index_count, index_info) = generate_emulating_index_buffer(draw_clause, vertex_count, m_index_buffer_ring_info);
			return{ prims, false, 0, vertex_count - 1, index_count, 0, index_info };
		}

	private:
		vk::data_heap& m_index_buffer_ring_info;
		rsx::vertex_input_layout& m_vertex_layout;
	};
}

// vanillad1: X301: attribute views made, logged every 10 s with the other upload counters
u32 g_vd1_view_remakes = 0;
u32 g_vd1_views_reused = 0;  // vanillad1: X527.15 SP35: a draw found its view still covering its range
u32 g_vd1_views_dropped = 0; // vanillad1: X527.15 SP35: views dropped by a heap change

// vanillad1: X527.15 SP24 (live): exact reuse of an unchanged vertex block's uploaded bytes across draws and frames, and (SP23=3/4)
// of an index array's converted form (re/notes/X527.15/vertex_reuse.md). An entry: the exact (guest address, size) list the stock
// copy reads (a draw's persistent vertex blocks, or one index array with its type, primitive and restart state), its bytes in a slot
// of our own 64 MiB buffer (filled by the same routines), and the sum of the epochs of the chunks it spans. A chunk is a texture-
// cache section of context vd1_vertex, read-only, owned by the cache's protection manager (texture_cache.h vd1_vx_arm); every time
// one turns dirty its chunk's epoch (rsx::g_vd1_vx_epochs, texture_cache_utils.h set_dirty) moves. Epochs only grow, so an entry
// whose epoch sum is unchanged has no chunk written since it was filled: the per-draw check is a table probe and a few atomic loads,
// no lock, no map, nothing allocated (build b06f3945: the hashed chunk map and the reader lock cost ~0.8 ms a frame at the plaza).
// SP24: 1 = the draw binds the slot (no ring copy), 2 = the stock copy runs and every would-be reuse is compared with the guest
// bytes now. RSX thread only (the slot free list also takes the GPU-done callbacks: locked).
namespace
{
	// The watch size: VANILLAD1_VXREUSE_CHUNK_KB=16 / 32 / 64 (read once at boot; 64 by default)
	inline u32 vd1_vx_chunk_size_get()
	{
		static const u32 s_size = []() -> u32
		{
			const char* env = std::getenv("VANILLAD1_VXREUSE_CHUNK_KB");
			const u32 kb = (env && *env) ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 0u;
			const u32 size = (kb == 16 || kb == 32) ? kb * 1024 : 0x10000;
			rsx_log.notice("vanillad1: vxreuse: %u KiB watches (VANILLAD1_VXREUSE_CHUNK_KB)", size / 1024);
			return size;
		}();
		return s_size;
	}
	#define vd1_vx_chunk_size vd1_vx_chunk_size_get()
	inline u32 vd1_vx_chunk_shift() { return static_cast<u32>(std::countr_zero(vd1_vx_chunk_size)); }
	constexpr u32 vd1_vx_max_entry_chunks = 32;
	constexpr u32 vd1_vx_table_size = 65536; // entries, direct-mapped by key (a power of two)
	constexpr u32 vd1_vx_max_chunks_armed = 16384;

	struct vd1_vx_chunk_t
	{
		vk::cached_texture_section* sec = nullptr;
		u32 arm_epoch = 0;    // the chunk's epoch when it was armed: clean while it is unchanged
		u32 armed_frame = umax;
		u32 window_start = 0; // the storm rule: re-arms in a 64-frame window
		u32 rearms = 0;
		u32 hot_level = 0;    // each time it goes hot it stays out twice as long (600 frames up to 9,600)
		u32 hot_until = 0;
	};

	struct vd1_vx_entry_t
	{
		u64 key = 0;          // 0 = empty
		u32 kind = 0, aux = 0, n = 0; // kind 0 vertex; index: 1 | type << 4 | primitive << 8 | restart << 16 | emulated restart << 17; aux = restart index
		u32 src[4]{}, size[4]{};
		u32 cfirst[4]{}, ccount[4]{};
		u64 epoch_sum = 0;
		u32 slot = umax, total = 0, last_frame = 0;
		u32 min_index = 0, max_index = 0, index_count = 0;
	};

	struct vd1_vxr_stats_t
	{
		u64 eligible = 0, hits = 0, hit_bytes = 0, misses_new = 0, misses_changed = 0, misses_unarmable = 0, misses_slot = 0;
		u64 uncacheable = 0, armed = 0, rearmed = 0, hot = 0, conflicts = 0, compared = 0, different = 0;
		u64 ix_eligible = 0, ix_hits = 0, ix_hit_bytes = 0, ix_new = 0, ix_changed = 0, ix_unarmable = 0, ix_compared = 0, ix_different = 0;
		u64 seen_once = 0; // keys seen a first time (no slot until a second sighting)
		u32 logged = 0;
	};

	std::vector<vd1_vx_chunk_t> g_vd1_vx_chunks;
	std::unique_ptr<atomic_t<u32>[]> g_vd1_vx_epoch_store;
	// build 2676d832: a flat 65,536-row table (7.6 MB) was probed cold on every draw and cost what the copies saved (+0.2 % against
	// +3.7 % with the map): back to the compact map (values stored densely, a few thousand entries)
	rsx::unordered_map<u64, vd1_vx_entry_t> g_vd1_vx_emap;
	u32 g_vd1_vx_entries_used = 0;
	// a block (or index array) gets a slot only when seen a second time at the same address and size: blocks that move every
	// frame are never stored. A direct-mapped list of keys seen once (32 KiB)
	std::array<u64, 4096> g_vd1_vx_seen{};
	u32 g_vd1_vx_sweep_pos = 0;
	u32 g_vd1_vx_chunks_ever = 0; // chunks armed at least once (the texture cache keeps their sections)
	u64 g_vd1_vx_swept = 0;
	vd1_vxr_stats_t g_vd1_vxr{};
	std::unique_ptr<vk::buffer> g_vd1_vx_buf;
	std::unique_ptr<vk::buffer_view> g_vd1_vx_view;
	u8* g_vd1_vx_map = nullptr;
	u32 g_vd1_vx_buf_size = 0;
	u64 g_vd1_vx_used = 0;
	bool g_vd1_ix_bind = false; // this draw's index list is in the slot buffer (read by upload_vertex_data)

	// The slot allocator: free ranges by offset, first fit, 256-byte aligned; a slot comes back only after the GPU is done
	std::map<u32, u32> g_vd1_vx_free;
	shared_mutex g_vd1_vx_free_lock;

	void vd1_vx_free_now(u32 off, u32 size)
	{
		std::lock_guard lock(g_vd1_vx_free_lock);
		g_vd1_vx_used -= size;
		auto it = g_vd1_vx_free.emplace(off, size).first;
		if (auto next = std::next(it); next != g_vd1_vx_free.end() && it->first + it->second == next->first)
		{
			it->second += next->second;
			g_vd1_vx_free.erase(next);
		}
		if (it != g_vd1_vx_free.begin())
		{
			if (auto prev = std::prev(it); prev->first + prev->second == it->first)
			{
				prev->second += it->second;
				g_vd1_vx_free.erase(it);
			}
		}
	}

	struct vd1_vx_slot_release
	{
		u32 off = 0, size = 0;
		~vd1_vx_slot_release() { vd1_vx_free_now(off, size); }
	};

	void vd1_vx_free_later(u32 off, u32 size)
	{
		auto p = std::make_unique<vd1_vx_slot_release>();
		p->off = off;
		p->size = size;
		vk::get_resource_manager()->dispose(p); // freed once every command buffer submitted so far has finished
	}

	u32 vd1_vx_alloc(u32 size)
	{
		std::lock_guard lock(g_vd1_vx_free_lock);
		for (auto it = g_vd1_vx_free.begin(); it != g_vd1_vx_free.end(); ++it)
		{
			if (it->second >= size)
			{
				const u32 off = it->first, rest = it->second - size;
				g_vd1_vx_free.erase(it);
				if (rest) g_vd1_vx_free.emplace(off + size, rest);
				g_vd1_vx_used += size;
				return off;
			}
		}
		return umax;
	}

	bool vd1_vx_init(const vk::render_device& dev, u64 max_view)
	{
		if (g_vd1_vx_buf) return true;
		g_vd1_vx_buf_size = static_cast<u32>(std::min<u64>(64ull << 20, max_view) & ~0xffffull);
		if (g_vd1_vx_buf_size < (1u << 20)) return false;

		const u32 nchunks = static_cast<u32>(0x1'0000'0000ull >> vd1_vx_chunk_shift());
		g_vd1_vx_chunks.assign(nchunks, vd1_vx_chunk_t{});
		g_vd1_vx_epoch_store = std::make_unique<atomic_t<u32>[]>(nchunks); // zeroed; lives for the process (the hook may read it)
		g_vd1_vx_emap.clear();
		g_vd1_vx_entries_used = 0;
		rsx::g_vd1_vx_shift = vd1_vx_chunk_shift();
		rsx::g_vd1_vx_epochs = g_vd1_vx_epoch_store.get();

		const auto& memory_map = dev.get_memory_mapping();
		g_vd1_vx_buf = std::make_unique<vk::buffer>(dev, g_vd1_vx_buf_size, memory_map.host_visible_coherent, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
			VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT, 0, VMM_ALLOCATION_POOL_SYSTEM);
		g_vd1_vx_map = static_cast<u8*>(g_vd1_vx_buf->map(0, g_vd1_vx_buf_size)); // mapped for the buffer's life
		g_vd1_vx_view = std::make_unique<vk::buffer_view>(dev, g_vd1_vx_buf->value, VK_FORMAT_R8_UINT, 0, g_vd1_vx_buf_size);
		g_vd1_vx_free.clear();
		g_vd1_vx_free.emplace(0u, g_vd1_vx_buf_size);
		g_vd1_vx_used = 0;
		rsx_log.notice("vanillad1: vxreuse: a %u MiB slot buffer for unchanged vertex blocks and index lists (SP24, SP23=3)", g_vd1_vx_buf_size >> 20);
		return true;
	}

	u64 vd1_vx_hash(const vd1_vx_entry_t& w)
	{
		u64 k = (u64{w.kind} << 40) ^ (u64{w.aux} * 0x100000001b3ull) ^ w.n;
		for (u32 b = 0; b < w.n; b++)
		{
			k = (k ^ w.src[b] ^ (u64{w.size[b]} << 32)) * 0x9E3779B97F4A7C15ull;
		}
		return k ? k : 1;
	}

	// The chunk index ranges of the entry's blocks; false: past the address space or more than 32 chunks
	bool vd1_vx_ranges(vd1_vx_entry_t& w)
	{
		const u32 shift = vd1_vx_chunk_shift();
		u32 total = 0;
		for (u32 b = 0; b < w.n; b++)
		{
			w.cfirst[b] = w.ccount[b] = 0;
			if (!w.size[b]) continue;
			const u64 first = w.src[b] >> shift;
			const u64 last = (u64{w.src[b]} + w.size[b] - 1) >> shift;
			if (last >= (0x1'0000'0000ull >> shift)) return false;
			w.cfirst[b] = static_cast<u32>(first);
			w.ccount[b] = static_cast<u32>(last - first + 1);
			total += w.ccount[b];
			if (total > vd1_vx_max_entry_chunks) return false;
		}
		return true;
	}

	u64 vd1_vx_epoch_sum(const vd1_vx_entry_t& w)
	{
		const auto* ep = g_vd1_vx_epoch_store.get();
		u64 s = 0;
		for (u32 b = 0; b < w.n; b++)
		{
			for (u32 i = 0; i < w.ccount[b]; i++)
			{
				s += ep[w.cfirst[b] + i].load();
			}
		}
		return s;
	}

	vd1_vx_entry_t* vd1_vx_find(const vd1_vx_entry_t& w)
	{
		const auto it = g_vd1_vx_emap.find(w.key);
		if (it == g_vd1_vx_emap.end()) return nullptr;
		auto& t = it->second;
		if (t.kind == w.kind && t.aux == w.aux && t.n == w.n &&
			std::memcmp(t.src, w.src, sizeof(w.src)) == 0 && std::memcmp(t.size, w.size, sizeof(w.size)) == 0)
		{
			return &t;
		}
		return nullptr;
	}

	vd1_vx_entry_t* vd1_vx_by_key(u64 key)
	{
		const auto it = g_vd1_vx_emap.find(key);
		return it == g_vd1_vx_emap.end() ? nullptr : &it->second;
	}

	// vanillad1: X527.15 SP36 (live): the front record of an entry the full path validated, in a 2,048-row direct-mapped table
	// (~90 KiB, cache-resident). Build 79874637, Cosmodrome slow heading: the full path's map probe, entry and per-chunk epoch
	// loads cost ~200 ns a draw (0.8 ms a frame at 3,746 draws) in cache misses. A record holds while no watch anywhere turned
	// dirty (rsx::g_vd1_vx_any_epoch, moved with every chunk epoch) and no entry was erased or replaced (g_vd1_vx_map_gen): then
	// every chunk of its entry is at the epoch it was validated at and its slot is still its own. A record's use is folded into
	// its entry's age at the sweep, so a block drawn only through its record is never swept.
	struct vd1_vx_front_t
	{
		u64 key = 0;
		u32 kind = 0, aux = 0, n = 0;
		u32 src[4]{}, size[4]{};
		u32 slot = umax, total = 0;
		u32 min_index = 0, max_index = 0, index_count = 0;
		u32 any_epoch = 0, map_gen = 0, frame = 0;
		u32 cfirst[4]{}, ccount[4]{};
		u64 epoch_sum = 0; // when another watch turned dirty: the record still holds while its own chunks' epochs sum to this
	};
	std::array<vd1_vx_front_t, 2048> g_vd1_vx_front{};
	u32 g_vd1_vx_map_gen = 1;
	u64 g_vd1_vx_front_hits = 0, g_vd1_vx_front_noted = 0, g_vd1_vx_front_compared = 0, g_vd1_vx_front_different = 0;

	vd1_vx_front_t& vd1_vx_front_row(u64 key)
	{
		return g_vd1_vx_front[(key ^ (key >> 23)) & 2047];
	}

	// The record of this exact key, valid now; nullptr otherwise
	vd1_vx_front_t* vd1_vx_front_find(const vd1_vx_entry_t& w, u32 any_now)
	{
		auto& f = vd1_vx_front_row(w.key);
		if (f.key != w.key || f.map_gen != g_vd1_vx_map_gen || f.kind != w.kind || f.aux != w.aux || f.n != w.n ||
			std::memcmp(f.src, w.src, sizeof(w.src)) != 0 || std::memcmp(f.size, w.size, sizeof(w.size)) != 0)
		{
			return nullptr;
		}

		if (f.any_epoch != any_now)
		{
			// a watch turned dirty somewhere since: this record's own chunks decide (any_now was read before these loads)
			const auto* ep = g_vd1_vx_epoch_store.get();
			u64 sum = 0;
			for (u32 b = 0; b < f.n; b++)
			{
				for (u32 i = 0; i < f.ccount[b]; i++)
				{
					sum += ep[f.cfirst[b] + i].load();
				}
			}
			if (sum != f.epoch_sum)
			{
				return nullptr;
			}
			f.any_epoch = any_now;
		}
		return &f;
	}

	// After the full path validated (or made) the entry: any_now must have been read before that validation
	void vd1_vx_front_note(const vd1_vx_entry_t& e, u32 any_now, u32 frame)
	{
		auto& f = vd1_vx_front_row(e.key);
		f.key = e.key;
		f.kind = e.kind;
		f.aux = e.aux;
		f.n = e.n;
		std::memcpy(f.src, e.src, sizeof(f.src));
		std::memcpy(f.size, e.size, sizeof(f.size));
		f.slot = e.slot;
		f.total = e.total;
		f.min_index = e.min_index;
		f.max_index = e.max_index;
		f.index_count = e.index_count;
		f.any_epoch = any_now;
		f.map_gen = g_vd1_vx_map_gen;
		f.frame = frame;
		std::memcpy(f.cfirst, e.cfirst, sizeof(f.cfirst));
		std::memcpy(f.ccount, e.ccount, sizeof(f.ccount));
		f.epoch_sum = e.epoch_sum;
		g_vd1_vx_front_noted++;
	}

	// The entry goes (its slot after the GPU); the reference is dead afterwards
	void vd1_vx_erase(vd1_vx_entry_t& t)
	{
		const u64 key = t.key;
		if (!key) return;
		if (t.slot != umax) vd1_vx_free_later(t.slot, t.total);
		g_vd1_vx_emap.erase(key);
		g_vd1_vx_entries_used = ::size32(g_vd1_vx_emap);
		g_vd1_vx_map_gen++; // SP36: every front record is checked again by the full path
	}

	// Entries not drawn for more than max_age frames go: every 32 frames (age 32), or at once when the slots run out (age 2)
	void vd1_vx_sweep(u32 frame, u32 max_age, u32 /*rows*/)
	{
		for (auto it = g_vd1_vx_emap.begin(); it != g_vd1_vx_emap.end();)
		{
			// SP36: a draw served by the entry's front record counts as a use of the entry
			if (const auto& f = vd1_vx_front_row(it->first); f.key == it->first && frame - f.frame < frame - it->second.last_frame)
			{
				it->second.last_frame = f.frame;
			}

			if (frame - it->second.last_frame > max_age)
			{
				g_vd1_vx_map_gen++;
				if (it->second.slot != umax) vd1_vx_free_later(it->second.slot, it->second.total);
				it = g_vd1_vx_emap.erase(it);
				g_vd1_vx_swept++;
			}
			else
			{
				++it;
			}
		}
		g_vd1_vx_entries_used = ::size32(g_vd1_vx_emap);
	}

	// The second-sighting rule: true when this key was seen once before without an entry (it may be stored now)
	bool vd1_vx_seen_twice(u64 key)
	{
		auto& s = g_vd1_vx_seen[(key ^ (key >> 29)) & 4095];
		if (s == key)
		{
			s = 0;
			return true;
		}
		s = key;
		g_vd1_vxr.seen_once++;
		return false;
	}

	// A chunk armed and unchanged since; false: hot, armed already this frame and written since, or refused
	bool vd1_vx_ready_chunk(vk::texture_cache& tc, u32 idx, u32 frame)
	{
		auto& c = g_vd1_vx_chunks[idx];
		if (frame < c.hot_until) return false;

		const u32 now = g_vd1_vx_epoch_store[idx].load(); // read before arming: a write after the arm moves it past this
		if (c.sec && now == c.arm_epoch) return true;
		if (c.armed_frame == frame) return false; // once a frame

		// the storm guard: found written 4 times within 64 frames: hot, 600 frames the first time, twice as long each time after
		if (c.sec && c.armed_frame != umax)
		{
			if (frame - c.window_start > 64)
			{
				c.window_start = frame;
				c.rearms = 0;
			}
			if (++c.rearms >= 4)
			{
				c.rearms = 0;
				c.hot_until = frame + (600u << std::min<u32>(c.hot_level, 4));
				c.hot_level++;
				c.sec = nullptr;
				g_vd1_vxr.hot++;
				return false;
			}
		}

		if (c.armed_frame == umax && g_vd1_vx_chunks_ever >= vd1_vx_max_chunks_armed) return false;
		u32 conflicts = 0;
		auto* sec = tc.vd1_vx_arm(idx << vd1_vx_chunk_shift(), vd1_vx_chunk_size, conflicts);
		g_vd1_vxr.conflicts += conflicts;
		if (!sec) return false;

		if (c.armed_frame == umax) g_vd1_vx_chunks_ever++;
		(c.armed_frame == umax ? g_vd1_vxr.armed : g_vd1_vxr.rearmed)++;
		c.sec = sec;
		c.arm_epoch = now;
		c.armed_frame = frame;
		return true;
	}

	// A new entry: its chunks armed first (a write after this is seen), its slot allocated and the table row taken; the caller
	// fills the slot. nullptr: a chunk is hot or refused, or no slot
	vd1_vx_entry_t* vd1_vx_make(vk::texture_cache& tc, vd1_vx_entry_t& w, u32 frame, u32 bytes, u64& unarmable, u64& no_slot)
	{
		for (u32 b = 0; b < w.n; b++)
		{
			for (u32 i = 0; i < w.ccount[b]; i++)
			{
				if (!vd1_vx_ready_chunk(tc, w.cfirst[b] + i, frame))
				{
					unarmable++;
					return nullptr;
				}
			}
		}

		const u32 aligned = (bytes + 255) & ~255u;
		const u32 slot = vd1_vx_alloc(aligned);
		if (slot == umax)
		{
			vd1_vx_sweep(frame, 2, vd1_vx_table_size); // full: entries not drawn for two frames go (slots back after the GPU)
			no_slot++;
			return nullptr;
		}

		w.slot = slot;
		w.total = aligned;
		w.last_frame = frame;
		w.epoch_sum = vd1_vx_epoch_sum(w);

		auto& t = g_vd1_vx_emap[w.key];
		if (t.key)
		{
			if (t.slot != umax) vd1_vx_free_later(t.slot, t.total); // a colliding entry (the same hash, another block) gives way
			g_vd1_vx_map_gen++; // SP36: its front record goes with it
		}
		t = w;
		g_vd1_vx_entries_used = ::size32(g_vd1_vx_emap);
		return &t;
	}

	// The vertex draw: the slot to bind (=1), or umax for the stock copy (=2 always, after its compare)
	u32 vd1_vx_draw(u32 mode, vk::texture_cache& tc, const rsx::draw_command_processor& dp, const vk::render_device& dev, u64 max_view,
		const rsx::vertex_input_layout& layout, u32 vertex_base, u32 vertex_count, u32 required)
	{
		const usz nb = layout.interleaved_blocks.size();
		if (!nb || nb > 4 || !vd1_vx_init(dev, max_view)) return umax;

		vd1_vx_entry_t want{};
		want.n = static_cast<u32>(nb);
		u32 total = 0;
		for (usz b = 0; b < nb; b++)
		{
			auto* block = layout.interleaved_blocks[b]; // the same (caching) range helper the copy calls
			const auto range = block->calculate_required_range(vertex_base, vertex_count);
			want.size[b] = range.second * block->attribute_stride;
			want.src[b] = block->real_offset_address + range.first * block->attribute_stride;
			total += want.size[b];
		}
		want.key = vd1_vx_hash(want);

		g_vd1_vxr.eligible++;
		if (total != required || !total || !vd1_vx_ranges(want))
		{
			g_vd1_vxr.uncacheable++;
			return umax;
		}

		const u32 frame = g_vd1_frame;

		// SP36: the front record first (=1 takes it; =2 notes its verdict and the full path decides)
		const u32 front_mode = mode == 1 ? vd1::live(vd1::lf::SP36) : 0u;
		const u32 any_now = rsx::g_vd1_vx_any_epoch.load(); // read before any validation below
		vd1_vx_front_t* front = front_mode ? vd1_vx_front_find(want, any_now) : nullptr;
		if (front && front_mode == 1)
		{
			front->frame = frame;
			g_vd1_vx_front_hits++;
			g_vd1_vxr.hits++;
			g_vd1_vxr.hit_bytes += front->total;
			return front->slot;
		}
		const u32 front_slot = front ? front->slot : umax;

		if (auto* e = vd1_vx_find(want))
		{
			if (e->epoch_sum == vd1_vx_epoch_sum(*e))
			{
				e->last_frame = frame;
				if (mode == 1)
				{
					if (front_mode == 2 && front)
					{
						g_vd1_vx_front_compared++;
						if (front_slot != e->slot) g_vd1_vx_front_different++;
					}
					if (front_mode) vd1_vx_front_note(*e, any_now, frame);
					g_vd1_vxr.hits++;
					g_vd1_vxr.hit_bytes += e->total;
					return e->slot;
				}

				// =2: what the reuse would have drawn, against the guest bytes the stock copy reads now
				if (!g_cfg.video.multithreaded_rsx)
				{
					g_vd1_vxr.compared++;
					u32 off = 0;
					for (u32 b = 0; b < e->n; b++)
					{
						if (std::memcmp(g_vd1_vx_map + e->slot + off, vm::_ptr<u8>(e->src[b]), e->size[b]) != 0)
						{
							g_vd1_vxr.different++;
							if (g_vd1_vxr.logged++ < 8)
							{
								rsx_log.error("vanillad1: vxreuse check: block 0x%x+0x%x (%s memory) changed while its chunks stayed armed: a write the "
									"faults did not see", e->src[b], e->size[b], (e->src[b] >> 28) == 0xc ? "RSX local" : "main");
							}
							vd1_vx_erase(*e);
							return umax;
						}
						off += e->size[b];
					}
				}
				return umax;
			}

			g_vd1_vxr.misses_changed++;
			vd1_vx_erase(*e);
		}

		if (front_mode == 2 && front)
		{
			// the record said "reuse" where the full path finds no valid entry
			g_vd1_vx_front_compared++;
			g_vd1_vx_front_different++;
		}

		if (!vd1_vx_seen_twice(want.key)) return umax; // a block gets a slot only at its second sighting
		auto* e = vd1_vx_make(tc, want, frame, total, g_vd1_vxr.misses_unarmable, g_vd1_vxr.misses_slot);
		if (!e) return umax;
		g_vd1_vxr.misses_new++;

		{
			const rsx::vd1_split::scoped_tsc vd1_split_t(rsx::vd1_split::field_if_on(rsx::vd1_split::ctr().vertex_tsc)); // vanillad1: X527.18 SPLIT
			dp.write_vertex_data_to_memory(layout, vertex_base, vertex_count, g_vd1_vx_map + e->slot, nullptr);
		}
		if (front_mode) vd1_vx_front_note(*e, any_now, frame); // its chunks were armed after any_now was read: a later dirty moves it
		return mode == 1 ? e->slot : umax;
	}

	// The index path (SP23=3 reuse, 4 check): the mode, and the description of this indexed draw's index array as an entry
	u32 vd1_ix_mode()
	{
		const u32 v = vd1::live(vd1::lf::SP23);
		return v == 3 ? 1u : (v == 4 ? 2u : 0u);
	}

	bool vd1_ix_describe(vd1_vx_entry_t& w, const std::span<const std::byte>& src, rsx::index_array_type type, rsx::primitive_type prim,
		bool restart, bool emulate_restart, u32 restart_index)
	{
		const auto* p = reinterpret_cast<const u8*>(src.data());
		const auto* base = reinterpret_cast<const u8*>(vm::g_base_addr);
		if (p < base || p >= base + 0x1'0000'0000ull || src.size() > 0x1000'0000u) return false;
		w.kind = 1u | (static_cast<u32>(type) << 4) | (static_cast<u32>(prim) << 8) | (restart ? (1u << 16) : 0u) | (emulate_restart ? (1u << 17) : 0u);
		w.aux = restart_index;
		w.n = 1;
		w.src[0] = static_cast<u32>(p - base);
		w.size[0] = static_cast<u32>(src.size());
		w.key = vd1_vx_hash(w);
		return vd1_vx_ranges(w);
	}
}

// vanillad1: X527.15 SP24: the renderer's teardown (before the device goes)
void vd1_vx_shutdown()
{
	g_vd1_vx_emap.clear();
	g_vd1_vx_front.fill({}); // SP36
	g_vd1_vx_map_gen++;
	g_vd1_vx_entries_used = 0;
	for (auto& c : g_vd1_vx_chunks) c = {};
	g_vd1_vx_view.reset();
	if (g_vd1_vx_buf)
	{
		g_vd1_vx_buf->unmap();
		g_vd1_vx_buf.reset();
	}
	g_vd1_vx_map = nullptr;
}

vk::buffer_view* vd1_vx_view()
{
	return g_vd1_vx_view.get();
}

// vanillad1: X527.15 SP23=3/4: the index lists' exact reuse. The entry: one index array (guest address and size) with its type,
// primitive, restart state and restart index; the slot holds stock's converted list (byte-swapped, expanded, restart removed) and
// the entry its min / max index and index count. The same watches, epochs and slots as the vertex blocks. Set per draw by
// upload_vertex_data: the texture cache and the device the draw command visitor cannot reach.
namespace
{
	vk::texture_cache* g_vd1_vx_tc = nullptr;
	const vk::render_device* g_vd1_vx_dev = nullptr;
	u64 g_vd1_vx_maxview = 0;

	// The description of a draw's index array between vd1_ix_begin and vd1_ix_make_slot (RSX thread)
	vd1_vx_entry_t& vd1_ix_pending()
	{
		static vd1_vx_entry_t s_want;
		return s_want;
	}

	bool vd1_ix_begin(vd1_ix_state& s, const std::span<const std::byte>& src, rsx::index_array_type type, rsx::primitive_type prim,
		bool restart, bool emulate_restart, u32 restart_index, u64& offset, u32& min_index, u32& max_index, u32& index_count)
	{
		s.mode = vd1_ix_mode();
		if (!s.mode) return false; // off: one load
		vd1_ix_pending().key = 0;
		if (!g_vd1_vx_tc || !g_vd1_vx_dev || !vd1_vx_init(*g_vd1_vx_dev, g_vd1_vx_maxview))
		{
			s.mode = 0;
			return false;
		}

		vd1_vx_entry_t want{};
		if (!vd1_ix_describe(want, src, type, prim, restart, emulate_restart, restart_index))
		{
			s.mode = 0;
			return false;
		}
		g_vd1_vxr.ix_eligible++;

		// SP36: the front record first (=1 takes it; =2 notes its verdict and the full path decides)
		const u32 front_mode = s.mode == 1 ? vd1::live(vd1::lf::SP36) : 0u;
		s.any_now = rsx::g_vd1_vx_any_epoch.load();
		vd1_vx_front_t* front = front_mode ? vd1_vx_front_find(want, s.any_now) : nullptr;
		if (front && front_mode == 1)
		{
			front->frame = g_vd1_frame;
			g_vd1_vx_front_hits++;
			g_vd1_vxr.ix_hits++;
			g_vd1_vxr.ix_hit_bytes += front->total;
			offset = front->slot;
			min_index = front->min_index;
			max_index = front->max_index;
			index_count = front->index_count;
			g_vd1_ix_bind = true;
			return true;
		}

		if (auto* e = vd1_vx_find(want))
		{
			if (e->epoch_sum == vd1_vx_epoch_sum(*e))
			{
				e->last_frame = g_vd1_frame;
				if (s.mode == 1)
				{
					if (front_mode == 2 && front)
					{
						g_vd1_vx_front_compared++;
						if (front->slot != e->slot || front->index_count != e->index_count || front->min_index != e->min_index ||
							front->max_index != e->max_index)
						{
							g_vd1_vx_front_different++;
						}
					}
					if (front_mode) vd1_vx_front_note(*e, s.any_now, g_vd1_frame);
					g_vd1_vxr.ix_hits++;
					g_vd1_vxr.ix_hit_bytes += e->total;
					offset = e->slot;
					min_index = e->min_index;
					max_index = e->max_index;
					index_count = e->index_count;
					g_vd1_ix_bind = true;
					return true;
				}
				s.row = e->key; // =2: compared after the stock conversion
				return false;
			}

			g_vd1_vxr.ix_changed++;
			vd1_vx_erase(*e);
		}

		if (front_mode == 2 && front)
		{
			g_vd1_vx_front_compared++;
			g_vd1_vx_front_different++; // the record said "reuse" where the full path finds no valid entry
		}

		// remember the description for vd1_ix_make_slot (stored only at its second sighting)
		s.row = 0;
		if (!vd1_vx_seen_twice(want.key)) return false;
		vd1_ix_pending() = want;
		s.made = false;
		return false;
	}

	void* vd1_ix_make_slot(vd1_ix_state& s, u32 bytes)
	{
		u64 no_slot = 0;
		auto& want = vd1_ix_pending();
		if (!want.key) return nullptr;
		auto* e = vd1_vx_make(*g_vd1_vx_tc, want, g_vd1_frame, bytes, g_vd1_vxr.ix_unarmable, no_slot);
		want = {};
		if (!e) return nullptr;
		s.row = e->key;
		s.made = true;
		g_vd1_vxr.ix_new++;
		return g_vd1_vx_map + e->slot;
	}

	u64 vd1_ix_finish(vd1_ix_state& s, u32 min_index, u32 max_index, u32 index_count)
	{
		auto* e = vd1_vx_by_key(s.row);
		if (!e) return umax;
		e->min_index = min_index;
		e->max_index = max_index;
		e->index_count = index_count;
		if (s.mode == 1) g_vd1_ix_bind = true;
		if (s.mode == 1 && vd1::live(vd1::lf::SP36)) vd1_vx_front_note(*e, s.any_now, g_vd1_frame); // SP36
		return e->slot;
	}

	void vd1_ix_abort(vd1_ix_state& s)
	{
		if (auto* e = s.row ? vd1_vx_by_key(s.row) : nullptr) vd1_vx_erase(*e);
		s.row = 0;
	}

	void vd1_ix_after_stock(vd1_ix_state& s, const void* stock_bytes, u32 bytes, u32 min_index, u32 max_index, u32 index_count)
	{
		if (auto* pe = s.row ? vd1_vx_by_key(s.row) : nullptr)
		{
			// a valid entry: its list against stock's
			auto& e = *pe;
			g_vd1_vxr.ix_compared++;
			if (e.min_index != min_index || e.max_index != max_index || e.index_count != index_count ||
				std::memcmp(g_vd1_vx_map + e.slot, stock_bytes, bytes) != 0)
			{
				g_vd1_vxr.ix_different++;
				if (g_vd1_vxr.logged++ < 8)
				{
					rsx_log.error("vanillad1: vxreuse index check: list 0x%x+0x%x differs from stock's (min %u/%u, max %u/%u, count %u/%u)",
						e.src[0], e.size[0], e.min_index, min_index, e.max_index, max_index, e.index_count, index_count);
				}
				vd1_vx_erase(e);
			}
			return;
		}

		// no entry yet: make one from stock's bytes (=2 only; =1 converts into the slot itself)
		if (void* slot = vd1_ix_make_slot(s, bytes))
		{
			std::memcpy(slot, stock_bytes, bytes);
			vd1_ix_finish(s, min_index, max_index, index_count);
		}
	}
}

// vanillad1: X527.21 OFFSCREEN (live SP48; ../vd1_offscreen.h): called at the start of VKGSRender::end for every draw while
// SP48 is on; returns true when the draw is proven wholly outside its view (the caller skips it only under SP48=1).
// The decision is made before the vertex upload, so an indexed draw's vertex range is not scanned here:
//   - the index range: stock's min / max of the draw's index array, remembered per (address, bytes, type, primitive, restart)
//     the first time upload_vertex_data computes it (vd1_off_index_note, from the visitor) and valid while the array's
//     watches hold;
//   - the box: the least and greatest decoded x, y, z of the position array's vertices [first, first + count), decoded as
//     the host's vertex fetch does (RSXVertexFetch.glsl: float, CMP 11/11/10, s16 normalised, s16), per (address, count,
//     stride, type, size), valid while its watches hold.
// The watches are SP24's (64 KiB read-only chunks of the texture cache, an epoch a chunk that moves when one turns dirty): an
// entry is made only after every chunk of its range is armed and unchanged since its arming (vd1_vx_ready_chunk), it keeps
// the sum of their arming epochs, and the bytes are read after that; epochs only grow, so the entry holds exactly while the
// live sum equals it. The holes are SP24's (re/notes/X527.15/vertex_reuse.md: a PUTLLC store, a host label). An array is
// watched only at its second sighting (data that moves every frame is never armed).
// Then evaluate() (the program's recipe with this draw's constants and viewport) says which planes the box is beyond.
// Refused per draw: more than one subdraw, an SP40 or instanced clause, immediate or inlined data, position not an enabled
// array of stride > 0 and frequency <= 1, a format the scan does not decode, w read from a 4-component position, an
// unmapped address, a range past 2 MiB or 32 chunks, a hot or unarmable chunk, a non-finite coordinate.
// Lines every 10 s: "vanillad1: OFFSCREEN 10s: ..." (programs and draws by verdict) and "vanillad1: OFFSCREEN draws 10s:
// ..." (proven-program draws by what stopped them, tested, outside by target kind and plane, the tables' work).
namespace
{
	enum vd1_off_stop : u32
	{
		off_clause, off_input, off_format, off_reads_w, off_address, off_size, off_unwatchable, off_first_sight, off_index_pending,
		off_bad_box, off_stops
	};

	const char* const vd1_off_stop_names[off_stops] =
	{
		"clause (subdraws, SP40, instanced, immediate)", "position input", "position format", "w read from data", "address",
		"range too large", "hot or unarmable watch", "first sighting", "index range not yet known", "non-finite box"
	};

	struct vd1_off_stats_t
	{
		u64 draws = 0;
		u64 by_verdict[rsx::vd1_off::v_count]{}; // draws by their program's verdict
		u64 by_gate[rsx::vd1_off::g_count]{};    // proven-program draws stopped by the renderer's state
		u64 by_stop[off_stops]{};                // proven-program draws stopped here
		u64 tested = 0, outside[2]{}, by_plane[5]{}; // outside: [0] a colour target bound, [1] depth only
		u64 boxes_made = 0, box_vertices = 0, boxes_changed = 0, index_noted = 0, index_changed = 0;
		u64 last_us = 0;
	};
	vd1_off_stats_t g_vd1_off{};

	struct vd1_off_watch_t
	{
		u32 cfirst = 0, ccount = 0;
		u32 any_epoch = 0; // rsx::g_vd1_vx_any_epoch when the watch last held
		u64 epoch_sum = 0; // the chunks' arming epochs
	};

	struct vd1_off_ix_t
	{
		u32 addr = 0, bytes = 0, kind = 0, restart = 0; // kind: index type | primitive << 8 | restart enabled << 16
		u32 first_index = 0, last_index = 0;            // stock's min / max
		bool valid = false;
		vd1_off_watch_t watch;
	};

	struct vd1_off_box_t
	{
		u32 addr = 0, count = 0, format = 0; // format: stride | type << 8 | size << 12
		f32 lo[3]{}, hi[3]{};
		bool valid = false, finite = false;
		vd1_off_watch_t watch;
	};

	std::array<vd1_off_ix_t, 2048> g_vd1_off_ix{};
	std::array<vd1_off_box_t, 2048> g_vd1_off_boxes{};
	std::array<u64, 2048> g_vd1_off_seen{};
	vd1_off_ix_t g_vd1_off_ix_pending{}; // armed by this draw's test, completed by its index scan (valid = waiting)

	u64 vd1_off_hash(u32 a, u32 b, u32 c, u32 d)
	{
		u64 k = (u64{a} << 32 | b) * 0x9E3779B97F4A7C15ull;
		k = (k ^ (k >> 29) ^ (u64{c} << 32 | d)) * 0xBF58476D1CE4E5B9ull;
		return k ^ (k >> 31);
	}

	// True at a key's second sighting
	bool vd1_off_seen_twice(u64 key)
	{
		auto& s = g_vd1_off_seen[key & 2047];
		if (s == key)
		{
			return true;
		}
		s = key;
		return false;
	}

	// The range's chunks, each armed and unchanged since its arming; the sum is of the arming epochs
	bool vd1_off_watch(vk::texture_cache& tc, u32 addr, u32 bytes, u32 any_now, vd1_off_watch_t& w)
	{
		const u32 shift = vd1_vx_chunk_shift();
		const u64 first = addr >> shift;
		const u64 last = (u64{addr} + bytes - 1) >> shift;
		if (!bytes || last >= (0x1'0000'0000ull >> shift) || last - first >= vd1_vx_max_entry_chunks)
		{
			return false;
		}

		w.cfirst = static_cast<u32>(first);
		w.ccount = static_cast<u32>(last - first + 1);
		w.any_epoch = any_now; // read by the caller before this
		w.epoch_sum = 0;
		for (u32 i = 0; i < w.ccount; i++)
		{
			if (!vd1_vx_ready_chunk(tc, w.cfirst + i, g_vd1_frame))
			{
				return false;
			}
			w.epoch_sum += g_vd1_vx_chunks[w.cfirst + i].arm_epoch;
		}
		return true;
	}

	// any_now: rsx::g_vd1_vx_any_epoch, read before this
	bool vd1_off_watch_holds(vd1_off_watch_t& w, u32 any_now)
	{
		if (w.any_epoch == any_now)
		{
			return true; // no watch anywhere turned dirty since it last held
		}

		const auto* ep = g_vd1_vx_epoch_store.get();
		u64 sum = 0;
		for (u32 i = 0; i < w.ccount; i++)
		{
			sum += ep[w.cfirst + i].load();
		}
		if (sum != w.epoch_sum)
		{
			return false;
		}
		w.any_epoch = any_now;
		return true;
	}

	// The guest address of an offset as the vertex upload resolves it (rsx::get_address without its exception); umax: not mapped
	u32 vd1_off_address(u32 offset, u32 location)
	{
		const auto render = rsx::get_current_renderer();
		if (location == CELL_GCM_LOCATION_LOCAL)
		{
			if (offset < render->local_mem_size)
			{
				return rsx::constants::local_mem_base + offset;
			}
			return umax;
		}
		if (location == CELL_GCM_LOCATION_MAIN)
		{
			return render->iomap_table.get_addr(offset);
		}
		return umax;
	}

	// The bytes one vertex's position takes; 0: a format the scan does not decode
	u32 vd1_off_element_bytes(rsx::vertex_base_type type, u32 size)
	{
		switch (type)
		{
		case rsx::vertex_base_type::cmp: return 4;
		case rsx::vertex_base_type::f: return 4 * size;
		case rsx::vertex_base_type::s1:
		case rsx::vertex_base_type::s32k: return 2 * size;
		default: return 0;
		}
	}

	// The box of count positions at p, decoded as RSXVertexFetch.glsl's fetch_attribute does; false: a non-finite float
	bool vd1_off_scan(const u8* p, u32 stride, rsx::vertex_base_type type, u32 size, u32 count, f32* lo, f32* hi)
	{
		const u32 comps = std::min<u32>(size, 3);

		if (type == rsx::vertex_base_type::f)
		{
			f32 vlo[3] = { 0.f, 0.f, 0.f }, vhi[3] = { 0.f, 0.f, 0.f }; // a component the array does not carry reads 0
			for (u32 c = 0; c < comps; c++)
			{
				vlo[c] = std::numeric_limits<f32>::max();
				vhi[c] = std::numeric_limits<f32>::lowest();
			}

			bool finite = true;
			for (u32 i = 0; i < count; i++, p += stride)
			{
				for (u32 c = 0; c < comps; c++)
				{
					const u8* e = p + c * 4; // big-endian
					const f32 v = std::bit_cast<f32>((u32{e[0]} << 24) | (u32{e[1]} << 16) | (u32{e[2]} << 8) | u32{e[3]});
					finite = finite && (std::fabs(v) <= std::numeric_limits<f32>::max()); // false for NaN and infinity
					vlo[c] = std::min(vlo[c], v);
					vhi[c] = std::max(vhi[c], v);
				}
			}

			for (u32 c = 0; c < 3; c++)
			{
				lo[c] = vlo[c];
				hi[c] = vhi[c];
			}
			return finite;
		}

		// The integer formats: the decode is monotonic, so the integers' range is the box's
		s32 ilo[3] = { 0, 0, 0 }, ihi[3] = { 0, 0, 0 }; // a component the array does not carry reads integer 0
		const bool cmp = type == rsx::vertex_base_type::cmp;
		const u32 icomps = cmp ? 3u : comps;
		for (u32 c = 0; c < icomps; c++)
		{
			ilo[c] = 0x7fffffff;
			ihi[c] = -0x7fffffff;
		}

		for (u32 i = 0; i < count; i++, p += stride)
		{
			s32 v[3]{};
			if (cmp)
			{
				const u32 bits = (u32{p[0]} << 24) | (u32{p[1]} << 16) | (u32{p[2]} << 8) | u32{p[3]}; // big-endian
				v[0] = static_cast<s16>(static_cast<u16>((bits & 0x7ff) << 5));
				v[1] = static_cast<s16>(static_cast<u16>(((bits >> 11) & 0x7ff) << 5));
				v[2] = static_cast<s16>(static_cast<u16>(((bits >> 22) & 0x3ff) << 6));
			}
			else
			{
				for (u32 c = 0; c < icomps; c++)
				{
					v[c] = static_cast<s16>(static_cast<u16>((u32{p[c * 2]} << 8) | u32{p[c * 2 + 1]}));
				}
			}

			for (u32 c = 0; c < icomps; c++)
			{
				ilo[c] = std::min(ilo[c], v[c]);
				ihi[c] = std::max(ihi[c], v[c]);
			}
		}

		for (u32 c = 0; c < 3; c++)
		{
			switch (type)
			{
			case rsx::vertex_base_type::cmp:
				lo[c] = static_cast<f32>(ilo[c]) / 32767.f;
				hi[c] = static_cast<f32>(ihi[c]) / 32767.f;
				break;
			case rsx::vertex_base_type::s1:
				lo[c] = (static_cast<f32>(ilo[c]) + 0.5f) / 32767.5f;
				hi[c] = (static_cast<f32>(ihi[c]) + 0.5f) / 32767.5f;
				break;
			default: // s32k
				lo[c] = static_cast<f32>(ilo[c]);
				hi[c] = static_cast<f32>(ihi[c]);
				break;
			}
		}
		return true;
	}

	void vd1_off_tick(u32 mode)
	{
		auto& st = g_vd1_off;
		const u64 now = get_system_time();
		if (now - st.last_us < 10'000'000)
		{
			return;
		}

		if (st.last_us)
		{
			using namespace rsx::vd1_off;
			const auto& c = rsx::vd1_off::cache();
			u32 programs = 0, programs_refused = 0;
			u64 draws_refused = 0, gated = 0, stopped = 0;
			std::string why_programs, why_draws, why_gated, why_stopped;
			for (u32 v = 0; v < v_count; v++)
			{
				programs += c.programs[v];
				if (v == v_proven) continue;
				programs_refused += c.programs[v];
				draws_refused += st.by_verdict[v];
				if (c.programs[v]) fmt::append(why_programs, "%s%s %u", why_programs.empty() ? "" : ", ", verdict_names[v], c.programs[v]);
				if (st.by_verdict[v]) fmt::append(why_draws, "%s%s %llu", why_draws.empty() ? "" : ", ", verdict_names[v], st.by_verdict[v]);
			}
			for (u32 g = 1; g < g_count; g++)
			{
				gated += st.by_gate[g];
				if (st.by_gate[g]) fmt::append(why_gated, "%s%s %llu", why_gated.empty() ? "" : ", ", gate_names[g], st.by_gate[g]);
			}
			for (u32 r = 0; r < off_stops; r++)
			{
				stopped += st.by_stop[r];
				if (st.by_stop[r]) fmt::append(why_stopped, "%s%s %llu", why_stopped.empty() ? "" : ", ", vd1_off_stop_names[r], st.by_stop[r]);
			}

			rsx_log.notice("vanillad1: OFFSCREEN 10s: SP48=%u draws %llu; vertex programs seen %u: proven %u, refused %u (%s); "
				"draws with a proven program %llu (%.1f %%), refused %llu (%s)",
				mode, st.draws, programs, c.programs[v_proven], programs_refused, why_programs,
				st.by_verdict[v_proven], st.draws ? 100. * st.by_verdict[v_proven] / st.draws : 0., draws_refused, why_draws);

			const u64 outside_all = st.outside[0] + st.outside[1];
			rsx_log.notice("vanillad1: OFFSCREEN draws 10s: SP48=%u proven-program draws %llu: stopped by the renderer's state %llu (%s), "
				"by the draw %llu (%s); tested %llu, wholly outside %llu (%.1f %% of all draws; %s): colour target bound %llu, depth-only target %llu; "
				"by first plane: x high %llu, x low %llu, y high %llu, y low %llu, behind %llu; boxes made %llu (%llu vertices scanned), "
				"found changed %llu; index ranges noted %llu, found changed %llu",
				mode, st.by_verdict[v_proven], gated, why_gated, stopped, why_stopped, st.tested, outside_all,
				st.draws ? 100. * outside_all / st.draws : 0., mode == 1 ? "skipped" : "would be skipped", st.outside[0], st.outside[1],
				st.by_plane[0], st.by_plane[1], st.by_plane[2], st.by_plane[3], st.by_plane[4], st.boxes_made, st.box_vertices,
				st.boxes_changed, st.index_noted, st.index_changed);
		}

		st = {};
		st.last_us = now;
	}

	// From the visitor, after stock's scan (or a cache of it) gave an indexed draw's min / max: completes the range this
	// draw's test armed, when the scan read exactly that array
	void vd1_off_index_note(const std::span<const std::byte>& src, u32 first_index, u32 last_index)
	{
		auto& p = g_vd1_off_ix_pending;
		if (!p.valid)
		{
			return; // off, or nothing waiting: one load
		}

		p.valid = false;
		if (reinterpret_cast<const u8*>(src.data()) != reinterpret_cast<const u8*>(vm::g_base_addr) + p.addr || src.size() != p.bytes ||
			first_index > last_index)
		{
			return;
		}

		auto& row = g_vd1_off_ix[vd1_off_hash(p.addr, p.bytes, p.kind, p.restart) & 2047];
		row = p;
		row.first_index = first_index;
		row.last_index = last_index;
		row.valid = true;
		g_vd1_off.index_noted++;
	}
}

bool vd1_off_draw(u32 mode, u32 gate, bool depth_only, vk::texture_cache& tc, const vk::render_device& dev, u64 max_view)
{
	auto& st = g_vd1_off;
	vd1_off_tick(mode);
	st.draws++;
	g_vd1_off_ix_pending.valid = false;

	const auto& regs = rsx::method_registers;
	const auto& prog = rsx::vd1_off::current_program(regs.transform_program.data(), regs.transform_program_start());
	st.by_verdict[prog.verdict]++;
	if (prog.verdict != rsx::vd1_off::v_proven)
	{
		return false;
	}

	if (gate)
	{
		st.by_gate[gate < rsx::vd1_off::g_count ? gate : 0]++;
		return false;
	}

	const auto stop = [&st](vd1_off_stop why) -> bool
	{
		st.by_stop[why]++;
		return false;
	};

	// One subdraw of an array in guest memory
	const auto& clause = regs.current_draw_clause;
	const auto* range = clause.vd1_only_range();
	const bool indexed = clause.command == rsx::draw_command::indexed;
	if (!range || clause.vd1_dmerge || clause.is_immediate_draw || clause.is_trivial_instanced_draw ||
		(!indexed && clause.command != rsx::draw_command::array))
	{
		return stop(off_clause);
	}

	// The position: an enabled array, one element a vertex
	const auto& pos = regs.vertex_arrays_info[0];
	const u32 size = pos.size();
	const u32 stride = pos.stride();
	const rsx::vertex_base_type type = pos.type();
	if (!(regs.vertex_attrib_input_mask() & 1) || !size || !stride || pos.frequency() > 1 || (regs.frequency_divider_operation_mask() & 1))
	{
		return stop(off_input);
	}

	const u32 element = vd1_off_element_bytes(type, size);
	if (!element)
	{
		return stop(off_format);
	}

	if (prog.reads_w && size >= 4 && type != rsx::vertex_base_type::cmp)
	{
		return stop(off_reads_w); // w comes from the data: the box is of x, y, z only
	}

	if (!vd1_vx_init(dev, max_view))
	{
		return stop(off_unwatchable);
	}

	const u32 any_now = rsx::g_vd1_vx_any_epoch.load(); // before every validation below

	// The vertex range
	u32 first = range->first;
	u32 count = range->count;
	if (indexed)
	{
		const rsx::index_array_type index_type = regs.index_type();
		const u32 type_size = get_index_type_size(index_type);
		const u32 base = vd1_off_address(regs.index_array_address(), regs.index_array_location());
		const u64 bytes = u64{range->count} * type_size;
		if (base == umax || bytes > 0x200000 || u64{range->first} * type_size + bytes > 0x1000'0000ull)
		{
			return stop(base == umax ? off_address : off_size);
		}

		// stock's span (get_raw_index_array): the aligned address, then the range
		const u32 addr = ((0u - type_size) & base) + range->first * type_size;
		const u32 kind = static_cast<u32>(index_type) | (static_cast<u32>(clause.primitive) << 8) | (regs.restart_index_enabled() ? (1u << 16) : 0u);
		const u32 restart = regs.restart_index();
		const u64 key = vd1_off_hash(addr, static_cast<u32>(bytes), kind, restart);
		auto& row = g_vd1_off_ix[key & 2047];
		const bool same = row.valid && row.addr == addr && row.bytes == bytes && row.kind == kind && row.restart == restart;
		if (!same || !vd1_off_watch_holds(row.watch, any_now))
		{
			if (same)
			{
				row.valid = false;
				st.index_changed++;
			}
			else if (!vd1_off_seen_twice(key))
			{
				return stop(off_first_sight);
			}

			// armed now; this draw's own index scan (upload_vertex_data) fills it in
			vd1_off_ix_t want{};
			want.addr = addr;
			want.bytes = static_cast<u32>(bytes);
			want.kind = kind;
			want.restart = restart;
			if (!vd1_off_watch(tc, addr, want.bytes, any_now, want.watch))
			{
				return stop(off_unwatchable);
			}
			want.valid = true;
			g_vd1_off_ix_pending = want;
			return stop(off_index_pending);
		}

		// as upload_vertex_data: the vertices [min + base index, max + base index]
		first = rsx::get_index_from_base(row.first_index, regs.vertex_data_base_index());
		count = row.last_index - row.first_index + 1;
	}

	if (!count || count > 0x100000)
	{
		return stop(off_size);
	}

	// The position array's block
	// (stock resolves the address of the interleaved block's lowest attribute, at most one stride below this one, and adds the
	// difference: the same address unless the two sit in different 1 MiB mapping units, which is refused)
	const u32 array_offset = rsx::get_vertex_offset_from_base(regs.vertex_data_base_offset(), pos.offset() & 0x7fffffff);
	const u32 array_base = vd1_off_address(array_offset, pos.offset() >> 31);
	const u64 block_start = u64{array_base} + u64{first} * stride;
	const u64 block_bytes = u64{count - 1} * stride + element;
	if (array_base == umax || (array_offset & 0xfffff) < stride || block_start + block_bytes > 0x1'0000'0000ull)
	{
		return stop(off_address);
	}
	if (block_bytes > 0x200000)
	{
		return stop(off_size);
	}

	const u32 addr = static_cast<u32>(block_start);
	const u32 format = stride | (static_cast<u32>(type) << 8) | (size << 12);
	const u64 key = vd1_off_hash(addr, count, format, 0x626f78);
	auto& box = g_vd1_off_boxes[key & 2047];
	const bool same = box.valid && box.addr == addr && box.count == count && box.format == format;
	if (!same || !vd1_off_watch_holds(box.watch, any_now))
	{
		if (same)
		{
			box.valid = false;
			st.boxes_changed++;
		}
		else if (!vd1_off_seen_twice(key))
		{
			return stop(off_first_sight);
		}

		vd1_off_box_t made{};
		made.addr = addr;
		made.count = count;
		made.format = format;
		if (!vd1_off_watch(tc, addr, static_cast<u32>(block_bytes), any_now, made.watch))
		{
			return stop(off_unwatchable);
		}
		if (!vm::check_addr(addr, vm::page_readable, static_cast<u32>(block_bytes)))
		{
			return stop(off_address);
		}

		// armed first, read after: a write from here on moves a chunk's epoch off the sum
		made.finite = vd1_off_scan(vm::get_super_ptr<u8>(addr), stride, type, size, count, made.lo, made.hi);
		made.valid = true;
		box = made;
		st.boxes_made++;
		st.box_vertices += count;
	}

	if (!box.finite)
	{
		return stop(off_bad_box);
	}

	// The viewport as fill_scale_offset_data gives it to the shader
	const int clip_w = regs.surface_clip_width();
	const int clip_h = regs.surface_clip_height();
	if (clip_w <= 0 || clip_h <= 0)
	{
		return stop(off_input);
	}

	const f32 scale_x = regs.viewport_scale_x() / (clip_w / 2.f);
	f32 offset_x = regs.viewport_offset_x() - (clip_w / 2.f);
	offset_x /= clip_w / 2.f;
	const f32 scale_y = regs.viewport_scale_y() / (clip_h / 2.f);
	f32 offset_y = regs.viewport_offset_y() - (clip_h / 2.f);
	offset_y /= clip_h / 2.f;

	f32 lo[5] = { box.lo[0], box.lo[1], box.lo[2], 0.f, 0.f };
	f32 hi[5] = { box.hi[0], box.hi[1], box.hi[2], 0.f, 0.f };
	const u32 planes = rsx::vd1_off::evaluate(prog, regs.transform_constants.data(), lo, hi, scale_x, offset_x, scale_y, offset_y);
	st.tested++;
	if (!planes)
	{
		return false;
	}

	st.outside[depth_only ? 1 : 0]++;
	st.by_plane[std::countr_zero(planes)]++;
	return true;
}

// vanillad1: index and multi-block vertex caches (X302): the ring offsets they hold last a frame, like the vertex cache's
void vd1_purge_upload_caches()
{
	// X301 p24: IXC keeps the index cache across frames (bounded); its guard: this frame's index allocation under 1/8 ring
	if (!vd1::live(vd1::lf::IXC) || g_vd1_index_cache.size() > 65536)
	{
		g_vd1_index_cache.clear();
	}
	g_vd1_idx_frame++;
	{
		const u64 frame_alloc = g_vd1_idx_total - g_vd1_idx_frame_start;
		g_vd1_idx_frame_start = g_vd1_idx_total;
		g_vd1_ixc_guard_ok = vd1_xc_guard(frame_alloc, g_vd1_idx_ring_size);
	}
	g_vd1_frame++; // X301: entries from earlier frames count only under VXC
	if (vd1::live(vd1::lf::SP24) || vd1_ix_mode())
	{
		if (!(g_vd1_frame & 31)) vd1_vx_sweep(g_vd1_frame, 32, 0); // vanillad1: X527.15 SP24: entries not drawn for 32 frames go
	}

	// X301 p24: this frame's attribute allocation; VXC=1 reuses older entries next frame only if it stayed under 1/8 ring
	{
		const u64 frame_alloc = g_vd1_attr_total - g_vd1_attr_frame_start;
		g_vd1_attr_frame_start = g_vd1_attr_total;
		g_vd1_vxc_guard_ok = vd1_xc_guard(frame_alloc, g_vd1_attr_ring_size);
		g_vd1_attr_frame_max = std::max(g_vd1_attr_frame_max, frame_alloc);
		g_vd1_attr_frame_sum += frame_alloc;
	}
	if (!vd1::live(vd1::lf::VXC) || g_vd1_vertex_cache.size() > 65536)
	{
		g_vd1_vertex_cache.clear();
	}
	g_vd1_emu_index_cache.clear(); // vanillad1: X301: EIDX

	// vanillad1: X301: the upload counters of the last 10 s (attribute views, EIDX, VXC)
	static u64 s_last_ms = 0;
	static u32 s_frames = 0;
	s_frames++;
	if (const u64 now = get_system_time() / 1000; now - s_last_ms >= 10'000)
	{
		if (s_last_ms)
		{
			rsx_log.notice("vanillad1: attrib views 10s: made=%u reused=%u dropped=%u (SP35=%u) frames=%u; emulated index lists: EIDX=%u made=%u reused=%u",
				g_vd1_view_remakes, g_vd1_views_reused, g_vd1_views_dropped, vd1::live(vd1::lf::SP35), s_frames, vd1::live(vd1::lf::EIDX), g_vd1_emu_index_made, g_vd1_emu_index_hits);
			if (vd1::live(vd1::lf::VXC))
			{
				rsx_log.notice("vanillad1: vxc 10s: VXC=%u hits from earlier frames=%u, this frame=%u, misses=%u, entries=%u",
					vd1::live(vd1::lf::VXC), g_vd1_vxc_old_hits, g_vd1_vxc_new_hits, g_vd1_vxc_misses, static_cast<u32>(g_vd1_vertex_cache.size()));
			}
			if (vd1::live(vd1::lf::IXC))
			{
				rsx_log.notice("vanillad1: ixc 10s: hits from earlier frames=%u, misses=%u, entries=%u, guard=%u",
					g_vd1_ixc_old_hits, g_vd1_ixc_misses, static_cast<u32>(g_vd1_index_cache.size()), g_vd1_ixc_guard_ok ? 1u : 0u);
			}
			if (const u32 vd1_cnt = vd1::live(vd1::lf::SP22); vd1_cnt && s_frames) // vanillad1: X527.15 SP22
			{
				const auto& v = g_vd1_vx;
				const double f = s_frames;
				const double us_per_tick = utils::get_tsc_freq() ? 1e6 / static_cast<double>(utils::get_tsc_freq()) : 0.;
				rsx_log.notice("vanillad1: vxstats 10s: SP22=%u frames %u; a frame: draws %.0f (no vertex data %.0f; blocks 0/1/2/3/4+: %.0f/%.0f/%.0f/%.0f/%.0f); "
					"vertex: stock cache hits %.0f misses %.0f, multi-block hits %.0f misses %.0f, not cacheable %.0f; copied %.0f KB persistent, %.0f KB volatile "
					"in %.0f copies, %.0f us; index: indexed draws %.0f, cache hits %.0f, uploads %.0f (%.0f KB, restart %.0f), %.0f us with the emulated lists; "
					"emulated: draws %.0f, made %.0f (%.0f KB), reused %.0f (SP23 prefix %.0f); SP23=%u compared %llu, different %llu (10 s)",
					vd1_cnt, s_frames, v.draws / f, v.vx_none / f, v.blocks[0] / f, v.blocks[1] / f, v.blocks[2] / f, v.blocks[3] / f, v.blocks[4] / f,
					v.stock_hits / f, v.stock_misses / f, v.multi_hits / f, v.multi_misses / f, v.uncached / f,
					v.persistent_bytes / 1024. / f, v.volatile_bytes / 1024. / f, v.copies / f, v.copy_ticks * us_per_tick / f,
					v.idx_draws / f, v.idx_hits / f, v.idx_uploads / f, v.idx_bytes / 1024. / f, v.idx_restart / f, v.idx_ticks * us_per_tick / f,
					v.emu_draws / f, v.emu_made / f, v.emu_bytes / 1024. / f, v.emu_reused / f, v.emu_prefix / f,
					vd1::live(vd1::lf::SP23), v.emu_compared, v.emu_different);
			}
			g_vd1_vx = {};

			// vanillad1: X527.15 SP24: the vertex reuse
			if (const u32 vd1_vx_mode = vd1::live(vd1::lf::SP24); vd1_vx_mode || vd1_ix_mode())
			{
				const auto& r = g_vd1_vxr;
				auto& by = rsx::g_vd1_vx_dirty_by;
				u32 tracked = 0, hot_now = 0;
				for (const auto& c : g_vd1_vx_chunks)
				{
					if (c.sec) tracked++;
					if (g_vd1_frame < c.hot_until) hot_now++;
				}
				rsx_log.notice("vanillad1: vxreuse 10s: SP24=%u frames %u; draws eligible %llu, reuse hits %llu (%.1f MiB not copied), misses: new %llu, "
					"chunk changed %llu, hot or unarmable %llu, no slot %llu, uncacheable %llu; chunks armed %llu, re-armed %llu, made hot %llu, "
					"refused %llu, tracked %u; entries %u, slot MiB used %.1f of %u; watches dirtied by: write fault %u, read with write-back %u, "
					"surface over it %u, unmap %u, other %u, direct %u; =2 compared %llu, different %llu; entries swept (not drawn for 32 frames) %llu, "
					"chunks hot now %u, keys seen once (no slot until seen again) %llu; index lists (SP23=%u): eligible %llu, reuse hits %llu (%.1f MiB not converted), new %llu, changed %llu, "
					"hot or unarmable %llu, =2 compared %llu, different %llu; front records (SP36=%u): taken %llu, noted %llu, =2 compared %llu, different %llu",
					vd1_vx_mode, s_frames, r.eligible, r.hits, r.hit_bytes / 1048576., r.misses_new, r.misses_changed, r.misses_unarmable, r.misses_slot,
					r.uncacheable, r.armed, r.rearmed, r.hot, r.conflicts, tracked, g_vd1_vx_entries_used, g_vd1_vx_used / 1048576.,
					g_vd1_vx_buf_size >> 20, by[1].load(), by[2].load(), by[3].load(), by[4].load(), by[5].load(), by[0].load(), r.compared, r.different,
					g_vd1_vx_swept, hot_now, r.seen_once, vd1::live(vd1::lf::SP23), r.ix_eligible, r.ix_hits, r.ix_hit_bytes / 1048576., r.ix_new, r.ix_changed,
					r.ix_unarmable, r.ix_compared, r.ix_different, vd1::live(vd1::lf::SP36), g_vd1_vx_front_hits, g_vd1_vx_front_noted, g_vd1_vx_front_compared,
					g_vd1_vx_front_different);
				g_vd1_vx_front_hits = g_vd1_vx_front_noted = g_vd1_vx_front_compared = g_vd1_vx_front_different = 0;
			}
			g_vd1_vx_swept = 0;
			for (auto& c : rsx::g_vd1_vx_dirty_by) c = 0;
			g_vd1_vxr = {};

			if (s_frames)
			{
				rsx_log.notice("vanillad1: attrib ring 10s: KB a frame avg=%u max=%u, ring KB=%u, guard=%u",
					static_cast<u32>(g_vd1_attr_frame_sum / s_frames / 1024), static_cast<u32>(g_vd1_attr_frame_max / 1024),
					static_cast<u32>(g_vd1_attr_ring_size / 1024), g_vd1_vxc_guard_ok ? 1u : 0u);
			}
		}
		s_last_ms = now;
		g_vd1_view_remakes = 0;
		g_vd1_views_reused = 0;
		g_vd1_views_dropped = 0;
		g_vd1_emu_index_made = 0;
		g_vd1_vxc_old_hits = 0;
		g_vd1_vxc_new_hits = 0;
		g_vd1_vxc_misses = 0;
		g_vd1_attr_frame_max = 0;
		g_vd1_attr_frame_sum = 0;
		g_vd1_ixc_old_hits = 0;
		g_vd1_ixc_misses = 0;
		g_vd1_emu_index_hits = 0;
		s_frames = 0;
	}
}

vk::vertex_upload_info VKGSRender::upload_vertex_data()
{
	// vanillad1: X301 p24: a changed heap moves every ring offset the caches hold (X302's per-frame ones too): none survives
	if (vk::test_status_interrupt(vk::heap_changed))
	{
		g_vd1_vertex_cache.clear();
		g_vd1_index_cache.clear();
		g_vd1_emu_index_cache.clear(); // vanillad1: X527.15: EIDX's / SP23's ring offsets move with the heap too
	}

	// vanillad1: X527.15 SP22: counters
	const u32 vd1_cnt = vd1::live(vd1::lf::SP22);
	if (vd1_cnt)
	{
		g_vd1_vx.draws++;
		g_vd1_vx.blocks[std::min<usz>(m_vertex_layout.interleaved_blocks.size(), 4)]++;
	}

	// vanillad1: X527.15 SP23=3/4: what the visitor's index path needs, and whether it took the list from the slot buffer
	g_vd1_vx_tc = &m_texture_cache;
	g_vd1_vx_dev = m_device;
	g_vd1_vx_maxview = m_texbuffer_view_size;
	g_vd1_ix_bind = false;

	draw_command_visitor visitor(m_index_buffer_ring_info, m_vertex_layout);
	auto result = std::visit(visitor, m_draw_processor.get_draw_command(rsx::method_registers));

	m_vd1_ix_buffer = (g_vd1_ix_bind && g_vd1_vx_buf) ? g_vd1_vx_buf->value : VK_NULL_HANDLE;
	g_vd1_ix_bind = false;

	const u32 vertex_count = (result.max_index - result.min_index) + 1;
	u32 vertex_base = result.min_index;
	u32 index_base = 0;

	if (result.index_rebase)
	{
		vertex_base = rsx::get_index_from_base(vertex_base, rsx::method_registers.vertex_data_base_index());
		index_base = result.min_index;
	}

	//Do actual vertex upload
	auto required = calculate_memory_requirements(m_vertex_layout, vertex_base, vertex_count);
	u32 persistent_range_base = -1, volatile_range_base = -1;
	usz persistent_offset = -1, volatile_offset = -1;

	// vanillad1: X527.15 SP24: an unchanged block's bytes from our slot buffer (=1), or the check beside the stock copy (=2)
	m_vd1_vx_bind = nullptr;
	if (const u32 vd1_vx_mode = vd1::live(vd1::lf::SP24); vd1_vx_mode && required.first > 0 &&
		rsx::method_registers.current_draw_clause.command != rsx::draw_command::inlined_array &&
		!rsx::method_registers.current_draw_clause.is_immediate_draw)
	{
		if (const u32 vd1_slot = vd1_vx_draw(vd1_vx_mode, m_texture_cache, m_draw_processor, *m_device, m_texbuffer_view_size,
				m_vertex_layout, vertex_base, vertex_count, required.first);
			vd1_slot != umax)
		{
			persistent_range_base = vd1_slot; // the slot view covers the whole buffer from 0
			m_vd1_vx_bind = vd1_vx_view();
		}
	}

	if (required.first > 0 && !m_vd1_vx_bind)
	{
		//Check if cacheable
		//Only data in the 'persistent' block may be cached
		//TODO: make vertex cache keep local data beyond frame boundaries and hook notify command
		bool in_cache = false;
		bool to_store = false;
		u32  storage_address = -1;
		vd1_vertex_entry vd1_entry{}; // vanillad1: multi-block vertex cache (X302)
		u64 vd1_vertex_key = 0;
		bool vd1_store = false;

		m_frame_stats.vertex_cache_request_count++;

		// X301: VXC=1 the full-content check (p24), 2 the three-sample experiment (p23)
		const u32 vd1_vxc_mode = vd1::live(vd1::lf::VXC);
		const bool vd1_vxc = vd1_vxc_mode != 0;
		g_vd1_attr_ring_size = m_attrib_ring_info.size();

		// X301 p24: a changed heap moves every ring offset: no entry survives it (this frame's included)
		if (vk::test_status_interrupt(vk::heap_changed))
		{
			g_vd1_vertex_cache.clear();
		}

		if (!vd1_vxc && m_vertex_layout.interleaved_blocks.size() == 1 &&
			rsx::method_registers.current_draw_clause.command != rsx::draw_command::inlined_array)
		{
			const auto data_offset = (vertex_base * m_vertex_layout.interleaved_blocks[0]->attribute_stride);
			storage_address = m_vertex_layout.interleaved_blocks[0]->real_offset_address + data_offset;

			if (auto cached = m_vertex_cache->find_vertex_range(storage_address, required.first))
			{
				ensure(cached->local_address == storage_address);

				in_cache = true;
				persistent_range_base = cached->offset_in_heap;
			}
			else
			{
				to_store = true;
			}
		}
		else if (const usz vd1_blocks = m_vertex_layout.interleaved_blocks.size();
			(vd1::live(vd1::lf::E10) || vd1_vxc) && vd1_blocks > (vd1_vxc ? 0u : 1u) && vd1_blocks <= 4 && required.first >= 8 &&
			rsx::method_registers.current_draw_clause.command != rsx::draw_command::inlined_array)
		{
			vd1_entry.count = static_cast<u32>(vd1_blocks);
			vd1_entry.length = required.first;
			vd1_entry.vertex_count = vertex_count;
			vd1_vertex_key = u64{required.first} << 32 | vertex_count;

			for (usz b = 0; b < vd1_blocks; b++)
			{
				const auto& block = m_vertex_layout.interleaved_blocks[b];
				const u32 address = block->real_offset_address + (block->single_vertex ? 0 : vertex_base * block->attribute_stride);
				vd1_entry.address[b] = address;
				vd1_entry.stride[b] = block->attribute_stride;
				vd1_entry.fingerprint[b] = *utils::bless<u64>(vm::get_super_ptr<char>(address));
				if (vd1_vxc)
				{
					// the exact range the upload copies (write_vertex_data_to_memory), so a sample never reads past it
					const auto vd1_range = block->calculate_required_range(vertex_base, vertex_count);
					const u32 vd1_addr = block->real_offset_address + vd1_range.first * block->attribute_stride;
					const u32 vd1_bytes = vd1_range.second * block->attribute_stride;
					vd1_entry.vxc_fp[b] = vd1_vxc_mode == 2 ? vd1_vxc_sample(vd1_addr, vd1_bytes) : vd1_vxc_hash(vd1_addr, vd1_bytes);
				}
				vd1_vertex_key = (vd1_vertex_key ^ address ^ (u64{block->attribute_stride} << 40)) * 0x9E3779B97F4A7C15ull;
			}

			if (const auto found = g_vd1_vertex_cache.find(vd1_vertex_key); found != g_vd1_vertex_cache.end())
			{
				auto& e = found->second;
				if (e.count == vd1_entry.count && e.length == vd1_entry.length && e.vertex_count == vd1_entry.vertex_count &&
					std::memcmp(e.address, vd1_entry.address, sizeof(u32) * vd1_blocks) == 0 &&
					std::memcmp(e.stride, vd1_entry.stride, sizeof(u32) * vd1_blocks) == 0 &&
					std::memcmp(e.fingerprint, vd1_entry.fingerprint, sizeof(u64) * vd1_blocks) == 0)
				{
					// X301: an entry from an earlier frame only under VXC, young enough in the ring, with its extra samples
					const bool this_frame = e.frame == g_vd1_frame;
					// p24: VXC=1 reuses an older entry only within 1/8 of the ring of its writing, and only while the last frame
					// allocated under 1/8: the ring then needs ~7 frames to come back over it, and at most 2 are in flight
					const u64 vd1_window = vd1_vxc_mode == 2 ? m_attrib_ring_info.size() / 4 : vd1_xc_window(m_attrib_ring_info.size());
					const bool old_ok = vd1_vxc && !this_frame && (vd1_vxc_mode == 2 || g_vd1_vxc_guard_ok) &&
						g_vd1_attr_total - e.total_end < vd1_window &&
						std::memcmp(e.vxc_fp, vd1_entry.vxc_fp, sizeof(u64) * vd1_blocks) == 0;

					if (this_frame || old_ok)
					{
						in_cache = true;
						persistent_range_base = e.offset_in_heap;
						if (vd1_vxc) (this_frame ? g_vd1_vxc_new_hits : g_vd1_vxc_old_hits)++;
					}
				}
			}

			vd1_store = !in_cache;
			if (vd1_vxc && !in_cache) g_vd1_vxc_misses++;
		}

		if (vd1_cnt) // vanillad1: X527.15 SP22: which cache answered
		{
			if (to_store || (storage_address != umax && in_cache)) (in_cache ? g_vd1_vx.stock_hits : g_vd1_vx.stock_misses)++;
			else if (vd1_entry.count) (in_cache ? g_vd1_vx.multi_hits : g_vd1_vx.multi_misses)++;
			else g_vd1_vx.uncached++;
			if (!in_cache) g_vd1_vx.persistent_bytes += required.first;
		}

		if (!in_cache)
		{
			m_frame_stats.vertex_cache_miss_count++;

			persistent_offset = static_cast<u32>(m_attrib_ring_info.alloc<256>(required.first));
			vd1_attr_advance(persistent_offset, required.first, m_attrib_ring_info.size()); // X301: VXC's ring age
			persistent_range_base = static_cast<u32>(persistent_offset);

			if (to_store)
			{
				//store ref in vertex cache
				m_vertex_cache->store_range(storage_address, required.first, static_cast<u32>(persistent_offset));
			}

			if (vd1_store) // vanillad1: multi-block vertex cache (X302)
			{
				vd1_entry.offset_in_heap = static_cast<u32>(persistent_offset);
				vd1_entry.total_end = g_vd1_attr_total;
				vd1_entry.frame = g_vd1_frame;
				g_vd1_vertex_cache[vd1_vertex_key] = vd1_entry;
			}
		}
	}

	if (required.second > 0)
	{
		volatile_offset = static_cast<u32>(m_attrib_ring_info.alloc<256>(required.second));
		vd1_attr_advance(volatile_offset, required.second, m_attrib_ring_info.size()); // X301: VXC's ring age
		volatile_range_base = static_cast<u32>(volatile_offset);
	}

	// vanillad1: X527.15 SP22: the copies' bytes and time (=2)
	const u64 vd1_c0 = vd1_vx_tsc(vd1_cnt);
	if (vd1_cnt)
	{
		g_vd1_vx.volatile_bytes += required.second;
		if (!required.first && !required.second) g_vd1_vx.vx_none++;
	}

	//Write all the data once if possible
	if (required.first && required.second && volatile_offset > persistent_offset)
	{
		//Do this once for both to save time on map/unmap cycles
		const usz block_end = (volatile_offset + required.second);
		const usz block_size = block_end - persistent_offset;
		const usz volatile_offset_in_block = volatile_offset - persistent_offset;

		void *block_mapping = m_attrib_ring_info.map(persistent_offset, block_size);
		{
			const rsx::vd1_split::scoped_tsc vd1_split_t(rsx::vd1_split::field_if_on(rsx::vd1_split::ctr().vertex_tsc)); // vanillad1: X527.18 SPLIT
			m_draw_processor.write_vertex_data_to_memory(m_vertex_layout, vertex_base, vertex_count, block_mapping, static_cast<char*>(block_mapping) + volatile_offset_in_block);
		}
		m_attrib_ring_info.unmap();
	}
	else
	{
		if (required.first > 0 && persistent_offset != umax)
		{
			void *persistent_mapping = m_attrib_ring_info.map(persistent_offset, required.first);
			m_draw_processor.write_vertex_data_to_memory(m_vertex_layout, vertex_base, vertex_count, persistent_mapping, nullptr);
			m_attrib_ring_info.unmap();
		}

		if (required.second > 0)
		{
			void *volatile_mapping = m_attrib_ring_info.map(volatile_offset, required.second);
			m_draw_processor.write_vertex_data_to_memory(m_vertex_layout, vertex_base, vertex_count, nullptr, volatile_mapping);
			m_attrib_ring_info.unmap();
		}
	}

	if (vd1_cnt && ((required.first && persistent_offset != umax) || required.second))
	{
		g_vd1_vx.copies++;
		g_vd1_vx.copy_ticks += vd1_vx_tsc(vd1_cnt) - vd1_c0;
	}

	if (vk::test_status_interrupt(vk::heap_changed))
	{
		// Check for validity
		if (m_persistent_attribute_storage &&
			m_persistent_attribute_storage->info.buffer != m_attrib_ring_info.heap->value)
		{
			vk::get_resource_manager()->dispose(m_persistent_attribute_storage);
			g_vd1_views_dropped++; // vanillad1: X527.15 SP35
		}

		if (m_volatile_attribute_storage &&
			m_volatile_attribute_storage->info.buffer != m_attrib_ring_info.heap->value)
		{
			vk::get_resource_manager()->dispose(m_volatile_attribute_storage);
			g_vd1_views_dropped++; // vanillad1: X527.15 SP35
		}

		m_vertex_env_buffer_info = { *m_vertex_env_ring_info.heap, 0, VK_WHOLE_SIZE };
		m_vertex_constants_buffer_info = { *m_transform_constants_ring_info.heap, 0, VK_WHOLE_SIZE };
		m_fragment_env_buffer_info = { *m_fragment_env_ring_info.heap, 0, VK_WHOLE_SIZE };
		m_fragment_texture_params_buffer_info = { *m_fragment_texture_params_ring_info.heap, 0, VK_WHOLE_SIZE };
		m_raster_env_buffer_info = { *m_raster_env_ring_info.heap, 0, VK_WHOLE_SIZE };
		m_vertex_layout_stream_info = { *m_vertex_layout_ring_info.heap, 0, VK_WHOLE_SIZE };
		m_fragment_constants_buffer_info = { *m_fragment_constants_ring_info.heap, 0, VK_WHOLE_SIZE };

		vk::clear_status_interrupt(vk::heap_changed);
	}

	// vanillad1: X527.15 SP35 (live): when the driver's texel-view limit covers the whole attribute ring (64 MiB here), one view
	// of the whole ring from offset 0 serves every draw (the ring offset is then the view offset: the same bytes addressed); it is
	// made again only when the heap changes. Stock makes a view from the draw's own offset and remakes it whenever an offset falls
	// outside it. Counted in "vanillad1: attrib views 10s" (made / reused / dropped by a heap change).
	const bool vd1_whole_view = vd1::live(vd1::lf::SP35) == 1 && m_texbuffer_view_size >= m_attrib_ring_info.size();
	auto vd1_whole_view_get = [&](std::unique_ptr<vk::buffer_view>& view)
	{
		if (view && view->info.buffer == m_attrib_ring_info.heap->value && view->info.offset == 0 && view->info.range == m_attrib_ring_info.size())
		{
			g_vd1_views_reused++;
			return;
		}

		vk::get_resource_manager()->dispose(view);
		view = std::make_unique<vk::buffer_view>(*m_device, m_attrib_ring_info.heap->value, VK_FORMAT_R8_UINT, 0, m_attrib_ring_info.size());
		g_vd1_view_remakes++;
	};

	if (vd1_whole_view && persistent_range_base != umax && !m_vd1_vx_bind)
	{
		vd1_whole_view_get(m_persistent_attribute_storage); // persistent_range_base stays the ring offset
	}
	else if (persistent_range_base != umax && !m_vd1_vx_bind) // vanillad1: X527.15 SP24: the slot's own view is bound instead
	{
		if (!m_persistent_attribute_storage || !m_persistent_attribute_storage->in_range(persistent_range_base, required.first, persistent_range_base))
		{
			ensure(m_texbuffer_view_size >= required.first); // "Incompatible driver (MacOS?)"
			vk::get_resource_manager()->dispose(m_persistent_attribute_storage);

			//View 64M blocks at a time (different drivers will only allow a fixed viewable heap size, 64M should be safe)
			const usz view_size = (persistent_range_base + m_texbuffer_view_size) > m_attrib_ring_info.size() ? m_attrib_ring_info.size() - persistent_range_base : m_texbuffer_view_size;
			m_persistent_attribute_storage = std::make_unique<vk::buffer_view>(*m_device, m_attrib_ring_info.heap->value, VK_FORMAT_R8_UINT, persistent_range_base, view_size);
			persistent_range_base = 0;
			g_vd1_view_remakes++; // vanillad1: X301: views made (the 10-s line)
		}
		else
		{
			g_vd1_views_reused++; // vanillad1: X527.15 SP35: counted on the stock path too
		}
	}

	if (vd1_whole_view && volatile_range_base != umax)
	{
		vd1_whole_view_get(m_volatile_attribute_storage); // volatile_range_base stays the ring offset
	}
	else if (volatile_range_base != umax)
	{
		if (!m_volatile_attribute_storage || !m_volatile_attribute_storage->in_range(volatile_range_base, required.second, volatile_range_base))
		{
			ensure(m_texbuffer_view_size >= required.second); // "Incompatible driver (MacOS?)"
			vk::get_resource_manager()->dispose(m_volatile_attribute_storage);

			const usz view_size = (volatile_range_base + m_texbuffer_view_size) > m_attrib_ring_info.size() ? m_attrib_ring_info.size() - volatile_range_base : m_texbuffer_view_size;
			m_volatile_attribute_storage = std::make_unique<vk::buffer_view>(*m_device, m_attrib_ring_info.heap->value, VK_FORMAT_R8_UINT, volatile_range_base, view_size);
			volatile_range_base = 0;
			g_vd1_view_remakes++; // vanillad1: X301: views made (the 10-s line)
		}
		else
		{
			g_vd1_views_reused++; // vanillad1: X527.15 SP35: counted on the stock path too
		}
	}

	return{ result.native_primitive_type,                 // Primitive
			result.vertex_draw_count,                     // Vertex count
			vertex_count,                                 // Allocated vertex count
			vertex_base,                                  // First vertex in stream
			index_base,                                   // Index of vertex at data location 0
			result.vertex_index_offset,                   // Index offset
			persistent_range_base, volatile_range_base,   // Binding range
			result.index_info };                          // Index buffer info
}
