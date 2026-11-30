#include "stdafx.h"
#include "Emu/vd1_live.h"
#include "Emu/Cell/timers.hpp" // vanillad1: X301: get_system_time for the 10-s lines
#include "VKGSRender.h"
#include "../Common/BufferUtils.h"
#include "../rsx_methods.h"
#include "vkutils/buffer_object.h"
#include "util/asm.hpp" // vanillad1: X527.15 SP22: utils::get_tsc, get_tsc_freq
#include "Emu/system_config.h" // vanillad1: X527.15 SP23: g_cfg.video.multithreaded_rsx (the check mode)

#include <span>
#include <map> // vanillad1: X527.15 SP24: the slot free list
#include <bit> // vanillad1: X301 p24: std::rotl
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
		const u32 vd1_sp23 = vd1::live(vd1::lf::SP23);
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
			std::tie(min_index, max_index, index_count) = write_index_array_data_to_buffer(
				dst,
				command.raw_index_buffer, index_type,
				rsx::method_registers.current_draw_clause.primitive,
				rsx::method_registers.restart_index_enabled(),
				rsx::method_registers.restart_index(),
				[](auto prim) { return !vk::is_primitive_native(prim); });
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

			m_index_buffer_ring_info.unmap();

			if (vd1_cacheable) // vanillad1: index cache (X302)
			{
				g_vd1_index_cache[vd1_key] = { vd1_src.data(), vd1_src.size(), upload_size, vd1_restart_index, vd1_key_bits, vd1_first8, vd1_last8,
					offset_in_index_buffer, min_index, max_index, index_count, vd1_hash, g_vd1_idx_total, g_vd1_idx_frame };
			}

			std::optional<std::tuple<VkDeviceSize, VkIndexType>> index_info =
				std::make_tuple(offset_in_index_buffer, vk::get_index_type(index_type));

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

// vanillad1: X527.15 SP24 (live): exact reuse of an unchanged vertex block's uploaded bytes across draws and frames
// (re/notes/X527.15/vertex_reuse.md). An entry: the exact (guest address, size) list write_vertex_data_to_memory copies for a
// draw's persistent blocks, its bytes in a slot of our own 64 MiB buffer (filled by the same call), and the generation of each
// 64 KiB chunk it spans. A chunk is a texture-cache section of context vd1_vertex, read-only, owned by the cache's protection
// manager (texture_cache.h vd1_vx_arm): any write it learns of makes the section dirty. The entry holds while every chunk is
// clean at its generation. 1 = the draw binds the slot (no ring copy); 2 = the stock copy runs and every would-be reuse is
// compared with the guest bytes now. RSX thread only (the slot free list also takes the GPU-done callbacks: locked).
namespace
{
	// The watch size: VANILLAD1_VXREUSE_CHUNK_KB=16 / 32 / 64 (read once at boot; 64 by default). Smaller chunks share fewer
	// static blocks with written ones, at more sections and more chunks an entry spans (at most 32).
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
	constexpr u32 vd1_vx_max_entry_chunks = 32;
	constexpr usz vd1_vx_max_entries = 65536;

	struct vd1_vx_chunk_t
	{
		vk::cached_texture_section* sec = nullptr;
		u32 gen = 0;
		u32 armed_frame = umax;
		u32 window_start = 0; // the storm rule: re-arms in a 64-frame window
		u32 rearms = 0;
		u32 hot_level = 0;    // each time it goes hot it stays out twice as long (600 frames up to 9,600)
		u32 hot_until = 0;
	};

	struct vd1_vx_entry_t
	{
		u32 n = 0, total = 0, slot = umax, last_frame = 0, nchunks = 0;
		u32 src[4]{}, size[4]{};
		u32 chunk[vd1_vx_max_entry_chunks]{}, gen[vd1_vx_max_entry_chunks]{};
	};

	struct vd1_vxr_stats_t
	{
		u64 eligible = 0, hits = 0, hit_bytes = 0, misses_new = 0, misses_changed = 0, misses_unarmable = 0, misses_slot = 0;
		u64 uncacheable = 0, armed = 0, rearmed = 0, hot = 0, conflicts = 0, compared = 0, different = 0;
		u32 logged = 0;
	};

	rsx::unordered_map<u32, vd1_vx_chunk_t> g_vd1_vx_chunks;
	rsx::unordered_map<u64, vd1_vx_entry_t> g_vd1_vx_entries;
	vd1_vxr_stats_t g_vd1_vxr{};
	std::unique_ptr<vk::buffer> g_vd1_vx_buf;
	std::unique_ptr<vk::buffer_view> g_vd1_vx_view;
	u8* g_vd1_vx_map = nullptr;
	u32 g_vd1_vx_buf_size = 0;
	u64 g_vd1_vx_used = 0;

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
		const auto& memory_map = dev.get_memory_mapping();
		g_vd1_vx_buf = std::make_unique<vk::buffer>(dev, g_vd1_vx_buf_size, memory_map.host_visible_coherent, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
			VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, 0, VMM_ALLOCATION_POOL_SYSTEM);
		g_vd1_vx_map = static_cast<u8*>(g_vd1_vx_buf->map(0, g_vd1_vx_buf_size)); // mapped for the buffer's life
		g_vd1_vx_view = std::make_unique<vk::buffer_view>(dev, g_vd1_vx_buf->value, VK_FORMAT_R8_UINT, 0, g_vd1_vx_buf_size);
		g_vd1_vx_free.clear();
		g_vd1_vx_free.emplace(0u, g_vd1_vx_buf_size);
		g_vd1_vx_used = 0;
		rsx_log.notice("vanillad1: vxreuse: a %u MiB slot buffer for unchanged vertex blocks (SP24)", g_vd1_vx_buf_size >> 20);
		return true;
	}

	// The entry's chunks clean at its generations (one reader lock on the cache)
	bool vd1_vx_valid(vk::texture_cache& tc, const vd1_vx_entry_t& e)
	{
		bool ok = true;
		tc.vd1_vx_locked([&]()
		{
			for (u32 i = 0; ok && i < e.nchunks; i++)
			{
				const auto found = g_vd1_vx_chunks.find(e.chunk[i]);
				ok = found != g_vd1_vx_chunks.end() && found->second.gen == e.gen[i] &&
					vk::texture_cache::vd1_vx_clean(found->second.sec, e.chunk[i], vd1_vx_chunk_size);
			}
		});
		return ok;
	}

	// A chunk armed and clean for this frame's new entry; false: hot, armed already this frame and written since, or refused
	bool vd1_vx_ready_chunk(vk::texture_cache& tc, u32 base, u32 frame)
	{
		auto& c = g_vd1_vx_chunks[base];
		if (frame < c.hot_until) return false;

		bool clean = false;
		if (c.sec)
		{
			tc.vd1_vx_locked([&]() { clean = vk::texture_cache::vd1_vx_clean(c.sec, base, vd1_vx_chunk_size); });
		}
		if (clean) return true;
		if (c.armed_frame == frame) return false; // once a frame

		// the storm guard (live build 4baa746f: ~30 chunks re-armed 2,285 times per 10 s and only 9 went hot under "three in a row
		// within two frames"): found written 4 times within 64 frames: hot, for 600 frames the first time and twice as long each
		// time after (up to 9,600), so a chunk written every few frames stays out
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

		if (g_vd1_vx_chunks.size() > 16384) return false; // 1 GiB of 64 KiB watches, 256 MiB of 16 KiB ones
		u32 conflicts = 0;
		auto* sec = tc.vd1_vx_arm(base, vd1_vx_chunk_size, conflicts);
		g_vd1_vxr.conflicts += conflicts;
		if (!sec) return false;

		(c.armed_frame == umax ? g_vd1_vxr.armed : g_vd1_vxr.rearmed)++;
		c.sec = sec;
		c.gen++;
		c.armed_frame = frame;
		return true;
	}

	void vd1_vx_drop(u64 key, vd1_vx_entry_t& e)
	{
		if (e.slot != umax) vd1_vx_free_later(e.slot, e.total);
		g_vd1_vx_entries.erase(key);
	}

	// Entries not drawn for more than max_age frames go, their slots after the GPU (live build 4baa746f: entries were dropped
	// only when looked up again, so blocks whose address moves every frame filled the 32,768 cap with dead entries on a static
	// scene: "no slot" 329,667 and "new" 363,217 per 10 s with 40 of 64 MiB used). Every 32 frames (age 32), and at once when
	// the entries or the slots run out (age 2).
	u64 g_vd1_vx_swept = 0;
	void vd1_vx_sweep(u32 frame, u32 max_age)
	{
		for (auto it = g_vd1_vx_entries.begin(); it != g_vd1_vx_entries.end();)
		{
			if (frame - it->second.last_frame > max_age)
			{
				if (it->second.slot != umax) vd1_vx_free_later(it->second.slot, it->second.total);
				it = g_vd1_vx_entries.erase(it);
				g_vd1_vx_swept++;
			}
			else
			{
				++it;
			}
		}
	}

	// The draw: the slot to bind (=1), or umax for the stock copy (=2 always, after its compare)
	u32 vd1_vx_draw(u32 mode, vk::texture_cache& tc, const rsx::draw_command_processor& dp, const vk::render_device& dev, u64 max_view,
		const rsx::vertex_input_layout& layout, u32 vertex_base, u32 vertex_count, u32 required)
	{
		const usz nb = layout.interleaved_blocks.size();
		if (!nb || nb > 4 || !vd1_vx_init(dev, max_view)) return umax;

		vd1_vx_entry_t want{};
		want.n = static_cast<u32>(nb);
		u64 key = u64{nb} * 0x9E3779B97F4A7C15ull;
		for (usz b = 0; b < nb; b++)
		{
			auto* block = layout.interleaved_blocks[b]; // the same (caching) range helper the copy calls
			const auto range = block->calculate_required_range(vertex_base, vertex_count);
			want.size[b] = range.second * block->attribute_stride;
			want.src[b] = block->real_offset_address + range.first * block->attribute_stride;
			want.total += want.size[b];
			key = (key ^ want.src[b] ^ (u64{want.size[b]} << 32)) * 0x9E3779B97F4A7C15ull;
		}

		g_vd1_vxr.eligible++;
		if (want.total != required || !want.total)
		{
			g_vd1_vxr.uncacheable++;
			return umax;
		}

		const u32 frame = g_vd1_frame;
		if (auto found = g_vd1_vx_entries.find(key); found != g_vd1_vx_entries.end())
		{
			auto& e = found->second;
			const bool same = e.n == want.n && std::memcmp(e.src, want.src, sizeof(want.src)) == 0 && std::memcmp(e.size, want.size, sizeof(want.size)) == 0;
			if (same && vd1_vx_valid(tc, e))
			{
				e.last_frame = frame;
				if (mode == 1)
				{
					g_vd1_vxr.hits++;
					g_vd1_vxr.hit_bytes += e.total;
					return e.slot;
				}

				// =2: what the reuse would have drawn, against the guest bytes the stock copy reads now
				if (!g_cfg.video.multithreaded_rsx)
				{
					g_vd1_vxr.compared++;
					u32 off = 0;
					for (u32 b = 0; b < e.n; b++)
					{
						if (std::memcmp(g_vd1_vx_map + e.slot + off, vm::_ptr<u8>(e.src[b]), e.size[b]) != 0)
						{
							g_vd1_vxr.different++;
							if (g_vd1_vxr.logged++ < 8)
							{
								rsx_log.error("vanillad1: vxreuse check: block 0x%x+0x%x (%s memory) changed while its chunks stayed armed: a write the "
									"faults did not see", e.src[b], e.size[b], (e.src[b] >> 28) == 0xc ? "RSX local" : "main");
							}
							vd1_vx_drop(key, e);
							return umax;
						}
						off += e.size[b];
					}
				}
				return umax;
			}

			g_vd1_vxr.misses_changed++;
			vd1_vx_drop(key, e);
		}

		// A new entry: its chunks armed first (a write after this is seen), then the slot filled by the stock copy routine
		u32 chunks[vd1_vx_max_entry_chunks];
		u32 nc = 0;
		for (u32 b = 0; b < want.n; b++)
		{
			if (!want.size[b]) continue;
			const u64 first = want.src[b] & ~u64{vd1_vx_chunk_size - 1};
			const u64 last = (u64{want.src[b]} + want.size[b] - 1) & ~u64{vd1_vx_chunk_size - 1};
			if (last >= 0x1'0000'0000ull)
			{
				g_vd1_vxr.uncacheable++;
				return umax;
			}
			for (u64 c64 = first; c64 <= last; c64 += vd1_vx_chunk_size)
			{
				const u32 c = static_cast<u32>(c64);
				if (std::find(chunks, chunks + nc, c) != chunks + nc) continue;
				if (nc == vd1_vx_max_entry_chunks)
				{
					g_vd1_vxr.uncacheable++;
					return umax;
				}
				chunks[nc++] = c;
			}
		}

		for (u32 i = 0; i < nc; i++)
		{
			if (!vd1_vx_ready_chunk(tc, chunks[i], frame))
			{
				g_vd1_vxr.misses_unarmable++;
				return umax;
			}
		}

		if (g_vd1_vx_entries.size() >= vd1_vx_max_entries)
		{
			vd1_vx_sweep(frame, 2);
			if (g_vd1_vx_entries.size() >= vd1_vx_max_entries)
			{
				g_vd1_vxr.misses_slot++;
				return umax;
			}
		}

		const u32 aligned = (want.total + 255) & ~255u;
		u32 slot = vd1_vx_alloc(aligned);
		if (slot == umax)
		{
			// full: entries not drawn for two frames go (their slots come back once the GPU is done with them)
			vd1_vx_sweep(frame, 2);
			g_vd1_vxr.misses_slot++;
			return umax;
		}
		g_vd1_vxr.misses_new++; // counted when an entry is made (hot, unarmable and no-slot misses have their own counts)

		want.slot = slot;
		want.total = aligned;
		want.last_frame = frame;
		want.nchunks = nc;
		for (u32 i = 0; i < nc; i++)
		{
			want.chunk[i] = chunks[i];
			want.gen[i] = g_vd1_vx_chunks[chunks[i]].gen;
		}

		dp.write_vertex_data_to_memory(layout, vertex_base, vertex_count, g_vd1_vx_map + slot, nullptr);
		g_vd1_vx_entries[key] = want;
		return mode == 1 ? slot : umax;
	}
}

// vanillad1: X527.15 SP24: the renderer's teardown (before the device goes)
void vd1_vx_shutdown()
{
	g_vd1_vx_entries.clear();
	g_vd1_vx_chunks.clear();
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
	if (vd1::live(vd1::lf::SP24) && !(g_vd1_frame & 31))
	{
		vd1_vx_sweep(g_vd1_frame, 32); // vanillad1: X527.15 SP24: entries not drawn for 32 frames go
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
			rsx_log.notice("vanillad1: attrib views 10s: made=%u frames=%u; emulated index lists: EIDX=%u made=%u reused=%u",
				g_vd1_view_remakes, s_frames, vd1::live(vd1::lf::EIDX), g_vd1_emu_index_made, g_vd1_emu_index_hits);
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
			if (const u32 vd1_vx_mode = vd1::live(vd1::lf::SP24))
			{
				const auto& r = g_vd1_vxr;
				auto& by = rsx::g_vd1_vx_dirty_by;
				u32 tracked = 0, hot_now = 0;
				for (const auto& [base, c] : g_vd1_vx_chunks)
				{
					if (c.sec) tracked++;
					if (g_vd1_frame < c.hot_until) hot_now++;
				}
				rsx_log.notice("vanillad1: vxreuse 10s: SP24=%u frames %u; draws eligible %llu, reuse hits %llu (%.1f MiB not copied), misses: new %llu, "
					"chunk changed %llu, hot or unarmable %llu, no slot %llu, uncacheable %llu; chunks armed %llu, re-armed %llu, made hot %llu, "
					"refused %llu, tracked %u; entries %u, slot MiB used %.1f of %u; watches dirtied by: write fault %u, read with write-back %u, "
					"surface over it %u, unmap %u, other %u, direct %u; =2 compared %llu, different %llu; entries swept (not drawn for 32 frames) %llu, "
					"chunks hot now %u",
					vd1_vx_mode, s_frames, r.eligible, r.hits, r.hit_bytes / 1048576., r.misses_new, r.misses_changed, r.misses_unarmable, r.misses_slot,
					r.uncacheable, r.armed, r.rearmed, r.hot, r.conflicts, tracked, ::size32(g_vd1_vx_entries), g_vd1_vx_used / 1048576.,
					g_vd1_vx_buf_size >> 20, by[1].load(), by[2].load(), by[3].load(), by[4].load(), by[5].load(), by[0].load(), r.compared, r.different,
					g_vd1_vx_swept, hot_now);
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

	draw_command_visitor visitor(m_index_buffer_ring_info, m_vertex_layout);
	auto result = std::visit(visitor, m_draw_processor.get_draw_command(rsx::method_registers));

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
		m_draw_processor.write_vertex_data_to_memory(m_vertex_layout, vertex_base, vertex_count, block_mapping, static_cast<char*>(block_mapping) + volatile_offset_in_block);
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
		}

		if (m_volatile_attribute_storage &&
			m_volatile_attribute_storage->info.buffer != m_attrib_ring_info.heap->value)
		{
			vk::get_resource_manager()->dispose(m_volatile_attribute_storage);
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

	if (persistent_range_base != umax && !m_vd1_vx_bind) // vanillad1: X527.15 SP24: the slot's own view is bound instead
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
	}

	if (volatile_range_base != umax)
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
