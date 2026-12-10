#include "stdafx.h"
#include "VKResourceManager.h"
#include "VKDMA.h"
#include "vkutils/device.h"

#include "Emu/Memory/vm.h"
#include "Emu/RSX/RSXThread.h"
#include "Utilities/mutex.h"

#include "util/asm.hpp"
#include "Emu/vd1_live.h"
#include <unordered_map>
#include <cstdlib>

namespace vk
{
	static constexpr usz s_dma_block_length = 0x00010000;
	static constexpr u32 s_dma_block_mask   = 0xFFFF0000;

	std::unordered_map<u32, std::unique_ptr<dma_block>> g_dma_pool;
	shared_mutex g_dma_mutex;

	// Validation
	atomic_t<u64> s_allocated_dma_pool_size{ 0 };

	dma_block::~dma_block()
	{
		// Use safe free (uses gc to clean up)
		free();
	}

	void* dma_block::map_range(const utils::address_range32& range)
	{
		if (inheritance_info.parent)
		{
			return inheritance_info.parent->map_range(range);
		}

		if (memory_mapping == nullptr)
		{
			memory_mapping = static_cast<u8*>(allocated_memory->map(0, VK_WHOLE_SIZE));
			ensure(memory_mapping);
		}

		ensure(range.start >= base_address);
		u32 start = range.start;
		start -= base_address;
		return memory_mapping + start;
	}

	void dma_block::unmap()
	{
		if (inheritance_info.parent)
		{
			inheritance_info.parent->unmap();
		}
		else
		{
			allocated_memory->unmap();
			memory_mapping = nullptr;
		}
	}

	void dma_block::allocate(const render_device& dev, usz size)
	{
		// Acquired blocks are always to be assumed dirty. It is not possible to synchronize host access and inline
		// buffer copies without causing weird issues. Overlapped incomplete data ends up overwriting host-uploaded data.
		free();

		allocated_memory = std::make_unique<vk::buffer>(dev, size,
			dev.get_memory_mapping().host_visible_coherent, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
			VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0,
			VMM_ALLOCATION_POOL_UNDEFINED);

		// Initialize memory contents. This isn't something that happens often.
		// Pre-loading the contents helps to avoid leakage when mixed types of allocations are in use (NVIDIA)
		// TODO: Fix memory lost when old object goes out of use with in-flight data.
		auto dst = static_cast<u8*>(allocated_memory->map(0, size));
		auto src = vm::get_super_ptr<u8>(base_address);

		if (rsx::get_location(base_address) == CELL_GCM_LOCATION_LOCAL ||
			vm::check_addr(base_address, 0, static_cast<u32>(size))) [[ likely ]]
		{
			// Linear virtual memory space. Copy all at once.
			std::memcpy(dst, src, size);
		}
		else
		{
			// Some games will have address holes in the range and page in data using faults.
			// Copy page by page. Slow, but we only really have to do this a handful of times.
			// Note that base_address is 16k aligned.
			for (u32 address = base_address; address < (base_address + size); address += 4096, src += 4096, dst += 4096)
			{
				if (vm::check_addr(address, 0))
				{
					std::memcpy(dst, src, 4096);
				}
			}
		}

		allocated_memory->unmap();

		s_allocated_dma_pool_size += allocated_memory->size();
	}

	void dma_block::free()
	{
		if (allocated_memory)
		{
			// Do some accounting before the allocation info is no more
			s_allocated_dma_pool_size -= allocated_memory->size();

			// If you have both a memory allocation AND a parent block at the same time, you're in trouble
			ensure(head() == this);

			if (memory_mapping)
			{
				// vma allocator does not allow us to destroy mapped memory on windows
				unmap();
				ensure(!memory_mapping);
			}

			// Move allocation to gc
			auto gc = vk::get_resource_manager();
			gc->dispose(allocated_memory);
		}
	}

	void dma_block::init(const render_device& dev, u32 addr, usz size)
	{
		ensure((size > 0) && !((size | addr) & ~s_dma_block_mask));
		base_address = addr;

		allocate(dev, size);
		ensure(!inheritance_info.parent);
	}

	void dma_block::init(dma_block* parent, u32 addr, usz size)
	{
		ensure((size > 0) && !((size | addr) & ~s_dma_block_mask));

		base_address = addr;
		inheritance_info.parent = parent;
		inheritance_info.block_offset = (addr - parent->base_address);
	}

	void dma_block::flush(const utils::address_range32& range)
	{
		if (inheritance_info.parent)
		{
			// Parent may be a different type of block
			inheritance_info.parent->flush(range);
			return;
		}

		auto src = map_range(range);
		auto dst = vm::get_super_ptr(range.start);
		std::memcpy(dst, src, range.length());

		// NOTE: Do not unmap. This can be extremely slow on some platforms.
	}

	// vanillad1 (X550 R2): what the staged loads copy. Order 009's profile (the Deck, the ship fight) has libc's copy at
	// 9.9 % of the graphics thread, about 2.8 ms a frame, and the one caller perf could name is sync_dma_impl<true>: a
	// load = a memcpy of guest memory into a staged block's buffer before the card reads it (a passthrough block copies
	// nothing). Counted always (a few adds beside a copy of kilobytes to megabytes); printed every 10 s with live SP62=1:
	// "dma load 10s": the loads, the MiB, and the eight ranges with the most bytes.
	namespace vd1_dma_load
	{
		struct row_t { u32 start = 0, len = 0; u64 bytes = 0, n = 0; };

		std::mutex g_lock;
		row_t g_rows[8];
		u64 g_bytes = 0, g_n = 0, g_other_bytes = 0, g_last_us = 0;
		u64 g_us = 0, g_nt_n = 0, g_nt_bytes = 0, g_nt_us = 0, g_nt_diff = 0; // SP94 (DMANT); g_nt_diff is a running total

		// vanillad1 (X550 R2) DMANT (live SP94: 1 use, 2 check). The two hand-off buffers (0x445a3a80, 0x44813a80; staged
		// because VANILLAD1_PT_DENY keeps passthrough off them) are loaded whole once a frame each: 2.5 MB each, 290 MB a
		// second on the PC at 60 frames a second (k8's "dma load 10s"), the Deck's 2.8 ms a frame in libc's copy. memcpy
		// reads each destination line before it writes it and leaves both buffers' 5 MB in the caches (the Deck's L3 is
		// 4 MB for all eight threads; glibc streams only above about three quarters of the cache size). Here a load of
		// 256 KiB or more is copied with streaming stores: the destination is not read and not cached, and the source is
		// fetched with the non-temporal hint. The same bytes land at the same moment, so nothing the card reads changes.
		// 2 = check: the destination is compared with the source after the copy; a difference is counted and the range
		// copied again with memcpy (a writer to the source in between shows here too).
		void nt_copy(u8* dst, const u8* src, usz len)
		{
#if defined(ARCH_X64)
			if (const usz head = (64 - (reinterpret_cast<uptr>(dst) & 63)) & 63; head && head <= len)
			{
				std::memcpy(dst, src, head);
				dst += head;
				src += head;
				len -= head;
			}

			for (; len >= 64; dst += 64, src += 64, len -= 64)
			{
				_mm_prefetch(reinterpret_cast<const char*>(src) + 512, _MM_HINT_NTA);
				const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
				const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16));
				const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 32));
				const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 48));
				_mm_stream_si128(reinterpret_cast<__m128i*>(dst), a);
				_mm_stream_si128(reinterpret_cast<__m128i*>(dst + 16), b);
				_mm_stream_si128(reinterpret_cast<__m128i*>(dst + 32), c);
				_mm_stream_si128(reinterpret_cast<__m128i*>(dst + 48), d);
			}

			_mm_sfence();
#endif
			if (len)
			{
				std::memcpy(dst, src, len);
			}
		}

		// The load's copy, timed. Returns nothing: note() books the range afterwards.
		void copy(u8* dst, const u8* src, u32 len)
		{
			const u32 mode = len >= 0x40000 ? vd1::live(vd1::lf::SP94) : 0u;
			const u64 t0 = get_system_time();

			if (!mode)
			{
				std::memcpy(dst, src, len);
			}
			else
			{
				nt_copy(dst, src, len);
			}

			const u64 dt = get_system_time() - t0;
			bool diff = false;

			if (mode == 2 && std::memcmp(dst, src, len) != 0)
			{
				diff = true;
				std::memcpy(dst, src, len);
			}

			std::lock_guard lock(g_lock);
			g_us += dt;
			if (mode)
			{
				g_nt_n++;
				g_nt_bytes += len;
				g_nt_us += dt;
				g_nt_diff += diff;
			}
		}

		void note(u32 start, u32 len)
		{
			std::lock_guard lock(g_lock);
			g_bytes += len;
			g_n++;

			row_t* slot = nullptr;
			for (auto& r : g_rows)
			{
				if (r.n && r.start == start)
				{
					slot = &r;
					break;
				}
				if (!r.n && !slot)
				{
					slot = &r;
				}
			}

			if (slot)
			{
				slot->start = start;
				slot->len = std::max(slot->len, len);
				slot->bytes += len;
				slot->n++;
			}
			else
			{
				g_other_bytes += len;
			}

			const u64 now = get_system_time();
			if (now - g_last_us < 10'000'000)
			{
				return;
			}

			if (g_last_us && vd1::live(vd1::lf::SP62) == 1)
			{
				std::sort(std::begin(g_rows), std::end(g_rows), [](const row_t& a, const row_t& b) { return a.bytes > b.bytes; });
				std::string rows;
				for (const auto& r : g_rows)
				{
					if (r.n) fmt::append(rows, " 0x%08x %.1f MiB (%llu loads, up to 0x%x bytes)", r.start, r.bytes / 1048576., r.n, r.len);
				}
				rsx_log.notice("vanillad1: dma load 10s: %llu loads copied %.1f MiB of guest memory into staged blocks in %.1f ms; by start address:%s; "
					"other addresses %.1f MiB; SP94=%u: streamed %llu loads, %.1f MiB in %.1f ms, check differ %llu (a running total)",
					g_n, g_bytes / 1048576., g_us / 1000., rows, g_other_bytes / 1048576.,
					vd1::live(vd1::lf::SP94), g_nt_n, g_nt_bytes / 1048576., g_nt_us / 1000., g_nt_diff);
			}

			for (auto& r : g_rows)
			{
				r = {};
			}
			g_bytes = g_n = g_other_bytes = 0;
			g_us = g_nt_n = g_nt_bytes = g_nt_us = 0;
			g_last_us = now;
		}
	}

	void dma_block::load(const utils::address_range32& range)
	{
		if (inheritance_info.parent)
		{
			// Parent may be a different type of block
			inheritance_info.parent->load(range);
			return;
		}

		auto src = vm::get_super_ptr(range.start);
		auto dst = map_range(range);
		vd1_dma_load::copy(static_cast<u8*>(dst), static_cast<const u8*>(src), range.length()); // vanillad1 (X550 R2): memcpy, or SP94's streamed copy
		vd1_dma_load::note(range.start, range.length()); // vanillad1 (X550 R2)

		// NOTE: Do not unmap. This can be extremely slow on some platforms.
	}

	dma_mapping_handle dma_block::get(const utils::address_range32& range)
	{
		if (inheritance_info.parent)
		{
			return inheritance_info.parent->get(range);
		}

		ensure(range.start >= base_address);
		ensure(range.end <= end());

		// mark_dirty(range);
		return { (range.start - base_address), allocated_memory.get() };
	}

	dma_block* dma_block::head()
	{
		if (!inheritance_info.parent)
			return this;

		return inheritance_info.parent->head();
	}

	const dma_block* dma_block::head() const
	{
		if (!inheritance_info.parent)
			return this;

		return inheritance_info.parent->head();
	}

	void dma_block::set_parent(dma_block* parent)
	{
		ensure(parent);
		ensure(parent->base_address < base_address);
		if (inheritance_info.parent == parent)
		{
			// Nothing to do
			return;
		}

		if (allocated_memory)
		{
			// Acquired blocks are always to be assumed dirty. It is not possible to synchronize host access and inline
			// buffer copies without causing weird issues. Overlapped incomplete data ends up overwriting host-uploaded data.
			free();
		}

		inheritance_info.parent = parent;
		inheritance_info.block_offset = (base_address - parent->base_address);
	}

	void dma_block::extend(const render_device& dev, usz new_size)
	{
		ensure(allocated_memory);
		if (new_size <= allocated_memory->size())
			return;

		allocate(dev, new_size);
	}

	u32 dma_block::start() const
	{
		return base_address;
	}

	u32 dma_block::end() const
	{
		auto source = head();
		return (source->base_address + source->allocated_memory->size() - 1);
	}

	u32 dma_block::size() const
	{
		return (allocated_memory) ? allocated_memory->size() : 0;
	}

	void dma_block_EXT::allocate(const render_device& dev, usz size)
	{
		// Acquired blocks are always to be assumed dirty. It is not possible to synchronize host access and inline
		// buffer copies without causing weird issues. Overlapped incomplete data ends up overwriting host-uploaded data.
		free();

		allocated_memory = std::make_unique<vk::buffer>(dev,
			VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			vm::get_super_ptr<void>(base_address),
			size);

		s_allocated_dma_pool_size += allocated_memory->size();
	}

	void* dma_block_EXT::map_range(const utils::address_range32& range)
	{
		return vm::get_super_ptr<void>(range.start);
	}

	void dma_block_EXT::unmap()
	{
		// NOP
	}

	void dma_block_EXT::flush(const utils::address_range32&)
	{
		// NOP
	}

	void dma_block_EXT::load(const utils::address_range32&)
	{
		// NOP
	}

	bool test_host_pointer([[maybe_unused]] u32 base_address, [[maybe_unused]] usz length)
	{
#ifdef _WIN32
		MEMORY_BASIC_INFORMATION mem_info;
		if (!::VirtualQuery(vm::get_super_ptr<const void>(base_address), &mem_info, sizeof(mem_info)))
		{
			rsx_log.error("VirtualQuery failed! LastError=%s", fmt::win_error{GetLastError(), nullptr});
			return false;
		}

		return (mem_info.RegionSize >= length);
#else
		return true; // *nix behavior is unknown with NVIDIA drivers
#endif
	}

	// vanillad1: passthrough labels only (L20.2.1). With VANILLAD1_PT_LABELS_ONLY=1 only the blocks
	// a host GPU label is written to become passthrough (dma_block_EXT); everything else is staged.
	static thread_local bool s_dma_label_hint = false;

	void set_dma_label_hint(bool label)
	{
		s_dma_label_hint = label;
	}

	void create_dma_block(std::unique_ptr<dma_block>& block, u32 base_address, usz expected_length)
	{
		static const bool s_pt_labels_only = []()
		{
			const char* env = std::getenv("VANILLAD1_PT_LABELS_ONLY");
			const bool on = env && *env == '1';
			if (on) rsx_log.notice("vanillad1: passthrough DMA only for host labels (VANILLAD1_PT_LABELS_ONLY=1)");
			return on;
		}();

		// vanillad1: passthrough deny range (L20.2.1): VANILLAD1_PT_DENY=<start>-<end> (hex) stages the
		// blocks overlapping the range; passthrough stays on everywhere else
		// vanillad1: X515.11 p30: several ranges, comma separated (the first as before)
		static const std::vector<std::pair<u32, u32>> s_pt_deny = []() -> std::vector<std::pair<u32, u32>>
		{
			std::vector<std::pair<u32, u32>> out;
			const char* env = std::getenv("VANILLAD1_PT_DENY");
			while (env && *env)
			{
				char* rest = nullptr;
				const u32 lo = static_cast<u32>(std::strtoul(env, &rest, 16));
				char* rest2 = rest;
				const u32 hi = (rest && *rest == '-') ? static_cast<u32>(std::strtoul(rest + 1, &rest2, 16)) : 0;
				if (hi > lo)
				{
					rsx_log.notice("vanillad1: no passthrough DMA for 0x%x-0x%x (VANILLAD1_PT_DENY)", lo, hi);
					out.emplace_back(lo, hi);
				}
				env = (rest2 && *rest2 == ',') ? rest2 + 1 : nullptr;
			}
			return out;
		}();

		bool allow_host_buffers = false;
		if (rsx::get_current_renderer()->get_backend_config().supports_passthrough_dma)
		{
			allow_host_buffers =
#if defined(_WIN32)
				(vk::get_driver_vendor() == driver_vendor::NVIDIA) ?
					test_host_pointer(base_address, expected_length) :
#endif
				true;

			if (s_pt_labels_only && !s_dma_label_hint)
			{
				allow_host_buffers = false;
			}

			if (allow_host_buffers && !s_dma_label_hint)
			{
				for (const auto& vd1_r : s_pt_deny)
				{
					if (base_address < vd1_r.second && u64{base_address} + expected_length > vd1_r.first)
					{
						allow_host_buffers = false;
						rsx_log.notice("vanillad1: staged DMA block 0x%x-0x%x (VANILLAD1_PT_DENY)", base_address, base_address + expected_length - 1);
						break;
					}
				}
			}

			if (!allow_host_buffers)
			{
				rsx_log.trace("Requested DMA passthrough for block 0x%x->0x%x but this was not possible.",
					base_address, base_address + expected_length - 1);
			}
		}

		if (allow_host_buffers)
		{
			block.reset(new dma_block_EXT());
		}
		else
		{
			block.reset(new dma_block());
		}

		block->init(*g_render_device, base_address, expected_length);
	}

	dma_mapping_handle map_dma(u32 local_address, u32 length)
	{
		// Not much contention expected here, avoid searching twice
		std::lock_guard lock(g_dma_mutex);

		const auto map_range = utils::address_range32::start_length(local_address, length);
		auto first_block = (local_address & s_dma_block_mask);

		if (auto found = g_dma_pool.find(first_block); found != g_dma_pool.end())
		{
			if (found->second->end() >= map_range.end)
			{
				return found->second->get(map_range);
			}
		}

		auto last_block = (map_range.end & s_dma_block_mask);
		if (first_block == last_block) [[likely]]
		{
			auto &block_info = g_dma_pool[first_block];
			ensure(!block_info);

			create_dma_block(block_info, first_block, s_dma_block_length);
			return block_info->get(map_range);
		}

		// Scan range for overlapping sections and update 'chains' accordingly
		for (auto block = first_block; block <= last_block; block += s_dma_block_length)
		{
			if (auto& entry = g_dma_pool[block])
			{
				first_block = std::min(first_block, entry->head()->start() & s_dma_block_mask);
				last_block = std::max(last_block, entry->end() & s_dma_block_mask);
			}
		}

		std::vector<std::unique_ptr<dma_block>> stale_references;
		dma_block* block_head = nullptr;

		for (auto block = first_block; block <= last_block; block += s_dma_block_length)
		{
			auto& entry = g_dma_pool[block];

			if (block == first_block)
			{
				if (entry)
				{
					// Then the references to this object do not go to the end of the list as will be done with this new allocation.
					// A dumb release is therefore safe...
					ensure(entry->end() < map_range.end);
					stale_references.push_back(std::move(entry));
				}

				auto required_size = (last_block - first_block + s_dma_block_length);
				create_dma_block(entry, block, required_size);
				block_head = entry->head();
			}
			else if (entry)
			{
				ensure((entry->end() & s_dma_block_mask) <= last_block);
				entry->set_parent(block_head);
			}
			else
			{
				entry.reset(new dma_block());
				entry->init(block_head, block, s_dma_block_length);
			}
		}

		// Check that all the math adds up...
		stale_references.clear();
		ensure(s_allocated_dma_pool_size == g_dma_pool.size() * s_dma_block_length);

		ensure(block_head);
		return block_head->get(map_range);
	}

	void unmap_dma(u32 local_address, u32 length)
	{
		std::lock_guard lock(g_dma_mutex);

		const u32 start = (local_address & s_dma_block_mask);
		const u32 end = utils::align(local_address + length, static_cast<u32>(s_dma_block_length));

		for (u32 block = start; block < end;)
		{
			if (auto found = g_dma_pool.find(block); found != g_dma_pool.end())
			{
				auto head = found->second->head();
				if (dynamic_cast<dma_block_EXT*>(head))
				{
					// Passthrough block. Must unmap from GPU
					const u32 start_block = head->start();
					const u32 last_block = head->start() + head->size();

					for (u32 block_ = start_block; block_ < last_block; block_ += s_dma_block_length)
					{
						g_dma_pool.erase(block_);
					}

					block = last_block;
					continue;
				}
			}

			block += s_dma_block_length;
		}

		ensure(s_allocated_dma_pool_size == g_dma_pool.size() * s_dma_block_length);
	}

	template<bool load>
	void sync_dma_impl(u32 local_address, u32 length)
	{
		reader_lock lock(g_dma_mutex);

		const auto limit = local_address + length - 1;
		while (length)
		{
			u32 block = (local_address & s_dma_block_mask);
			if (auto found = g_dma_pool.find(block); found != g_dma_pool.end())
			{
				const auto sync_end = std::min(limit, found->second->end());
				const auto range = utils::address_range32::start_end(local_address, sync_end);

				if constexpr (load)
				{
					found->second->load(range);
				}
				else
				{
					found->second->flush(range);
				}

				if (sync_end < limit) [[unlikely]]
				{
					// Technically legal but assuming a map->flush usage, this shouldnot happen
					// Optimizations could in theory batch together multiple transfers though
					rsx_log.error("Sink request spans multiple allocated blocks!");
					const auto write_end = (sync_end + 1u);
					const auto written = (write_end - local_address);
					length -= written;
					local_address = write_end;
					continue;
				}

				break;
			}
			else
			{
				rsx_log.error("Sync command on range not mapped!");
				return;
			}
		}
	}

	void load_dma(u32 local_address, u32 length)
	{
		sync_dma_impl<true>(local_address, length);
	}

	void flush_dma(u32 local_address, u32 length)
	{
		sync_dma_impl<false>(local_address, length);
	}

	void clear_dma_resources()
	{
		g_dma_pool.clear();
	}
}
