#pragma once

#include "RSXFragmentProgram.h"
#include "RSXVertexProgram.h"

#include "Utilities/mutex.h"
#include "util/logs.hpp"
#include "util/fnv_hash.hpp"
#include "util/v128.hpp"
#include <util/bless.hpp>
#include "Emu/vd1_live.h"

#include <array>
#include <cstring> // vanillad1: X527.14d PWIDE
#include "util/tsc.hpp" // vanillad1: X527.14p PHASE
#include <memory>  // vanillad1: X527.14d PWIDE

#include <span>
#include <unordered_map>

enum class SHADER_TYPE
{
	SHADER_TYPE_VERTEX,
	SHADER_TYPE_FRAGMENT
};

namespace program_hash_util
{
	struct vertex_program_utils
	{
		struct vertex_program_metadata
		{
			bit_set<rsx::max_vertex_program_instructions> instruction_mask;
			u32 ucode_length;
			u32 referenced_textures_mask;
			u16 referenced_inputs_mask;
			u16 reserved;
		};

		static usz get_vertex_program_ucode_hash(const RSXVertexProgram &program);

		static vertex_program_metadata analyse_vertex_program(const u32* data, u32 entry, RSXVertexProgram& dst_prog);
	};

	struct vertex_program_storage_hash
	{
		usz operator()(const RSXVertexProgram &program) const;
	};

	struct vertex_program_compare
	{
		static bool compare_properties(const RSXVertexProgram& binary1, const RSXVertexProgram& binary2);

		bool operator()(const RSXVertexProgram &binary1, const RSXVertexProgram &binary2) const;
	};

	struct fragment_program_utils
	{
		struct fragment_program_metadata
		{
			u32 program_start_offset;
			u32 program_ucode_length;
			u32 program_constants_buffer_length;
			u16 referenced_textures_mask;
			u16 bx2_texture_reads_mask;

			bool has_pack_instructions;
			bool has_branch_instructions;
			bool is_nop_shader;           // Does this affect Z-pass testing???
			usz ucode_hash;               // vanillad1: fragment hash (X302): get_fragment_program_ucode_hash's value, 0 = not worked out
			bool vd1_long_scan;           // vanillad1: start scan cap (X301.1): vd1_fp_scan_cap NOPs and still no program
		};

		/**
		* returns true if the given source Operand is a constant
		*/

		static bool is_any_src_constant(v128 sourceOperand);

		static usz get_fragment_program_ucode_size(const void* ptr);

		// vanillad1: start scan cap (X301.1). Destiny (BLUS31181) draws with the shader program register at local offset 0,
		// which holds float data, not a program: every 16 bytes read as a NOP with no END bit, so the scan for the
		// program's start ran ~2.4 MB to the first word that looked like an opcode, dozens of times a frame (22 % of
		// the RSX thread in the Riksis fight). A real program has at most a few NOPs of padding in front.
		// vd1_cap_scan: stop there and report the NOP program (start 0, 16 bytes); else only vd1_long_scan is set.
		static constexpr s32 vd1_fp_scan_cap = 1024;
		static fragment_program_metadata analyse_fragment_program(const void* ptr, bool vd1_cap_scan = false);

		static usz get_fragment_program_ucode_hash(const RSXFragmentProgram &program);
	};

	struct fragment_program_storage_hash
	{
		usz operator()(const RSXFragmentProgram &program) const;
	};

	struct fragment_program_compare
	{
		static bool compare_properties(const RSXFragmentProgram& binary1, const RSXFragmentProgram& binary2);

		bool operator()(const RSXFragmentProgram &binary1, const RSXFragmentProgram &binary2) const;
	};
}

namespace rsx
{
	struct program_cache_hint_t
	{
		template <typename T>
		T* get_fragment_program() const
		{
			return utils::bless<T>(m_cached_fragment_program);
		}

		template <typename T>
		T* get_vertex_program() const
		{
			return utils::bless<T>(m_cached_vertex_program);
		}

		bool has_vertex_program() const
		{
			return m_cached_vertex_program != nullptr;
		}

		bool has_fragment_program() const
		{
			return m_cached_fragment_program != nullptr;
		}

		// Invalidate caches if the renderer state shows they are out of date
		void invalidate(u32 flags);

		// Invalidate vertex program if the cached program is not compatible with the incoming
		void invalidate_vertex_program(const RSXVertexProgram& p);

		// Invalidate fragment program if the cached program is not compatible with the incoming
		void invalidate_fragment_program(const RSXFragmentProgram& p);

		// Helper - optionally cache the vertex program if possible
		static void cache_vertex_program(program_cache_hint_t* cache, const RSXVertexProgram& ref, void* vertex_program);

		// Helper - optionally cache the fragment program if possible
		static void cache_fragment_program(program_cache_hint_t* cache, const RSXFragmentProgram& ref, void* fragment_program);

	protected:
		void* m_cached_fragment_program = nullptr;
		void* m_cached_vertex_program = nullptr;

		RSXFragmentProgram m_cached_fp_properties;
		RSXVertexProgram m_cached_vp_properties;
	};

	void write_fragment_constants_to_buffer(const std::span<f32>& buffer, const RSXFragmentProgram& rsx_prog, const std::vector<u32>& offsets_cache, bool sanitize = true);
}


/**
* Cache for program help structure (blob, string...)
* The class is responsible for creating the object so the state only has to call getGraphicPipelineState
* Template argument is a struct which has the following type declaration :
* - a typedef VertexProgramData to a type that encapsulate vertex program info. It should provide an Id member.
* - a typedef FragmentProgramData to a types that encapsulate fragment program info. It should provide an Id member and a fragment constant offset vector.
* - a typedef PipelineData encapsulating monolithic program.
* - a typedef pipeline_properties to a type that encapsulate various state info relevant to program compilation (alpha test, primitive type,...)
* - a	typedef ExtraData type that will be passed to the buildProgram function.
* It should also contains the following function member :
* - static void recompile_fragment_program(RSXFragmentProgram *RSXFP, FragmentProgramData& fragmentProgramData, usz ID);
* - static void recompile_vertex_program(RSXVertexProgram *RSXVP, VertexProgramData& vertexProgramData, usz ID);
* - static PipelineData build_program(VertexProgramData &vertexProgramData, FragmentProgramData &fragmentProgramData, const pipeline_properties &pipeline_properties, const ExtraData& extraData);
* - static void validate_pipeline_properties(const VertexProgramData &vertexProgramData, const FragmentProgramData &fragmentProgramData, pipeline_properties& props);
*/
template<typename backend_traits>
class program_state_cache
{
	using pipeline_storage_type = typename backend_traits::pipeline_storage_type;
	using pipeline_type = typename backend_traits::pipeline_type;
	using pipeline_properties = typename backend_traits::pipeline_properties;
	using vertex_program_type = typename backend_traits::vertex_program_type;
	using fragment_program_type = typename backend_traits::fragment_program_type;

	using binary_to_vertex_program = std::unordered_map<RSXVertexProgram, vertex_program_type, program_hash_util::vertex_program_storage_hash, program_hash_util::vertex_program_compare> ;
	using binary_to_fragment_program = std::unordered_map<RSXFragmentProgram, fragment_program_type, program_hash_util::fragment_program_storage_hash, program_hash_util::fragment_program_compare>;

	using pipeline_data_type = std::tuple<pipeline_type*, const vertex_program_type*, const fragment_program_type*>;

	struct pipeline_key
	{
		u32 vertex_program_id;
		u32 fragment_program_id;
		pipeline_properties properties;
	};

	struct pipeline_key_hash
	{
		usz operator()(const pipeline_key &key) const
		{
			usz hashValue = 0;
			hashValue ^= rpcs3::hash_base<unsigned>(key.vertex_program_id);
			hashValue ^= rpcs3::hash_base<unsigned>(key.fragment_program_id);
			hashValue ^= rpcs3::hash_struct<pipeline_properties>(key.properties);
			return hashValue;
		}
	};

	struct pipeline_key_compare
	{
		bool operator()(const pipeline_key &key1, const pipeline_key &key2) const
		{
			return (key1.vertex_program_id == key2.vertex_program_id) && (key1.fragment_program_id == key2.fragment_program_id) && (key1.properties == key2.properties);
		}
	};

protected:
	using decompiler_callback_t = std::function<void(const pipeline_properties&, const RSXVertexProgram&, const RSXFragmentProgram&)>;

	shared_mutex m_vertex_mutex;
	shared_mutex m_fragment_mutex;
	shared_mutex m_pipeline_mutex;
	shared_mutex m_decompiler_mutex;

	atomic_t<usz> m_next_id = 0;
	bool m_cache_miss_flag; // Set if last lookup did not find any usable cached programs

	binary_to_vertex_program m_vertex_shader_cache;
	binary_to_fragment_program m_fragment_shader_cache;
	std::unordered_map<pipeline_key, pipeline_storage_type, pipeline_key_hash, pipeline_key_compare> m_storage;

	decompiler_callback_t notify_pipeline_compiled;

	vertex_program_type __null_vertex_program;
	fragment_program_type __null_fragment_program;
	pipeline_storage_type __null_pipeline_handle;

	// vanillad1: X527 PMEMO (live): the last 4 non-null pipelines by their key (vp id, fp id, the properties before
	// validate_pipeline_properties narrows them, as pipeline_key holds them). A value in m_storage is written once from the
	// null placeholder and never replaced until clear(), so a memo of non-null results is exact. Only lookups with a cache hint
	// use it (the RSX thread; the shader cache loader's threads pass none). PMEMO=2: check mode (the memo looked up, stock used,
	// a different answer counted).
	struct vd1_pmemo_t
	{
		u32 vp_id = umax;
		u32 fp_id = umax;
		pipeline_properties props{};
		pipeline_type* pipe = nullptr;
	};
	std::array<vd1_pmemo_t, 4> m_vd1_pmemo{};
	u32 m_vd1_pmemo_next = 0;

	// vanillad1: X527.14d PWIDE (live SP4): PMEMO's exact memo, wide: 256 entries direct-mapped by a cheap index over the
	// two program ids and eight words of the properties, each entry the full key (pre-validate properties, compared whole).
	// Stock's lookup hashes the whole key (FNV over ~450 bytes) and walks a large unordered_map, whose nodes and the key
	// compare's 7 cache lines miss: X527 plaza at 100 %, get_graphics_pipeline's own time 6.5 % of the RSX thread. A hit
	// costs the index, one compare in a 120 KB table and validate_pipeline_properties (stock's side effect). Entries are
	// non-null pipelines only, which m_storage never replaces until clear() (PMEMO's reasoning). SP4=1: hits returned;
	// SP4=2: check mode (the memo looked up, stock used, a different answer counted). Counters also count the calls whose key
	// equals the previous call's (the ceiling of a "same as the last draw" early-out).
	struct vd1_pwide_t
	{
		u32 vp_id = umax;
		u32 fp_id = umax;
		pipeline_type* pipe = nullptr;
		pipeline_properties props{};
	};
	std::unique_ptr<std::array<vd1_pwide_t, 256>> m_vd1_pwide;
	std::array<u8, 64> m_vd1_pw_way{}; // X527.14g: SP4=3's replacement counter per set
	u32 m_vd1_pw_last_vp = umax, m_vd1_pw_last_fp = umax;
	pipeline_properties m_vd1_pw_last_props{};

	static u32 vd1_pwide_index(u32 vp_id, u32 fp_id, const pipeline_properties& props)
	{
		constexpr usz words = sizeof(pipeline_properties) / sizeof(u64);
		const u8* bits = reinterpret_cast<const u8*>(&props);
		u64 h = (u64{vp_id} * 0x9E3779B97F4A7C15ull) ^ (u64{fp_id} * 0xC2B2AE3D27D4EB4Full);
		for (usz n = 0; n < 8; n++)
		{
			u64 v = 0;
			std::memcpy(&v, bits + ((n * words) / 8) * sizeof(u64), sizeof(u64));
			h = (h ^ v) * 0x100000001B3ull;
		}
		return static_cast<u32>((h ^ (h >> 29) ^ (h >> 47)) & 255);
	}

	// vanillad1: X527.14m FPCMEMO (live SP39, search_fragment_program): map elements found before, by a content index
	struct vd1_fcmemo_t
	{
		const RSXFragmentProgram* key = nullptr;
		fragment_program_type* prog = nullptr;
	};
	std::array<vd1_fcmemo_t, 256> m_vd1_fcmemo{};

	// vanillad1: X527.14n VPCMEMO (live SP46, search_vertex_program): map elements found before, by a content index
	struct vd1_vcmemo_t
	{
		const RSXVertexProgram* key = nullptr;
		vertex_program_type* prog = nullptr;
	};
	std::array<vd1_vcmemo_t, 256> m_vd1_vcmemo{};

public:
	u32 m_vd1_fc_stats[4]{};    // vanillad1: X527.14m FPCMEMO: lookups, hits, misses, check-mode mismatches
	u32 m_vd1_vc_stats[4]{};    // vanillad1: X527.14n VPCMEMO: lookups, hits, misses, check-mode mismatches

	// vanillad1: X527.14n PGSAME (live SP45): the backend says, per lookup, that the properties it passes are byte for byte
	// those of the previous lookup (m_vd1_pg_same: not decoded again since, the same topology, restart and render pass, and
	// the previous lookup's validation changed nothing), and records the previous lookup's result (both program ids and the
	// non-null pipeline). Then, with both searches finding the same programs, stock's key equals the previous key and its
	// map entry (never replaced until clear()) is the previous pipeline: returned without PWIDE / PMEMO, the key, its hash
	// and the map. Read once and cleared by the lookup.
	bool m_vd1_ph_on = false;   // vanillad1: X527.14p PHASE (SP47): the backend times this lookup's two program searches
	u64 m_vd1_ph_search = 0;    // their ticks, read and cleared by the backend
	bool m_vd1_pg_same = false;
	u32 m_vd1_pg_vp = umax, m_vd1_pg_fp = umax;
	pipeline_type* m_vd1_pg_pipe = nullptr;
	pipeline_type* m_vd1_pg_would = nullptr; // check mode: the pipeline this lookup would have returned
	u32 m_vd1_pg_stats[4]{}; // lookups with the same properties, hits, misses (other programs), check-mode mismatches
	u32 m_vd1_pmemo_stats[3]{}; // hits, misses, check-mode mismatches (read and cleared by the backend's 10-s line)
	u32 m_vd1_pw_stats[5]{};    // vanillad1: X527.14d PWIDE: calls, hits, misses, check-mode mismatches, same key as the previous call

	// vanillad1: X536 rung 43 (SP57=43): the backend asks for a stop after the two program searches (RSX thread lookups only,
	// those with a cache hint); the lookup clears the request and says it stopped
	bool m_vd1_stop_after_search = false;
	bool m_vd1_search_stopped = false;

	// vanillad1: X536 PREC (SP60): clear() moves this, so the backend's program record (VKGSRender) is emptied with the maps
	// whose elements and pipelines its entries point at
	u32 m_vd1_clear_gen = 0;

	// vanillad1: X536 PREC: a record hit leaves the miss flag as the found lookup it replaces would (stock: false on a hit)
	void vd1_note_record_hit() { m_cache_miss_flag = false; }

protected:

	/// bool here to inform that the program was preexisting.
	std::tuple<const vertex_program_type&, bool> search_vertex_program(
		rsx::program_cache_hint_t* cache_hint,
		const RSXVertexProgram& rsx_vp)
	{
		if (cache_hint && cache_hint->has_vertex_program())
		{
			// The caller guarantees that the cached vertex program is correct.
			return std::forward_as_tuple(*cache_hint->get_vertex_program<vertex_program_type>(), true);
		}

		// vanillad1: X527.14n VPCMEMO (live SP46): the vertex program found by content without the map's hash, FPCMEMO's way
		// (search_vertex_program 1.2-1.6 % of the RSX thread at the cosmodrome headings). 256 entries chosen by the word count,
		// ctrl, output mask and the first 4 words, each a map element found before (its key, whose data the map owns, and its
		// program); a hit needs the map's own equality, program_hash_util::vertex_program_compare, so it is the element find()
		// returns; elements are never moved or erased until clear(), which empties this too. RSX thread lookups only (a cache
		// hint). 1 = hits returned; 2 = check mode (looked up, stock find used, a different element counted).
		const u32 vd1_vc = cache_hint ? vd1::live(vd1::lf::SP46) : 0;
		vd1_vcmemo_t* vd1_vc_e = nullptr;
		vertex_program_type* vd1_vc_hit = nullptr;
		if (vd1_vc && rsx_vp.data.size() >= 4)
		{
			u64 h = (u64{static_cast<u32>(rsx_vp.data.size())} * 0x9E3779B97F4A7C15ull) ^ (u64{rsx_vp.ctrl} * 0xC2B2AE3D27D4EB4Full) ^ (u64{rsx_vp.output_mask} << 17);
			for (u32 k = 0; k < 4; k++) h = (h ^ rsx_vp.data[k]) * 0x100000001B3ull;
			vd1_vc_e = &m_vd1_vcmemo[static_cast<u32>((h ^ (h >> 31)) & 255)];
			m_vd1_vc_stats[0]++;

			if (vd1_vc_e->key && program_hash_util::vertex_program_compare()(*vd1_vc_e->key, rsx_vp))
			{
				vd1_vc_hit = vd1_vc_e->prog;
			}
			m_vd1_vc_stats[vd1_vc_hit ? 1 : 2]++;

			if (vd1_vc_hit && vd1_vc == 1)
			{
				rsx::program_cache_hint_t::cache_vertex_program(cache_hint, rsx_vp, vd1_vc_hit);
				return std::forward_as_tuple(*vd1_vc_hit, true);
			}
		}

		bool recompile = false;
		vertex_program_type* new_shader;
		{
			reader_lock lock(m_vertex_mutex);

			const auto& I = m_vertex_shader_cache.find(rsx_vp);
			if (I != m_vertex_shader_cache.end())
			{
				if (vd1_vc_e) // vanillad1: X527.14n VPCMEMO: check, then remember the element
				{
					if (vd1_vc_hit && vd1_vc_hit != &(I->second)) m_vd1_vc_stats[3]++;
					vd1_vc_e->key = &(I->first);
					vd1_vc_e->prog = &(I->second);
				}
				rsx::program_cache_hint_t::cache_vertex_program(cache_hint, rsx_vp, &(I->second));
				return std::forward_as_tuple(I->second, true);
			}

			rsx_log.trace("VP not found in buffer!");

			lock.upgrade();
			auto [it, inserted] = m_vertex_shader_cache.try_emplace(rsx_vp);
			new_shader = &(it->second);
			recompile = inserted;
		}

		if (recompile)
		{
			backend_traits::recompile_vertex_program(rsx_vp, *new_shader, m_next_id++);
		}

		rsx::program_cache_hint_t::cache_vertex_program(cache_hint, rsx_vp, new_shader);
		return std::forward_as_tuple(*new_shader, false);
	}

	/// bool here to inform that the program was preexisting.
	std::tuple<const fragment_program_type&, bool> search_fragment_program(rsx::program_cache_hint_t* cache_hint, const RSXFragmentProgram& rsx_fp)
	{
		if (cache_hint && cache_hint->has_fragment_program())
		{
			// The caller guarantees that the cached fragemnt program is correct.
			return std::forward_as_tuple(*cache_hint->get_fragment_program<fragment_program_type>(), true);
		}

		// vanillad1: X527.14m FPCMEMO (live SP39): the fragment program found by content without the map's hash. FPMRU keys by
		// guest address and hits ~0.3 % (632 of 245,000 per 10 s): Destiny writes each draw's program to a new address, so the
		// stock search hashes the whole ucode and walks the map every time (search_fragment_program 2.2-2.5 % of the RSX thread
		// at the cosmodrome headings). 256 entries, chosen by the length, ctrl and the first 16 ucode bytes, each a map element
		// found before (its key, whose data is the map's own clone, and its program); a hit needs the map's own equality,
		// fragment_program_compare, so it is the element find() returns. Elements are never moved or erased until clear(),
		// which empties the memo too. RSX thread lookups only (a cache hint). 1 = hits returned; 2 = check mode (looked up,
		// stock find used, a different element counted).
		const u32 vd1_fc = cache_hint ? vd1::live(vd1::lf::SP39) : 0;
		vd1_fcmemo_t* vd1_fc_e = nullptr;
		fragment_program_type* vd1_fc_hit = nullptr;
		if (vd1_fc && rsx_fp.ucode_length >= 16)
		{
			u32 w[4];
			std::memcpy(w, rsx_fp.get_data(), sizeof(w));
			u64 h = (u64{rsx_fp.ucode_length} * 0x9E3779B97F4A7C15ull) ^ (u64{rsx_fp.ctrl} * 0xC2B2AE3D27D4EB4Full);
			for (u32 v : w) h = (h ^ v) * 0x100000001B3ull;
			vd1_fc_e = &m_vd1_fcmemo[static_cast<u32>((h ^ (h >> 31)) & 255)];
			m_vd1_fc_stats[0]++;

			if (vd1_fc_e->key && program_hash_util::fragment_program_compare()(*vd1_fc_e->key, rsx_fp))
			{
				vd1_fc_hit = vd1_fc_e->prog;
			}
			m_vd1_fc_stats[vd1_fc_hit ? 1 : 2]++;

			if (vd1_fc_hit && vd1_fc == 1)
			{
				rsx::program_cache_hint_t::cache_fragment_program(cache_hint, rsx_fp, vd1_fc_hit);
				return std::forward_as_tuple(*vd1_fc_hit, true);
			}
		}

		bool recompile = false;
		typename binary_to_fragment_program::iterator it;
		fragment_program_type* new_shader;
		{
			reader_lock lock(m_fragment_mutex);

			const auto& I = m_fragment_shader_cache.find(rsx_fp);
			if (I != m_fragment_shader_cache.end())
			{
				if (vd1_fc_e) // vanillad1: X527.14m FPCMEMO: check, then remember the element
				{
					if (vd1_fc_hit && vd1_fc_hit != &(I->second)) m_vd1_fc_stats[3]++;
					vd1_fc_e->key = &(I->first);
					vd1_fc_e->prog = &(I->second);
				}
				rsx::program_cache_hint_t::cache_fragment_program(cache_hint, rsx_fp, &(I->second));
				return std::forward_as_tuple(I->second, true);
			}

			rsx_log.trace("FP not found in buffer!");

			lock.upgrade();
			std::tie(it, recompile) = m_fragment_shader_cache.try_emplace(rsx_fp);
			new_shader = &(it->second);
		}

		if (recompile)
		{
			it->first.clone_data();
			backend_traits::recompile_fragment_program(rsx_fp, *new_shader, m_next_id++);
		}

		rsx::program_cache_hint_t::cache_fragment_program(cache_hint, rsx_fp, new_shader);
		return std::forward_as_tuple(*new_shader, false);
	}

public:

	struct program_buffer_patch_entry
	{
		union
		{
			u32 hex_key;
			f32 fp_key;
		};

		union
		{
			u32 hex_value;
			f32 fp_value;
		};

		program_buffer_patch_entry() = default;

		program_buffer_patch_entry(f32 key, f32 value)
		{
			fp_key = key;
			fp_value = value;
		}

		program_buffer_patch_entry(u32 key, u32 value)
		{
			hex_key = key;
			hex_value = value;
		}

		bool test_and_set(f32 value, f32* dst) const
		{
			u32 hex = std::bit_cast<u32>(value);
			if ((hex & 0x7FFFFFFF) == (hex_key & 0x7FFFFFFF))
			{
				hex = (hex & ~0x7FFFFFF) | hex_value;
				*dst = std::bit_cast<f32>(hex);
				return true;
			}

			return false;
		}
	};

public:
	program_state_cache() = default;
	~program_state_cache()
	{}

	template<typename... Args>
	pipeline_data_type get_graphics_pipeline(
		rsx::program_cache_hint_t* cache_hint,
		const RSXVertexProgram& vertex_shader,
		const RSXFragmentProgram& fragment_shader,
		pipeline_properties& pipeline_properties,
		bool compile_async,
		bool allow_notification,
		Args&& ...args
	)
	{
		const bool vd1_ph = cache_hint && m_vd1_ph_on; // vanillad1: X527.14p PHASE
		const u64 vd1_ph_t0 = vd1_ph ? utils::get_tsc() : 0;
		const auto& vp_search = search_vertex_program(cache_hint, vertex_shader);
		const auto& fp_search = search_fragment_program(cache_hint, fragment_shader);
		if (vd1_ph) m_vd1_ph_search += utils::get_tsc() - vd1_ph_t0;

		const bool already_existing_fragment_program = std::get<1>(fp_search);
		const bool already_existing_vertex_program = std::get<1>(vp_search);
		const vertex_program_type& vertex_program = std::get<0>(vp_search);
		const fragment_program_type& fragment_program = std::get<0>(fp_search);

		// vanillad1: X536 rung 43 (SP57=43, set by VKGSRender::load_program for the RSX thread's lookup only): stop after the two
		// program searches; the backend sees m_vd1_search_stopped and drops the draw without using this result
		if (cache_hint && m_vd1_stop_after_search) [[unlikely]]
		{
			m_vd1_stop_after_search = false;
			m_vd1_search_stopped = true;
			m_vd1_pg_same = false; // PGSAME's flag, read and cleared below in a lookup that runs on
			m_vd1_pg_would = nullptr;
			return { nullptr, &vertex_program, &fragment_program };
		}

		// vanillad1: X527.14n PGSAME (SP45, above): the previous lookup's pipeline when the properties and both programs repeat
		{
			// X527.14o: the flags are the RSX thread's (the only caller with a cache hint): read and cleared only there, so a
			// shader-cache loader thread's lookup cannot clear them between the backend's set and this read
			bool vd1_same = false;
			if (cache_hint)
			{
				vd1_same = m_vd1_pg_same;
				m_vd1_pg_same = false;
				m_vd1_pg_would = nullptr;
			}
			const u32 vd1_pg = cache_hint ? vd1::live(vd1::lf::SP45) : 0;
			if (vd1_pg && vd1_same && already_existing_vertex_program && already_existing_fragment_program)
			{
				m_vd1_pg_stats[0]++;
				const bool vd1_hit = m_vd1_pg_pipe && m_vd1_pg_vp == vertex_program.id && m_vd1_pg_fp == fragment_program.id;
				m_vd1_pg_stats[vd1_hit ? 1 : 2]++;
				if (vd1_hit)
				{
					if (vd1_pg == 1)
					{
						backend_traits::validate_pipeline_properties(vertex_program, fragment_program, pipeline_properties); // stock's side effect
						m_cache_miss_flag = false;
						return { m_vd1_pg_pipe, &vertex_program, &fragment_program };
					}
					m_vd1_pg_would = m_vd1_pg_pipe;
				}
			}
		}

		// vanillad1: X527.14d PWIDE (SP4, above): before PMEMO and the key's copy, its hash and the map search
		const u32 vd1_pw = cache_hint ? vd1::live(vd1::lf::SP4) : 0;
		vd1_pwide_t* vd1_pw_slot = nullptr;
		pipeline_type* vd1_pw_hit = nullptr;
		if (vd1_pw && already_existing_vertex_program && already_existing_fragment_program)
		{
			m_vd1_pw_stats[0]++;
			// vanillad1: X536 piece C: the repeat counter (a 450-byte compare and copy on every lookup) runs only in PWIDE's check
			// modes (SP4 = 2 / 4); in its use modes the line's last count stays 0
			const bool vd1_pw_check = vd1_pw == 2 || vd1_pw == 4;
			if (!vd1_pw_check)
			{
				// nothing: no compare, no copy
			}
			else if (m_vd1_pw_last_vp == vertex_program.id && m_vd1_pw_last_fp == fragment_program.id && m_vd1_pw_last_props == pipeline_properties)
			{
				m_vd1_pw_stats[4]++;
			}
			else
			{
				m_vd1_pw_last_vp = vertex_program.id;
				m_vd1_pw_last_fp = fragment_program.id;
				m_vd1_pw_last_props = pipeline_properties;
			}

			if (!m_vd1_pwide)
			{
				m_vd1_pwide = std::make_unique<std::array<vd1_pwide_t, 256>>();
			}

			if (vd1_pw >= 3)
			{
				// X527.14g: SP4=3 (4 = its check mode): 64 sets of 4 ways, the set chosen by the whole key's FNV hash (stock's
				// own hash_struct). SP4=1's index samples 8 of the properties' ~57 words, so keys that differ only elsewhere (a
				// blend factor, a depth function) always share a slot and evict each other: 147,542 misses of 470,084 lookups
				// per 10 s at the plaza (100 %), mismatches 0. The way replaced on a miss rotates per set.
				// X527.14h: the type deduced: inside this function "pipeline_properties" names the parameter, not the type
				// (stock's pipeline_key_hash spells hash_struct<pipeline_properties> at class scope, where it is the type)
				const u64 vd1_h = static_cast<u64>(rpcs3::hash_struct(pipeline_properties)) ^
					((u64{vertex_program.id} << 32 | fragment_program.id) * 0x9E3779B97F4A7C15ull);
				const u32 vd1_set = static_cast<u32>((vd1_h ^ (vd1_h >> 23) ^ (vd1_h >> 41)) & 63);

				for (u32 w = 0; w < 4; w++)
				{
					vd1_pwide_t& e = (*m_vd1_pwide)[vd1_set * 4 + w];
					if (e.pipe && e.vp_id == vertex_program.id && e.fp_id == fragment_program.id && e.props == pipeline_properties)
					{
						vd1_pw_slot = &e;
						vd1_pw_hit = e.pipe;
						break;
					}
				}

				if (!vd1_pw_hit)
				{
					vd1_pw_slot = &(*m_vd1_pwide)[vd1_set * 4 + (m_vd1_pw_way[vd1_set]++ & 3)];
				}
			}
			else
			{
				vd1_pw_slot = &(*m_vd1_pwide)[vd1_pwide_index(vertex_program.id, fragment_program.id, pipeline_properties)];
				if (vd1_pw_slot->pipe && vd1_pw_slot->vp_id == vertex_program.id && vd1_pw_slot->fp_id == fragment_program.id &&
					vd1_pw_slot->props == pipeline_properties)
				{
					vd1_pw_hit = vd1_pw_slot->pipe;
				}
			}
			m_vd1_pw_stats[vd1_pw_hit ? 1 : 2]++;

			if (vd1_pw_hit && (vd1_pw == 1 || vd1_pw == 3))
			{
				backend_traits::validate_pipeline_properties(vertex_program, fragment_program, pipeline_properties); // stock's side effect
				m_cache_miss_flag = false;
				return { vd1_pw_hit, &vertex_program, &fragment_program };
			}
		}

		// vanillad1: X527 PMEMO: before the key's copy, its hash and the map search
		const u32 vd1_pm = cache_hint ? vd1::live(vd1::lf::PMEMO) : 0;
		pipeline_type* vd1_hit = nullptr;
		if (vd1_pm && already_existing_vertex_program && already_existing_fragment_program)
		{
			for (const auto& m : m_vd1_pmemo)
			{
				if (m.pipe && m.vp_id == vertex_program.id && m.fp_id == fragment_program.id && m.props == pipeline_properties)
				{
					vd1_hit = m.pipe;
					break;
				}
			}
			m_vd1_pmemo_stats[vd1_hit ? 0 : 1]++;
			if (vd1_hit && vd1_pm == 1)
			{
				backend_traits::validate_pipeline_properties(vertex_program, fragment_program, pipeline_properties); // stock's side effect
				m_cache_miss_flag = false;
				return { vd1_hit, &vertex_program, &fragment_program };
			}
		}

		const pipeline_key key = { vertex_program.id, fragment_program.id, pipeline_properties };

		m_cache_miss_flag = true;

		if (already_existing_vertex_program && already_existing_fragment_program)
		{
			// There is a high chance the pipeline object was compiled if the two shaders already existed before
			backend_traits::validate_pipeline_properties(vertex_program, fragment_program, pipeline_properties);

			reader_lock lock(m_pipeline_mutex);
			if (const auto I = m_storage.find(key); I != m_storage.end())
			{
				m_cache_miss_flag = (I->second == __null_pipeline_handle);
				if (vd1_pw_slot && I->second) // vanillad1: X527.14d PWIDE: remember it (the pre-validate key), or check it
				{
					if (vd1_pw_hit && vd1_pw_hit != I->second.get()) m_vd1_pw_stats[3]++;
					if (!vd1_pw_hit)
					{
						vd1_pw_slot->vp_id = key.vertex_program_id;
						vd1_pw_slot->fp_id = key.fragment_program_id;
						vd1_pw_slot->props = key.properties;
						vd1_pw_slot->pipe = I->second.get();
					}
				}
				if (vd1_pm && I->second) // vanillad1: X527 PMEMO: remember it (the pre-validate key, as stored)
				{
					if (vd1_hit && vd1_hit != I->second.get()) m_vd1_pmemo_stats[2]++;
					if (!vd1_hit)
					{
						auto& m = m_vd1_pmemo[m_vd1_pmemo_next++ & 3];
						m.vp_id = key.vertex_program_id;
						m.fp_id = key.fragment_program_id;
						m.props = key.properties;
						m.pipe = I->second.get();
					}
				}
				return { I->second.get(), &vertex_program, &fragment_program };
			}
		}

		{
			std::lock_guard lock(m_pipeline_mutex);

			// Check if another submission completed in the mean time
			if (const auto I = m_storage.find(key); I != m_storage.end())
			{
				m_cache_miss_flag = (I->second == __null_pipeline_handle);
				return { I->second.get(), &vertex_program, &fragment_program };
			}

			// Insert a placeholder if the key still doesn't exist to avoid re-linking of the same pipeline
			m_storage[key] = std::move(__null_pipeline_handle);
		}

		rsx_log.notice("Add program (vp id = %d, fp id = %d)", vertex_program.id, fragment_program.id);

		std::function<pipeline_type* (pipeline_storage_type&)> callback;

		if (allow_notification)
		{
			callback = [this, vertex_shader, fragment_shader_ = RSXFragmentProgram::clone(fragment_shader), key]
			(pipeline_storage_type& pipeline) -> pipeline_type*
			{
				if (!pipeline)
				{
					return nullptr;
				}

				rsx_log.success("Program compiled successfully");
				notify_pipeline_compiled(key.properties, vertex_shader, fragment_shader_);

				std::lock_guard lock(m_pipeline_mutex);
				auto& pipe_result = m_storage[key];
				pipe_result = std::move(pipeline);
				return pipe_result.get();
			};
		}
		else
		{
			callback = [this, key](pipeline_storage_type& pipeline) -> pipeline_type*
			{
				if (!pipeline)
				{
					return nullptr;
				}

				std::lock_guard lock(m_pipeline_mutex);
				auto& pipe_result = m_storage[key];
				pipe_result = std::move(pipeline);
				return pipe_result.get();
			};
		}

		auto result = backend_traits::build_pipeline(
			vertex_program,                 // VS, must already be decompiled and recompiled above
			fragment_program,               // FS, must already be decompiled and recompiled above
			pipeline_properties,             // Pipeline state
			compile_async,                  // Allow asynchronous compilation
			callback,                       // Insertion and notification callback
			std::forward<Args>(args)...);   // Other arguments

		return { result, &vertex_program, &fragment_program };
	}

	void fill_fragment_constants_buffer(std::span<f32> dst_buffer, const fragment_program_type& fragment_program, const RSXFragmentProgram& rsx_prog, bool sanitize = false) const
	{
		if (dst_buffer.size_bytes() < (fragment_program.constant_offsets.size() * 16))
		{
			// This can happen if CELL alters the shader after it has been loaded by RSX.
			rsx_log.error("Insufficient constants buffer size passed to fragment program! Corrupt shader?");
			return;
		}

		rsx::write_fragment_constants_to_buffer(dst_buffer, rsx_prog, fragment_program.constant_offsets, sanitize);
	}

	void clear()
	{
		std::scoped_lock lock(m_vertex_mutex, m_fragment_mutex, m_decompiler_mutex, m_pipeline_mutex);

		notify_pipeline_compiled = {};
		m_fragment_shader_cache.clear();
		m_vertex_shader_cache.clear();
		m_storage.clear();
		for (auto& m : m_vd1_pmemo) m.pipe = nullptr; // vanillad1: X527 PMEMO
		m_vd1_pwide.reset(); // vanillad1: X527.14d PWIDE
		m_vd1_fcmemo.fill({}); // vanillad1: X527.14m FPCMEMO
		m_vd1_vcmemo.fill({}); // vanillad1: X527.14n VPCMEMO
		m_vd1_pg_pipe = nullptr; // vanillad1: X527.14n PGSAME
		m_vd1_pg_vp = m_vd1_pg_fp = umax;
		m_vd1_pw_last_vp = m_vd1_pw_last_fp = umax;
		m_vd1_clear_gen++; // vanillad1: X536 PREC: the program record is emptied at its next lookup
	}
};
