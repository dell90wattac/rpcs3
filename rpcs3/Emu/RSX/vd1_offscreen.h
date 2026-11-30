#pragma once

// vanillad1: X527.21 OFFSCREEN (live SP48): draws that are provably wholly outside their view are not drawn (re/notes/X527.18/
// fewer_draws.md: 9.5 % of a plaza frame's host draws, 19 % of its shadow-cascade draws; ~2.75 us of the RSX thread each).
// Exact or refused: a draw is skipped only when no vertex it can reach produces a fragment on the host.
//   SP48=0  stock (one flag load in VKGSRender::end).
//   SP48=2  counts only: the prover's verdicts, the draws tested and the ones that would be skipped. Nothing is skipped.
//   SP48=1  the skip, at the start of VKGSRender::end (before textures, program, environment): the surfaces' write barriers
//           and write marking still run, every dirty bit stays set for the next draw.
// This file: the vertex-program prover and its cache, and the draw's evaluation. RSX thread only. The boxes, the index
// ranges and the counters: VK/VKVertexBuffers.cpp (vd1_off_draw).
//
// The prover. The game writes its position as two or three affine stages (object matrix, then view-projection, through
// temporaries; re/notes/X527.21/progress.md), never as four DP4 of the input, so the rule is the general one: the backward
// slice of output 0, exact per component, must be affine in input 0's x, y, z:
//   - vector MOV, ADD, MUL, MAD, DP3, DPH, DP4 and scalar MOV only, every product with at most one side that depends on the
//     input (the other side: constants, or temporaries computed from constants only);
//   - MIN / MAX of an input-dependent value against one that is not: the result becomes a new box dimension (its range over
//     the box), at most two a program (the game's commonest decorator program clamps z and shears by it);
//   - sources: input 0, temporaries written earlier in the slice, absolute constants c[0..467]; any swizzle, negate allowed;
//   - refused: a flow instruction or a source of type 0 anywhere in the program (the walk is the linear one from the start
//     word to the first end bit, which is the decompiler's when nothing branches), a conditional or saturated write, abs,
//     another input, relative constant addressing, a temporary read before the slice wrote it, a position component never
//     written, any other opcode, more than 48 slice instructions.
// The verdict is a function of the words from the start instruction to the first end bit only, so it is cached by them.
// The recipe (the slice in order) is what the draw evaluates with its current constants (evaluate()).

#include "util/types.hpp"
#include "Program/RSXVertexProgram.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

namespace rsx::vd1_off
{
	enum verdict_t : u8
	{
		v_proven = 0,
		v_flow,        // a branch, call, return, push or pop anywhere in the program
		v_no_end,      // no end bit before instruction 512, or a start past it
		v_source,      // a source of register type 0 (the decompiler stops there) or a constant index past c[467]
		v_conditional, // a write of the slice under a condition code
		v_saturate,
		v_opcode,      // an opcode outside the rule
		v_abs,
		v_input,       // another input than 0
		v_relative,    // c[N + a]
		v_unwritten,   // a temporary read before the slice wrote it
		v_partial,     // a position component never written
		v_product,     // two input-dependent operands multiplied (or compared by MIN / MAX)
		v_clamps,      // more than two MIN / MAX dimensions
		v_long,        // more than 48 slice instructions
		v_count
	};

	inline const char* const verdict_names[v_count] =
	{
		"proven", "flow", "no end", "source type", "conditional write", "saturate", "opcode", "abs", "another input",
		"relative constant", "temporary read before written", "position not fully written", "product of two input-dependent values",
		"more than two clamps", "slice too long"
	};

	constexpr u32 max_vars = 2;        // MIN / MAX dimensions
	constexpr u32 max_slice_ops = 48;
	constexpr u8 reg_output0 = 64;     // the register index of output 0 beside the 64 temporaries
	constexpr u8 no_reg = 0xff;
	constexpr u32 max_instructions = rsx::max_vertex_program_instructions;

	struct src_t
	{
		u8 type = 0;   // vp_reg_type
		u8 neg = 0;
		u16 index = 0; // the temporary or the constant
		u8 swz[4]{};
	};

	struct op_t
	{
		u8 kind = 0;                 // the vector opcode (a scalar MOV is stored as a vector MOV of its source)
		u8 dst[2]{no_reg, no_reg};   // a temporary, or reg_output0
		u8 mask[2]{};                // the components of each destination that the position needs (x = bit 0)
		u8 scalar0 = 0;              // per component (MUL, MAD, MIN, MAX) or per term (the dots): set = source 0 is the side
		                             // that does not depend on the input (clear = source 1 is)
		u8 var[4]{no_reg, no_reg, no_reg, no_reg}; // MIN / MAX: the box dimension the component becomes; no_reg = both sides constant
		src_t s[3]{};                // in the opcode's own order (ADD: sources 0 and 2 of the instruction)
	};

	struct program_t
	{
		u32 start = 0;
		std::vector<u32> words;      // from the start instruction to the first end bit
		verdict_t verdict = v_no_end;
		bool reads_w = false;        // the slice reads input 0's w (the draw must have a position of fewer than 4 components)
		u8 vars = 0;
		std::vector<op_t> ops;       // the slice, in program order
	};

	inline bool is_flow(u32 sca_opcode)
	{
		switch (sca_opcode)
		{
		case RSX_SCA_OPCODE_BRA:
		case RSX_SCA_OPCODE_BRI:
		case RSX_SCA_OPCODE_CAL:
		case RSX_SCA_OPCODE_CLI:
		case RSX_SCA_OPCODE_RET:
		case RSX_SCA_OPCODE_BRB:
		case RSX_SCA_OPCODE_CLB:
		case RSX_SCA_OPCODE_PSH:
		case RSX_SCA_OPCODE_POP:
			return true;
		default:
			return false;
		}
	}

	// words: count instructions from the program's start, the last one with the end bit
	inline verdict_t prove(program_t& p, const u32* words, u32 count)
	{
		for (u32 i = 0; i < count; i++)
		{
			D1 d1{};
			D2 d2{};
			D3 d3{};
			d1.HEX = words[i * 4 + 1];
			d2.HEX = words[i * 4 + 2];
			d3.HEX = words[i * 4 + 3];

			if (is_flow(d1.sca_opcode))
			{
				return v_flow;
			}

			if (!(d2.src0l & 3) || !(d2.src1 & 3) || !(d3.src2l & 3))
			{
				return v_source;
			}
		}

		// Backwards: which components of which registers the position needs, and the instructions that write them
		u8 need[65]{};
		need[reg_output0] = 0xf;
		std::vector<op_t> rev;

		for (u32 i = count; i-- > 0;)
		{
			D0 d0{};
			D1 d1{};
			D2 d2{};
			D3 d3{};
			d0.HEX = words[i * 4 + 0];
			d1.HEX = words[i * 4 + 1];
			d2.HEX = words[i * 4 + 2];
			d3.HEX = words[i * 4 + 3];

			if (d0.cond == 0)
			{
				continue; // the decompiler writes nothing (SetDST)
			}

			SRC src[3]{};
			src[0].src0l = d2.src0l;
			src[0].src0h = d1.src0h;
			src[1].src1 = d2.src1;
			src[2].src2l = d3.src2l;
			src[2].src2h = d2.src2h;
			const bool src_abs[3] = { !!d0.src0_abs, !!d0.src1_abs, !!d0.src2_abs };

			const u8 vec_mask = static_cast<u8>(d3.vec_writemask_x | (d3.vec_writemask_y << 1) | (d3.vec_writemask_z << 2) | (d3.vec_writemask_w << 3));
			const u8 sca_mask = static_cast<u8>(d3.sca_writemask_x | (d3.sca_writemask_y << 1) | (d3.sca_writemask_z << 2) | (d3.sca_writemask_w << 3));

			// The scalar result is written after the vector one: it comes first going backwards
			for (u32 pass = 0; pass < 2; pass++)
			{
				const bool sca = pass == 0;
				const u32 opcode = sca ? d1.sca_opcode : d1.vec_opcode;
				if (!opcode)
				{
					continue;
				}

				op_t op{};
				const u8 write_mask = sca ? sca_mask : vec_mask;
				const bool to_output = sca ? !d0.vec_result : !!d0.vec_result;
				const u32 tmp = sca ? d3.sca_dst_tmp : d0.dst_tmp;
				u32 dsts = 0;
				u8 hit = 0;

				if (to_output && d3.dst == 0)
				{
					op.dst[dsts] = reg_output0;
					op.mask[dsts] = static_cast<u8>(need[reg_output0] & write_mask);
					hit = static_cast<u8>(hit | op.mask[dsts++]);
				}

				if (tmp != 0x3f && (sca || opcode != RSX_VEC_OPCODE_ARL)) // ARL writes an address register
				{
					op.dst[dsts] = static_cast<u8>(tmp);
					op.mask[dsts] = static_cast<u8>(need[tmp] & write_mask);
					hit = static_cast<u8>(hit | op.mask[dsts++]);
				}

				if (!hit)
				{
					continue;
				}

				if (d0.cond_test_enable && d0.cond != 7)
				{
					return v_conditional;
				}

				if (d0.staturate)
				{
					return v_saturate;
				}

				u32 use[3]{};
				u32 uses = 0;
				if (sca)
				{
					if (opcode != RSX_SCA_OPCODE_MOV)
					{
						return v_opcode;
					}
					op.kind = RSX_VEC_OPCODE_MOV;
					use[uses++] = 2;
				}
				else
				{
					op.kind = static_cast<u8>(opcode);
					switch (opcode)
					{
					case RSX_VEC_OPCODE_MOV:
						use[uses++] = 0;
						break;
					case RSX_VEC_OPCODE_ADD: // $0 + $2
						use[uses++] = 0;
						use[uses++] = 2;
						break;
					case RSX_VEC_OPCODE_MAD:
						use[uses++] = 0;
						use[uses++] = 1;
						use[uses++] = 2;
						break;
					case RSX_VEC_OPCODE_MUL:
					case RSX_VEC_OPCODE_DP3:
					case RSX_VEC_OPCODE_DPH:
					case RSX_VEC_OPCODE_DP4:
					case RSX_VEC_OPCODE_MIN:
					case RSX_VEC_OPCODE_MAX:
						use[uses++] = 0;
						use[uses++] = 1;
						break;
					default:
						return v_opcode;
					}
				}

				// The destinations' components are satisfied here; the sources' are needed above
				for (u32 d = 0; d < dsts; d++)
				{
					need[op.dst[d]] = static_cast<u8>(need[op.dst[d]] & ~op.mask[d]);
				}

				const bool dot = op.kind == RSX_VEC_OPCODE_DP3 || op.kind == RSX_VEC_OPCODE_DPH || op.kind == RSX_VEC_OPCODE_DP4;
				for (u32 k = 0; k < uses; k++)
				{
					const SRC& from = src[use[k]];
					if (src_abs[use[k]])
					{
						return v_abs;
					}

					src_t& s = op.s[k];
					s.type = static_cast<u8>(from.reg_type);
					s.neg = static_cast<u8>(from.neg);
					s.swz[0] = static_cast<u8>(from.swz_x);
					s.swz[1] = static_cast<u8>(from.swz_y);
					s.swz[2] = static_cast<u8>(from.swz_z);
					s.swz[3] = static_cast<u8>(from.swz_w);

					u8 comps = 0;
					if (dot)
					{
						const u32 terms = (op.kind == RSX_VEC_OPCODE_DP4 || (op.kind == RSX_VEC_OPCODE_DPH && k == 1)) ? 4u : 3u;
						for (u32 j = 0; j < terms; j++)
						{
							comps |= static_cast<u8>(1u << s.swz[j]);
						}
					}
					else
					{
						for (u32 c = 0; c < 4; c++)
						{
							if (hit & (1u << c))
							{
								comps |= static_cast<u8>(1u << s.swz[c]);
							}
						}
					}

					switch (from.reg_type)
					{
					case RSX_VP_REGISTER_TYPE_TEMP:
						s.index = static_cast<u16>(from.tmp_src);
						need[from.tmp_src] = static_cast<u8>(need[from.tmp_src] | comps);
						break;
					case RSX_VP_REGISTER_TYPE_INPUT:
						if (d1.input_src != 0 || d0.index_input)
						{
							return v_input;
						}
						if (comps & 8)
						{
							p.reads_w = true;
						}
						break;
					case RSX_VP_REGISTER_TYPE_CONSTANT:
						if (d3.index_const)
						{
							return v_relative;
						}
						if (d1.const_src >= 468)
						{
							return v_source;
						}
						s.index = static_cast<u16>(d1.const_src);
						break;
					default:
						return v_source;
					}
				}

				rev.push_back(op);
			}
		}

		for (u32 t = 0; t < 64; t++)
		{
			if (need[t])
			{
				return v_unwritten; // the host's temporaries start at 0, the console's do not: not relied on
			}
		}

		if (need[reg_output0])
		{
			return v_partial;
		}

		if (rev.size() > max_slice_ops)
		{
			return v_long;
		}

		p.ops.assign(rev.rbegin(), rev.rend());

		// Forwards: which components depend on the input; each product's constant side; the MIN / MAX dimensions
		u8 dep[65]{};
		u32 vars = 0;
		for (op_t& op : p.ops)
		{
			const auto depends = [&dep](const src_t& s, u32 comp) -> bool
			{
				switch (s.type)
				{
				case RSX_VP_REGISTER_TYPE_TEMP: return !!((dep[s.index] >> comp) & 1);
				case RSX_VP_REGISTER_TYPE_INPUT: return comp < 3; // w is 1 (a 4-component position that the slice reads w of is refused per draw)
				default: return false;
				}
			};

			const u8 hit = static_cast<u8>(op.mask[0] | op.mask[1]);
			u8 out = 0;

			switch (op.kind)
			{
			case RSX_VEC_OPCODE_MOV:
			case RSX_VEC_OPCODE_ADD:
			{
				for (u32 c = 0; c < 4; c++)
				{
					if (!(hit & (1u << c))) continue;
					if (depends(op.s[0], op.s[0].swz[c]) || (op.kind == RSX_VEC_OPCODE_ADD && depends(op.s[1], op.s[1].swz[c])))
					{
						out |= static_cast<u8>(1u << c);
					}
				}
				break;
			}
			case RSX_VEC_OPCODE_MUL:
			case RSX_VEC_OPCODE_MAD:
			case RSX_VEC_OPCODE_MIN:
			case RSX_VEC_OPCODE_MAX:
			{
				const bool clamp = op.kind == RSX_VEC_OPCODE_MIN || op.kind == RSX_VEC_OPCODE_MAX;
				for (u32 c = 0; c < 4; c++)
				{
					if (!(hit & (1u << c))) continue;
					const bool a = depends(op.s[0], op.s[0].swz[c]);
					const bool b = depends(op.s[1], op.s[1].swz[c]);
					if (a && b)
					{
						return v_product;
					}
					if (b)
					{
						op.scalar0 |= static_cast<u8>(1u << c);
					}
					if (clamp && (a || b))
					{
						if (vars >= max_vars)
						{
							return v_clamps;
						}
						op.var[c] = static_cast<u8>(vars++);
					}
					if (a || b || (op.kind == RSX_VEC_OPCODE_MAD && depends(op.s[2], op.s[2].swz[c])))
					{
						out |= static_cast<u8>(1u << c);
					}
				}
				break;
			}
			default: // the dots
			{
				const u32 terms = op.kind == RSX_VEC_OPCODE_DP4 ? 4u : 3u;
				bool any = false;
				for (u32 j = 0; j < terms; j++)
				{
					const bool a = depends(op.s[0], op.s[0].swz[j]);
					const bool b = depends(op.s[1], op.s[1].swz[j]);
					if (a && b)
					{
						return v_product;
					}
					if (b)
					{
						op.scalar0 |= static_cast<u8>(1u << j);
					}
					any = any || a || b;
				}
				if (op.kind == RSX_VEC_OPCODE_DPH)
				{
					any = any || depends(op.s[1], op.s[1].swz[3]);
				}
				out = any ? hit : u8{0};
				break;
			}
			}

			for (u32 d = 0; d < 2; d++)
			{
				if (op.dst[d] != no_reg)
				{
					dep[op.dst[d]] = static_cast<u8>((dep[op.dst[d]] & ~op.mask[d]) | (out & op.mask[d]));
				}
			}
		}

		p.vars = static_cast<u8>(vars);
		return v_proven;
	}

	// The verdicts, by the program's words. A draw whose words equal the last draw's costs one compare of them.
	struct cache_t
	{
		std::unordered_multimap<u64, std::unique_ptr<program_t>> all;
		program_t* cur = nullptr;
		program_t unreadable{};          // a start past the last instruction
		u32 programs[v_count]{};         // distinct programs by verdict, since boot (or since the cache was emptied)
	};

	inline cache_t& cache()
	{
		static cache_t s;
		return s;
	}

	// program_words: the transform program registers (max_vertex_program_instructions * 4 words); start: the start instruction
	inline const program_t& current_program(const u32* program_words, u32 start)
	{
		auto& c = cache();
		if (c.cur && c.cur->start == start &&
			std::memcmp(program_words + start * 4, c.cur->words.data(), c.cur->words.size() * sizeof(u32)) == 0)
		{
			return *c.cur;
		}

		if (start >= max_instructions)
		{
			return c.unreadable;
		}

		u32 count = 0;
		bool ended = false;
		u64 hash = 0xcbf29ce484222325ull ^ start;
		for (u32 i = start; i < max_instructions && !ended; i++, count++)
		{
			for (u32 w = 0; w < 4; w++)
			{
				hash = (hash ^ program_words[i * 4 + w]) * 0x100000001b3ull;
			}
			ended = !!(program_words[i * 4 + 3] & 1);
		}

		const auto found = c.all.equal_range(hash);
		for (auto it = found.first; it != found.second; ++it)
		{
			program_t& p = *it->second;
			if (p.start == start && p.words.size() == usz{count} * 4 &&
				std::memcmp(program_words + start * 4, p.words.data(), p.words.size() * sizeof(u32)) == 0)
			{
				c.cur = &p;
				return p;
			}
		}

		if (c.all.size() >= 4096)
		{
			c.all.clear();
			c.cur = nullptr;
			for (auto& n : c.programs) n = 0;
		}

		auto made = std::make_unique<program_t>();
		made->start = start;
		made->words.assign(program_words + start * 4, program_words + (start + count) * 4);
		made->verdict = ended ? prove(*made, made->words.data(), count) : v_no_end;
		if (made->verdict != v_proven)
		{
			made->ops.clear();
		}
		c.programs[made->verdict]++;
		c.cur = made.get();
		c.all.emplace(hash, std::move(made));
		return *c.cur;
	}

	// The draw's test (stage B). Every register component is carried as an affine form over the box: lane [1] the constant,
	// [2..4] the coefficients of the position's x, y, z, [5..6] those of the clamp dimensions, and lane [0] its magnitude: the
	// same expression with every term's absolute value, which bounds the value, every intermediate sum, and (times 2^-24 per
	// operation) the float32 rounding of the host's shader and of this evaluation. An affine form's least value over the box
	// is its constant plus, per dimension, the lesser of coefficient * low and coefficient * high: exact, so no corner is
	// enumerated. A MIN / MAX result is a new dimension whose range is the clamp of its operand's range over the box (the
	// operand's range widened by the slack first): the true vertices lie inside that larger box, so the test stays one-sided.
	// The host's position is gl_Position * scale_offset_mat (x' = scale_x * x + offset_x * w, likewise y; w unchanged; the
	// zclip transform touches z only), its view x' and y' in [-w, w] with w > 0 (the viewport is the whole clip area,
	// VKGSRender::set_viewport). A plane counts only when the whole box is beyond it by more than slack * magnitude: 2^-14
	// against ~2^-18 of rounding for the longest slice allowed. No z plane (depth clamp and the zclip transform decide those).
	constexpr u32 lane_count = 8;
	constexpr f32 slack = 1.f / 16384;
	constexpr f32 tiny = 1e-30f;

	enum plane_t : u32
	{
		plane_x_high = 1,  // x' > w everywhere
		plane_x_low = 2,   // x' < -w
		plane_y_high = 4,
		plane_y_low = 8,
		plane_behind = 16, // w < 0
	};

	// lo / hi: the position box in [0..2] ([3..4]: the clamp dimensions, written here); constants: the transform constants'
	// words. Returns the planes the whole box is beyond (0: draw it). RSX thread only (one static register file).
	inline u32 evaluate(const program_t& p, const u32 (*constants)[4], f32* lo, f32* hi, f32 scale_x, f32 offset_x, f32 scale_y, f32 offset_y)
	{
		const u32 nl = 5u + p.vars;
		const u32 dims = 3u + p.vars;
		lo[3] = lo[4] = hi[3] = hi[4] = 0.f;

		static f32 reg[65][4][lane_count]; // every component is written before it is read: the slice's rule (prove)

		const auto load = [&](const src_t& s, u32 comp, f32* out)
		{
			if (s.type == RSX_VP_REGISTER_TYPE_TEMP)
			{
				const f32* r = reg[s.index][comp];
				out[0] = r[0];
				if (s.neg)
				{
					for (u32 l = 1; l < nl; l++) out[l] = -r[l];
				}
				else
				{
					for (u32 l = 1; l < nl; l++) out[l] = r[l];
				}
				return;
			}

			for (u32 l = 1; l < nl; l++) out[l] = 0.f;

			if (s.type == RSX_VP_REGISTER_TYPE_INPUT)
			{
				if (comp < 3)
				{
					out[0] = std::max(std::fabs(lo[comp]), std::fabs(hi[comp]));
					out[2 + comp] = s.neg ? -1.f : 1.f;
				}
				else
				{
					out[0] = 1.f;
					out[1] = s.neg ? -1.f : 1.f;
				}
				return;
			}

			const f32 c = std::bit_cast<f32>(constants[s.index][comp]);
			out[0] = std::fabs(c);
			out[1] = s.neg ? -c : c;
		};

		// An operand that does not depend on the input: its value and magnitude
		const auto scalar = [&](const src_t& s, u32 comp, f32& value, f32& mag)
		{
			if (s.type == RSX_VP_REGISTER_TYPE_TEMP)
			{
				const f32* r = reg[s.index][comp];
				value = s.neg ? -r[1] : r[1];
				mag = r[0];
			}
			else if (s.type == RSX_VP_REGISTER_TYPE_INPUT)
			{
				value = s.neg ? -1.f : 1.f; // w
				mag = 1.f;
			}
			else
			{
				const f32 c = std::bit_cast<f32>(constants[s.index][comp]);
				value = s.neg ? -c : c;
				mag = std::fabs(c);
			}
		};

		const auto lowest = [&](const f32* g) -> f32
		{
			f32 r = g[1];
			for (u32 d = 0; d < dims; d++) r += std::min(g[2 + d] * lo[d], g[2 + d] * hi[d]);
			return r;
		};

		const auto highest = [&](const f32* g) -> f32
		{
			f32 r = g[1];
			for (u32 d = 0; d < dims; d++) r += std::max(g[2 + d] * lo[d], g[2 + d] * hi[d]);
			return r;
		};

		for (const op_t& op : p.ops)
		{
			const u32 hit = op.mask[0] | op.mask[1];
			f32 res[4][lane_count];
			f32 a[lane_count], b[lane_count];
			f32 k = 0.f, kmag = 0.f;

			switch (op.kind)
			{
			case RSX_VEC_OPCODE_MOV:
			{
				for (u32 c = 0; c < 4; c++)
				{
					if (hit & (1u << c)) load(op.s[0], op.s[0].swz[c], res[c]);
				}
				break;
			}
			case RSX_VEC_OPCODE_ADD:
			{
				for (u32 c = 0; c < 4; c++)
				{
					if (!(hit & (1u << c))) continue;
					load(op.s[0], op.s[0].swz[c], a);
					load(op.s[1], op.s[1].swz[c], b);
					for (u32 l = 0; l < nl; l++) res[c][l] = a[l] + b[l];
				}
				break;
			}
			case RSX_VEC_OPCODE_MUL:
			case RSX_VEC_OPCODE_MAD:
			{
				for (u32 c = 0; c < 4; c++)
				{
					if (!(hit & (1u << c))) continue;
					const u32 side = (op.scalar0 >> c) & 1; // 1: source 0 is the constant side, source 1 the other
					load(op.s[side], op.s[side].swz[c], a);
					scalar(op.s[side ^ 1], op.s[side ^ 1].swz[c], k, kmag);
					res[c][0] = a[0] * kmag;
					for (u32 l = 1; l < nl; l++) res[c][l] = a[l] * k;
					if (op.kind == RSX_VEC_OPCODE_MAD)
					{
						load(op.s[2], op.s[2].swz[c], b);
						for (u32 l = 0; l < nl; l++) res[c][l] += b[l];
					}
				}
				break;
			}
			case RSX_VEC_OPCODE_MIN:
			case RSX_VEC_OPCODE_MAX:
			{
				const bool is_min = op.kind == RSX_VEC_OPCODE_MIN;
				for (u32 c = 0; c < 4; c++)
				{
					if (!(hit & (1u << c))) continue;
					const u32 side = (op.scalar0 >> c) & 1;
					scalar(op.s[side ^ 1], op.s[side ^ 1].swz[c], k, kmag);
					for (u32 l = 1; l < nl; l++) res[c][l] = 0.f;

					if (op.var[c] == no_reg)
					{
						// both sides constant
						f32 k2 = 0.f, k2mag = 0.f;
						scalar(op.s[side], op.s[side].swz[c], k2, k2mag);
						res[c][0] = std::max(kmag, k2mag);
						res[c][1] = is_min ? std::min(k, k2) : std::max(k, k2);
						continue;
					}

					load(op.s[side], op.s[side].swz[c], a);
					const f32 widen = slack * a[0] + tiny;
					const f32 from = lowest(a) - widen;
					const f32 to = highest(a) + widen;
					const u32 dim = 3u + op.var[c];
					lo[dim] = is_min ? std::min(from, k) : std::max(from, k);
					hi[dim] = is_min ? std::min(to, k) : std::max(to, k);
					res[c][0] = std::max(a[0], kmag);
					res[c][2 + dim] = 1.f;
				}
				break;
			}
			default: // DP3, DPH, DP4
			{
				f32 acc[lane_count]{};
				const u32 terms = op.kind == RSX_VEC_OPCODE_DP4 ? 4u : 3u;
				for (u32 j = 0; j < terms; j++)
				{
					const u32 side = (op.scalar0 >> j) & 1;
					load(op.s[side], op.s[side].swz[j], a);
					scalar(op.s[side ^ 1], op.s[side ^ 1].swz[j], k, kmag);
					acc[0] += a[0] * kmag;
					for (u32 l = 1; l < nl; l++) acc[l] += a[l] * k;
				}
				if (op.kind == RSX_VEC_OPCODE_DPH)
				{
					load(op.s[1], op.s[1].swz[3], b);
					for (u32 l = 0; l < nl; l++) acc[l] += b[l];
				}
				for (u32 c = 0; c < 4; c++)
				{
					if (hit & (1u << c)) std::memcpy(res[c], acc, sizeof(f32) * nl);
				}
				break;
			}
			}

			// The whole right-hand side first, then the masked write (a destination may be one of the sources)
			for (u32 d = 0; d < 2; d++)
			{
				if (op.dst[d] == no_reg) continue;
				for (u32 c = 0; c < 4; c++)
				{
					if (op.mask[d] & (1u << c)) std::memcpy(reg[op.dst[d]][c], res[c], sizeof(f32) * nl);
				}
			}
		}

		const f32* px = reg[reg_output0][0];
		const f32* py = reg[reg_output0][1];
		const f32* pw = reg[reg_output0][3];
		f32 xs[lane_count], ys[lane_count], g[lane_count];
		xs[0] = std::fabs(scale_x) * px[0] + std::fabs(offset_x) * pw[0];
		ys[0] = std::fabs(scale_y) * py[0] + std::fabs(offset_y) * pw[0];
		for (u32 l = 1; l < nl; l++)
		{
			xs[l] = scale_x * px[l] + offset_x * pw[l];
			ys[l] = scale_y * py[l] + offset_y * pw[l];
		}

		const f32 mag_x = xs[0] + pw[0];
		const f32 mag_y = ys[0] + pw[0];
		if (!(mag_x < 1e30f) || !(mag_y < 1e30f))
		{
			return 0; // not finite (a NaN fails every compare below too), or past what float32 carries with room
		}

		u32 planes = 0;
		g[0] = 0.f;
		for (u32 l = 1; l < nl; l++) g[l] = xs[l] - pw[l];
		if (lowest(g) > slack * mag_x + tiny) planes |= plane_x_high;
		for (u32 l = 1; l < nl; l++) g[l] = -xs[l] - pw[l];
		if (lowest(g) > slack * mag_x + tiny) planes |= plane_x_low;
		for (u32 l = 1; l < nl; l++) g[l] = ys[l] - pw[l];
		if (lowest(g) > slack * mag_y + tiny) planes |= plane_y_high;
		for (u32 l = 1; l < nl; l++) g[l] = -ys[l] - pw[l];
		if (lowest(g) > slack * mag_y + tiny) planes |= plane_y_low;
		for (u32 l = 1; l < nl; l++) g[l] = -pw[l];
		if (lowest(g) > slack * pw[0] + tiny) planes |= plane_behind;
		return planes;
	}

	// What stopped a draw with a proven program before its geometry was looked at (the renderer's state, VKGSRender::end)
	enum gate_t : u32
	{
		g_none = 0,
		g_capture,     // a frame capture is recording
		g_query,       // an occlusion query / zcull report is open or due
		g_probe,       // SP2 / SP3 (HOVER) read this draw's state
		g_barrier,     // the depth surface's cyclic barrier is pending
		g_inherit,     // a bound surface still has contents to inherit (its write barrier does work)
		g_clip_planes, // user clip planes
		g_polygon,     // points or lines (primitive or polygon mode): they have width
		g_count
	};

	inline const char* const gate_names[g_count] =
	{
		"", "frame capture", "occlusion query", "SP2/SP3 probe", "cyclic barrier", "surface inherits", "user clip planes", "points or lines"
	};
}
