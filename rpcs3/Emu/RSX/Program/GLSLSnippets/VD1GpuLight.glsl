R"(
#version 450
// vanillad1 X300.2: Destiny's deferred lighting SPU job (spu_deferred_lighting_job) as one compute pass.
// One workgroup = one 32x24 tile, one invocation = one pixel. Port of re/notes/X300.2/oracle.py.
// One storage buffer holds everything (32-bit words, host order); the push block gives the offsets.
// X467.2: VD1_SCALED 1 = the variant for a resolution-scaled frame: w x h (P+0x64 / +0x68) are the host size, the last tile
// row / column may be partial (780 / 24 = 32.5 at 125 %; its invocations outside take part in the barriers and nothing else),
// the push block's last two words move the rays by the host pixel centres. VD1_SCALED 0 = the guest-size pass, as before.
// X527.18 GL1: VD1_IMG 1 = depth, G-buffer A and the NV0039 source read from their surfaces as sampled images (texelFetch of
// a UNORM8 texel, the byte back by round(x * 255): exact) instead of copies into the buffer; far tiles write G-buffer A's
// word back into o_g so the copy out leaves them as they were. VD1_IMG 2 = also the light target's far tiles from its image
// (f16 -> f32 -> packHalf2x16), so its copy in goes too. VD1_IMG 0 = the buffers, as before.
#define VD1_VK %vk
#define VD1_SCALED %scaled
// X541: VD1_GTILE 1 (VANILLAD1_GPU_LIGHT_GUEST_TILE) = with VD1_SCALED, a tile is far (left alone) only when the guest 32x24 tile(s)
// under it are: the SPU job's own test; 0 = the host tile's own far test, as before
#define VD1_GTILE %gtile
#define VD1_IMG %img
// X527.18 SP16: VD1_STORE 1 = the light target and G-buffer A's pair stored straight into their surfaces (the two bindings after
// the samplers: an R32_UINT view of G-buffer A, an R32G32_UINT view of the light target; surfaces made with STORAGE usage and a mutable
// format under VANILLAD1_GPU_LIGHT_STORE=1) instead of into the buffer for a copy out
#define VD1_STORE %store
// X527.18 GL2: VD1_POWLUT 1 = c and d (spu_pow of the 8-bit buffer's byte, squared) from a 256 x 2 table at o_lut that this
// shader fills itself in a one-group dispatch with flags bit 4 (the same code on the same 256 inputs: bit-equal); 0 = per pixel
#define VD1_POWLUT %powlut
// X527.18 GL3: VD1_QUAD 1 = each light's quad gate (the 4 pixels of a row group OR their two bits, the SPU's 4-lane rule)
// by subgroupClusteredOr(bits, 4) instead of a shared word and a tile-wide barrier at every light. Exact when the quad is one
// cluster of its subgroup: each tile checks that once (clustered min / max of the invocation index) and takes the barrier
// path otherwise. The host picks it only with clustered subgroup ops in compute and a subgroup of 4 or more.
#define VD1_QUAD %quad
#if VD1_QUAD
#extension GL_KHR_shader_subgroup_clustered : require
#endif
// X527.18 SP15: VD1_EARLY 1 (with VD1_LSH) = lights that cannot reach any pixel of the group leave the list (vd1_unreached)
#define VD1_EARLY %early
// X527.18 SP14: VD1_SPLIT 1 = a 32 x 24 tile as three groups of 32 x 8 (the host dispatches 3 x the rows): each group takes
// the whole tile's depth range (its own row and the two others') and so the same light list, and the quads are 4 pixels of a
// row: the same result in groups a third the size (finer occupancy steps, a barrier waits for 8 warps, not 24)
#define VD1_SPLIT %split
#if VD1_SPLIT
#define VD1_LYI 8
#define VD1_NQ 64u
#define VD1_NI 256u
#else
#define VD1_LYI 24
#define VD1_NQ 192u
#define VD1_NI 768u
#endif
layout(local_size_x = 32, local_size_y = VD1_LYI, local_size_z = 1) in;
#if VD1_VK
layout(set = 0, binding = 0, std430) buffer ssbo0 { uint data[]; };
layout(push_constant) uniform push_block {
#else
layout(std430, binding = 0) buffer ssbo0 { uint data[]; };
layout(std140, binding = 0) uniform push_block {
#endif
	uint o_z;      // linear depth, f32 bits, w x h
	uint o_g;      // G-buffer word A<<24|R<<16|G<<8|B (in), the 2 x FP16 write-back (out, lit tiles)
	uint o_m;      // the 8-bit buffer, 4 bytes a word, little-endian, pitch w
	uint o_l;      // the light target, 2 words a texel (packHalf2x16(R,G), packHalf2x16(B,A)), in place
	uint o_p;      // the slot's 0x280-B parameter block
	uint o_lt;     // the light records, 60 words each
	uint o_t;      // the static 0x9350-B table (TAB, KPAIRS at word 8960, CURVE at word 8980)
	uint n_lights;
	uint flags;    // bit 0: write the light target, bit 1: write the G-buffer pair
	uint o_lut;    // the 8-bit buffer's lookup: 256 x (c = s^P+0x1cc, d = s^P+0x16c), s = max((i/255)^2, 1e-4)
	uint bias_x;   // X467.2, VD1_SCALED: f32 bits, the rays' sub-pixel offset at the host size, 0.5 - 0.5 * W / w (unused otherwise)
	uint bias_y;   // the same for H / h
};

#if VD1_IMG
// flags bit 2: the 8-bit buffer's byte from img_x (the NV0039 source) at bit (flags >> 16) & 31 of its word; else from o_m
#if VD1_VK
layout(set = 0, binding = 1) uniform sampler2D img_z;
layout(set = 0, binding = 2) uniform sampler2D img_g;
layout(set = 0, binding = 3) uniform sampler2D img_x;
#if VD1_IMG == 2
layout(set = 0, binding = 4) uniform sampler2D img_l;
#endif
#else
layout(binding = 1) uniform sampler2D img_z;
layout(binding = 2) uniform sampler2D img_g;
layout(binding = 3) uniform sampler2D img_x;
#if VD1_IMG == 2
layout(binding = 4) uniform sampler2D img_l;
#endif
#endif
#if VD1_STORE   // (only with VD1_IMG: the host makes it VD1_IMG 1)
// the bindings right after the samplers (the host's numbers, %sbg / %sbl: a descriptor table needs 0 .. N-1 without a gap)
#if VD1_VK
layout(set = 0, binding = %sbg, r32ui) uniform writeonly uimage2D img_go;
layout(set = 0, binding = %sbl, rg32ui) uniform writeonly uimage2D img_lo;
#else
layout(binding = %sbg, r32ui) uniform writeonly uimage2D img_go;
layout(binding = %sbl, rg32ui) uniform writeonly uimage2D img_lo;
#endif
#endif
// a B8G8R8A8_UNORM texel as the host word a copy to a buffer gives (bytes B, G, R, A)
uint word8888(vec4 c)
{
	const uvec4 b = uvec4(round(clamp(c, 0.0, 1.0) * 255.0));
	return (b.a << 24) | (b.r << 16) | (b.g << 8) | b.b;
}
#endif

shared uint s_zmin, s_zmax;
#if VD1_SCALED && VD1_GTILE
shared uint s_gzmin;   // X541: the guest 32x24 tile(s) under this host tile: their depth minimum (the SPU job's far test)
#endif
shared uint s_vis[8];
shared uint s_qa[VD1_NQ];
shared uint s_q[3][VD1_NQ];
#if VD1_QUAD
shared uint s_qbad;   // X527.18 GL3: a quad of this tile is not one cluster of 4: the barrier path
#endif

float P(uint off) { return uintBitsToFloat(data[o_p + (off >> 2)]); }
vec3 P3(uint off) { return vec3(P(off), P(off + 4u), P(off + 8u)); }
float LF(uint l, uint k) { return uintBitsToFloat(data[o_lt + l * 60u + k]); }
vec3 L3(uint l, uint k) { return vec3(LF(l, k), LF(l, k + 1u), LF(l, k + 2u)); }
float TB(uint i) { return uintBitsToFloat(data[o_t + i]); }

// X527.18 SP13: VD1_LSH 1 = the per-light loop walks the tile's visible lights as a compacted list (s_map, in light order)
// and reads the first VD1_LSH_CAP records from shared memory, copied once a tile (the rest from the buffer): the same words,
// so the same result; the loop no longer tests every light's bit, nor waits on dependent buffer loads at every light.
// The loop body reads a record's word k as RX(k) (FX a float, F3X three): with VD1_LSH 0 exactly LF / L3, as before.
#define VD1_LSH %lsh
#if VD1_LSH
#define VD1_LSH_CAP 64u
shared uint s_map[200];
shared uint s_rec[64 * 60];
uint RS(uint ls, uint l, uint k) { return ls < VD1_LSH_CAP ? s_rec[ls * 60u + k] : data[o_lt + l * 60u + k]; }
#define RX(k) RS(ls, l, (k))
#else
#define RX(k) data[o_lt + l * 60u + (k)]
#endif
#define FX(k) uintBitsToFloat(RX(k))
#define F3X(k) vec3(FX(k), FX((k) + 1u), FX((k) + 2u))

#if VD1_EARLY
shared uint s_keep[8];
// The box of every position a pixel of the group can reconstruct: pos = cam + depth * ray, ray bilinear in (u, v) over
// the group's pixel rectangle (its extremes at the rectangle's corners) and depth in the tile's range [zmin, zmax] (the
// words' low byte cleared: the true maximum is at most 2^-15 above), so each coordinate's extremes are among the four
// corner rays times the two depths. Nothing per pixel is touched (the per-pixel arithmetic compiles as before).
void vd1_group_box(float u0, float u1, float v0, float v1, float d0, float d1, out vec3 bmin, out vec3 bmax)
{
	const vec3 cam = P3(0x110u);
	const vec3 A = P3(0xc0u), B = P3(0xd0u), C = P3(0xe0u), D = P3(0xf0u);
	const vec3 r00 = (A * (1.0 - u0) + B * u0) * (1.0 - v0) + (C * (1.0 - u0) + D * u0) * v0;
	const vec3 r10 = (A * (1.0 - u1) + B * u1) * (1.0 - v0) + (C * (1.0 - u1) + D * u1) * v0;
	const vec3 r01 = (A * (1.0 - u0) + B * u0) * (1.0 - v1) + (C * (1.0 - u0) + D * u0) * v1;
	const vec3 r11 = (A * (1.0 - u1) + B * u1) * (1.0 - v1) + (C * (1.0 - u1) + D * u1) * v1;
	const vec3 rmin = min(min(r00, r10), min(r01, r11)), rmax = max(max(r00, r10), max(r01, r11));
	bmin = cam + min(min(d0 * rmin, d0 * rmax), min(d1 * rmin, d1 * rmax));
	bmax = cam + max(max(d0 * rmin, d0 * rmax), max(d1 * rmin, d1 * rmax));
}
// True only when light l gives att = 0 on every pixel of the box: att = sat(|dl| * +0x2c + +0x3c)^2 * (spot, clip and
// lane factors, none of which can make 0 positive), and with +0x2c < 0 the falloff is 0 wherever |dl| * -k11 >= k15.
// |dl| >= the box's distance to the light's point (LP; a capsule's point LP + Dn * t, |t| <= |hw|, inside LP +- |Dn| hw)
// less the rounding of pos, ray and dl (m: 1e-4 of the coordinates' size, ~800 x a few ulps), and a 0.1 % margin on the
// product. Anything not finite fails a comparison and keeps the light.
bool vd1_unreached(uint l, vec3 bmin, vec3 bmax)
{
	const float k11 = LF(l, 11u), k15 = LF(l, 15u);
	if (!(k11 < 0.0)) return false;
	const uint t = data[o_lt + l * 60u + 51u] >> 24;
	const vec3 LP = L3(l, 8u);
	const vec3 e = (t >= 2u && t <= 5u) ? abs(L3(l, 52u)) * abs(LF(l, 55u)) : vec3(0.0);
	const vec3 gap = max(max((LP - e) - bmax, bmin - (LP + e)), vec3(0.0));
	const vec3 ab = max(abs(bmin), abs(bmax));
	const float big = max(max(ab.x, ab.y), ab.z) + max(max(abs(LP.x), abs(LP.y)), abs(LP.z)) + max(max(e.x, e.y), e.z);
	const float dlow = length(gap) - (1e-4 * big + 1e-6);
	return dlow > 0.0 && (dlow * (-k11)) * 0.999 > k15 + 1e-6;
}
#endif
float sat(float x) { return clamp(x, 0.0, 1.0); }
float dot3(vec3 a, vec3 b) { return a.z * b.z + (a.y * b.y + a.x * b.x); }

const vec4 LUT8[8] = vec4[8](
	vec4(-0.0, 0.037037, -0.0, 0.0),
	vec4(0.13270199, 0.006273, 0.002531, -7.1e-05),
	vec4(0.28589299, -0.002873, 0.001772, -2.0e-05),
	vec4(0.42568401, -0.000989, 0.000493, 2.6e-05),
	vec4(0.56427503, 0.000201, -2.0e-06, 3.3e-05),
	vec4(0.70318103, 0.000598, -0.000143, 2.7e-05),
	vec4(0.84124100, 0.000556, -0.00012, 1.9e-05),
	vec4(0.98002899, 0.000319, -7.8e-05, 1.2e-05));
vec4 lut8(float k)
{
	float x = 7.0 - k * 7.0;
	int i = int(clamp(floor(x), 0.0, 7.0));
	float fr = x - float(i);
	return LUT8[min(i + 1, 7)] * fr + (1.0 - fr) * LUT8[i];
}

// 0x08120's pow for the 8-bit buffer's lookup (bit-exact in f32): log2 by a polynomial in the mantissa, then e^x by
// its Taylor series after an integer split that biases negative exponents by -4 (so ~1 % below pow() at the far end)
float spu_pow(float s, float p)
{
	const int xi = floatBitsToInt(max(s, uintBitsToFloat(0x38d1b717u)));
	const int e = ((xi >> 23) & 255) - 127;
	const float f = intBitsToFloat(xi - (e << 23)) - 1.0;
	const float r34 = f * (f * uintBitsToFloat(0x3ef5162du) + uintBitsToFloat(0xbf389e54u)) + uintBitsToFloat(0x3fb8aa10u);
	const float r10 = f * (f * (f * (f * uintBitsToFloat(0xbc188b0du) + uintBitsToFloat(0x3d5541c9u)) + uintBitsToFloat(0xbe0cd4fdu))
		+ uintBitsToFloat(0x3e77adbdu)) + uintBitsToFloat(0xbeb1d206u);
	const float y = p * (((f * f) * (f * f) * r10 + f * r34) + float(e));
	const int ei = int(y + (y < 0.0 ? -4.0 : 0.0));
	const float t = (float(ei) - y) * uintBitsToFloat(0x3f317218u);
	const float a = t * (t * (t * uintBitsToFloat(0xbe2aaa4fu) + uintBitsToFloat(0x3efffffdu)) - 1.0) + 1.0;
	const float b = t * (t * (t * uintBitsToFloat(0xb9142e40u) + uintBitsToFloat(0x3aae4f6fu)) + uintBitsToFloat(0xbc08026du)) + uintBitsToFloat(0x3d2aa0e5u);
	return ldexp((t * t) * (t * t) * b + a, ei);
}

// 0x0a780 / 0x09588's shared terms: H = normalize(L + V); Cv over sqrt(1 - N.H); Tb from the table; inv = 1/(|L+V|^2 + 0.3)
void brdf(vec3 N, vec3 V, vec3 L, uint mat, float a, float b, out float Cv, out float Tb, out float inv)
{
	vec3 h = L + V;
	float l2 = dot3(h, h);
	float ndh = dot3(N, h * inversesqrt(l2));
	float u = sat(sqrt(1.0 - sat(ndh)));
	float u31 = u * 31.0; uint i = uint(u31); float fr = u31 - float(i);
	uint ci = mat * 32u + i;
	Cv = TB(8980u + min(ci + 1u, 319u)) * fr + TB(8980u + ci) * (1.0 - fr);
	uint ti = mat * 896u + i * 28u + uint(15.0 - a * 15.0);
	Tb = (TB(min(ti + 28u, 8959u)) * fr + TB(ti) * (1.0 - fr)) * b;
	inv = 1.0 / (l2 + 0.3);
}

float plane(float nx, float ny, float tt, float nn, vec3 p, float r)
{
	float inv = 1.0 / sqrt(nn + tt * tt);
	return (nx * inv) * p.x + (ny * inv) * p.y + (tt * inv) * p.z + r;
}
bool out_of(float nx, float ny, float tt, float nn, vec3 p0, float r0, vec3 p1, float r1, bool two)
{
	return plane(nx, ny, tt, nn, p0, r0) < 0.0 && (!two || plane(nx, ny, tt, nn, p1, r1) < 0.0);
}
// 0x0a150: type 0 a sphere, 2-5 a capsule, 8-9 a cone (apex radius 0), against the tile's 8 planes and depth range
bool visible(uint l, uint t, float X0, float X1, float Y0, float Y1, float zmin, float zmax)
{
	vec3 p0 = L3(l, 0u); float r = LF(l, 3u); vec3 p1 = L3(l, 5u);
	bool two = t >= 2u, cone = t >= 8u;
	float r0 = cone ? 0.0 : r;
	if (out_of(1.0, 0.0, X0, 1.0, p0, r0, p1, r, two) || out_of(-1.0, 0.0, -X1, 1.0, p0, r0, p1, r, two) ||
		out_of(0.0, 1.0, Y0, 1.0, p0, r0, p1, r, two) || out_of(0.0, -1.0, -Y1, 1.0, p0, r0, p1, r, two) ||
		out_of(1.0, 1.0, X0 + Y0, 2.0, p0, r0, p1, r, two) || out_of(-1.0, -1.0, -X1 - Y1, 2.0, p0, r0, p1, r, two) ||
		out_of(1.0, -1.0, X0 - Y1, 2.0, p0, r0, p1, r, two) || out_of(-1.0, 1.0, -X1 + Y0, 2.0, p0, r0, p1, r, two))
		return false;
	float zfar = two ? max(p1.z + r, cone ? p0.z : p0.z + r) : p0.z + r;
	float znear = two ? min(p1.z - r, cone ? p0.z : p0.z - r) : p0.z - r;
	return !(-zmax > zfar) && !(znear > -zmin);
}

// 0x09ad8: the ambient's front lobe around the light's axis A.xyz (wrap A.w), colour B.xyz, specular weight B.w, times att
void fill_lobe(vec3 N, vec3 V, uint mat, float a, float b, float att, uint l, uint ls, uint o, float kx, float ky, inout vec4 acc)
{
	const vec3 A3 = F3X(o), B3 = F3X(o + 4u);
	const float w = FX(o + 3u);
	const vec4 co = lut8(w);
	const float ndl = dot3(A3, N);
	const float front = sat(ndl * w + (0.5 - w * 0.5));
	acc.rgb += ((B3 * (front * front)) * att) * kx;
	const vec3 h = A3 + V;
	const float u = sat(sqrt(sat(1.0 - dot3(N, h * inversesqrt(dot3(h, h))))));
	const float u31 = u * 31.0; const uint i = uint(u31); const float fr = u31 - float(i);
	const float rr = 15.0 - a * 15.0;
	const float poly = (rr * rr * rr) * co.w + ((rr * rr) * co.z + (rr * co.y + co.x));
	const uint idx = mat * 896u + i * 28u + uint(sat(poly) * 27.0);
	const float T = TB(min(idx + 28u, 8959u)) * fr + TB(idx) * (1.0 - fr);
	acc.a += ((FX(o + 7u) * ((T * b) * sat(ndl))) * att) * ky;
}

bool handled(uint t) { return t <= 5u || t == 8u || t == 9u; }

void main()
{
#if VD1_POWLUT
	if ((flags & 16u) != 0u)
	{
		// X527.18 GL2: the table pass (one group): entry i = the per-pixel code's c, d for the byte i
		const uint i = gl_LocalInvocationIndex;
		if (gl_WorkGroupID.x == 0u && gl_WorkGroupID.y == 0u && i < 256u)
		{
			const float sm = (float(i) / 255.0) * (float(i) / 255.0);
			const float c = spu_pow(sm, P(0x1ccu)), d = spu_pow(sm, P(0x16cu));
			data[o_lut + i * 2u] = floatBitsToUint(c);
			data[o_lut + i * 2u + 1u] = floatBitsToUint(d);
		}
		return;
	}
#endif
	const uint w = floatBitsToUint(P(0x64u)), hh = floatBitsToUint(P(0x68u));
	const uvec2 g = gl_GlobalInvocationID.xy;
	const uint li = gl_LocalInvocationIndex, lane = g.x & 3u;
	const uint qi = gl_LocalInvocationID.y * 8u + (gl_LocalInvocationID.x >> 2);
#if VD1_SCALED
	const bool inb = g.x < w && g.y < hh;   // false only in a partial tile
	const uint pix = inb ? g.y * w + g.x : 0u;
	const float bx = uintBitsToFloat(bias_x), by = uintBitsToFloat(bias_y);
#else
	const uint pix = g.y * w + g.x;
#endif
#if VD1_IMG
#if VD1_SCALED
	const ivec2 tc = inb ? ivec2(g) : ivec2(0);   // the texel of pix (the buffer path reads word 0 outside the frame)
#else
	const ivec2 tc = ivec2(g);
#endif
#endif
	if (li == 0u) { s_zmin = 0xffffffffu; s_zmax = 0u; }
#if VD1_SCALED && VD1_GTILE
	if (li == 0u) s_gzmin = 0xffffffffu;
#endif
	if (li < 8u) s_vis[li] = 0u;
#if VD1_EARLY
	if (li < 8u) s_keep[li] = 0u;
#endif
	if (li < VD1_NQ) { s_qa[li] = 0u; s_q[0][li] = 0u; s_q[1][li] = 0u; s_q[2][li] = 0u; }
#if VD1_QUAD
	if (li == 0u) s_qbad = 0u;
#endif
	barrier();
#if VD1_QUAD
	// every invocation active here: the cluster of 4 holding li must be li's quad (li 4k .. 4k + 3, k = li >> 2)
	if (subgroupClusteredMin(li, 4u) != (li & ~3u) || subgroupClusteredMax(li, 4u) != (li | 3u)) atomicOr(s_qbad, 1u);
#endif
#if VD1_IMG
	const uint zw = word8888(texelFetch(img_z, tc, 0));
#else
	const uint zw = data[o_z + pix];
#endif
#if VD1_SPLIT
	// X527.18 SP14: the tile's three 8-row bands: this invocation's column in each (its own word for its own band)
	const uint trow = gl_WorkGroupID.y / 3u, band = gl_WorkGroupID.y % 3u;
	for (uint j = 0u; j < 3u; ++j)
	{
		const uint yy = trow * 24u + j * 8u + gl_LocalInvocationID.y;
#if VD1_SCALED
		if (!(g.x < w && yy < hh)) continue;
#endif
#if VD1_IMG
		const uint zj = j == band ? zw : word8888(texelFetch(img_z, ivec2(int(g.x), int(yy)), 0));
#else
		const uint zj = j == band ? zw : data[o_z + yy * w + g.x];
#endif
		atomicMin(s_zmin, zj & 0xffffff00u);
		atomicMax(s_zmax, zj & 0xffffff00u);
	}
#else
	const uint trow = gl_WorkGroupID.y;
#if VD1_SCALED
	if (inb)
	{
		atomicMin(s_zmin, zw & 0xffffff00u);
		atomicMax(s_zmax, zw & 0xffffff00u);
	}
#else
	atomicMin(s_zmin, zw & 0xffffff00u);
	atomicMax(s_zmax, zw & 0xffffff00u);
#endif
#endif
	barrier();
	const float zmin = uintBitsToFloat(s_zmin), zmax = uintBitsToFloat(s_zmax);
	// 0x0571c: the job leaves a far tile alone (the whole group returns)
#if VD1_SCALED && VD1_GTILE
	bool vd1_far = !(55188.0 > zmin);
	// X541: only a host tile that is all far can differ: then the guest tile(s) under it decide (zmin is the same for the
	// whole group, so the barrier below is in uniform control flow; a tile with a near pixel does no extra work)
	if (vd1_far)
	{
		// X541: the job leaves a GUEST tile alone when all its 32x24 guest pixels are far; a host tile is a piece of one
		// (or, at a scale that is not a whole number, of up to four): their minimum over one sample a guest pixel (the
		// hand-off holds the guest depth resampled nearest, so the host texel of a guest pixel's centre is its depth)
		const float scx = 1.0 - 2.0 * bx, scy = 1.0 - 2.0 * by;   // W / w, H / h
		const uint gwid = uint(float(w) / scx + 0.5), ghei = uint(float(hh) / scy + 0.5);
		const uint hx0 = gl_WorkGroupID.x * 32u, hy0 = trow * 24u;
		const uint gtx0 = min(uint(floor((float(hx0) + 0.5) / scx)), gwid - 1u) / 32u, gty0 = min(uint(floor((float(hy0) + 0.5) / scy)), ghei - 1u) / 24u;
		const uint gtx1 = min(uint(floor((float(min(hx0 + 31u, w - 1u)) + 0.5) / scx)), gwid - 1u) / 32u;
		const uint gty1 = min(uint(floor((float(min(hy0 + 23u, hh - 1u)) + 0.5) / scy)), ghei - 1u) / 24u;
		for (uint ty = gty0; ty <= gty1; ++ty)
		for (uint tx = gtx0; tx <= gtx1; ++tx)
		for (uint j = 0u; j < uint(24 / VD1_LYI); ++j)
		{
			const uint gpx = tx * 32u + gl_LocalInvocationID.x, gpy = ty * 24u + j * uint(VD1_LYI) + gl_LocalInvocationID.y;
			if (gpx >= gwid || gpy >= ghei) continue;
			const uint hx = min(uint(floor((float(gpx) + 0.5) * scx)), w - 1u), hy = min(uint(floor((float(gpy) + 0.5) * scy)), hh - 1u);
#if VD1_IMG
			const uint zg = word8888(texelFetch(img_z, ivec2(int(hx), int(hy)), 0));
#else
			const uint zg = data[o_z + hy * w + hx];
#endif
			atomicMin(s_gzmin, zg & 0xffffff00u);
		}
		barrier();
		vd1_far = !(55188.0 > uintBitsToFloat(s_gzmin));
	}
	if (vd1_far)
#else
	if (!(55188.0 > zmin))
#endif
	{
#if VD1_IMG && !VD1_STORE
		// X527.18 GL1: no copy in: the far tile's words go into the buffer the copy out reads (SP16: the surface keeps them)
#if VD1_SCALED
		if (inb)
#endif
		{
			data[o_g + pix] = word8888(texelFetch(img_g, tc, 0));
#if VD1_IMG == 2
			const vec4 lv = texelFetch(img_l, tc, 0);
			data[o_l + pix * 2u] = packHalf2x16(lv.rg);
			data[o_l + pix * 2u + 1u] = packHalf2x16(lv.ba);
#endif
		}
#endif
		return;
	}
#if VD1_QUAD
	const bool qfast = s_qbad == 0u;   // the same for the whole tile (written before the barrier above)
#endif

	// ---- the tile's light list (0x0a150), one light per invocation
	if (li < n_lights)
	{
		const uint t = data[o_lt + li * 60u + 51u] >> 24;
		const float sx = P(0x80u), sy = P(0x94u), ox = P(0xa0u), oy = P(0xa4u);   // + the projection's off-centre terms
#if VD1_SCALED
		const float c0 = float(gl_WorkGroupID.x * 32u) + bx, r0 = float(trow * 24u) + by;
#else
		const float c0 = float(gl_WorkGroupID.x * 32u), r0 = float(trow * 24u);
#endif
		const float X0 = (((c0 / float(w)) * 2.0 - 1.0) + ox) / sx, X1 = ((((c0 + 32.0) / float(w)) * 2.0 - 1.0) + ox) / sx;
		const float Y0 = (oy - (((r0 + 24.0) / float(hh)) * 2.0 - 1.0)) / sy, Y1 = (oy - ((r0 / float(hh)) * 2.0 - 1.0)) / sy;
		if (handled(t) && visible(li, t, X0, X1, Y0, Y1, zmin, zmax)) atomicOr(s_vis[li >> 5], 1u << (li & 31u));
	}

	// ---- decode (0x07390)
	const float depth = uintBitsToFloat(zw);
#if VD1_SCALED
	const float u = (float(g.x) + bx) / float(w), v = (float(g.y) + by) / float(hh);
#else
	const float u = float(g.x) / float(w), v = float(g.y) / float(hh);
#endif
	const vec3 cam = P3(0x110u);
	const vec3 ray = (P3(0xc0u) * (1.0 - u) + P3(0xd0u) * u) * (1.0 - v) + (P3(0xe0u) * (1.0 - u) + P3(0xf0u) * u) * v;
	const vec3 pos = cam + depth * ray;
#if VD1_IMG
	const uint gw = word8888(texelFetch(img_g, tc, 0));   // here, not before the light list: one register less across it
#else
	const uint gw = data[o_g + pix];
#endif
	const vec3 rawn = vec3((gw >> 16) & 255u, (gw >> 8) & 255u, gw & 255u) * (2.0 / 255.0) - 1.0;
	const float ln = length(rawn);
	const vec3 N = rawn / ln;
	const float a = sat(4.0 * ln - 3.0);
	const vec3 dv = cam - pos;
	const float l2xy = dv.y * dv.y + dv.x * dv.x;
	const vec3 V = dv * inversesqrt(dv.z * dv.z + l2xy);
	const float f0 = sat(sqrt(l2xy) * P(0x19cu) + P(0x1acu));
	const uint mat = min(((gw >> 24) * 0xaabu) >> 16, 9u);
	const float sb = (15.0 - a * 15.0) * TB(8961u + mat * 2u) + TB(8960u + mat * 2u);
	const float b = sb * sb;
#if VD1_IMG
	const uint mk = (flags & 4u) != 0u ? (word8888(texelFetch(img_x, tc, 0)) >> ((flags >> 16) & 31u)) & 255u :
		(data[o_m + (pix >> 2)] >> (8u * (pix & 3u))) & 255u;
#else
	const uint mk = (data[o_m + (pix >> 2)] >> (8u * (pix & 3u))) & 255u;
#endif
#if VD1_POWLUT
	const float c = uintBitsToFloat(data[o_lut + mk * 2u]), d = uintBitsToFloat(data[o_lut + mk * 2u + 1u]);   // X527.18 GL2
#else
	const float sm = (float(mk) / 255.0) * (float(mk) / 255.0);
	const float c = spu_pow(sm, P(0x1ccu)), d = spu_pow(sm, P(0x16cu));   // (o_lut, the CPU's table: no longer read)
#endif

	// ---- hemisphere ambient (0x08410) and the sun pair's quad gate
	const vec3 D = P3(0x1c0u);
	const float kF = P(0x17cu), kB = P(0x18cu);
	const float ndl0 = dot3(D, N);
	const bool neg = (floatBitsToUint(ndl0) >> 31) != 0u;
	const vec3 S = P3(0x160u);
	const float nds = dot3(N, S);
#if VD1_SCALED
	if (inb)
#endif
	atomicOr(s_qa[qi], (neg ? (1u << lane) : 0u) | (nds > 0.0 ? 16u : 0u));
	barrier();
	const uint qa = s_qa[qi];
#if VD1_LSH
	// X527.18 SP13: the tile's visible lights in order (s_vis is complete since the barrier above), then their records
	uint vcnt = bitCount(s_vis[0]) + bitCount(s_vis[1]) + bitCount(s_vis[2]) + bitCount(s_vis[3]) +
		bitCount(s_vis[4]) + bitCount(s_vis[5]) + bitCount(s_vis[6]) + bitCount(s_vis[7]);
	if (vcnt != 0u)   // the same for the whole group: a group with no light skips the barriers
	{
#if VD1_EARLY
		// X527.18 SP15: a visible light whose falloff cannot reach any position of this group's box is left out of the
		// list: att = 0 on every pixel. Not for a depth range with a sign bit or not finite (the uint min / max of mixed signs).
		if (li < n_lights && (s_vis[li >> 5] & (1u << (li & 31u))) != 0u)
		{
			bool keep = true;
			if ((floatBitsToUint(zmax) >> 31) == 0u && zmax < 3.0e38)
			{
#if VD1_SCALED
				const float ub = bx, vb = by;
#else
				const float ub = 0.0, vb = 0.0;
#endif
				const uint x0 = gl_WorkGroupID.x * 32u, y0 = gl_WorkGroupID.y * uint(VD1_LYI);
				vec3 bmin, bmax;
				vd1_group_box((float(x0) + ub) / float(w), (float(x0 + 31u) + ub) / float(w), (float(y0) + vb) / float(hh),
					(float(y0 + uint(VD1_LYI) - 1u) + vb) / float(hh), zmin, zmax * 1.0001, bmin, bmax);
				keep = !vd1_unreached(li, bmin, bmax);
			}
			if (keep) atomicOr(s_keep[li >> 5], 1u << (li & 31u));
		}
		barrier();
		vcnt = bitCount(s_keep[0]) + bitCount(s_keep[1]) + bitCount(s_keep[2]) + bitCount(s_keep[3]) +
			bitCount(s_keep[4]) + bitCount(s_keep[5]) + bitCount(s_keep[6]) + bitCount(s_keep[7]);
#define VD1_LIST s_keep
#else
#define VD1_LIST s_vis
#endif
		if (li < n_lights && (VD1_LIST[li >> 5] & (1u << (li & 31u))) != 0u)
		{
			uint sl = bitCount(VD1_LIST[li >> 5] & ((1u << (li & 31u)) - 1u));
			for (uint j = 0u; j < (li >> 5); ++j) sl += bitCount(VD1_LIST[j]);
			s_map[sl] = li;
		}
		barrier();
		const uint nrec = min(vcnt, VD1_LSH_CAP) * 60u;
		for (uint i = li; i < nrec; i += VD1_NI) s_rec[i] = data[o_lt + s_map[i / 60u] * 60u + i % 60u];
		barrier();
	}
#endif
	const float front = sat(ndl0 * kF + (0.5 - kF * 0.5)), back = sat((0.5 - kB * 0.5) - ndl0 * kB);
	const vec3 CF = P3(0x190u) * f0 + P3(0x170u), CB = P3(0x1a0u) * f0 + P3(0x180u);
	vec4 acc;
	acc.rgb = CB * ((back * back) * c) + CF * ((front * front) * c);
	{
		const vec3 Hh = normalize(D * (neg ? -1.0 : 1.0) + V);
		const float uu = sat(sqrt(sat(1.0 - dot3(N, Hh))));
		const float u31 = uu * 31.0; const uint i = uint(u31); const float fr = u31 - float(i);
		const vec4 cF = lut8(kF), cB = lut8(kB);
		const vec4 co = vec4((qa & 1u) != 0u ? cB.x : cF.x, (qa & 2u) != 0u ? cB.y : cF.y,
			(qa & 4u) != 0u ? cB.z : cF.z, (qa & 8u) != 0u ? cB.w : cF.w);   // lane k of the quad supplies coefficient k
		const float rr = 15.0 - a * 15.0;
		const float poly = (rr * rr * rr) * co.w + ((rr * rr) * co.z + (rr * co.y + co.x));
		const uint idx = mat * 896u + i * 28u + uint(sat(poly) * 27.0);
		const float T = TB(min(idx + 28u, 8959u)) * fr + TB(idx) * (1.0 - fr);
		const float spec = neg ? P(0x1bcu) * f0 + P(0x1b4u) : P(0x1b8u) * f0 + P(0x1b0u);
		acc.a = spec * (((T * b) * abs(ndl0)) * c);
	}
	float hi = 0.0, lo = 0.0;
	if ((qa & 16u) != 0u)
	{
		float Cv, Tb, inv;
		brdf(N, V, S, mat, a, b, Cv, Tb, inv);
		const float sn = sat(nds);
		hi = (sn * Cv) * d; lo = ((inv * sn) * Tb) * d;
	}

	// ---- per light (type functions via LS 0xdd40, the N.L gate 0x0a908, accumulate 0x09588)
	const bool bit5 = ((zw >> 5) & 1u) != 0u;
	const uint dbg = (flags >> 8) & 15u;   // test bench only: 1 ambient alone, 2 (N, a) * 4, 3 pos / 64
	if (dbg == 2u) acc = vec4(N, a) * 4.0;
	if (dbg == 4u) acc = vec4(hi, lo, d, c / 3.0) * 4.0;
	if (dbg == 3u) acc = vec4(pos / 64.0, depth / 64.0) * vec4(4.0, 4.0, 4.0, 4.0 / 3.0);
	uint k = 0u;
#if VD1_LSH
	for (uint ls = 0u; ls < (dbg == 0u ? vcnt : 0u); ++ls)
	{
		const uint l = s_map[ls];
#else
	for (uint l = 0u; l < (dbg == 0u ? n_lights : 0u); ++l)
	{
		if ((s_vis[l >> 5] & (1u << (l & 31u))) == 0u) continue;
		const uint ls = 0u;
#endif
		const uint tw = RX(51u);
		const uint t = tw >> 24, ce = (tw >> 8) & 255u, cf = tw & 255u;
		const vec3 LP = F3X(8u);
		vec3 dl;
		if (t >= 2u && t <= 5u)
		{
			const vec3 Dn = F3X(52u); const float hw = abs(FX(55u));
			const float s0 = ((0.0 - LP.x * Dn.x) - LP.y * Dn.y) - LP.z * Dn.z;
			const float tp = Dn.z * pos.z + (Dn.y * pos.y + (Dn.x * pos.x + s0));
			dl = Dn * clamp(tp, -hw, hw) + LP - pos;
		}
		else dl = LP - pos;
		const float d2 = dot3(dl, dl), rs = inversesqrt(d2);
		const vec3 Lv = dl * rs;
		const float fall = sat((rs * d2) * FX(11u) + FX(15u));
		float att = fall * fall;
		if (t == 4u || t == 5u || t == 8u || t == 9u)
		{
			const vec3 E = t <= 5u ? F3X(56u) : F3X(52u);
			att *= sat((((0.0 - E.x * Lv.x) - E.y * Lv.y) - E.z * Lv.z) * FX(36u) + FX(37u));
		}
		if (t == 1u || t == 3u || t == 5u || t == 9u)   // the odd types: the even type's shape and two clip planes
		{
			const float p1 = pos.z * FX(42u) + (pos.y * FX(41u) + (pos.x * FX(40u) + FX(43u)));
			const float p2 = pos.z * FX(46u) + (pos.y * FX(45u) + (pos.x * FX(44u) + FX(47u)));
			if (!(p1 > 0.0 && p2 > 0.0)) att = 0.0;
		}
		const bool lo_m = (((ce & 15u) >> (3u - lane)) & 1u) != 0u, hi_m = (((ce >> 4) >> (3u - lane)) & 1u) != 0u;
		if (!((bit5 != lo_m) || hi_m)) att = 0.0;
		const float ndl = dot3(N, Lv);
		const uint bits = (att > 0.0 ? 1u : 0u) | (ndl > 0.0 ? 2u : 0u);
#if VD1_QUAD
		uint qb;
		if (qfast)
		{
			// X527.18 GL3: the quad's OR from its own cluster: no shared word, no wait for the tile (a quad's four pixels take
			// the same branches around here: its qb decides them)
#if VD1_SCALED
			qb = subgroupClusteredOr(inb ? bits : 0u, 4u);
#else
			qb = subgroupClusteredOr(bits, 4u);
#endif
		}
		else
		{
			// the stock gate below, for a tile whose quads are not clusters
			const uint q = k % 3u; k++;
#if VD1_SCALED
			if (bits != 0u && inb) atomicOr(s_q[q][qi], bits);
#else
			if (bits != 0u) atomicOr(s_q[q][qi], bits);
#endif
			barrier();
			qb = s_q[q][qi];
			if (li < VD1_NQ) s_q[(q + 2u) % 3u][li] = 0u;
		}
#else
		const uint q = k % 3u; k++;
#if VD1_SCALED
		if (bits != 0u && inb) atomicOr(s_q[q][qi], bits);
#else
		if (bits != 0u) atomicOr(s_q[q][qi], bits);
#endif
		barrier();
		const uint qb = s_q[q][qi];
		if (li < VD1_NQ) s_q[(q + 2u) % 3u][li] = 0u;   // read last round, written again two rounds on
#endif
		if ((qb & 1u) == 0u) continue;
		const float kx = FX(48u), ky = FX(49u);
		// +0xcf bit 0 (0x05bd4): no N.L gate, back-facing quads still get the +0x30 term
		if ((qb & 2u) != 0u || (cf & 1u) != 0u)
		{
			float Cv, Tb, inv;
			brdf(N, V, Lv, mat, a, b, Cv, Tb, inv);
			const float sn = sat(ndl);
			acc.rgb += ((sn * Cv * F3X(16u) + F3X(12u)) * att) * kx;
			acc.a += ((((inv * sn) * Tb) * FX(19u)) * att) * ky;
		}
		// +0xcd bit 0 (0x05c94) / bit 1 (0x05ce0): a fill lobe (0x09ad8) around +0x50 / +0x70, colour +0x60 / +0x80
		const uint cd = (tw >> 16) & 255u;
		if ((cd & 1u) != 0u) fill_lobe(N, V, mat, a, b, att, l, ls, 20u, kx, ky, acc);
		if ((cd & 2u) != 0u) fill_lobe(N, V, mat, a, b, att, l, ls, 28u, kx, ky, acc);
	}

	if (mat == 9u) { acc.a = 0.0; lo = 0.0; }   // material 9: no specular (every lit dump pixel: the SPU writes 0 in A and the pair's low half)
#if VD1_SCALED
	if (!inb) return;
#endif
#if VD1_STORE
	// X527.18 SP16: straight into the two surfaces (uint views of their texels: the same bits a copy of the words gives);
	// a far tile and anything not written keep the surface's own content, so neither needs a copy in or out
	if ((flags & 1u) != 0u)
		imageStore(img_lo, ivec2(g), uvec4(packHalf2x16(vec2(acc.r * 0.25, acc.g * 0.25)), packHalf2x16(vec2(acc.b * 0.25, acc.a * 0.75)), 0u, 0u));
	if ((flags & 2u) != 0u) imageStore(img_go, ivec2(g), uvec4(packHalf2x16(vec2(lo, hi)), 0u, 0u, 0u));
#else
	if ((flags & 1u) != 0u)
	{
		data[o_l + pix * 2u] = packHalf2x16(vec2(acc.r * 0.25, acc.g * 0.25));
		data[o_l + pix * 2u + 1u] = packHalf2x16(vec2(acc.b * 0.25, acc.a * 0.75));
	}
	// (VD1_IMG 2 needs flags bit 0, as the host always sets it: a lit tile's light target is never left in place)
	if ((flags & 2u) != 0u) data[o_g + pix] = packHalf2x16(vec2(lo, hi));
#if VD1_IMG
	else data[o_g + pix] = gw;
#endif
#endif
}
)"
