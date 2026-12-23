/* 
Copyright (c) 2015 - 2024 Advanced Micro Devices, Inc. All rights reserved.
 
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
 
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
 
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/


#include "ago_internal.h"
#include <algorithm>
#include <vector>

//=======================================
//				Types
//=======================================
typedef signed char			S8;
typedef unsigned char		U8;
typedef unsigned short		U16;
typedef unsigned int		U32;
typedef unsigned long long	U64;
typedef signed short		S16;
typedef signed int			S32;
typedef signed long long	S64;

union DECL_ALIGN(16) XMM128
{
	__m128	f;
	__m128d	d;
	__m128i	i;
	__m64	m64[2];
	double	f64[2];
	U64		u64[2];
	S64		s64[2];
	float	f32[4];
	S32		s32[4];
	U32		u32[4];
	S16		s16[8];
	U16		u16[8];
	U8		u8[16];
	S8      s8[16];
} ATTR_ALIGN(16);

#define FP_BITS		18
#define FP_MUL		(1<<FP_BITS)
#define FP_ROUND    (1<<17)

// Image remapping primitive
/*
Remap with nearest neighbor interpolation type
The map table has 16 bit values out of which 13 bits are used for integer position and 3 bit for fractional.
Assumption: the value of 0xffff in map table corresponds to border and the border values will be substituted by 1.
The BORDER policy is not specified
*/
static const __m128i CONST_7		= _mm_set1_epi16((short) 7);
static const __m128i CONST_3		= _mm_set1_epi16((short) 3);
static const __m128i CONST_FFFF		= _mm_set1_epi16((short) 0xFFFF);
static const __m128i CONST_0000FFFF = _mm_set1_epi32((int) 0x0000FFFF);

// Compute integer source offsets + fractional parts for 4 map entries.
// Map layout per entry: 16-bit x, 16-bit y. 3 LSBs are fraction, rest integer.
// Source coordinates are clamped to [0, srcW-2] x [0, srcH-2] so the bilinear
// 2x2 neighborhood always stays in-bounds, matching the HIP path.
// #1806: fracBits is the remap table's actual fractional-bit count
// (remap_fractional_bits, adaptive by source size, ago_util.cpp), not always
// 3. The map is genuinely unsigned (ago_coord2d_ushort_t), so pMap must not
// be reinterpreted as signed -- a coordinate >= 32768 (source dims >= 4096 at
// 3 fractional bits) would otherwise sign-extend into a negative value.
static inline __m128i AgoRemapComputeOffsets_SSE(ago_coord2d_ushort_t *pMap, const __m128i &sstride, int bpp, int srcW, int srcH, int fracBits, __m128i &mapfrac, __m128i &mapxy)
{
    const int fracMask = (1 << fracBits) - 1;
    const __m128i vFracMask = _mm_set1_epi16((short)fracMask);
    const __m128i vFracBits = _mm_cvtsi32_si128(fracBits);
    __m128i map = _mm_loadu_si128((__m128i *)pMap);        // [x0,y0,x1,y1,x2,y2,x3,y3] as 16-bit

    mapfrac = _mm_and_si128(map, vFracMask);
    mapxy = _mm_srl_epi16(map, vFracBits);                 // [x0_int,y0_int,...] (logical shift)

    // Clamp to source bounds so that (x0+1, y0+1) is always valid.
    __m128i maxxy = _mm_set1_epi32(((srcH - 2) << 16) | (srcW - 2));
    mapxy = _mm_max_epi16(mapxy, _mm_setzero_si128());
    mapxy = _mm_min_epi16(mapxy, maxxy);

    __m128i ypart = _mm_srli_epi32(mapxy, 16);
    __m128i xpart = _mm_and_si128(mapxy, CONST_0000FFFF);
    ypart = _mm_mullo_epi32(ypart, sstride);
    xpart = _mm_mullo_epi32(xpart, _mm_set1_epi32(bpp));
    return _mm_add_epi32(xpart, ypart);      // [off0,off1,off2,off3]
}

// Decode a single remap entry into a clamped byte offset, matching
// AgoRemapComputeOffsets_SSE exactly for one entry. Used by the two-pixel tail
// of the bilinear paths so it does not have to load four entries (which would
// read past the remap allocation when only one or two entries remain in a row).
static inline int AgoRemapComputeOffset1(const ago_coord2d_ushort_t *pMap, int srcStride, int bpp, int srcW, int srcH, int fracBits, int &fx, int &fy)
{
    const int fracMask = (1 << fracBits) - 1;
    vx_uint32 mx16 = pMap->x, my16 = pMap->y;
    fx = mx16 & fracMask; fy = my16 & fracMask;
    int mx = mx16 >> fracBits, my = my16 >> fracBits;   // logical shift, always >= 0
    if (mx > srcW - 2) mx = srcW - 2;
    if (my > srcH - 2) my = srcH - 2;
    return my * srcStride + mx * bpp;
}

// Read one packed 24-bit RGB pixel into the low three bytes of a dword (R,G,B,0),
// touching exactly three bytes. This is the same value the wide-load-and-shuffle
// produced for the low lane, without reading past the image allocation at the
// bottom-right pixel.
static inline int AgoLoadRGB24(const vx_uint8 *p)
{
    return (int)((vx_uint32)p[0] | ((vx_uint32)p[1] << 8) | ((vx_uint32)p[2] << 16));
}

int HafCpu_Remap_U8_U8_Nearest
(
	vx_uint32              dstWidth,
	vx_uint32              dstHeight,
	vx_uint8             * pDstImage,
	vx_uint32              dstImageStrideInBytes,
	vx_uint32              srcWidth,
	vx_uint32              srcHeight,
	vx_uint8             * pSrcImage,
	vx_uint32              srcImageStrideInBytes,
	ago_coord2d_ushort_t  * pMap,
	vx_uint32              mapStrideInBytes,
	vx_uint32              fractionalBits
)
{
	__m128i zeromask = _mm_setzero_si128();
	__m128i mapxy, mapfrac;

	const __m128i sstride = _mm_set1_epi32(srcImageStrideInBytes);
	// #1806: the remap table's integer/fractional split is adaptive
	// (remap_fractional_bits, ago_util.cpp) so large source images still fit
	// in a uint16 -- decode with the actual bit count instead of a hardcoded
	// 3, and use a logical (unsigned) shift so values >= 32768 (source dims
	// >= 4096 at 3 fractional bits) are not sign-extended into negative
	// coordinates.
	const int fracMask = (1 << fractionalBits) - 1;
	const __m128i vFracMask = _mm_set1_epi16((short)fracMask);
	const __m128i vHalfMask = _mm_set1_epi16((short)(fracMask >> 1));
	const __m128i vFracBits = _mm_cvtsi32_si128((int)fractionalBits);
	unsigned char *pchDst = (unsigned char*)pDstImage;
	unsigned char *pchDstlast = (unsigned char*)pDstImage + dstHeight*dstImageStrideInBytes;
	unsigned char *pchMap = (unsigned char *)pMap;
	vx_uint32 extra_pixels = dstWidth&3;

	while (pchDst < pchDstlast)
	{
		ago_coord2d_ushort_t *pMapY_X = (ago_coord2d_ushort_t *)pchMap;
		unsigned int *pdst = (unsigned int *)pchDst;
		unsigned int *pdstLast = pdst + (dstWidth >> 2);
		while (pdst < pdstLast)
		{
			__m128i temp0;
			// read remap table location for (x,y)
			mapxy = _mm_loadu_si128((__m128i *)pMapY_X );		// mapped table [src_y4,src_x4 .....src_y2,src_x1,src_y0,src_x0]
			// check for boundary values: will be substituted by 1.
			temp0 = _mm_cmpeq_epi16(mapxy, CONST_FFFF);
			mapxy = _mm_andnot_si128(temp0, mapxy);
			temp0 = _mm_and_si128(temp0, vFracMask);		// frac=fracMask will be rounded to 1
			mapxy = _mm_or_si128(mapxy, temp0);			// combined result

			// get the fractional part for rounding
			mapfrac = _mm_and_si128(mapxy, vFracMask);
			mapxy = _mm_srl_epi16(mapxy, vFracBits);			// mapxy is the int part (logical shift).

			// check if the fractional part is more than half, then round to next location
			mapfrac = _mm_cmpgt_epi16(mapfrac, vHalfMask);
			mapfrac = _mm_and_si128(mapfrac, _mm_set1_epi16((short)1) );
			// add rounding
			mapxy = _mm_add_epi16(mapxy, mapfrac);

			// getPixel from src at mapxy position
			// calculate (mapxy.y*srcImageStrideInBytes + mapxy.x)
			temp0 = _mm_srli_epi32(mapxy, 16);					//[0000src_y4......0000src_y0]
			mapxy = _mm_and_si128(mapxy, CONST_0000FFFF);		// [0000src_x4......0000src_x0]
			temp0 = _mm_mullo_epi32(temp0, sstride);				// temp0 = src_y*stride;
			mapxy = _mm_add_epi32(mapxy, temp0);				// mapxy = src_y*stride + src_x;

			// read each src pixel from mapped position and copy to dst
			*pdst++ = pSrcImage[M128I(mapxy).m128i_i32[0]] | (pSrcImage[M128I(mapxy).m128i_i32[1]] << 8) |
				(pSrcImage[M128I(mapxy).m128i_i32[2]] << 16) | (pSrcImage[M128I(mapxy).m128i_i32[3]] << 24);
			pMapY_X += 4;
		}
		// process extra pixels if any
		if (extra_pixels){
			unsigned char *pd = (unsigned char *)pdst;
			for (unsigned int i = 0; i < extra_pixels; i++, pMapY_X++){
				int x = (pMapY_X->x != 0xFFFF) ? (pMapY_X->x >> fractionalBits) + (((pMapY_X->x & fracMask) > (vx_uint32)(fracMask >> 1)) ? 1 : 0) : 0;
				int y = (pMapY_X->y != 0xFFFF) ? (pMapY_X->y >> fractionalBits) + (((pMapY_X->y & fracMask) > (vx_uint32)(fracMask >> 1)) ? 1 : 0) : 0;
				pd[i] = pSrcImage[y*srcImageStrideInBytes + x];
			}
		}
		pchDst += dstImageStrideInBytes;
		pchMap += mapStrideInBytes;
	}

	return AGO_SUCCESS;
}

/*
Remap with nearest neighbor interpolation type
The map table has 16 bit values out of which 13 bits are used for integer position and 3 bit for fractional.
Assumption: the value of 0xffff in map table corresponds to border and border.
The BORDER policy is constant
*/

int HafCpu_Remap_U8_U8_Nearest_Constant
(
	vx_uint32              dstWidth,
	vx_uint32              dstHeight,
	vx_uint8             * pDstImage,
	vx_uint32              dstImageStrideInBytes,
	vx_uint32              srcWidth,
	vx_uint32              srcHeight,
	vx_uint8             * pSrcImage,
	vx_uint32              srcImageStrideInBytes,
	ago_coord2d_ushort_t  * pMap,
	vx_uint32              mapStrideInBytes,
	vx_uint8               border,
	vx_uint32              fractionalBits
)
{
	__m128i zeromask = _mm_setzero_si128();
	__m128i mapxy, mapfrac, sstride;

	const __m128i srcb = _mm_set1_epi32((srcHeight*srcImageStrideInBytes) - 1);
	sstride = _mm_set1_epi32(srcImageStrideInBytes);
	// #1806: see HafCpu_Remap_U8_U8_Nearest -- decode with the actual
	// fractional-bit count (adaptive per source size) instead of a hardcoded
	// 3, via a logical (unsigned) shift so large coordinates are not
	// sign-extended into negative, spuriously-out-of-bounds values.
	const int fracMask = (1 << fractionalBits) - 1;
	const __m128i vFracMask = _mm_set1_epi16((short)fracMask);
	const __m128i vHalfMask = _mm_set1_epi16((short)(fracMask >> 1));
	const __m128i vFracBits = _mm_cvtsi32_si128((int)fractionalBits);
	unsigned char *pchDst = (unsigned char*)pDstImage;
	unsigned char *pchDstlast = (unsigned char*)pDstImage + dstHeight*dstImageStrideInBytes;
	unsigned char *pchMap = (unsigned char *)pMap;
	vx_uint32 extra_pixels = dstWidth&3;

	while (pchDst < pchDstlast)
	{
		ago_coord2d_ushort_t *pMapY_X = (ago_coord2d_ushort_t *)pchMap;
		unsigned int *pdst = (unsigned int *)pchDst;
		unsigned int *pdstLast = pdst + (dstWidth>> 2);
		while (pdst < pdstLast)
		{
			__m128i temp0, temp1;
			int mask;
			// read remap table location for (x,y)
			mapxy = _mm_loadu_si128((__m128i *)pMapY_X);		// mapped table [src_y4,src_x4 .....src_y2,src_x1,src_y0,src_x0]
			// check for boundary values: will be substituted by 1.
			temp1 = _mm_cmpeq_epi16(mapxy, CONST_FFFF);
			mapxy = _mm_andnot_si128(temp1, mapxy);
			temp0 = _mm_and_si128(temp1, zeromask);
			mapxy = _mm_or_si128(mapxy, temp0);			// combined result

			// get the fractional part for rounding
			mapfrac = _mm_and_si128(mapxy, vFracMask);
			mapxy = _mm_srl_epi16(mapxy, vFracBits);
			// check if the fractional part is more than half, then round to next location
			mapfrac = _mm_cmpgt_epi16(mapfrac, vHalfMask);
			mapfrac = _mm_and_si128(mapfrac, _mm_set1_epi16((short)1));
			// add rounding
			mapxy = _mm_add_epi16(mapxy, mapfrac);
			// getPixel from src at mapxy position
			// calculate (mapxy.y*srcImageStrideInBytes + mapxy.x)
			temp0 = _mm_srli_epi32(mapxy, 16);					//[0000src_y4......0000src_y0]
			mapxy = _mm_and_si128(mapxy, CONST_0000FFFF);		// [0000src_x4......0000src_x0]
			// check if rounded x or y exceed source bounds (the 1D byte-offset check
			// below is insufficient for wide images because a large x at a small y
			// can still be below srcHeight*stride).
			{
				__m128i maxx = _mm_set1_epi32((int)srcWidth - 1);
				__m128i maxy = _mm_set1_epi32((int)srcHeight - 1);
				__m128i xinvalid = _mm_cmpgt_epi32(mapxy, maxx);
				__m128i yinvalid = _mm_cmpgt_epi32(temp0, maxy);
				temp1 = _mm_or_si128(temp1, _mm_or_si128(xinvalid, yinvalid));
			}
			temp0 = _mm_mullo_epi32(temp0, sstride);				// temp0 = src_y*stride;
			mapxy = _mm_add_epi32(mapxy, temp0);				// mapxy = src_y*stride + src_x;
			// check if pixels exceed boundary
			temp0 = _mm_cmpgt_epi32(mapxy, srcb);
			temp1 = _mm_or_si128(temp1, temp0);
			mask  = _mm_movemask_epi8(temp1);

			// read each src pixel from mapped position and copy to dst
			if (!mask){
				*pdst++ = pSrcImage[M128I(mapxy).m128i_i32[0]] | (pSrcImage[M128I(mapxy).m128i_i32[1]] << 8) |
					(pSrcImage[M128I(mapxy).m128i_i32[2]] << 16) | (pSrcImage[M128I(mapxy).m128i_i32[3]] << 24);
			}
			else
			{
				// copy each checking for boundary
				unsigned int dstpel = (mask & 0xf) ? border : pSrcImage[M128I(mapxy).m128i_i32[0]];
				dstpel |= (mask & 0xf0) ? (border << 8) : (pSrcImage[M128I(mapxy).m128i_i32[1]] << 8);
				dstpel |= (mask & 0xf00) ? (border << 16) : (pSrcImage[M128I(mapxy).m128i_i32[2]] << 16);
				dstpel |= (mask & 0xf000) ? (border << 24) : (pSrcImage[M128I(mapxy).m128i_i32[3]] << 24);
				*pdst++ = dstpel;
			}
			pMapY_X += 4;
		}
		// process extra pixels if any
		if (extra_pixels){
			unsigned char *pd = (unsigned char *)pdst;
			for (unsigned int i = 0; i < extra_pixels; i++, pMapY_X++){
				vx_uint32 mx16 = pMapY_X->x;
				vx_uint32 my16 = pMapY_X->y;
				if (mx16 == 0xFFFF || my16 == 0xFFFF) {
					pd[i] = border;
				} else {
					int x = (int)(mx16 >> fractionalBits) + (((mx16 & fracMask) > (vx_uint32)(fracMask >> 1)) ? 1 : 0);
					int y = (int)(my16 >> fractionalBits) + (((my16 & fracMask) > (vx_uint32)(fracMask >> 1)) ? 1 : 0);
					pd[i] = ((x >= 0) && (y >= 0) && (x < (int)srcWidth) && (y < (int)srcHeight)) ? pSrcImage[y*srcImageStrideInBytes + x] : border;
				}
			}
		}
		pchDst += dstImageStrideInBytes;
		pchMap += mapStrideInBytes;
	}

	return AGO_SUCCESS;
}

int HafCpu_Remap_U8_U8_Bilinear
(
	vx_uint32              dstWidth,
	vx_uint32              dstHeight,
	vx_uint8             * pDstImage,
	vx_uint32              dstImageStrideInBytes,
	vx_uint32              srcWidth,
	vx_uint32              srcHeight,
	vx_uint8             * pSrcImage,
	vx_uint32              srcImageStrideInBytes,
	ago_coord2d_ushort_t  * pMap,
	vx_uint32              mapStrideInBytes,
	vx_uint32              fractionalBits
)
{
	__m128i zeromask = _mm_setzero_si128();
	__m128i mapxy, mapfrac;

	const __m128i sstride = _mm_set1_epi32(srcImageStrideInBytes);
	// #1806: generalize from the hardcoded 3 fractional bits -- see
	// HafCpu_Remap_U8_U8_Nearest for the decode side. The bilinear weight
	// range scales with fractionalBits too: full weight is scale*scale where
	// scale = 1 << fractionalBits (8*8=64 at the original 3 bits), so the
	// final normalizing shift is 2*fractionalBits and the rounding constant
	// is half of that range (0 when fractionalBits is 0, i.e. no fraction).
	const int fracMask = (1 << fractionalBits) - 1;
	const int scale = 1 << fractionalBits;
	const int normShift = 2 * (int)fractionalBits;
	const int normRound = (normShift > 0) ? (1 << (normShift - 1)) : 0;
	const __m128i cFFFF = _mm_set1_epi16((short)0xFFFF);
	const __m128i c7 = _mm_set1_epi16((short)fracMask);
	const __m128i c8 = _mm_set1_epi16((short)scale);
	const __m128i c0000FFFF = _mm_set1_epi32(0x0000FFFF);
	const __m128i c8_16 = _mm_set1_epi16((short)scale);
	const __m128i round = _mm_set1_epi32(normRound);
	const __m128i vFracBits = _mm_cvtsi32_si128((int)fractionalBits);
	const __m128i vNormShift = _mm_cvtsi32_si128(normShift);

	auto process_block4 = [&](ago_coord2d_ushort_t *pMapY_X, unsigned char *pDst) -> __m128i {
		__m128i temp0, temp1, w_xy, oneminusxy, p12, p34;
		unsigned char *p0;
		mapxy = _mm_loadu_si128((__m128i *)pMapY_X);
		temp0 = _mm_cmpeq_epi16(mapxy, cFFFF);
		mapxy = _mm_andnot_si128(temp0, mapxy);
		temp0 = _mm_and_si128(temp0, c8_16);
		mapxy = _mm_or_si128(mapxy, temp0);

		mapfrac = _mm_and_si128(mapxy, c7);
		oneminusxy = _mm_sub_epi16(c8, mapfrac);
		mapxy = _mm_srl_epi16(mapxy, vFracBits);
		temp0 = _mm_srli_epi32(mapxy, 16);
		mapxy = _mm_and_si128(mapxy, c0000FFFF);
		temp0 = _mm_mullo_epi32(temp0, sstride);
		mapxy = _mm_add_epi32(mapxy, temp0);

		p0 = &pSrcImage[M128I(mapxy).m128i_i32[0]];
		p12 = _mm_cvtsi32_si128(((unsigned int *)p0)[0]);
		p34 = _mm_cvtsi32_si128(((unsigned int *)(p0 + srcImageStrideInBytes))[0]);
		temp0 = _mm_unpacklo_epi16(oneminusxy, mapfrac);
		temp1 = _mm_unpacklo_epi32(temp0, temp0);
		temp0 = _mm_unpackhi_epi32(temp0, temp0);
		w_xy = _mm_unpacklo_epi64(temp1, temp0);
		temp1 = _mm_unpackhi_epi64(temp1, temp0);
		temp1 = _mm_shufflelo_epi16(temp1, 0xd8);
		temp1 = _mm_shufflehi_epi16(temp1, 0xd8);
		w_xy = _mm_mullo_epi16(w_xy, temp1);
		p12 = _mm_unpacklo_epi16(p12, p34);
		p0 = &pSrcImage[M128I(mapxy).m128i_i32[1]];
		temp0 = _mm_cvtsi32_si128(((unsigned int *)p0)[0]);
		p34 = _mm_cvtsi32_si128(((unsigned int *)(p0 + srcImageStrideInBytes))[0]);
		temp0 = _mm_unpacklo_epi16(temp0, p34);
		p12 = _mm_unpacklo_epi32(p12, temp0);
		p12 = _mm_unpacklo_epi8(p12, zeromask);
		p12 = _mm_madd_epi16(p12, w_xy);
		p34 = _mm_hadd_epi32(p12, p12);

		temp0 = _mm_unpackhi_epi16(oneminusxy, mapfrac);
		temp1 = _mm_unpacklo_epi32(temp0, temp0);
		temp0 = _mm_unpackhi_epi32(temp0, temp0);
		w_xy = _mm_unpacklo_epi64(temp1, temp0);
		temp1 = _mm_unpackhi_epi64(temp1, temp0);
		temp1 = _mm_shufflelo_epi16(temp1, 0xd8);
		temp1 = _mm_shufflehi_epi16(temp1, 0xd8);
		w_xy = _mm_mullo_epi16(w_xy, temp1);
		p0 = &pSrcImage[M128I(mapxy).m128i_i32[2]];
		p12 = _mm_cvtsi32_si128(((unsigned int *)p0)[0]);
		temp0 = _mm_cvtsi32_si128(((unsigned int *)(p0 + srcImageStrideInBytes))[0]);
		p12 = _mm_unpacklo_epi16(p12, temp0);
		p0 = &pSrcImage[M128I(mapxy).m128i_i32[3]];
		temp0 = _mm_cvtsi32_si128(((unsigned int *)p0)[0]);
		temp1 = _mm_cvtsi32_si128(((unsigned int *)(p0 + srcImageStrideInBytes))[0]);
		temp0 = _mm_unpacklo_epi16(temp0, temp1);
		p12 = _mm_unpacklo_epi32(p12, temp0);
		p12 = _mm_unpacklo_epi8(p12, zeromask);
		p12 = _mm_madd_epi16(p12, w_xy);
		temp0 = _mm_hadd_epi32(p12, p12);
		p34 = _mm_unpacklo_epi64(p34, temp0);
		p34 = _mm_add_epi32(p34, round);
		p34 = _mm_srl_epi32(p34, vNormShift);
		p34 = _mm_packus_epi32(p34, zeromask);
		p34 = _mm_packus_epi16(p34, zeromask);
		return p34;
	};

	for (vx_uint32 y = 0; y < dstHeight; ++y)
	{
		ago_coord2d_ushort_t *pMapY_X = (ago_coord2d_ushort_t *)((vx_uint8 *)pMap + (size_t)y * mapStrideInBytes);
		unsigned int *pdst = (unsigned int *)(pDstImage + (size_t)y * dstImageStrideInBytes);
		vx_uint32 x = 0;
		// Main loop: 8 pixels per iteration
		for (; x + 8 <= dstWidth; x += 8, pMapY_X += 8, pdst += 2)
		{
			__m128i lo = process_block4(pMapY_X, (unsigned char *)pdst);
			__m128i hi = process_block4(pMapY_X + 4, (unsigned char *)pdst + 4);
			// Pack two 32-bit results (each containing 4 U8 pixels) into one 64-bit store
			__m128i combined = _mm_unpacklo_epi32(lo, hi);
			_mm_storel_epi64((__m128i *)pdst, combined);
		}
		// Tail: 4 pixels
		if (x + 4 <= dstWidth)
		{
			__m128i res = process_block4(pMapY_X, (unsigned char *)pdst);
			*pdst++ = M128I(res).m128i_i32[0];
			pMapY_X += 4;
			x += 4;
		}
		// Scalar tail
		for (; x < dstWidth; ++x, ++pdst, ++pMapY_X)
		{
			int mx = pMapY_X->x >> fractionalBits;
			int my = pMapY_X->y >> fractionalBits;
			int fx = pMapY_X->x & fracMask;
			int fy = pMapY_X->y & fracMask;
			int sx = std::max(0, std::min((int)srcWidth - 2, mx));
			int sy = std::max(0, std::min((int)srcHeight - 2, my));
			int w00 = (scale - fx) * (scale - fy), w10 = fx * (scale - fy), w01 = (scale - fx) * fy, w11 = fx * fy;
			int v00 = pSrcImage[(size_t)sy * srcImageStrideInBytes + (size_t)sx];
			int v10 = pSrcImage[(size_t)sy * srcImageStrideInBytes + (size_t)(sx + 1)];
			int v01 = pSrcImage[(size_t)(sy + 1) * srcImageStrideInBytes + (size_t)sx];
			int v11 = pSrcImage[(size_t)(sy + 1) * srcImageStrideInBytes + (size_t)(sx + 1)];
			*(unsigned char *)pdst = (vx_uint8)((v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11 + normRound) >> normShift);
		}
	}

	return AGO_SUCCESS;
}


// SSE RGB bilinear remap: 2 pixels per iteration (load 3-byte pixels as masked 32-bit).
int HafCpu_Remap_U24_U24_Bilinear
(
	vx_uint32              dstWidth,
	vx_uint32              dstHeight,
	vx_uint8             * pDstImage,
	vx_uint32              dstImageStrideInBytes,
	vx_uint32              srcWidth,
	vx_uint32              srcHeight,
	vx_uint8             * pSrcImage,
	vx_uint32              srcImageStrideInBytes,
	ago_coord2d_ushort_t  * pMap,
	vx_uint32              mapStrideInBytes,
	vx_uint32              fractionalBits
)
{
	const __m128i sstride = _mm_set1_epi32((int)srcImageStrideInBytes);
	// #1806: see HafCpu_Remap_U8_U8_Bilinear -- the weight scale and
	// normalization shift/round both derive from fractionalBits, not the
	// original hardcoded 3/8/32/6.
	const int fracMask = (1 << fractionalBits) - 1;
	const int scale = 1 << fractionalBits;
	const int normShift = 2 * (int)fractionalBits;
	const int normRound = (normShift > 0) ? (1 << (normShift - 1)) : 0;
	const __m128i round32 = _mm_set1_epi32(normRound);
	const __m128i vNormShift128 = _mm_cvtsi32_si128(normShift);
	const __m128i rgbMask = _mm_set1_epi32(0x00FFFFFF);
	// 24-bit RGB pixels are loaded into 32-bit dwords (low 3 bytes valid, high byte zero).
	// Therefore channel bytes within the SSE register are spaced by 4, not 3.
	const __m128i shufR = _mm_setr_epi8(0, (char)0x80, 4, (char)0x80, 8, (char)0x80, 12, (char)0x80,
	                                    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);
	const __m128i shufG = _mm_setr_epi8(1, (char)0x80, 5, (char)0x80, 9, (char)0x80, 13, (char)0x80,
	                                    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);
	const __m128i shufB = _mm_setr_epi8(2, (char)0x80, 6, (char)0x80, 10, (char)0x80, 14, (char)0x80,
	                                    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);
	const __m128i zero128 = _mm_setzero_si128();
	const __m256i round32_avx = _mm256_set1_epi32(normRound);
	const __m256i shufR_avx = _mm256_setr_epi8(
	    0, (char)0x80, 4, (char)0x80, 8, (char)0x80, 12, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
	    0, (char)0x80, 4, (char)0x80, 8, (char)0x80, 12, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);
	const __m256i shufG_avx = _mm256_setr_epi8(
	    1, (char)0x80, 5, (char)0x80, 9, (char)0x80, 13, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
	    1, (char)0x80, 5, (char)0x80, 9, (char)0x80, 13, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);
	const __m256i shufB_avx = _mm256_setr_epi8(
	    2, (char)0x80, 6, (char)0x80, 10, (char)0x80, 14, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
	    2, (char)0x80, 6, (char)0x80, 10, (char)0x80, 14, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);



	for (vx_uint32 y = 0; y < dstHeight; ++y)
	{
		ago_coord2d_ushort_t *pMapY_X = (ago_coord2d_ushort_t *)((vx_uint8 *)pMap + y * mapStrideInBytes);
		vx_uint8 *pd = pDstImage + (size_t)y * dstImageStrideInBytes;
		vx_uint32 x = 0;
		for (; x + 4 <= dstWidth; x += 4, pd += 12, pMapY_X += 4)
		{
			__m128i mapfrac, mapxy;
			__m128i off = AgoRemapComputeOffsets_SSE(pMapY_X, sstride, 3, srcWidth, srcHeight, (int)fractionalBits, mapfrac, mapxy);

			int fx0 = M128I(mapfrac).m128i_i16[0];
			int fy0 = M128I(mapfrac).m128i_i16[1];
			int fx1 = M128I(mapfrac).m128i_i16[2];
			int fy1 = M128I(mapfrac).m128i_i16[3];
			int fx2 = M128I(mapfrac).m128i_i16[4];
			int fy2 = M128I(mapfrac).m128i_i16[5];
			int fx3 = M128I(mapfrac).m128i_i16[6];
			int fy3 = M128I(mapfrac).m128i_i16[7];

			int o0 = M128I(off).m128i_i32[0];
			int o1 = M128I(off).m128i_i32[1];
			int o2 = M128I(off).m128i_i32[2];
			int o3 = M128I(off).m128i_i32[3];

			// Pack exactly three bytes per pixel; a 16-byte vector load off the
			// bottom-right 3-byte pixel would read past the image allocation.
			__m128i tl128 = _mm_setr_epi32(
			    AgoLoadRGB24(pSrcImage + o0),
			    AgoLoadRGB24(pSrcImage + o1),
			    AgoLoadRGB24(pSrcImage + o2),
			    AgoLoadRGB24(pSrcImage + o3));
			__m128i tr128 = _mm_setr_epi32(
			    AgoLoadRGB24(pSrcImage + o0 + 3),
			    AgoLoadRGB24(pSrcImage + o1 + 3),
			    AgoLoadRGB24(pSrcImage + o2 + 3),
			    AgoLoadRGB24(pSrcImage + o3 + 3));
			__m128i bl128 = _mm_setr_epi32(
			    AgoLoadRGB24(pSrcImage + o0 + srcImageStrideInBytes),
			    AgoLoadRGB24(pSrcImage + o1 + srcImageStrideInBytes),
			    AgoLoadRGB24(pSrcImage + o2 + srcImageStrideInBytes),
			    AgoLoadRGB24(pSrcImage + o3 + srcImageStrideInBytes));
			__m128i br128 = _mm_setr_epi32(
			    AgoLoadRGB24(pSrcImage + o0 + srcImageStrideInBytes + 3),
			    AgoLoadRGB24(pSrcImage + o1 + srcImageStrideInBytes + 3),
			    AgoLoadRGB24(pSrcImage + o2 + srcImageStrideInBytes + 3),
			    AgoLoadRGB24(pSrcImage + o3 + srcImageStrideInBytes + 3));

			__m256i TL = _mm256_set_m128i(zero128, tl128);
			__m256i TR = _mm256_set_m128i(zero128, tr128);
			__m256i BL = _mm256_set_m128i(zero128, bl128);
			__m256i BR = _mm256_set_m128i(zero128, br128);

			__m256i wx = _mm256_setr_epi16(
			    (short)(scale - fx0), (short)fx0, (short)(scale - fx1), (short)fx1,
			    (short)(scale - fx2), (short)fx2, (short)(scale - fx3), (short)fx3,
			    (short)(scale - fx0), (short)fx0, (short)(scale - fx1), (short)fx1,
			    (short)(scale - fx2), (short)fx2, (short)(scale - fx3), (short)fx3);
			__m256i wy = _mm256_setr_epi16(
			    (short)(scale - fy0), (short)fy0, (short)(scale - fy1), (short)fy1,
			    (short)(scale - fy2), (short)fy2, (short)(scale - fy3), (short)fy3,
			    (short)(scale - fy0), (short)fy0, (short)(scale - fy1), (short)fy1,
			    (short)(scale - fy2), (short)fy2, (short)(scale - fy3), (short)fy3);

			__m256i fy_vec = _mm256_setr_epi32(fy0, fy1, fy2, fy3, 0, 0, 0, 0);
			__m256i onemyf_vec = _mm256_sub_epi32(_mm256_set1_epi32(scale), fy_vec);

			__m256i cR0 = _mm256_shuffle_epi8(TL, shufR_avx);
			__m256i cR1 = _mm256_shuffle_epi8(TR, shufR_avx);
			__m256i cR2 = _mm256_shuffle_epi8(BL, shufR_avx);
			__m256i cR3 = _mm256_shuffle_epi8(BR, shufR_avx);
			__m256i topR = _mm256_unpacklo_epi16(cR0, cR1);
			__m256i botR = _mm256_unpacklo_epi16(cR2, cR3);
			__m256i topR32 = _mm256_madd_epi16(topR, wx);
			__m256i botR32 = _mm256_madd_epi16(botR, wx);
			__m256i resR32 = _mm256_add_epi32(
			    _mm256_mullo_epi32(topR32, onemyf_vec),
			    _mm256_mullo_epi32(botR32, fy_vec));
			resR32 = _mm256_add_epi32(resR32, round32_avx);
			resR32 = _mm256_srl_epi32(resR32, vNormShift128);
			__m256i resR16 = _mm256_packus_epi32(resR32, resR32);
			__m256i resR8 = _mm256_packus_epi16(resR16, resR16);
			int rv = _mm_cvtsi128_si32(_mm256_castsi256_si128(resR8));

			__m256i cG0 = _mm256_shuffle_epi8(TL, shufG_avx);
			__m256i cG1 = _mm256_shuffle_epi8(TR, shufG_avx);
			__m256i cG2 = _mm256_shuffle_epi8(BL, shufG_avx);
			__m256i cG3 = _mm256_shuffle_epi8(BR, shufG_avx);
			__m256i topG = _mm256_unpacklo_epi16(cG0, cG1);
			__m256i botG = _mm256_unpacklo_epi16(cG2, cG3);
			__m256i topG32 = _mm256_madd_epi16(topG, wx);
			__m256i botG32 = _mm256_madd_epi16(botG, wx);
			__m256i resG32 = _mm256_add_epi32(
			    _mm256_mullo_epi32(topG32, onemyf_vec),
			    _mm256_mullo_epi32(botG32, fy_vec));
			resG32 = _mm256_add_epi32(resG32, round32_avx);
			resG32 = _mm256_srl_epi32(resG32, vNormShift128);
			__m256i resG16 = _mm256_packus_epi32(resG32, resG32);
			__m256i resG8 = _mm256_packus_epi16(resG16, resG16);
			int gv = _mm_cvtsi128_si32(_mm256_castsi256_si128(resG8));

			__m256i cB0 = _mm256_shuffle_epi8(TL, shufB_avx);
			__m256i cB1 = _mm256_shuffle_epi8(TR, shufB_avx);
			__m256i cB2 = _mm256_shuffle_epi8(BL, shufB_avx);
			__m256i cB3 = _mm256_shuffle_epi8(BR, shufB_avx);
			__m256i topB = _mm256_unpacklo_epi16(cB0, cB1);
			__m256i botB = _mm256_unpacklo_epi16(cB2, cB3);
			__m256i topB32 = _mm256_madd_epi16(topB, wx);
			__m256i botB32 = _mm256_madd_epi16(botB, wx);
			__m256i resB32 = _mm256_add_epi32(
			    _mm256_mullo_epi32(topB32, onemyf_vec),
			    _mm256_mullo_epi32(botB32, fy_vec));
			resB32 = _mm256_add_epi32(resB32, round32_avx);
			resB32 = _mm256_srl_epi32(resB32, vNormShift128);
			__m256i resB16 = _mm256_packus_epi32(resB32, resB32);
			__m256i resB8 = _mm256_packus_epi16(resB16, resB16);
			int bv = _mm_cvtsi128_si32(_mm256_castsi256_si128(resB8));

			pd[0]  = (vx_uint8)(rv);
			pd[1]  = (vx_uint8)(gv);
			pd[2]  = (vx_uint8)(bv);
			pd[3]  = (vx_uint8)(rv >> 8);
			pd[4]  = (vx_uint8)(gv >> 8);
			pd[5]  = (vx_uint8)(bv >> 8);
			pd[6]  = (vx_uint8)(rv >> 16);
			pd[7]  = (vx_uint8)(gv >> 16);
			pd[8]  = (vx_uint8)(bv >> 16);
			pd[9]  = (vx_uint8)(rv >> 24);
			pd[10] = (vx_uint8)(gv >> 24);
			pd[11] = (vx_uint8)(bv >> 24);
		}
		for (; x + 2 <= dstWidth; x += 2, pd += 6, pMapY_X += 2)
		{
			// Decode one entry at a time: a four-entry SSE load would read past
			// the remap allocation when fewer than four entries remain in the row.
			int fx0, fy0, fx1, fy1;
			int o0 = AgoRemapComputeOffset1(pMapY_X,     (int)srcImageStrideInBytes, 3, (int)srcWidth, (int)srcHeight, (int)fractionalBits, fx0, fy0);
			int o1 = AgoRemapComputeOffset1(pMapY_X + 1, (int)srcImageStrideInBytes, 3, (int)srcWidth, (int)srcHeight, (int)fractionalBits, fx1, fy1);

			__m128i weights = _mm_setr_epi16(
			    (short)((scale - fx0) * (scale - fy0)), (short)(fx0 * (scale - fy0)),
			    (short)((scale - fx0) * fy0),       (short)(fx0 * fy0),
			    (short)((scale - fx1) * (scale - fy1)), (short)(fx1 * (scale - fy1)),
			    (short)((scale - fx1) * fy1),       (short)(fx1 * fy1));

			// Pack exactly three bytes per pixel to avoid reading a fourth byte
			// off the final 3-byte pixel of the allocation.
			__m128i c0 = _mm_setr_epi32(
			    AgoLoadRGB24(pSrcImage + o0),
			    AgoLoadRGB24(pSrcImage + o0 + 3),
			    AgoLoadRGB24(pSrcImage + o0 + srcImageStrideInBytes),
			    AgoLoadRGB24(pSrcImage + o0 + srcImageStrideInBytes + 3));
			__m128i c1 = _mm_setr_epi32(
			    AgoLoadRGB24(pSrcImage + o1),
			    AgoLoadRGB24(pSrcImage + o1 + 3),
			    AgoLoadRGB24(pSrcImage + o1 + srcImageStrideInBytes),
			    AgoLoadRGB24(pSrcImage + o1 + srcImageStrideInBytes + 3));

			__m128i p0R = _mm_shuffle_epi8(c0, shufR);
			__m128i p1R = _mm_shuffle_epi8(c1, shufR);
			__m128i p01R = _mm_unpacklo_epi64(p0R, p1R);
			__m128i accR = _mm_madd_epi16(p01R, weights);
			accR = _mm_hadd_epi32(accR, accR);
			accR = _mm_add_epi32(accR, round32);
			accR = _mm_srl_epi32(accR, vNormShift128);
			accR = _mm_packus_epi32(accR, accR);
			accR = _mm_packus_epi16(accR, accR);
			int rv = _mm_cvtsi128_si32(accR) & 0xFFFF;

			__m128i p0G = _mm_shuffle_epi8(c0, shufG);
			__m128i p1G = _mm_shuffle_epi8(c1, shufG);
			__m128i p01G = _mm_unpacklo_epi64(p0G, p1G);
			__m128i accG = _mm_madd_epi16(p01G, weights);
			accG = _mm_hadd_epi32(accG, accG);
			accG = _mm_add_epi32(accG, round32);
			accG = _mm_srl_epi32(accG, vNormShift128);
			accG = _mm_packus_epi32(accG, accG);
			accG = _mm_packus_epi16(accG, accG);
			int gv = _mm_cvtsi128_si32(accG) & 0xFFFF;

			__m128i p0B = _mm_shuffle_epi8(c0, shufB);
			__m128i p1B = _mm_shuffle_epi8(c1, shufB);
			__m128i p01B = _mm_unpacklo_epi64(p0B, p1B);
			__m128i accB = _mm_madd_epi16(p01B, weights);
			accB = _mm_hadd_epi32(accB, accB);
			accB = _mm_add_epi32(accB, round32);
			accB = _mm_srl_epi32(accB, vNormShift128);
			accB = _mm_packus_epi32(accB, accB);
			accB = _mm_packus_epi16(accB, accB);
			int bv = _mm_cvtsi128_si32(accB) & 0xFFFF;

			pd[0] = (vx_uint8)(rv);
			pd[1] = (vx_uint8)(gv);
			pd[2] = (vx_uint8)(bv);
			pd[3] = (vx_uint8)(rv >> 8);
			pd[4] = (vx_uint8)(gv >> 8);
			pd[5] = (vx_uint8)(bv >> 8);
		}
		// scalar tail
		for (; x < dstWidth; ++x, pd += 3, ++pMapY_X)
		{
			int mx, my, fx, fy;
			if (pMapY_X->x == 0xFFFF || pMapY_X->y == 0xFFFF) {
				mx = 1; my = 1; fx = 0; fy = 0;
			} else {
				mx = pMapY_X->x >> fractionalBits;
				my = pMapY_X->y >> fractionalBits;
				fx = pMapY_X->x & fracMask;
				fy = pMapY_X->y & fracMask;
			}
			if (mx < 0) { mx = 0; fx = 0; }
			if (my < 0) { my = 0; fy = 0; }
			if (mx >= (int)srcWidth - 1) { mx = (int)srcWidth - 2; fx = 0; }
			if (my >= (int)srcHeight - 1) { my = (int)srcHeight - 2; fy = 0; }
			const vx_uint8 *p = pSrcImage + (size_t)my * srcImageStrideInBytes + (size_t)mx * 3;
			const vx_uint8 *p2 = p + srcImageStrideInBytes;
			int w00 = (scale - fx) * (scale - fy), w10 = fx * (scale - fy), w01 = (scale - fx) * fy, w11 = fx * fy;
			for (int c = 0; c < 3; ++c)
			{
				int v = (p[c] * w00 + p[c + 3] * w10 + p2[c] * w01 + p2[c + 3] * w11 + normRound) >> normShift;
				pd[c] = (vx_uint8)v;
			}
		}
	}
	return AGO_SUCCESS;
}


int HafCpu_Remap_U32_U32_Bilinear
(
	vx_uint32              dstWidth,
	vx_uint32              dstHeight,
	vx_uint8             * pDstImage,
	vx_uint32              dstImageStrideInBytes,
	vx_uint32              srcWidth,
	vx_uint32              srcHeight,
	vx_uint8             * pSrcImage,
	vx_uint32              srcImageStrideInBytes,
	ago_coord2d_ushort_t  * pMap,
	vx_uint32              mapStrideInBytes,
	vx_uint32              fractionalBits
)
{
	const __m128i sstride = _mm_set1_epi32((int)srcImageStrideInBytes);
	// #1806: see HafCpu_Remap_U8_U8_Bilinear -- the weight scale and
	// normalization shift/round both derive from fractionalBits, not the
	// original hardcoded 3/8/32/6.
	const int fracMask = (1 << fractionalBits) - 1;
	const int scale = 1 << fractionalBits;
	const int normShift = 2 * (int)fractionalBits;
	const int normRound = (normShift > 0) ? (1 << (normShift - 1)) : 0;
	const __m128i round32 = _mm_set1_epi32(normRound);
	const __m128i vNormShift128 = _mm_cvtsi32_si128(normShift);
	const __m128i zero128 = _mm_setzero_si128();
	const __m256i round32_avx = _mm256_set1_epi32(normRound);
	const __m128i shufR = _mm_setr_epi8(0, (char)0x80, 4, (char)0x80, 8, (char)0x80, 12, (char)0x80,
	                                    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);
	const __m128i shufG = _mm_setr_epi8(1, (char)0x80, 5, (char)0x80, 9, (char)0x80, 13, (char)0x80,
	                                    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);
	const __m128i shufB = _mm_setr_epi8(2, (char)0x80, 6, (char)0x80, 10, (char)0x80, 14, (char)0x80,
	                                    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);
	const __m128i shufA = _mm_setr_epi8(3, (char)0x80, 7, (char)0x80, 11, (char)0x80, 15, (char)0x80,
	                                    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);
	const __m256i shufR_avx = _mm256_setr_epi8(
	    0, (char)0x80, 4, (char)0x80, 8, (char)0x80, 12, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
	    0, (char)0x80, 4, (char)0x80, 8, (char)0x80, 12, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);
	const __m256i shufG_avx = _mm256_setr_epi8(
	    1, (char)0x80, 5, (char)0x80, 9, (char)0x80, 13, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
	    1, (char)0x80, 5, (char)0x80, 9, (char)0x80, 13, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);
	const __m256i shufB_avx = _mm256_setr_epi8(
	    2, (char)0x80, 6, (char)0x80, 10, (char)0x80, 14, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
	    2, (char)0x80, 6, (char)0x80, 10, (char)0x80, 14, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);
	const __m256i shufA_avx = _mm256_setr_epi8(
	    3, (char)0x80, 7, (char)0x80, 11, (char)0x80, 15, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
	    3, (char)0x80, 7, (char)0x80, 11, (char)0x80, 15, (char)0x80,
	    (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80);

	for (vx_uint32 y = 0; y < dstHeight; ++y)
	{
		ago_coord2d_ushort_t *pMapY_X = (ago_coord2d_ushort_t *)((vx_uint8 *)pMap + y * mapStrideInBytes);
		vx_uint8 *pd = pDstImage + (size_t)y * dstImageStrideInBytes;
		vx_uint32 x = 0;
		for (; x + 4 <= dstWidth; x += 4, pd += 16, pMapY_X += 4)
		{
			__m128i mapfrac, mapxy;
			__m128i off = AgoRemapComputeOffsets_SSE(pMapY_X, sstride, 4, srcWidth, srcHeight, (int)fractionalBits, mapfrac, mapxy);

			int fx0 = M128I(mapfrac).m128i_i16[0];
			int fy0 = M128I(mapfrac).m128i_i16[1];
			int fx1 = M128I(mapfrac).m128i_i16[2];
			int fy1 = M128I(mapfrac).m128i_i16[3];
			int fx2 = M128I(mapfrac).m128i_i16[4];
			int fy2 = M128I(mapfrac).m128i_i16[5];
			int fx3 = M128I(mapfrac).m128i_i16[6];
			int fy3 = M128I(mapfrac).m128i_i16[7];

			int o0 = M128I(off).m128i_i32[0];
			int o1 = M128I(off).m128i_i32[1];
			int o2 = M128I(off).m128i_i32[2];
			int o3 = M128I(off).m128i_i32[3];

			__m128i tl128 = _mm_setr_epi32(
			    (int)((const vx_uint32 *)(pSrcImage + o0))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o1))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o2))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o3))[0]);
			__m128i tr128 = _mm_setr_epi32(
			    (int)((const vx_uint32 *)(pSrcImage + o0 + 4))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o1 + 4))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o2 + 4))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o3 + 4))[0]);
			__m128i bl128 = _mm_setr_epi32(
			    (int)((const vx_uint32 *)(pSrcImage + o0 + srcImageStrideInBytes))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o1 + srcImageStrideInBytes))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o2 + srcImageStrideInBytes))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o3 + srcImageStrideInBytes))[0]);
			__m128i br128 = _mm_setr_epi32(
			    (int)((const vx_uint32 *)(pSrcImage + o0 + srcImageStrideInBytes + 4))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o1 + srcImageStrideInBytes + 4))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o2 + srcImageStrideInBytes + 4))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o3 + srcImageStrideInBytes + 4))[0]);

			__m256i TL = _mm256_set_m128i(zero128, tl128);
			__m256i TR = _mm256_set_m128i(zero128, tr128);
			__m256i BL = _mm256_set_m128i(zero128, bl128);
			__m256i BR = _mm256_set_m128i(zero128, br128);

			__m256i wx = _mm256_setr_epi16(
			    (short)(scale - fx0), (short)fx0, (short)(scale - fx1), (short)fx1,
			    (short)(scale - fx2), (short)fx2, (short)(scale - fx3), (short)fx3,
			    (short)(scale - fx0), (short)fx0, (short)(scale - fx1), (short)fx1,
			    (short)(scale - fx2), (short)fx2, (short)(scale - fx3), (short)fx3);
			__m256i wy = _mm256_setr_epi16(
			    (short)(scale - fy0), (short)fy0, (short)(scale - fy1), (short)fy1,
			    (short)(scale - fy2), (short)fy2, (short)(scale - fy3), (short)fy3,
			    (short)(scale - fy0), (short)fy0, (short)(scale - fy1), (short)fy1,
			    (short)(scale - fy2), (short)fy2, (short)(scale - fy3), (short)fy3);

			__m256i fy_vec = _mm256_setr_epi32(fy0, fy1, fy2, fy3, 0, 0, 0, 0);
			__m256i onemyf_vec = _mm256_sub_epi32(_mm256_set1_epi32(scale), fy_vec);

			__m256i cR0 = _mm256_shuffle_epi8(TL, shufR_avx);
			__m256i cR1 = _mm256_shuffle_epi8(TR, shufR_avx);
			__m256i cR2 = _mm256_shuffle_epi8(BL, shufR_avx);
			__m256i cR3 = _mm256_shuffle_epi8(BR, shufR_avx);
			__m256i topR = _mm256_unpacklo_epi16(cR0, cR1);
			__m256i botR = _mm256_unpacklo_epi16(cR2, cR3);
			__m256i topR32 = _mm256_madd_epi16(topR, wx);
			__m256i botR32 = _mm256_madd_epi16(botR, wx);
			__m256i resR32 = _mm256_add_epi32(
			    _mm256_mullo_epi32(topR32, onemyf_vec),
			    _mm256_mullo_epi32(botR32, fy_vec));
			resR32 = _mm256_add_epi32(resR32, round32_avx);
			resR32 = _mm256_srl_epi32(resR32, vNormShift128);
			__m256i resR16 = _mm256_packus_epi32(resR32, resR32);
			__m256i resR8 = _mm256_packus_epi16(resR16, resR16);
			int rv = _mm_cvtsi128_si32(_mm256_castsi256_si128(resR8));

			__m256i cG0 = _mm256_shuffle_epi8(TL, shufG_avx);
			__m256i cG1 = _mm256_shuffle_epi8(TR, shufG_avx);
			__m256i cG2 = _mm256_shuffle_epi8(BL, shufG_avx);
			__m256i cG3 = _mm256_shuffle_epi8(BR, shufG_avx);
			__m256i topG = _mm256_unpacklo_epi16(cG0, cG1);
			__m256i botG = _mm256_unpacklo_epi16(cG2, cG3);
			__m256i topG32 = _mm256_madd_epi16(topG, wx);
			__m256i botG32 = _mm256_madd_epi16(botG, wx);
			__m256i resG32 = _mm256_add_epi32(
			    _mm256_mullo_epi32(topG32, onemyf_vec),
			    _mm256_mullo_epi32(botG32, fy_vec));
			resG32 = _mm256_add_epi32(resG32, round32_avx);
			resG32 = _mm256_srl_epi32(resG32, vNormShift128);
			__m256i resG16 = _mm256_packus_epi32(resG32, resG32);
			__m256i resG8 = _mm256_packus_epi16(resG16, resG16);
			int gv = _mm_cvtsi128_si32(_mm256_castsi256_si128(resG8));

			__m256i cB0 = _mm256_shuffle_epi8(TL, shufB_avx);
			__m256i cB1 = _mm256_shuffle_epi8(TR, shufB_avx);
			__m256i cB2 = _mm256_shuffle_epi8(BL, shufB_avx);
			__m256i cB3 = _mm256_shuffle_epi8(BR, shufB_avx);
			__m256i topB = _mm256_unpacklo_epi16(cB0, cB1);
			__m256i botB = _mm256_unpacklo_epi16(cB2, cB3);
			__m256i topB32 = _mm256_madd_epi16(topB, wx);
			__m256i botB32 = _mm256_madd_epi16(botB, wx);
			__m256i resB32 = _mm256_add_epi32(
			    _mm256_mullo_epi32(topB32, onemyf_vec),
			    _mm256_mullo_epi32(botB32, fy_vec));
			resB32 = _mm256_add_epi32(resB32, round32_avx);
			resB32 = _mm256_srl_epi32(resB32, vNormShift128);
			__m256i resB16 = _mm256_packus_epi32(resB32, resB32);
			__m256i resB8 = _mm256_packus_epi16(resB16, resB16);
			int bv = _mm_cvtsi128_si32(_mm256_castsi256_si128(resB8));

			__m256i cA0 = _mm256_shuffle_epi8(TL, shufA_avx);
			__m256i cA1 = _mm256_shuffle_epi8(TR, shufA_avx);
			__m256i cA2 = _mm256_shuffle_epi8(BL, shufA_avx);
			__m256i cA3 = _mm256_shuffle_epi8(BR, shufA_avx);
			__m256i topA = _mm256_unpacklo_epi16(cA0, cA1);
			__m256i botA = _mm256_unpacklo_epi16(cA2, cA3);
			__m256i topA32 = _mm256_madd_epi16(topA, wx);
			__m256i botA32 = _mm256_madd_epi16(botA, wx);
			__m256i resA32 = _mm256_add_epi32(
			    _mm256_mullo_epi32(topA32, onemyf_vec),
			    _mm256_mullo_epi32(botA32, fy_vec));
			resA32 = _mm256_add_epi32(resA32, round32_avx);
			resA32 = _mm256_srl_epi32(resA32, vNormShift128);
			__m256i resA16 = _mm256_packus_epi32(resA32, resA32);
			__m256i resA8 = _mm256_packus_epi16(resA16, resA16);
			int av = _mm_cvtsi128_si32(_mm256_castsi256_si128(resA8));

			__m128i rg = _mm_unpacklo_epi8(_mm_cvtsi32_si128(rv), _mm_cvtsi32_si128(gv));
			__m128i ba = _mm_unpacklo_epi8(_mm_cvtsi32_si128(bv), _mm_cvtsi32_si128(av));
			__m128i rgba = _mm_unpacklo_epi16(rg, ba);
			_mm_storeu_si128((__m128i *)pd, rgba);
		}
		for (; x + 2 <= dstWidth; x += 2, pd += 8, pMapY_X += 2)
		{
			// Decode one entry at a time: a four-entry SSE load would read past
			// the remap allocation when fewer than four entries remain in the row.
			int fx0, fy0, fx1, fy1;
			int o0 = AgoRemapComputeOffset1(pMapY_X,     (int)srcImageStrideInBytes, 4, (int)srcWidth, (int)srcHeight, (int)fractionalBits, fx0, fy0);
			int o1 = AgoRemapComputeOffset1(pMapY_X + 1, (int)srcImageStrideInBytes, 4, (int)srcWidth, (int)srcHeight, (int)fractionalBits, fx1, fy1);

			__m128i weights = _mm_setr_epi16(
			    (short)((scale - fx0) * (scale - fy0)), (short)(fx0 * (scale - fy0)),
			    (short)((scale - fx0) * fy0),       (short)(fx0 * fy0),
			    (short)((scale - fx1) * (scale - fy1)), (short)(fx1 * (scale - fy1)),
			    (short)((scale - fx1) * fy1),       (short)(fx1 * fy1));

			__m128i c0 = _mm_setr_epi32(
			    (int)((const vx_uint32 *)(pSrcImage + o0))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o0 + 4))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o0 + srcImageStrideInBytes))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o0 + srcImageStrideInBytes + 4))[0]);
			__m128i c1 = _mm_setr_epi32(
			    (int)((const vx_uint32 *)(pSrcImage + o1))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o1 + 4))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o1 + srcImageStrideInBytes))[0],
			    (int)((const vx_uint32 *)(pSrcImage + o1 + srcImageStrideInBytes + 4))[0]);

			__m128i p0R = _mm_shuffle_epi8(c0, shufR);
			__m128i p1R = _mm_shuffle_epi8(c1, shufR);
			__m128i p01R = _mm_unpacklo_epi64(p0R, p1R);
			__m128i accR = _mm_madd_epi16(p01R, weights);
			accR = _mm_hadd_epi32(accR, accR);
			accR = _mm_add_epi32(accR, round32);
			accR = _mm_srl_epi32(accR, vNormShift128);
			accR = _mm_packus_epi32(accR, accR);
			accR = _mm_packus_epi16(accR, accR);
			int rv = _mm_cvtsi128_si32(accR) & 0xFFFF;

			__m128i p0G = _mm_shuffle_epi8(c0, shufG);
			__m128i p1G = _mm_shuffle_epi8(c1, shufG);
			__m128i p01G = _mm_unpacklo_epi64(p0G, p1G);
			__m128i accG = _mm_madd_epi16(p01G, weights);
			accG = _mm_hadd_epi32(accG, accG);
			accG = _mm_add_epi32(accG, round32);
			accG = _mm_srl_epi32(accG, vNormShift128);
			accG = _mm_packus_epi32(accG, accG);
			accG = _mm_packus_epi16(accG, accG);
			int gv = _mm_cvtsi128_si32(accG) & 0xFFFF;

			__m128i p0B = _mm_shuffle_epi8(c0, shufB);
			__m128i p1B = _mm_shuffle_epi8(c1, shufB);
			__m128i p01B = _mm_unpacklo_epi64(p0B, p1B);
			__m128i accB = _mm_madd_epi16(p01B, weights);
			accB = _mm_hadd_epi32(accB, accB);
			accB = _mm_add_epi32(accB, round32);
			accB = _mm_srl_epi32(accB, vNormShift128);
			accB = _mm_packus_epi32(accB, accB);
			accB = _mm_packus_epi16(accB, accB);
			int bv = _mm_cvtsi128_si32(accB) & 0xFFFF;

			__m128i p0A = _mm_shuffle_epi8(c0, shufA);
			__m128i p1A = _mm_shuffle_epi8(c1, shufA);
			__m128i p01A = _mm_unpacklo_epi64(p0A, p1A);
			__m128i accA = _mm_madd_epi16(p01A, weights);
			accA = _mm_hadd_epi32(accA, accA);
			accA = _mm_add_epi32(accA, round32);
			accA = _mm_srl_epi32(accA, vNormShift128);
			accA = _mm_packus_epi32(accA, accA);
			accA = _mm_packus_epi16(accA, accA);
			int av = _mm_cvtsi128_si32(accA) & 0xFFFF;

			pd[0] = (vx_uint8)(rv);
			pd[1] = (vx_uint8)(gv);
			pd[2] = (vx_uint8)(bv);
			pd[3] = (vx_uint8)(av);
			pd[4] = (vx_uint8)(rv >> 8);
			pd[5] = (vx_uint8)(gv >> 8);
			pd[6] = (vx_uint8)(bv >> 8);
			pd[7] = (vx_uint8)(av >> 8);
		}
		// scalar tail
		for (; x < dstWidth; ++x, pd += 4, ++pMapY_X)
		{
			int mx, my, fx, fy;
			if (pMapY_X->x == 0xFFFF || pMapY_X->y == 0xFFFF) {
				mx = 1; my = 1; fx = 0; fy = 0;
			} else {
				mx = pMapY_X->x >> fractionalBits;
				my = pMapY_X->y >> fractionalBits;
				fx = pMapY_X->x & fracMask;
				fy = pMapY_X->y & fracMask;
			}
			if (mx < 0) { mx = 0; fx = 0; }
			if (my < 0) { my = 0; fy = 0; }
			if (mx >= (int)srcWidth - 1) { mx = (int)srcWidth - 2; fx = 0; }
			if (my >= (int)srcHeight - 1) { my = (int)srcHeight - 2; fy = 0; }
			const vx_uint8 *p = pSrcImage + (size_t)my * srcImageStrideInBytes + (size_t)mx * 4;
			const vx_uint8 *p2 = p + srcImageStrideInBytes;
			int w00 = (scale - fx) * (scale - fy), w10 = fx * (scale - fy), w01 = (scale - fx) * fy, w11 = fx * fy;
			for (int c = 0; c < 4; ++c)
			{
				int v = (p[c] * w00 + p[c + 4] * w10 + p2[c] * w01 + p2[c + 4] * w11 + normRound) >> normShift;
				pd[c] = (vx_uint8)v;
			}
		}
	}
	return AGO_SUCCESS;
}

int HafCpu_Remap_U24_U24_Nearest
(
	vx_uint32              dstWidth,
	vx_uint32              dstHeight,
	vx_uint8             * pDstImage,
	vx_uint32              dstImageStrideInBytes,
	vx_uint32              srcWidth,
	vx_uint32              srcHeight,
	vx_uint8             * pSrcImage,
	vx_uint32              srcImageStrideInBytes,
	ago_coord2d_ushort_t  * pMap,
	vx_uint32              mapStrideInBytes,
	vx_uint32              fractionalBits
)
{
	const int fracMask = (1 << fractionalBits) - 1;
	for (vx_uint32 y = 0; y < dstHeight; ++y)
	{
		ago_coord2d_ushort_t *pMapY_X = (ago_coord2d_ushort_t *)((vx_uint8 *)pMap + y * mapStrideInBytes);
		vx_uint8 *pd = pDstImage + (size_t)y * dstImageStrideInBytes;
		for (vx_uint32 x = 0; x < dstWidth; ++x, pd += 3, ++pMapY_X)
		{
			int mx, my;
			if (pMapY_X->x == 0xFFFF || pMapY_X->y == 0xFFFF) {
				mx = 1; my = 1;
			} else {
				mx = (pMapY_X->x >> fractionalBits) + (((pMapY_X->x & fracMask) > (vx_uint32)(fracMask >> 1)) ? 1 : 0);
				my = (pMapY_X->y >> fractionalBits) + (((pMapY_X->y & fracMask) > (vx_uint32)(fracMask >> 1)) ? 1 : 0);
			}
			if (mx < 0) mx = 0;
			if (my < 0) my = 0;
			if (mx >= (int)srcWidth) mx = (int)srcWidth - 1;
			if (my >= (int)srcHeight) my = (int)srcHeight - 1;
			const vx_uint8 *p = pSrcImage + (size_t)my * srcImageStrideInBytes + (size_t)mx * 3;
			pd[0] = p[0]; pd[1] = p[1]; pd[2] = p[2];
		}
	}
	return AGO_SUCCESS;
}

// CPU scalar fallback for RGBX (U32) nearest remap.
int HafCpu_Remap_U32_U32_Nearest
(
	vx_uint32              dstWidth,
	vx_uint32              dstHeight,
	vx_uint8             * pDstImage,
	vx_uint32              dstImageStrideInBytes,
	vx_uint32              srcWidth,
	vx_uint32              srcHeight,
	vx_uint8             * pSrcImage,
	vx_uint32              srcImageStrideInBytes,
	ago_coord2d_ushort_t  * pMap,
	vx_uint32              mapStrideInBytes,
	vx_uint32              fractionalBits
)
{
	const int fracMask = (1 << fractionalBits) - 1;
	for (vx_uint32 y = 0; y < dstHeight; ++y)
	{
		ago_coord2d_ushort_t *pMapY_X = (ago_coord2d_ushort_t *)((vx_uint8 *)pMap + y * mapStrideInBytes);
		vx_uint8 *pd = pDstImage + (size_t)y * dstImageStrideInBytes;
		for (vx_uint32 x = 0; x < dstWidth; ++x, pd += 4, ++pMapY_X)
		{
			int mx, my;
			if (pMapY_X->x == 0xFFFF || pMapY_X->y == 0xFFFF) {
				mx = 1; my = 1;
			} else {
				mx = (pMapY_X->x >> fractionalBits) + (((pMapY_X->x & fracMask) > (vx_uint32)(fracMask >> 1)) ? 1 : 0);
				my = (pMapY_X->y >> fractionalBits) + (((pMapY_X->y & fracMask) > (vx_uint32)(fracMask >> 1)) ? 1 : 0);
			}
			if (mx < 0) mx = 0;
			if (my < 0) my = 0;
			if (mx >= (int)srcWidth) mx = (int)srcWidth - 1;
			if (my >= (int)srcHeight) my = (int)srcHeight - 1;
			const vx_uint32 *p = (const vx_uint32 *)(pSrcImage + (size_t)my * srcImageStrideInBytes + (size_t)mx * 4);
			*(vx_uint32 *)pd = *p;
		}
	}
	return AGO_SUCCESS;
}


int HafCpu_Remap_U24_U24_Bilinear_Constant
(
	vx_uint32				  dstWidth,
	vx_uint32				  dstHeight,
	vx_uint8				 * pDstImage,
	vx_uint32				  dstImageStrideInBytes,
	vx_uint32				  srcWidth,
	vx_uint32				  srcHeight,
	vx_uint8				 * pSrcImage,
	vx_uint32				  srcImageStrideInBytes,
	ago_coord2d_ushort_t  * pMap,
	vx_uint32				  mapStrideInBytes,
	vx_uint8				  borderValue,
	vx_uint32				  fractionalBits
)
{
	const int fracMask = (1 << fractionalBits) - 1;
	const int scale = 1 << fractionalBits;
	const int normShift = 2 * (int)fractionalBits;
	const int normRound = (normShift > 0) ? (1 << (normShift - 1)) : 0;
	for (vx_uint32 y = 0; y < dstHeight; ++y)
	{
		ago_coord2d_ushort_t *pMapY_X = (ago_coord2d_ushort_t *)((vx_uint8 *)pMap + (size_t)y * mapStrideInBytes);
		vx_uint8 *pd = pDstImage + (size_t)y * dstImageStrideInBytes;
		for (vx_uint32 x = 0; x < dstWidth; ++x, ++pMapY_X, pd += 3)
		{
			if (pMapY_X->x == 0xFFFF || pMapY_X->y == 0xFFFF) {
				pd[0] = borderValue;
				pd[1] = borderValue;
				pd[2] = borderValue;
			} else {
				int mx = pMapY_X->x >> fractionalBits;
				int my = pMapY_X->y >> fractionalBits;
				int fx = pMapY_X->x & fracMask;
				int fy = pMapY_X->y & fracMask;
				int w00 = (scale - fx) * (scale - fy), w10 = fx * (scale - fy), w01 = (scale - fx) * fy, w11 = fx * fy;
				for (int c = 0; c < 3; ++c)
				{
					int v00 = ((mx	   >= 0) && (my	   >= 0) && (mx	   < (int)srcWidth) && (my	   < (int)srcHeight)) ? pSrcImage[(size_t)my * srcImageStrideInBytes + (size_t)mx * 3 + c] : borderValue;
					int v10 = ((mx + 1 >= 0) && (my	   >= 0) && (mx + 1 < (int)srcWidth) && (my	   < (int)srcHeight)) ? pSrcImage[(size_t)my * srcImageStrideInBytes + (size_t)(mx + 1) * 3 + c] : borderValue;
					int v01 = ((mx	   >= 0) && (my + 1 >= 0) && (mx	   < (int)srcWidth) && (my + 1 < (int)srcHeight)) ? pSrcImage[(size_t)(my + 1) * srcImageStrideInBytes + (size_t)mx * 3 + c] : borderValue;
					int v11 = ((mx + 1 >= 0) && (my + 1 >= 0) && (mx + 1 < (int)srcWidth) && (my + 1 < (int)srcHeight)) ? pSrcImage[(size_t)(my + 1) * srcImageStrideInBytes + (size_t)(mx + 1) * 3 + c] : borderValue;
					pd[c] = (vx_uint8)((v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11 + normRound) >> normShift);
				}
			}
		}
	}
	return AGO_SUCCESS;
}

int HafCpu_Remap_U24_U24_Nearest_Constant
(
	vx_uint32				  dstWidth,
	vx_uint32				  dstHeight,
	vx_uint8				 * pDstImage,
	vx_uint32				  dstImageStrideInBytes,
	vx_uint32				  srcWidth,
	vx_uint32				  srcHeight,
	vx_uint8				 * pSrcImage,
	vx_uint32				  srcImageStrideInBytes,
	ago_coord2d_ushort_t  * pMap,
	vx_uint32				  mapStrideInBytes,
	vx_uint8				  borderValue,
	vx_uint32				  fractionalBits
)
{
	const int fracMask = (1 << fractionalBits) - 1;
	for (vx_uint32 y = 0; y < dstHeight; ++y)
	{
		ago_coord2d_ushort_t *pMapY_X = (ago_coord2d_ushort_t *)((vx_uint8 *)pMap + y * mapStrideInBytes);
		vx_uint8 *pd = pDstImage + (size_t)y * dstImageStrideInBytes;
		for (vx_uint32 x = 0; x < dstWidth; ++x, pd += 3, ++pMapY_X)
		{
			int mx, my;
			bool useBorder = false;
			if (pMapY_X->x == 0xFFFF || pMapY_X->y == 0xFFFF) {
				useBorder = true;
				mx = 0; my = 0;
			} else {
				mx = (pMapY_X->x >> fractionalBits) + (((pMapY_X->x & fracMask) > (vx_uint32)(fracMask >> 1)) ? 1 : 0);
				my = (pMapY_X->y >> fractionalBits) + (((pMapY_X->y & fracMask) > (vx_uint32)(fracMask >> 1)) ? 1 : 0);
			}
			for (int c = 0; c < 3; ++c)
			{
				if (useBorder)
					pd[c] = borderValue;
				else if (mx >= 0 && my >= 0 && mx < (int)srcWidth && my < (int)srcHeight)
						pd[c] = pSrcImage[(size_t)my * srcImageStrideInBytes + (size_t)mx * 3 + c];
				else
						pd[c] = borderValue;
			}
		}
	}
	return AGO_SUCCESS;
}

int HafCpu_Remap_U32_U32_Bilinear_Constant
(
	vx_uint32				  dstWidth,
	vx_uint32				  dstHeight,
	vx_uint8				 * pDstImage,
	vx_uint32				  dstImageStrideInBytes,
	vx_uint32				  srcWidth,
	vx_uint32				  srcHeight,
	vx_uint8				 * pSrcImage,
	vx_uint32				  srcImageStrideInBytes,
	ago_coord2d_ushort_t  * pMap,
	vx_uint32				  mapStrideInBytes,
	vx_uint8				  borderValue,
	vx_uint32				  fractionalBits
)
{
	const int fracMask = (1 << fractionalBits) - 1;
	const int scale = 1 << fractionalBits;
	const int normShift = 2 * (int)fractionalBits;
	const int normRound = (normShift > 0) ? (1 << (normShift - 1)) : 0;
	for (vx_uint32 y = 0; y < dstHeight; ++y)
	{
		ago_coord2d_ushort_t *pMapY_X = (ago_coord2d_ushort_t *)((vx_uint8 *)pMap + (size_t)y * mapStrideInBytes);
		vx_uint8 *pd = pDstImage + (size_t)y * dstImageStrideInBytes;
		for (vx_uint32 x = 0; x < dstWidth; ++x, ++pMapY_X, pd += 4)
		{
			if (pMapY_X->x == 0xFFFF || pMapY_X->y == 0xFFFF) {
				pd[0] = borderValue;
				pd[1] = borderValue;
				pd[2] = borderValue;
				pd[3] = borderValue;
			} else {
				int mx = pMapY_X->x >> fractionalBits;
				int my = pMapY_X->y >> fractionalBits;
				int fx = pMapY_X->x & fracMask;
				int fy = pMapY_X->y & fracMask;
				int w00 = (scale - fx) * (scale - fy), w10 = fx * (scale - fy), w01 = (scale - fx) * fy, w11 = fx * fy;
				for (int c = 0; c < 4; ++c)
				{
					int v00 = ((mx	   >= 0) && (my	   >= 0) && (mx	   < (int)srcWidth) && (my	   < (int)srcHeight)) ? pSrcImage[(size_t)my * srcImageStrideInBytes + (size_t)mx * 4 + c] : borderValue;
					int v10 = ((mx + 1 >= 0) && (my	   >= 0) && (mx + 1 < (int)srcWidth) && (my	   < (int)srcHeight)) ? pSrcImage[(size_t)my * srcImageStrideInBytes + (size_t)(mx + 1) * 4 + c] : borderValue;
					int v01 = ((mx	   >= 0) && (my + 1 >= 0) && (mx	   < (int)srcWidth) && (my + 1 < (int)srcHeight)) ? pSrcImage[(size_t)(my + 1) * srcImageStrideInBytes + (size_t)mx * 4 + c] : borderValue;
					int v11 = ((mx + 1 >= 0) && (my + 1 >= 0) && (mx + 1 < (int)srcWidth) && (my + 1 < (int)srcHeight)) ? pSrcImage[(size_t)(my + 1) * srcImageStrideInBytes + (size_t)(mx + 1) * 4 + c] : borderValue;
					pd[c] = (vx_uint8)((v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11 + normRound) >> normShift);
				}
			}
		}
	}
	return AGO_SUCCESS;
}

int HafCpu_Remap_U32_U32_Nearest_Constant
(
	vx_uint32				  dstWidth,
	vx_uint32				  dstHeight,
	vx_uint8				 * pDstImage,
	vx_uint32				  dstImageStrideInBytes,
	vx_uint32				  srcWidth,
	vx_uint32				  srcHeight,
	vx_uint8				 * pSrcImage,
	vx_uint32				  srcImageStrideInBytes,
	ago_coord2d_ushort_t  * pMap,
	vx_uint32				  mapStrideInBytes,
	vx_uint8				  borderValue,
	vx_uint32				  fractionalBits
)
{
	const int fracMask = (1 << fractionalBits) - 1;
	for (vx_uint32 y = 0; y < dstHeight; ++y)
	{
		ago_coord2d_ushort_t *pMapY_X = (ago_coord2d_ushort_t *)((vx_uint8 *)pMap + y * mapStrideInBytes);
		vx_uint8 *pd = pDstImage + (size_t)y * dstImageStrideInBytes;
		for (vx_uint32 x = 0; x < dstWidth; ++x, pd += 4, ++pMapY_X)
		{
			int mx, my;
			bool useBorder = false;
			if (pMapY_X->x == 0xFFFF || pMapY_X->y == 0xFFFF) {
				useBorder = true;
				mx = 0; my = 0;
			} else {
				mx = (pMapY_X->x >> fractionalBits) + (((pMapY_X->x & fracMask) > (vx_uint32)(fracMask >> 1)) ? 1 : 0);
				my = (pMapY_X->y >> fractionalBits) + (((pMapY_X->y & fracMask) > (vx_uint32)(fracMask >> 1)) ? 1 : 0);
			}
			for (int c = 0; c < 4; ++c)
			{
				if (useBorder)
					pd[c] = borderValue;
				else if (mx >= 0 && my >= 0 && mx < (int)srcWidth && my < (int)srcHeight)
						pd[c] = pSrcImage[(size_t)my * srcImageStrideInBytes + (size_t)mx * 4 + c];
				else
						pd[c] = borderValue;
			}
		}
	}
	return AGO_SUCCESS;
}

int HafCpu_Remap_U8_U8_Bilinear_Constant
(
	vx_uint32              dstWidth,
	vx_uint32              dstHeight,
	vx_uint8             * pDstImage,
	vx_uint32              dstImageStrideInBytes,
	vx_uint32              srcWidth,
	vx_uint32              srcHeight,
	vx_uint8             * pSrcImage,
	vx_uint32              srcImageStrideInBytes,
	ago_coord2d_ushort_t  * pMap,
	vx_uint32              mapStrideInBytes,
	vx_uint8               borderValue,
	vx_uint32              fractionalBits
)
{
	__m128i zeromask = _mm_setzero_si128();
	__m128i mapxy, mapfrac;

	const __m128i sstride = _mm_set1_epi32(srcImageStrideInBytes);
	const __m128i pborder = _mm_set1_epi32(borderValue);
	// #1806: see HafCpu_Remap_U8_U8_Bilinear for why the decode shift/mask and
	// the weight-normalization shift/rounding both need to scale with
	// fractionalBits instead of the hardcoded 3/8/32/6.
	const int fracMask = (1 << fractionalBits) - 1;
	const int scale = 1 << fractionalBits;
	const int normShift = 2 * (int)fractionalBits;
	const int normRound = (normShift > 0) ? (1 << (normShift - 1)) : 0;
	const __m128i round = _mm_set1_epi32(normRound);
	const __m128i vFracBits = _mm_cvtsi32_si128((int)fractionalBits);
	const __m128i vNormShift = _mm_cvtsi32_si128(normShift);

	unsigned char *pchDst = (unsigned char*)pDstImage;
	unsigned char *pchMap = (unsigned char *)pMap;

	auto scalar_pixel = [&](ago_coord2d_ushort_t *pMapY_X) -> vx_uint8 {
		int mx, my, fx, fy;
		bool useBorder = false;
		if (pMapY_X->x == 0xFFFF || pMapY_X->y == 0xFFFF) {
			useBorder = true;
			mx = 0; my = 0; fx = 0; fy = 0;
		} else {
			mx = pMapY_X->x >> fractionalBits;
			my = pMapY_X->y >> fractionalBits;
			fx = pMapY_X->x & fracMask;
			fy = pMapY_X->y & fracMask;
		}
		int w00 = (scale - fx) * (scale - fy), w10 = fx * (scale - fy), w01 = (scale - fx) * fy, w11 = fx * fy;
		int v00, v10, v01, v11;
		if (useBorder) {
			v00 = v10 = v01 = v11 = borderValue;
		} else {
			v00 = ((mx		 >= 0) && (my		 >= 0) && (mx		 < (int)srcWidth) && (my		 < (int)srcHeight)) ? pSrcImage[(size_t)my * srcImageStrideInBytes + (size_t)mx] : borderValue;
			v10 = ((mx + 1 >= 0) && (my		 >= 0) && (mx + 1 < (int)srcWidth) && (my		 < (int)srcHeight)) ? pSrcImage[(size_t)my * srcImageStrideInBytes + (size_t)(mx + 1)] : borderValue;
			v01 = ((mx		 >= 0) && (my + 1 >= 0) && (mx		 < (int)srcWidth) && (my + 1 < (int)srcHeight)) ? pSrcImage[(size_t)(my + 1) * srcImageStrideInBytes + (size_t)mx] : borderValue;
			v11 = ((mx + 1 >= 0) && (my + 1 >= 0) && (mx + 1 < (int)srcWidth) && (my + 1 < (int)srcHeight)) ? pSrcImage[(size_t)(my + 1) * srcImageStrideInBytes + (size_t)(mx + 1)] : borderValue;
		}
		return (vx_uint8)((v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11 + normRound) >> normShift);
	};

	// The SIMD path for a 4-pixel block is only valid when every pixel's 2x2 sample
	// neighborhood lies fully inside the source image and none of the entries are the
	// out-of-bounds sentinel (0xFFFF). The remap table is arbitrary, so an interior
	// destination pixel can still reference a source-edge coordinate; the in-bounds
	// test must therefore be made per block at run time. A destination-column heuristic
	// derived from srcWidth is wrong for non-identity maps (e.g. a mirror table) and
	// both over-reads the source buffer and skips constant-border substitution. Blocks
	// that are not fully safe, and the sub-4-pixel tail, use the scalar per-neighbor path.
	auto block_simd_safe = [&](const ago_coord2d_ushort_t *pMapY_X) -> bool {
		for (int k = 0; k < 4; ++k) {
			const ago_coord2d_ushort_t &m = pMapY_X[k];
			if (m.x == 0xFFFF || m.y == 0xFFFF)
				return false;
			int mx = m.x >> fractionalBits, my = m.y >> fractionalBits;
			if (mx < 0 || my < 0 || (mx + 3) >= (int)srcWidth || (my + 1) >= (int)srcHeight)
				return false;
		}
		return true;
	};

	for (vx_uint32 y = 0; y < dstHeight; ++y)
	{
		ago_coord2d_ushort_t *pMapRow = (ago_coord2d_ushort_t *)(pchMap + y * mapStrideInBytes);
		unsigned char *pDstRow = pchDst + y * dstImageStrideInBytes;

		vx_uint32 x = 0;
		for (; x + 4 <= dstWidth; x += 4)
		{
			ago_coord2d_ushort_t *pMapY_X = pMapRow + x;
			if (!block_simd_safe(pMapY_X))
			{
				for (int k = 0; k < 4; ++k)
					pDstRow[x + k] = scalar_pixel(pMapY_X + k);
				continue;
			}

			unsigned int *pdst = (unsigned int *)(pDstRow + x);
			__m128i temp0, temp1, w_xy, oneminusxy, p12, p34, mask;
			unsigned char *p0;
			mapxy = _mm_loadu_si128((__m128i *)pMapY_X);
			mask = _mm_cmpeq_epi16(mapxy, CONST_FFFF);
			mapxy = _mm_andnot_si128(mask, mapxy);
			mapxy = _mm_or_si128(mapxy, _mm_and_si128(mask, zeromask));

			mapfrac = _mm_and_si128(mapxy, _mm_set1_epi16((short)fracMask));
			oneminusxy = _mm_sub_epi16(_mm_set1_epi16((short)scale), mapfrac);
			mapxy = _mm_srl_epi16(mapxy, vFracBits);
			temp0 = _mm_srli_epi32(mapxy, 16);
			mapxy = _mm_and_si128(mapxy, CONST_0000FFFF);
			temp0 = _mm_mullo_epi32(temp0, sstride);
			mapxy = _mm_add_epi32(mapxy, temp0);

			p0 = &pSrcImage[M128I(mapxy).m128i_i32[0]];
			p12 = _mm_cvtsi32_si128(((unsigned int *)p0)[0]);
			p34 = _mm_cvtsi32_si128(((unsigned int *)(p0 + srcImageStrideInBytes))[0]);
			temp0 = _mm_unpacklo_epi16(oneminusxy, mapfrac);
			temp1 = _mm_unpacklo_epi32(temp0, temp0);
			temp0 = _mm_unpackhi_epi32(temp0, temp0);
			w_xy = _mm_unpacklo_epi64(temp1, temp0);
			temp1 = _mm_unpackhi_epi64(temp1, temp0);
			temp1 = _mm_shufflelo_epi16(temp1, 0xd8);
			temp1 = _mm_shufflehi_epi16(temp1, 0xd8);
			w_xy = _mm_mullo_epi16(w_xy, temp1);
			p12 = _mm_unpacklo_epi16(p12, p34);
			p0 = &pSrcImage[M128I(mapxy).m128i_i32[1]];
			temp0 = _mm_cvtsi32_si128(((unsigned int *)p0)[0]);
			p34 = _mm_cvtsi32_si128(((unsigned int *)(p0 + srcImageStrideInBytes))[0]);
			temp0 = _mm_unpacklo_epi16(temp0, p34);
			p12 = _mm_unpacklo_epi32(p12, temp0);
			p12 = _mm_unpacklo_epi8(p12, zeromask);
			p12 = _mm_madd_epi16(p12, w_xy);
			p34 = _mm_hadd_epi32(p12, p12);

			temp0 = _mm_unpackhi_epi16(oneminusxy, mapfrac);
			temp1 = _mm_unpacklo_epi32(temp0, temp0);
			temp0 = _mm_unpackhi_epi32(temp0, temp0);
			w_xy = _mm_unpacklo_epi64(temp1, temp0);
			temp1 = _mm_unpackhi_epi64(temp1, temp0);
			temp1 = _mm_shufflelo_epi16(temp1, 0xd8);
			temp1 = _mm_shufflehi_epi16(temp1, 0xd8);
			w_xy = _mm_mullo_epi16(w_xy, temp1);
			p0 = &pSrcImage[M128I(mapxy).m128i_i32[2]];
			p12 = _mm_cvtsi32_si128(((unsigned int *)p0)[0]);
			temp0 = _mm_cvtsi32_si128(((unsigned int *)(p0 + srcImageStrideInBytes))[0]);
			p12 = _mm_unpacklo_epi16(p12, temp0);
			p0 = &pSrcImage[M128I(mapxy).m128i_i32[3]];
			temp0 = _mm_cvtsi32_si128(((unsigned int *)p0)[0]);
			temp1 = _mm_cvtsi32_si128(((unsigned int *)(p0 + srcImageStrideInBytes))[0]);
			temp0 = _mm_unpacklo_epi16(temp0, temp1);
			p12 = _mm_unpacklo_epi32(p12, temp0);
			p12 = _mm_unpacklo_epi8(p12, zeromask);
			p12 = _mm_madd_epi16(p12, w_xy);
			temp0 = _mm_hadd_epi32(p12, p12);
			p34 = _mm_unpacklo_epi64(p34, temp0);
			p34 = _mm_add_epi32(p34, round);
			p34 = _mm_srl_epi32(p34, vNormShift);
			p34 = _mm_andnot_si128(mask, p34);
			mask = _mm_and_si128(mask, pborder);
			p34 = _mm_or_si128(p34, mask);
			p34 = _mm_packus_epi32(p34, zeromask);
			p34 = _mm_packus_epi16(p34, zeromask);
			*pdst++ = M128I(p34).m128i_i32[0];
		}

		for (; x < dstWidth; ++x)
			pDstRow[x] = scalar_pixel(pMapRow + x);
	}

	return AGO_SUCCESS;
}
// The dst pixels are nearest affine transformed (truncate towards zero rounding). Bounday_mode is not specified. 
// If the transformed location is out of bounds: 0 or max pixel will be used as substitution.
int HafCpu_WarpAffine_U8_U8_Nearest
(
vx_uint32             dstWidth,
vx_uint32             dstHeight,
vx_uint8            * pDstImage,
vx_uint32             dstImageStrideInBytes,
vx_uint32             srcWidth,
vx_uint32             srcHeight,
vx_uint8            * pSrcImage,
vx_uint32             srcImageStrideInBytes,
ago_affine_matrix_t * matrix,
vx_uint8			* pLocalData
)
{
	__m128  ymap, xmap, ydest, xdest;
	__m128i srcb, src_s;
	__m128i zeromask = _mm_setzero_si128();

	const float r00 = matrix->matrix[0][0];
	const float r10 = matrix->matrix[0][1];
	const float r01 = matrix->matrix[1][0];
	const float r11 = matrix->matrix[1][1];
	const float const1 = matrix->matrix[2][0];
	const float const2 = matrix->matrix[2][1];

	const __m128 srcbx = _mm_set1_ps((float)srcWidth);
	const __m128 srcby = _mm_set1_ps((float)srcHeight);
	const __m128 zero = _mm_set1_ps(0);
	srcb = _mm_set1_epi32((srcHeight*srcImageStrideInBytes) - 1);
	src_s = _mm_set1_epi32(srcImageStrideInBytes);

	// check if all mapped pixels are valid or not
	bool bBoder = (const1 < 0) | (const2 < 0) | (const1 >= srcWidth) | (const2 >= srcHeight);
	// check for (dstWidth, 0)
	float x1 = (r00*dstWidth + const1);
	float y1 = (r10*dstWidth + const2);
	bBoder |= (x1 < 0) | (y1 < 0) | (x1 >= srcWidth) | (y1 >= srcHeight);
	// check for (0, dstHeight)
	x1 = (r01*dstHeight + const1);
	y1 = (r11*dstHeight + const2);
	bBoder |= (x1 < 0) | (y1 < 0) | (x1 >= srcWidth) | (y1 >= srcHeight);
	// check for (dstWidth, dstHeight)
	x1 = (r00*dstWidth + r01*dstHeight + const1);
	y1 = (r10*dstWidth + r11*dstHeight + const2);
	bBoder |= (x1 < 0) | (y1 < 0) | (x1 >= srcWidth) | (y1 >= srcHeight);

	XMM128 mask;
	unsigned int x, y;
	float *r00_x, *r10_x;
	r00_x = (float*)pLocalData;
	r10_x = (float *)ALIGN16(r00_x + dstWidth);
	for (x = 0; x<dstWidth; x++){
		r00_x[x] = r00 * x;
		r10_x[x] = r10 * x;
	}
	y = 0;

	if (bBoder){
		while (y < dstHeight)
		{
			// calculate (y*m[0][1] + m[0][2]) for x and y
			xdest = _mm_set1_ps(y*r01 + const1);
			ydest = _mm_set1_ps(y*r11 + const2);

			unsigned int x = 0;
			unsigned int *dst = (unsigned int *)pDstImage;
			while (x < dstWidth)
			{
				__m128i xpels, ypels;
				// read x into xpel
				xmap = _mm_load_ps(&r00_x[x]);
				xmap = _mm_add_ps(xmap, xdest);				// xf = dst[x3, x2, x1, x0]
				ymap = _mm_load_ps(&r10_x[x]);
				ymap = _mm_add_ps(ymap, ydest);				// ymap <- r10*x + ty

				mask.f = _mm_cmpge_ps(xmap, zero);
				mask.f = _mm_and_ps(mask.f, _mm_cmplt_ps(xmap, srcbx));
				mask.f = _mm_and_ps(mask.f, _mm_cmpge_ps(ymap, zero));
				mask.f = _mm_and_ps(mask.f, _mm_cmplt_ps(ymap, srcby));

				// convert to integer with rounding towards zero
				xpels = _mm_cvttps_epi32(xmap);
				ypels = _mm_cvttps_epi32(ymap);

				// multiply ydest*srcImageStrideInBytes
				ypels = _mm_mullo_epi32(ypels, src_s);
				ypels = _mm_add_epi32(ypels, xpels);			// pixel location at src for dst image.

				// check if the values exceed boundary and clamp it to boundary :: need to do this to avoid memory access violations
				ypels = _mm_min_epi32(ypels, srcb);
				ypels = _mm_max_epi32(ypels, zeromask);

				// check if the values exceed boundary and clamp it to boundary
				xpels = _mm_set_epi32(pSrcImage[M128I(ypels).m128i_i32[3]], pSrcImage[M128I(ypels).m128i_i32[2]], pSrcImage[M128I(ypels).m128i_i32[1]], pSrcImage[M128I(ypels).m128i_i32[0]]);
				// mask for boundary: boundary pixels  will substituted with xero
				xpels = _mm_and_si128(xpels, mask.i);

				// convert to unsigned char and write to dst
				xpels = _mm_packus_epi32(xpels, zeromask);
				xpels = _mm_packus_epi16(xpels, zeromask);
				*dst++ = M128I(xpels).m128i_i32[0];
				x += 4;
			}
			y++;
			pDstImage += dstImageStrideInBytes;
		}
	}
	else
	{
		while (y < dstHeight)
		{
			unsigned int x = 0;
			unsigned int *dst = (unsigned int *)pDstImage;
			// calculate (y*m[0][1] + m[0][2]) for x and y
			xdest = _mm_set1_ps(y*r01 + const1);
			ydest = _mm_set1_ps(y*r11 + const2);
			while (x < dstWidth)
			{
				__m128i xpels, ypels;
				// read x into xpel
				xmap = _mm_load_ps(&r00_x[x]);
				xmap = _mm_add_ps(xmap, xdest);				// xf = dst[x3, x2, x1, x0]
				ymap = _mm_load_ps(&r10_x[x]);
				ymap = _mm_add_ps(ymap, ydest);				// ymap <- r10*x + ty

				// convert to integer with rounding towards zero
				xpels = _mm_cvttps_epi32(xmap);
				ypels = _mm_cvttps_epi32(ymap);
				// multiply ydest*srcImageStrideInBytes
				ypels = _mm_mullo_epi32(ypels, src_s);
				ypels = _mm_add_epi32(ypels, xpels);			// pixel location at src for dst image.

				// check if the values exceed boundary and clamp it to boundary
				xpels = _mm_set_epi32(pSrcImage[M128I(ypels).m128i_i32[3]], pSrcImage[M128I(ypels).m128i_i32[2]], pSrcImage[M128I(ypels).m128i_i32[1]], pSrcImage[M128I(ypels).m128i_i32[0]]);
				// convert to unsigned char and write to dst
				xpels = _mm_packus_epi32(xpels, zeromask);
				xpels = _mm_packus_epi16(xpels, zeromask);
				*dst++ = M128I(xpels).m128i_i32[0];
				x += 4;
			}
			y++;
			pDstImage += dstImageStrideInBytes;
		}
	}
	return AGO_SUCCESS;
}


// The dst pixels are nearest affine transformed (truncate towards zero rounding). Bounday_mode is not specified. 
// If the transformed location is out of bounds: border has to be substituted.
int HafCpu_WarpAffine_U8_U8_Nearest_Constant
(
	vx_uint32             dstWidth,
	vx_uint32             dstHeight,
	vx_uint8            * pDstImage,
	vx_uint32             dstImageStrideInBytes,
	vx_uint32             srcWidth,
	vx_uint32             srcHeight,
	vx_uint8            * pSrcImage,
	vx_uint32             srcImageStrideInBytes,
	ago_affine_matrix_t * matrix,
	vx_uint8              border,
	vx_rectangle_t        rect_valid,
	vx_uint8			* pLocalData
)
{
	__m128  ymap, xmap, ydest, xdest;
	__m128i pborder, srcb, src_s;
	__m128i zeromask = _mm_setzero_si128();
	const unsigned int u32_border = border | (border << 8) | (border << 16) | (border << 24);

	const float r00 = matrix->matrix[0][0];
	const float r10 = matrix->matrix[0][1];
	const float r01 = matrix->matrix[1][0];
	const float r11 = matrix->matrix[1][1];
	const float const1 = matrix->matrix[2][0];
	const float const2 = matrix->matrix[2][1];

	const __m128 srcbx = _mm_set1_ps((float)srcWidth);
	const __m128 srcby = _mm_set1_ps((float)srcHeight);
	const __m128 zero = _mm_set1_ps(0);

	const __m128 vl = _mm_set1_ps((float)rect_valid.start_x);
	const __m128 vr = _mm_set1_ps((float)rect_valid.end_x);
	const __m128 vt = _mm_set1_ps((float)rect_valid.start_y);
	const __m128 vb = _mm_set1_ps((float)rect_valid.end_y);

	srcb = _mm_set1_epi32((srcHeight*srcImageStrideInBytes) - 1);
	src_s = _mm_set1_epi32(srcImageStrideInBytes);
	pborder = _mm_cvtsi32_si128((int)border);
	pborder = _mm_shuffle_epi32(pborder, 0);
	// check if all mapped pixels are valid or not
	bool bBoder = (const1 < 0) | (const2 < 0) | (const1 >= srcWidth) | (const2 >= srcHeight);
	// check for (dstWidth, 0)
	float x1 = (r00*dstWidth + const1);
	float y1 = (r10*dstWidth + const2);
	bBoder |= (x1 < 0) | (y1 < 0) | (x1 >= srcWidth) | (y1 >= srcHeight);
	// check for (0, dstHeight)
	x1 = (r01*dstHeight + const1);
	y1 = (r11*dstHeight + const2);
	bBoder |= (x1 < 0) | (y1 < 0) | (x1 >= srcWidth) | (y1 >= srcHeight);
	// check for (dstWidth, dstHeight)
	x1 = (r00*dstWidth + r01*dstHeight + const1);
	y1 = (r10*dstWidth + r11*dstHeight + const2);
	bBoder |= (x1 < 0) | (y1 < 0) | (x1 >= srcWidth) | (y1 >= srcHeight);

	XMM128 mask;
	unsigned int x, y;
	float *r00_x = (float*)pLocalData;
	float *r10_x = (float *)ALIGN16(r00_x + dstWidth);
	for (x = 0; x<dstWidth; x++){
		r00_x[x] = r00 * x;
		r10_x[x] = r10 * x;
	}
	y = 0;

	if (bBoder){
		while (y < dstHeight)
		{
			// calculate (y*m[0][1] + m[0][2]) for x and y
			xdest = _mm_set1_ps(y*r01 + const1);
			ydest = _mm_set1_ps(y*r11 + const2);

			unsigned int x = 0;
			unsigned int *dst = (unsigned int *)pDstImage;
			while (x < dstWidth)
			{
				__m128i xpels, ypels;
				// read x into xpel
				xmap = _mm_load_ps(&r00_x[x]);
				xmap = _mm_add_ps(xmap, xdest);				// xf = dst[x3, x2, x1, x0]
				ymap = _mm_load_ps(&r10_x[x]);
				ymap = _mm_add_ps(ymap, ydest);				// ymap <- r10*x + ty

				mask.f = _mm_cmpge_ps(xmap, zero);
				mask.f = _mm_and_ps(mask.f, _mm_cmplt_ps(xmap, srcbx));
				mask.f = _mm_and_ps(mask.f, _mm_cmpge_ps(ymap, zero));
				mask.f = _mm_and_ps(mask.f, _mm_cmplt_ps(ymap, srcby));
				
				// mask for valid region rectangle
				mask.f = _mm_and_ps(mask.f, _mm_cmpge_ps(xmap, vl));
				mask.f = _mm_and_ps(mask.f, _mm_cmplt_ps(xmap, vr));
				mask.f = _mm_and_ps(mask.f, _mm_cmpge_ps(ymap, vt));
				mask.f = _mm_and_ps(mask.f, _mm_cmplt_ps(ymap, vb));

				//int m = _mm_movemask_ps(mask.f);
				//if (m){
					// convert to integer with rounding towards zero
					xpels = _mm_cvttps_epi32(xmap);
					ypels = _mm_cvttps_epi32(ymap);
					// multiply ydest*srcImageStrideInBytes
					ypels = _mm_mullo_epi32(ypels, src_s);
					ypels = _mm_add_epi32(ypels, xpels);			// pixel location at src for dst image.

					// check if the values exceed boundary and clamp it to boundary :: need to do this to avoid memory access violations
					ypels = _mm_min_epi32(ypels, srcb);
					ypels = _mm_max_epi32(ypels, zeromask);

					// check if the values exceed boundary and clamp it to boundary
					xpels = _mm_set_epi32(pSrcImage[M128I(ypels).m128i_i32[3]], pSrcImage[M128I(ypels).m128i_i32[2]], pSrcImage[M128I(ypels).m128i_i32[1]], pSrcImage[M128I(ypels).m128i_i32[0]]);
					// mask for boundary
					xpels = _mm_and_si128(xpels, mask.i);
					xpels = _mm_or_si128(xpels, _mm_andnot_si128(mask.i, pborder));			// combined result

					// convert to unsigned char and write to dst
					xpels = _mm_packus_epi32(xpels, zeromask);
					xpels = _mm_packus_epi16(xpels, zeromask);
					*dst++ = M128I(xpels).m128i_i32[0];
				//}
				//else
				//{
				//	*dst++ = u32_border;
				//}
				x += 4;
			}
			y++;
			pDstImage += dstImageStrideInBytes;
		}
	}
	else
	{
		while (y < dstHeight)
		{
			// calculate (y*m[0][1] + m[0][2]) for x and y
			xdest = _mm_set1_ps(y*r01 + const1);
			ydest = _mm_set1_ps(y*r11 + const2);

			unsigned int x = 0;
			unsigned int *dst = (unsigned int *)pDstImage;
			while (x < dstWidth)
			{
				__m128i xpels, ypels;
				// read x into xpel
				xmap = _mm_load_ps(&r00_x[x]);
				xmap = _mm_add_ps(xmap, xdest);				// xf = dst[x3, x2, x1, x0]
				ymap = _mm_load_ps(&r10_x[x]);
				ymap = _mm_add_ps(ymap, ydest);				// ymap <- r10*x + ty
				// convert to integer with rounding towards zero
				xpels = _mm_cvttps_epi32(xmap);
				ypels = _mm_cvttps_epi32(ymap);
				// multiply ydest*srcImageStrideInBytes
				ypels = _mm_mullo_epi32(ypels, src_s);
				ypels = _mm_add_epi32(ypels, xpels);			// pixel location at src for dst image.
				xpels = _mm_set_epi32(pSrcImage[M128I(ypels).m128i_i32[3]], pSrcImage[M128I(ypels).m128i_i32[2]], pSrcImage[M128I(ypels).m128i_i32[1]], pSrcImage[M128I(ypels).m128i_i32[0]]);
				// convert to unsigned char and write to dst
				xpels = _mm_packus_epi32(xpels, zeromask);
				xpels = _mm_packus_epi16(xpels, zeromask);
				*dst++ = M128I(xpels).m128i_i32[0];
				x += 4;
			}
			y++;
			pDstImage += dstImageStrideInBytes;
		}
	}
	return AGO_SUCCESS;
}

int HafCpu_WarpAffine_U8_U8_Bilinear
(
	vx_uint32             dstWidth,
	vx_uint32             dstHeight,
	vx_uint8            * pDstImage,
	vx_uint32             dstImageStrideInBytes,
	vx_uint32             srcWidth,
	vx_uint32             srcHeight,
	vx_uint8            * pSrcImage,
	vx_uint32             srcImageStrideInBytes,
	ago_affine_matrix_t * matrix,
	vx_uint8			* pLocalData
)
{
	// call the HafCpu_WarpAffine_U8_U8_Bilinear_Constant with border value 128
	__m128  ymap, xmap, ydest, xdest;
	__m128i srcb, src_s;
	const __m128i zeromask = _mm_setzero_si128();
	const __m128i one = _mm_set1_epi32(1);

	// do backward mapping to find the (x, y) locations in source corresponding to (x', y') from dest by doing inverse matrix
	const float r00 = matrix->matrix[0][0];
	const float r10 = matrix->matrix[0][1];
	const float r01 = matrix->matrix[1][0];
	const float r11 = matrix->matrix[1][1];
	const float const1 = matrix->matrix[2][0];
	const float const2 = matrix->matrix[2][1];

	const __m128 zero = _mm_set1_ps(0);
	const __m128i srcbx_i = _mm_set1_epi32(srcWidth);
	const __m128i srcby_i = _mm_set1_epi32(srcHeight);
	const __m128 srcbx = _mm_cvtepi32_ps(srcbx_i);
	const __m128 srcby = _mm_cvtepi32_ps(srcby_i);

	const __m128i p0mask = _mm_set1_epi32((int)0xFF);
	const __m128 oneFloat = _mm_set1_ps(1.0);
	srcb = _mm_set1_epi32((srcHeight*srcImageStrideInBytes) - 1);
	src_s = _mm_set1_epi32(srcImageStrideInBytes);

	XMM128 mask;
	unsigned int x, y;
	float *r00_x = (float*)pLocalData;
	float *r10_x = (float *)ALIGN16(r00_x + dstWidth);
	for (x = 0; x<dstWidth; x++){
		r00_x[x] = r00 * x;
		r10_x[x] = r10 * x;
	}
	bool bBoder = (const1 < 0) | (const2 < 0) | (const1 >= srcWidth) | (const2 >= srcHeight);
	// check for (dstWidth, 0)
	float x1 = (r00*dstWidth  + const1);
	float y1 = (r10*dstWidth  + const2);
	bBoder |= (x1 < 0) | (y1 < 0) | (x1 >= srcWidth) | (y1 >= srcHeight);
	// check for (0, dstHeight)
	x1 = (r01*dstHeight + const1);
	y1 = (r11*dstHeight + const2);
	bBoder |= (x1 < 0) | (y1 < 0) | (x1 >= srcWidth) | (y1 >= srcHeight);
	// check for (dstWidth, dstHeight)
	x1 = (r00*dstWidth + r01*dstHeight + const1);
	y1 = (r10*dstWidth + r11*dstHeight + const2);
	bBoder |= (x1 < 0) | (y1 < 0) | (x1 >= srcWidth) | (y1 >= srcHeight);

	y = 0;
	if (bBoder){
		__m128i srcb = _mm_set1_epi32((srcHeight-1)*srcImageStrideInBytes - 1);
		__m128i src_s = _mm_set1_epi32(srcImageStrideInBytes);

		while (y < dstHeight)
		{
			// calculate (y*m[0][1] + m[0][2]) for x and y
			xdest = _mm_set1_ps(y*r01 + const1);
			ydest = _mm_set1_ps(y*r11 + const2);

			x = 0;
			unsigned int *dst = (unsigned int *)pDstImage;
			while (x < dstWidth)
			{
				__m128 xFraction, yFraction, one_minus_xFraction, one_minus_yFraction;
				__m128 p0_f, p1_f, p2_f, p3_f;
				__m128i p0, p1, p2, p3, xint, yint;			// pixels in src 
				unsigned char *psrc;

				// read x into xpel
				xmap = _mm_load_ps(&r00_x[x]);
				xmap = _mm_add_ps(xmap, xdest);				// xf = dst[x3, x2, x1, x0]
				ymap = _mm_load_ps(&r10_x[x]);
				ymap = _mm_add_ps(ymap, ydest);				// ymap <- r10*x + ty

				mask.f = _mm_cmpge_ps(xmap, zero);
				mask.f = _mm_and_ps(mask.f, _mm_cmplt_ps(xmap, srcbx));
				mask.f = _mm_and_ps(mask.f, _mm_cmpge_ps(ymap, zero));
				mask.f = _mm_and_ps(mask.f, _mm_cmplt_ps(ymap, srcby));
				int m = _mm_movemask_ps(mask.f);
				if (m){
					// convert to integer with rounding towards zero
					xint = _mm_cvttps_epi32(xmap);
					yint = _mm_cvttps_epi32(ymap);

					//xFraction = xmap-xint;
					//yFraction = ymap-yint;
					xFraction = _mm_cvtepi32_ps(xint);
					yFraction = _mm_cvtepi32_ps(yint);
					xFraction = _mm_sub_ps(xmap, xFraction);
					yFraction = _mm_sub_ps(ymap, yFraction);

					// clip for boundary
					yint = _mm_mullo_epi32(yint, src_s);
					yint = _mm_add_epi32(yint, xint);
					//(1-xFraction)
					//(1-yFraction)
					one_minus_xFraction = _mm_sub_ps(oneFloat, xFraction);
					one_minus_yFraction = _mm_sub_ps(oneFloat, yFraction);
					yint = _mm_min_epi32(yint, srcb);
					yint = _mm_max_epi32(yint, zeromask);

					// read pixels from src and re-arrange
					psrc = pSrcImage + M128I(yint).m128i_u32[0];
					M128I(p0).m128i_u32[0] = ((unsigned int *)psrc)[0];
					M128I(p2).m128i_u32[0] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

					psrc = pSrcImage + M128I(yint).m128i_u32[1];
					M128I(p0).m128i_u32[1] = ((unsigned int *)psrc)[0];
					M128I(p2).m128i_u32[1] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

					psrc = pSrcImage + M128I(yint).m128i_u32[2];
					M128I(p0).m128i_u32[2] = ((unsigned int *)psrc)[0];
					M128I(p2).m128i_u32[2] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

					psrc = pSrcImage + M128I(yint).m128i_u32[3];
					M128I(p0).m128i_u32[3] = ((unsigned int *)psrc)[0];
					M128I(p2).m128i_u32[3] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

					// get p0, p1, p2, p3 by masking and shifting
					p1 = p0;
					p0 = _mm_and_si128(p0, p0mask);
					p1 = _mm_srli_epi32(p1, 8);
					p3 = p2;
					p2 = _mm_and_si128(p2, p0mask);
					p3 = _mm_srli_epi32(p3, 8);
					p1 = _mm_and_si128(p1, p0mask);
					p3 = _mm_and_si128(p3, p0mask);

					p0_f = _mm_cvtepi32_ps(p0);
					p1_f = _mm_cvtepi32_ps(p1);
					p2_f = _mm_cvtepi32_ps(p2);
					p3_f = _mm_cvtepi32_ps(p3);

					p0_f = _mm_mul_ps(p0_f, one_minus_xFraction);
					p0_f = _mm_mul_ps(p0_f, one_minus_yFraction);
					p1_f = _mm_mul_ps(p1_f, xFraction);
					p1_f = _mm_mul_ps(p1_f, one_minus_yFraction);
					p2_f = _mm_mul_ps(p2_f, one_minus_xFraction);
					p2_f = _mm_mul_ps(p2_f, yFraction);
					p3_f = _mm_mul_ps(p3_f, xFraction);
					p3_f = _mm_mul_ps(p3_f, yFraction);

					p0_f = _mm_add_ps(p0_f, p1_f);
					p2_f = _mm_add_ps(p2_f, p3_f);
					p0_f = _mm_add_ps(p0_f, p2_f);
					p0 = _mm_cvtps_epi32(p0_f);
					// mask for boundary
					p0 = _mm_and_si128(mask.i, p0);

					// convert to unsigned char and write to dst
					p0 = _mm_packus_epi32(p0, zeromask);
					p0 = _mm_packus_epi16(p0, zeromask);
					*dst++ = M128I(p0).m128i_i32[0];
				}
				else
				{
					*dst++ = 0;
				}
				x += 4;
			}
			y++;
			pDstImage += dstImageStrideInBytes;
		}
	}
	else{
		XMM128 xint = { 0 }, yint = { 0 };
		while (y < dstHeight)
		{
			// calculate (y*m[0][1] + m[0][2]) for x and y
			xdest = _mm_set1_ps(y*r01 + const1);
			ydest = _mm_set1_ps(y*r11 + const2);

			x = 0;
			unsigned int *dst = (unsigned int *)pDstImage;
			while (x < dstWidth)
			{
				__m128 xFraction, yFraction, one_minus_xFraction, one_minus_yFraction;
				__m128 p0_f, p1_f, p2_f, p3_f;
				__m128i p0, p1, p2, p3;			// pixels in src 
				unsigned char *psrc;
				// read x into xpel
				xmap = _mm_load_ps(&r00_x[x]);
				xmap = _mm_add_ps(xmap, xdest);				// xf = dst[x3, x2, x1, x0]
				ymap = _mm_load_ps(&r10_x[x]);
				ymap = _mm_add_ps(ymap, ydest);				// ymap <- r10*x + ty
				// convert to integer with rounding towards zero
				xint.i = _mm_cvttps_epi32(xmap);
				yint.i = _mm_cvttps_epi32(ymap);

				//xFraction = xmap-xint;
				//yFraction = ymap-yint;
				xFraction = _mm_cvtepi32_ps(xint.i);
				yFraction = _mm_cvtepi32_ps(yint.i);
				xFraction = _mm_sub_ps(xmap, xFraction);
				yFraction = _mm_sub_ps(ymap, yFraction);

				//(1-xFraction)
				//(1-yFraction)
				one_minus_xFraction = _mm_sub_ps(oneFloat, xFraction);
				one_minus_yFraction = _mm_sub_ps(oneFloat, yFraction);

				// read pixels from src and re-arrange
				psrc = pSrcImage + (yint.s32[0] * srcImageStrideInBytes + xint.s32[0]);
				M128I(p0).m128i_u32[0] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[0] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				psrc = pSrcImage + (yint.s32[1] * srcImageStrideInBytes + xint.s32[1]);
				M128I(p0).m128i_u32[1] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[1] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				psrc = pSrcImage + (yint.s32[2] * srcImageStrideInBytes + xint.s32[2]);
				M128I(p0).m128i_u32[2] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[2] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				psrc = pSrcImage + (yint.s32[3] * srcImageStrideInBytes + xint.s32[3]);
				M128I(p0).m128i_u32[3] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[3] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				// get p0, p1, p2, p3 by masking and shifting
				p1 = p0;
				p0 = _mm_and_si128(p0, p0mask);
				p1 = _mm_srli_epi32(p1, 8);
				p3 = p2;
				p2 = _mm_and_si128(p2, p0mask);
				p3 = _mm_srli_epi32(p3, 8);
				p1 = _mm_and_si128(p1, p0mask);
				p3 = _mm_and_si128(p3, p0mask);

				p0_f = _mm_cvtepi32_ps(p0);
				p1_f = _mm_cvtepi32_ps(p1);
				p2_f = _mm_cvtepi32_ps(p2);
				p3_f = _mm_cvtepi32_ps(p3);

				p0_f = _mm_mul_ps(p0_f, one_minus_xFraction);
				p0_f = _mm_mul_ps(p0_f, one_minus_yFraction);
				p1_f = _mm_mul_ps(p1_f, xFraction);
				p1_f = _mm_mul_ps(p1_f, one_minus_yFraction);
				p2_f = _mm_mul_ps(p2_f, one_minus_xFraction);
				p2_f = _mm_mul_ps(p2_f, yFraction);
				p3_f = _mm_mul_ps(p3_f, xFraction);
				p3_f = _mm_mul_ps(p3_f, yFraction);

				p0_f = _mm_add_ps(p0_f, p1_f);
				p2_f = _mm_add_ps(p2_f, p3_f);
				p0_f = _mm_add_ps(p0_f, p2_f);
				p0 = _mm_cvtps_epi32(p0_f);

				// convert to unsigned char and write to dst
				p0 = _mm_packus_epi32(p0, zeromask);
				p0 = _mm_packus_epi16(p0, zeromask);
				*dst++ = M128I(p0).m128i_i32[0];
				x += 4;
			}
			y++;
			pDstImage += dstImageStrideInBytes;
		}
	}
	return AGO_SUCCESS;
}

// the implementation currently uses floating point.
// TODO:: used fixed point for bilinear interpolation. We can do 8 pixels in the innel loop.
int HafCpu_WarpAffine_U8_U8_Bilinear_Constant
(
vx_uint32             dstWidth,
vx_uint32             dstHeight,
vx_uint8            * pDstImage,
vx_uint32             dstImageStrideInBytes,
vx_uint32             srcWidth,
vx_uint32             srcHeight,
vx_uint8            * pSrcImage,
vx_uint32             srcImageStrideInBytes,
ago_affine_matrix_t * matrix,
vx_uint8              border,
vx_uint8			* pLocalData
)
{
	__m128  ymap, xmap, ydest, xdest;
	__m128i srcb, src_s;
	const unsigned int u32_border = border | (border << 8) | (border << 16) | (border << 24);
	const __m128i zeromask = _mm_setzero_si128();
	const __m128i one = _mm_set1_epi32(1);
	const __m128i pborder = _mm_set1_epi32((int)border);	

	// do backward mapping to find the (x, y) locations in source corresponding to (x', y') from dest by doing inverse matrix
	const float r00 = matrix->matrix[0][0];
	const float r10 = matrix->matrix[0][1];
	const float r01 = matrix->matrix[1][0];
	const float r11 = matrix->matrix[1][1];
	const float const1 = matrix->matrix[2][0];
	const float const2 = matrix->matrix[2][1];

	const __m128 zero = _mm_set1_ps(0);
	const __m128i srcbx_i = _mm_set1_epi32(srcWidth);
	const __m128i srcby_i = _mm_set1_epi32(srcHeight);
	const __m128 srcbx = _mm_cvtepi32_ps(srcbx_i);
	const __m128 srcby = _mm_cvtepi32_ps(srcby_i);

	const __m128i p0mask = _mm_set1_epi32((int)0xFF);
	const __m128 oneFloat = _mm_set1_ps(1.0);
	srcb = _mm_set1_epi32((srcHeight)*srcImageStrideInBytes - 1);
	src_s = _mm_set1_epi32(srcImageStrideInBytes);

	XMM128 xint = { 0 }, yint = { 0 }, mask;
	unsigned int x, y;
	float *r00_x = (float*)pLocalData;
	float *r10_x = (float *)ALIGN16(r00_x + dstWidth);
	for (x = 0; x<dstWidth; x++){
		r00_x[x] = r00 * x;
		r10_x[x] = r10 * x;
	}
	bool bBoder = (const1 < 0) | (const2 < 0) | (const1 >= srcWidth) | (const2 >= srcHeight);
	// check for (dstWidth, 0)
	float x1 = (r00*dstWidth + const1);
	float y1 = (r10*dstWidth + const2);
	bBoder |= (x1 < 0) | (y1 < 0) | (x1 >= srcWidth) | (y1 >= srcHeight);
	// check for (0, dstHeight)
	x1 = (r01*dstHeight + const1);
	y1 = (r11*dstHeight + const2);
	bBoder |= (x1 < 0) | (y1 < 0) | (x1 >= srcWidth) | (y1 >= srcHeight);
	// check for (dstWidth, dstHeight)
	x1 = (r00*dstWidth + r01*dstHeight + const1);
	y1 = (r10*dstWidth + r11*dstHeight + const2);
	bBoder |= (x1 < 0) | (y1 < 0) | (x1 >= srcWidth) | (y1 >= srcHeight);

	y = 0;
	if (bBoder){
		while (y < dstHeight)
		{
			// calculate (y*m[0][1] + m[0][2]) for x and y
			xdest = _mm_set1_ps(y*r01 + const1);
			ydest = _mm_set1_ps(y*r11 + const2);

			unsigned int x = 0;
			unsigned int *dst = (unsigned int *)pDstImage;
			while (x < dstWidth)
			{
				__m128 xFraction, yFraction, one_minus_xFraction, one_minus_yFraction;
				__m128 p0_f, p1_f, p2_f, p3_f;
				__m128i p0, p1, p2, p3;			// pixels in src 
				unsigned char *psrc;

				// read x into xpel
				xmap = _mm_load_ps(&r00_x[x]);
				xmap = _mm_add_ps(xmap, xdest);				// xf = dst[x3, x2, x1, x0]
				ymap = _mm_load_ps(&r10_x[x]);
				ymap = _mm_add_ps(ymap, ydest);				// ymap <- r10*x + ty

				mask.f = _mm_cmpge_ps(xmap, zero);
				mask.f = _mm_and_ps(mask.f, _mm_cmplt_ps(xmap, srcbx));
				mask.f = _mm_and_ps(mask.f, _mm_cmpge_ps(ymap, zero));
				mask.f = _mm_and_ps(mask.f, _mm_cmplt_ps(ymap, srcby));
				//int m = _mm_movemask_ps(mask.f);
				//if (m){
					// convert to integer with rounding towards zero
					xint.i = _mm_cvttps_epi32(xmap);
					yint.i = _mm_cvttps_epi32(ymap);

					//xFraction = xmap-xint;
					//yFraction = ymap-yint;
					xFraction = _mm_cvtepi32_ps(xint.i);
					yFraction = _mm_cvtepi32_ps(yint.i);
					xFraction = _mm_sub_ps(xmap, xFraction);
					yFraction = _mm_sub_ps(ymap, yFraction);
					
					yint.i = _mm_mullo_epi32(yint.i, src_s);
					yint.i = _mm_add_epi32(yint.i, xint.i);
					//(1-xFraction)
					//(1-yFraction)
					one_minus_xFraction = _mm_sub_ps(oneFloat, xFraction);
					one_minus_yFraction = _mm_sub_ps(oneFloat, yFraction);
					yint.i = _mm_min_epi32(yint.i, srcb);
					yint.i = _mm_max_epi32(yint.i, zeromask);

					// read pixels from src and re-arrange
					psrc = pSrcImage + yint.s32[0];
					M128I(p0).m128i_u32[0] = ((unsigned int *)psrc)[0];
					M128I(p2).m128i_u32[0] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

					psrc = pSrcImage + yint.s32[1];
					M128I(p0).m128i_u32[1] = ((unsigned int *)psrc)[0];
					M128I(p2).m128i_u32[1] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

					psrc = pSrcImage + yint.s32[2];
					M128I(p0).m128i_u32[2] = ((unsigned int *)psrc)[0];
					M128I(p2).m128i_u32[2] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

					psrc = pSrcImage + yint.s32[3];
					M128I(p0).m128i_u32[3] = ((unsigned int *)psrc)[0];
					M128I(p2).m128i_u32[3] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

					// get p0, p1, p2, p3 by masking and shifting
					p1 = p0;
					p0 = _mm_and_si128(p0, p0mask);
					p1 = _mm_srli_epi32(p1, 8);
					p3 = p2;
					p2 = _mm_and_si128(p2, p0mask);
					p3 = _mm_srli_epi32(p3, 8);
					p1 = _mm_and_si128(p1, p0mask);
					p3 = _mm_and_si128(p3, p0mask);

					p0_f = _mm_cvtepi32_ps(p0);
					p1_f = _mm_cvtepi32_ps(p1);
					p2_f = _mm_cvtepi32_ps(p2);
					p3_f = _mm_cvtepi32_ps(p3);

					p0_f = _mm_mul_ps(p0_f, one_minus_xFraction);
					p0_f = _mm_mul_ps(p0_f, one_minus_yFraction);
					p1_f = _mm_mul_ps(p1_f, xFraction);
					p1_f = _mm_mul_ps(p1_f, one_minus_yFraction);
					p2_f = _mm_mul_ps(p2_f, one_minus_xFraction);
					p2_f = _mm_mul_ps(p2_f, yFraction);
					p3_f = _mm_mul_ps(p3_f, xFraction);
					p3_f = _mm_mul_ps(p3_f, yFraction);

					p0_f = _mm_add_ps(p0_f, p1_f);
					p2_f = _mm_add_ps(p2_f, p3_f);
					p0_f = _mm_add_ps(p0_f, p2_f);
					p0 = _mm_cvtps_epi32(p0_f);
					// mask for boundary
					p0 = _mm_and_si128(mask.i, p0);
					p0 = _mm_or_si128(p0, _mm_andnot_si128(mask.i, pborder));			// combined result

					// convert to unsigned char and write to dst
					p0 = _mm_packus_epi32(p0, zeromask);
					p0 = _mm_packus_epi16(p0, zeromask);
					*dst++ = M128I(p0).m128i_i32[0];
				/*}
				else
				{
					*dst++ = u32_border;
				}*/
				x += 4;
			}
			y++;
			pDstImage += dstImageStrideInBytes;
		}
	}
	else{
		while (y < dstHeight)
		{
			// calculate (y*m[0][1] + m[0][2]) for x and y
			xdest = _mm_set1_ps(y*r01 + const1);
			ydest = _mm_set1_ps(y*r11 + const2);

			unsigned int x = 0;
			unsigned int *dst = (unsigned int *)pDstImage;
			while (x < dstWidth)
			{
				__m128 xFraction, yFraction, one_minus_xFraction, one_minus_yFraction;
				__m128 p0_f, p1_f, p2_f, p3_f;
				__m128i p0, p1, p2, p3;			// pixels in src 
				unsigned char *psrc;
				// read x into xpel
				xmap = _mm_load_ps(&r00_x[x]);
				xmap = _mm_add_ps(xmap, xdest);				// xf = dst[x3, x2, x1, x0]
				ymap = _mm_load_ps(&r10_x[x]);
				ymap = _mm_add_ps(ymap, ydest);				// ymap <- r10*x + ty
				// convert to integer with rounding towards zero
				xint.i = _mm_cvttps_epi32(xmap);
				yint.i = _mm_cvttps_epi32(ymap);

				//xFraction = xmap-xint;
				//yFraction = ymap-yint;
				xFraction = _mm_cvtepi32_ps(xint.i);
				yFraction = _mm_cvtepi32_ps(yint.i);
				xFraction = _mm_sub_ps(xmap, xFraction);
				yFraction = _mm_sub_ps(ymap, yFraction);

				//(1-xFraction)
				//(1-yFraction)
				one_minus_xFraction = _mm_sub_ps(oneFloat, xFraction);
				one_minus_yFraction = _mm_sub_ps(oneFloat, yFraction);

				// read pixels from src and re-arrange
				psrc = pSrcImage + (yint.s32[0] * srcImageStrideInBytes + xint.s32[0]);
				M128I(p0).m128i_u32[0] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[0] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				psrc = pSrcImage + (yint.s32[1] * srcImageStrideInBytes + xint.s32[1]);
				M128I(p0).m128i_u32[1] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[1] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				psrc = pSrcImage + (yint.s32[2] * srcImageStrideInBytes + xint.s32[2]);
				M128I(p0).m128i_u32[2] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[2] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				psrc = pSrcImage + (yint.s32[3] * srcImageStrideInBytes + xint.s32[3]);
				M128I(p0).m128i_u32[3] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[3] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				// get p0, p1, p2, p3 by masking and shifting
				p1 = p0;
				p0 = _mm_and_si128(p0, p0mask);
				p1 = _mm_srli_epi32(p1, 8);
				p3 = p2;
				p2 = _mm_and_si128(p2, p0mask);
				p3 = _mm_srli_epi32(p3, 8);
				p1 = _mm_and_si128(p1, p0mask);
				p3 = _mm_and_si128(p3, p0mask);

				p0_f = _mm_cvtepi32_ps(p0);
				p1_f = _mm_cvtepi32_ps(p1);
				p2_f = _mm_cvtepi32_ps(p2);
				p3_f = _mm_cvtepi32_ps(p3);

				p0_f = _mm_mul_ps(p0_f, one_minus_xFraction);
				p0_f = _mm_mul_ps(p0_f, one_minus_yFraction);
				p1_f = _mm_mul_ps(p1_f, xFraction);
				p1_f = _mm_mul_ps(p1_f, one_minus_yFraction);
				p2_f = _mm_mul_ps(p2_f, one_minus_xFraction);
				p2_f = _mm_mul_ps(p2_f, yFraction);
				p3_f = _mm_mul_ps(p3_f, xFraction);
				p3_f = _mm_mul_ps(p3_f, yFraction);

				p0_f = _mm_add_ps(p0_f, p1_f);
				p2_f = _mm_add_ps(p2_f, p3_f);
				p0_f = _mm_add_ps(p0_f, p2_f);
				p0 = _mm_cvtps_epi32(p0_f);

				// convert to unsigned char and write to dst
				p0 = _mm_packus_epi32(p0, zeromask);
				p0 = _mm_packus_epi16(p0, zeromask);
				*dst++ = M128I(p0).m128i_i32[0];
				x += 4;
			}
			y++;
			pDstImage += dstImageStrideInBytes;
		}
	}

	return AGO_SUCCESS;
}

int HafCpu_WarpPerspective_U8_U8_Nearest
(
vx_uint32                  dstWidth,
vx_uint32                  dstHeight,
vx_uint8                 * pDstImage,
vx_uint32                  dstImageStrideInBytes,
vx_uint32                  srcWidth,
vx_uint32                  srcHeight,
vx_uint8                 * pSrcImage,
vx_uint32                  srcImageStrideInBytes,
ago_perspective_matrix_t * matrix,
vx_uint8				 * pLocalData
)
{
	return HafCpu_WarpPerspective_U8_U8_Nearest_Constant(dstWidth, dstHeight, pDstImage, dstImageStrideInBytes, srcWidth,
		srcHeight, pSrcImage, srcImageStrideInBytes, matrix, (unsigned char)0, pLocalData);
}


// This alogorithm implements Constant Denominator method described in 
// " A Novel Architechture for real time sprite decoding".
// The idea is to do perpective warping along the lines of constant divisor..
// The number of floating point divisions are reduced from O(Nsqared) to O(N)
/*
	forward mapping: 
		x' = (ax+by+c)/(gx+hy+1)
		y' = (dx+ey+f)/(gx+hy+1)
	backward mapping:
		x  = ((hf-e)x'+(b-hc)y'+(ec-bf))/(eg-dh)x'+(ah-bg)y'+(db-ae))
		y  = ((d-fg)x'+(cg-a)y'+(af-dc))/(eg-dh)x'+(ah-bg)y'+(db-ae))

*/


int HafCpu_WarpPerspective_U8_U8_Nearest_Constant
(
vx_uint32                  dstWidth,
vx_uint32                  dstHeight,
vx_uint8                 * pDstImage,
vx_uint32                  dstImageStrideInBytes,
vx_uint32                  srcWidth,
vx_uint32                  srcHeight,
vx_uint8                 * pSrcImage,
vx_uint32                  srcImageStrideInBytes,
ago_perspective_matrix_t * matrix,
vx_uint8                   border,
vx_uint8				 * pLocalData
)
{
	// calculate inverse mapping coefficients for x and y
	const float a = matrix->matrix[0][0];				
	const float d = matrix->matrix[0][1];
	const float g = matrix->matrix[0][2];
	const float b = matrix->matrix[1][0];
	const float e = matrix->matrix[1][1];
	const float h = matrix->matrix[1][2];
	const float c = matrix->matrix[2][0];		
	const float f = matrix->matrix[2][1];		
	const float i = matrix->matrix[2][2];

	// the unchecked path is used only when every sample, including the unused lanes of the last group of 4, is at least one pixel
	// inside the source; with a positive denominator the mapped rectangle is bounded by its four corners
	bool bBoder = 1;
	{
		const double xe = (double)(((dstWidth + 3) & ~3u) - 1), ye = (double)dstHeight - 1.0;
		const double cx[4] = { 0.0, xe, 0.0, xe }, cy[4] = { 0.0, 0.0, ye, ye };
		bool inside = true;
		for (int k = 0; k < 4; k++) {
			const double z = (double)g * cx[k] + (double)h * cy[k] + (double)i;
			if (!(z > 0.0)) { inside = false; break; }
			const double sx = ((double)a * cx[k] + (double)b * cy[k] + (double)c) / z;
			const double sy = ((double)d * cx[k] + (double)e * cy[k] + (double)f) / z;
			if (sx < 1.0 || sy < 1.0 || sx > (double)srcWidth - 2.0 || sy > (double)srcHeight - 2.0) { inside = false; break; }
		}
		bBoder = !inside;
	}

	XMM128 mask;
	__m128 xdest, ydest, zdest;
	const __m128i zeromask = _mm_setzero_si128();
	const __m128i one = _mm_set1_epi32(1);
	const __m128i pborder = _mm_set1_epi32((int)border);	
	const __m128i srcb = _mm_set1_epi32((srcHeight*srcImageStrideInBytes) - 1);
	const __m128i src_s = _mm_set1_epi32(srcImageStrideInBytes);
	const __m128 zero = _mm_set1_ps(0);
	const __m128 srcbx = _mm_set1_ps((float)srcWidth);
	const __m128 srcby = _mm_set1_ps((float)srcHeight);
	const __m128 oneFloat = _mm_set1_ps(1.0);

	unsigned int x;
	float *A_x = (float*)pLocalData;
	float *D_x = (float *)ALIGN16(A_x + dstWidth);
	float *G_x = (float *)ALIGN16(D_x + dstWidth);
	for (x = 0; x<dstWidth; x++){
		A_x[x] = a * x;
		D_x[x] = d * x;
		G_x[x] = g * x;			// (eg - dh)
	}

	unsigned int y = 0;
	// do the plain vanilla version with floating point division in inner_loop
	if (bBoder){
		while (y < dstHeight)
		{
			xdest = _mm_set1_ps(y*b + c);
			ydest = _mm_set1_ps(y*e + f);
			zdest = _mm_set1_ps(y*h + i);
			x = 0;
			unsigned int *dst = (unsigned int *)pDstImage;
			while (x < dstWidth)
			{
				__m128 xmap, ymap, zmap;
				__m128i xpels, ypels;

				zmap = _mm_load_ps(&G_x[x]);
				xmap = _mm_load_ps(&A_x[x]);
				zmap = _mm_add_ps(zmap, zdest);
				ymap = _mm_load_ps(&D_x[x]);
				zmap = _mm_div_ps(oneFloat, zmap);
				xmap = _mm_add_ps(xmap, xdest);				
				ymap = _mm_add_ps(ymap, ydest);				
				xmap = _mm_mul_ps(xmap, zmap);
				ymap = _mm_mul_ps(ymap, zmap);

				mask.f = _mm_cmpge_ps(xmap, zero);
				mask.f = _mm_and_ps(mask.f, _mm_cmplt_ps(xmap, srcbx));
				mask.f = _mm_and_ps(mask.f, _mm_cmpge_ps(ymap, zero));
				mask.f = _mm_and_ps(mask.f, _mm_cmplt_ps(ymap, srcby));

				// convert to integer with rounding towards zero
				xpels = _mm_cvttps_epi32(xmap);
				ypels = _mm_cvttps_epi32(ymap);
				// multiply ydest*srcImageStrideInBytes
				ypels = _mm_mullo_epi32(ypels, src_s);
				ypels = _mm_add_epi32(ypels, xpels);			// pixel location at src for dst image.

				// check if the values exceed boundary and clamp it to boundary :: need to do this to avoid memory access violations
				ypels = _mm_min_epi32(ypels, srcb);
				ypels = _mm_max_epi32(ypels, zeromask);

				// check if the values exceed boundary and clamp it to boundary
				xpels = _mm_set_epi32(pSrcImage[M128I(ypels).m128i_i32[3]], pSrcImage[M128I(ypels).m128i_i32[2]], pSrcImage[M128I(ypels).m128i_i32[1]], pSrcImage[M128I(ypels).m128i_i32[0]]);
				// mask for boundary
				xpels = _mm_and_si128(xpels, mask.i);
				xpels = _mm_or_si128(xpels, _mm_andnot_si128(mask.i, pborder));			// combined result

				// convert to unsigned char and write to dst
				xpels = _mm_packus_epi32(xpels, zeromask);
				xpels = _mm_packus_epi16(xpels, zeromask);
				*dst++ = M128I(xpels).m128i_i32[0];
				x += 4;
			}
			y++;
			pDstImage += dstImageStrideInBytes;
		}
	}
	else{
		while (y < dstHeight)
		{
			xdest = _mm_set1_ps(y*b + c);
			ydest = _mm_set1_ps(y*e + f);
			zdest = _mm_set1_ps(y*h + i);
			unsigned int *dst = (unsigned int *)pDstImage;
			x = 0;
			while (x < dstWidth)
			{
				__m128 xmap, ymap, zmap;
				__m128i xpels, ypels;

				zmap = _mm_load_ps(&G_x[x]);
				xmap = _mm_load_ps(&A_x[x]);
				zmap = _mm_add_ps(zmap, zdest);
				ymap = _mm_load_ps(&D_x[x]);
				zmap = _mm_div_ps(oneFloat, zmap);
				xmap = _mm_add_ps(xmap, xdest);				
				ymap = _mm_add_ps(ymap, ydest);				
				xmap = _mm_mul_ps(xmap, zmap);
				ymap = _mm_mul_ps(ymap, zmap);

				// convert to integer with rounding towards zero
				xpels = _mm_cvttps_epi32(xmap);
				ypels = _mm_cvttps_epi32(ymap);
				// multiply ydest*srcImageStrideInBytes
				ypels = _mm_mullo_epi32(ypels, src_s);
				ypels = _mm_add_epi32(ypels, xpels);			// pixel location at src for dst image.

				// check if the values exceed boundary and clamp it to boundary
				xpels = _mm_set_epi32(pSrcImage[M128I(ypels).m128i_i32[3]], pSrcImage[M128I(ypels).m128i_i32[2]], pSrcImage[M128I(ypels).m128i_i32[1]], pSrcImage[M128I(ypels).m128i_i32[0]]);
				// convert to unsigned char and write to dst
				xpels = _mm_packus_epi32(xpels, zeromask);
				xpels = _mm_packus_epi16(xpels, zeromask);
				*dst++ = M128I(xpels).m128i_i32[0];
				x += 4;
			}
			y++;
			pDstImage += dstImageStrideInBytes;
		}
	}

	return AGO_SUCCESS;
}

int HafCpu_WarpPerspective_U8_U8_Bilinear
(
vx_uint32                  dstWidth,
vx_uint32                  dstHeight,
vx_uint8                 * pDstImage,
vx_uint32                  dstImageStrideInBytes,
vx_uint32                  srcWidth,
vx_uint32                  srcHeight,
vx_uint8                 * pSrcImage,
vx_uint32                  srcImageStrideInBytes,
ago_perspective_matrix_t * matrix,
vx_uint8				 * pLocalData
)
{
	return HafCpu_WarpPerspective_U8_U8_Bilinear_Constant(dstWidth, dstHeight, pDstImage, dstImageStrideInBytes, srcWidth,
		srcHeight, pSrcImage, srcImageStrideInBytes, matrix, (unsigned char)0, pLocalData);
}


int HafCpu_WarpPerspective_U8_U8_Bilinear_Constant
(
vx_uint32                  dstWidth,
vx_uint32                  dstHeight,
vx_uint8                 * pDstImage,
vx_uint32                  dstImageStrideInBytes,
vx_uint32                  srcWidth,
vx_uint32                  srcHeight,
vx_uint8                 * pSrcImage,
vx_uint32                  srcImageStrideInBytes,
ago_perspective_matrix_t * matrix,
vx_uint8                   border,
vx_uint8				 * pLocalData
)
{
	// calculate inverse mapping coefficients for x and y
	const float a = matrix->matrix[0][0];
	const float d = matrix->matrix[0][1];
	const float g = matrix->matrix[0][2];
	const float b = matrix->matrix[1][0];
	const float e = matrix->matrix[1][1];
	const float h = matrix->matrix[1][2];
	const float c = matrix->matrix[2][0];
	const float f = matrix->matrix[2][1];
	const float i = matrix->matrix[2][2];

	XMM128 xint, yint, xmask, ymask;
	__m128 xdest, ydest, zdest;
	const __m128i zeromask = _mm_setzero_si128();
	const __m128i one = _mm_set1_epi32(1);
	const __m128i pborder = _mm_set1_epi32((int)border);	
	const __m128 zero = _mm_set1_ps(0);
	const __m128 oneFloat = _mm_set1_ps(1.0);
	const __m128i srcbx = _mm_set1_epi32((int)srcWidth);
	const __m128i srcby = _mm_set1_epi32((int)srcHeight);
	const __m128i p0mask = _mm_set1_epi32((int)0xFF);
	const __m128i srcb = _mm_set1_epi32((srcHeight)*srcImageStrideInBytes - 1);
	const __m128i src_s = _mm_set1_epi32(srcImageStrideInBytes);
	const __m128i srcbx1 = _mm_set1_epi32((int)(srcWidth));
	const __m128i srcby1 = _mm_set1_epi32((int)(srcHeight));
	const __m128i negone = _mm_set1_epi32((int)-1);

	unsigned int x;
	float *A_x = (float*)pLocalData;
	float *D_x = (float *)ALIGN16(A_x + dstWidth);
	float *G_x = (float *)ALIGN16(D_x + dstWidth);
	for (x = 0; x<dstWidth; x++){
		A_x[x] = a * x;
		D_x[x] = d * x;
		G_x[x] = g * x;			// (eg - dh)
	}

#if 0
	// find out if all the mapped pixels are within valid range or not
	// find out if all the mapped pixels are within valid range or not
	float z, x0, y0, x1, y1;
	z = (float)(1.0 / i);
	x0 = c * z;
	y0 = f * z;
	z = (float)(1.0 / (h * dstHeight + g*dstWidth + i));
	x1 = (a*dstWidth + b * dstHeight + c) * z;
	y1 = (d*dstWidth + e * dstHeight + f) * z;
	bool bBoder = (x0 < 0) | (y0 < 0) | (x0 >= srcWidth) | (y0 >= srcHeight);
	bBoder |= (x1 < 0) | (y1 < 0) | (x1 >= srcWidth) | (y1 >= srcHeight);
#endif
	bool bBoder = 1;

	unsigned int y = 0;
	if (bBoder){
		// do the plain vanilla version with floating point division in inner_loop
		while (y < dstHeight)
		{
			xdest = _mm_set1_ps(y*b + c);
			ydest = _mm_set1_ps(y*e + f);
			zdest = _mm_set1_ps(y*h + i);
			x = 0;
			unsigned int *dst = (unsigned int *)pDstImage;
			while (x < dstWidth)
			{
				__m128 xmap, ymap, zmap;
				__m128 xFraction, yFraction, one_minus_xFraction, one_minus_yFraction;
				__m128 p0_f, p1_f, p2_f, p3_f;
				__m128i p0 = _mm_set1_epi8(border), p1, p2 = _mm_set1_epi8(border), p3;	
				__m128i mask, mask1; // mask for boundary checking 
				unsigned char *psrc;
				zmap = _mm_load_ps(&G_x[x]);
				xmap = _mm_load_ps(&A_x[x]);
				zmap = _mm_add_ps(zmap, zdest);
				ymap = _mm_load_ps(&D_x[x]);
				zmap = _mm_div_ps(oneFloat, zmap);
				xmap = _mm_add_ps(xmap, xdest);
				ymap = _mm_add_ps(ymap, ydest);
				xmap = _mm_mul_ps(xmap, zmap);
				ymap = _mm_mul_ps(ymap, zmap);
				xmask.f = _mm_cmplt_ps(xmap, zero);
				ymask.f = _mm_cmplt_ps(ymap, zero);
				// convert to integer with rounding towards zero
				xint.i = _mm_cvttps_epi32(xmap);
				xint.i = _mm_sub_epi32(xint.i, _mm_srli_epi32(xmask.i, 31));
				yint.i = _mm_cvttps_epi32(ymap);
				yint.i = _mm_sub_epi32(yint.i, _mm_srli_epi32(ymask.i, 31));
				mask = _mm_cmplt_epi32(xint.i, srcbx);
				mask = _mm_andnot_si128(_mm_cmplt_epi32(xint.i, zeromask), mask);
				mask = _mm_and_si128(mask, _mm_cmplt_epi32(yint.i, srcby));
				mask = _mm_andnot_si128(_mm_cmplt_epi32(yint.i, zeromask), mask);
				mask1 = _mm_cmplt_epi32(xint.i, srcbx1);	// xmap+1 < srcWidth;
				mask1 = _mm_andnot_si128(_mm_cmplt_epi32(xint.i, negone), mask1);
				mask1 = _mm_and_si128(mask1, _mm_cmplt_epi32(yint.i, srcby1));
				mask1 = _mm_andnot_si128(_mm_cmplt_epi32(yint.i, negone), mask1);

				//xFraction = xmap-xint;
				//yFraction = ymap-yint;
				xFraction = _mm_cvtepi32_ps(xint.i);
				yFraction = _mm_cvtepi32_ps(yint.i);
				xFraction = _mm_sub_ps(xmap, xFraction);
				yFraction = _mm_sub_ps(ymap, yFraction);

				// clip for boundary
				yint.i = _mm_mullo_epi32(yint.i, src_s);
				yint.i = _mm_add_epi32(yint.i, xint.i);
				//(1-xFraction)
				//(1-yFraction)
				one_minus_xFraction = _mm_sub_ps(oneFloat, xFraction);
				one_minus_yFraction = _mm_sub_ps(oneFloat, yFraction);
				yint.i = _mm_min_epi32(yint.i, srcb);
				yint.i = _mm_max_epi32(yint.i, zeromask);

				// read pixels from src and re-arrange
				psrc = pSrcImage + yint.s32[0];
				M128I(p0).m128i_u32[0] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[0] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				psrc = pSrcImage + yint.s32[1];
				M128I(p0).m128i_u32[1] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[1] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				psrc = pSrcImage + yint.s32[2];
				M128I(p0).m128i_u32[2] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[2] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				psrc = pSrcImage + yint.s32[3];
				M128I(p0).m128i_u32[3] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[3] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				// get p0, p1, p2, p3 by masking and shifting
				p1 = p0;
				p0 = _mm_and_si128(p0, p0mask);
				p1 = _mm_srli_epi32(p1, 8);
				p3 = p2;
				p2 = _mm_and_si128(p2, p0mask);
				p3 = _mm_srli_epi32(p3, 8);
				p1 = _mm_and_si128(p1, p0mask);
				p3 = _mm_and_si128(p3, p0mask);
				// mask p0, p2 with border
				p0 = _mm_and_si128(p0, mask);
				p0 = _mm_or_si128(p0, _mm_andnot_si128(mask, pborder));			// combined result
				p2 = _mm_and_si128(p2, mask);
				p2 = _mm_or_si128(p2, _mm_andnot_si128(mask, pborder));			// combined result
				// mask p1 and p3 with border
				p1 = _mm_and_si128(p1, mask1);
				p1 = _mm_or_si128(p1, _mm_andnot_si128(mask1, pborder));			// combined result
				p3 = _mm_and_si128(p3, mask1);
				p3 = _mm_or_si128(p3, _mm_andnot_si128(mask1, pborder));			// combined result

				p0_f = _mm_cvtepi32_ps(p0);
				p1_f = _mm_cvtepi32_ps(p1);
				p2_f = _mm_cvtepi32_ps(p2);
				p3_f = _mm_cvtepi32_ps(p3);

				p0_f = _mm_mul_ps(p0_f, one_minus_xFraction);
				p0_f = _mm_mul_ps(p0_f, one_minus_yFraction);
				p1_f = _mm_mul_ps(p1_f, xFraction);
				p1_f = _mm_mul_ps(p1_f, one_minus_yFraction);
				p2_f = _mm_mul_ps(p2_f, one_minus_xFraction);
				p2_f = _mm_mul_ps(p2_f, yFraction);
				p3_f = _mm_mul_ps(p3_f, xFraction);
				p3_f = _mm_mul_ps(p3_f, yFraction);

				p0_f = _mm_add_ps(p0_f, p1_f);
				p0_f = _mm_add_ps(p0_f, p2_f);
				p0_f = _mm_add_ps(p0_f, p3_f);
				p0 = _mm_cvttps_epi32(p0_f);

				// convert to unsigned char and write to dst
				p0 = _mm_packus_epi32(p0, zeromask);
				p0 = _mm_packus_epi16(p0, zeromask);
				*dst++ = M128I(p0).m128i_i32[0];
				x += 4;
			}
			y++;
			pDstImage += dstImageStrideInBytes;
		}
	}else{ 
		// do the plain vanilla version with floating point division in inner_loop
		while (y < dstHeight)
		{
			xdest = _mm_set1_ps(y*b + c);
			ydest = _mm_set1_ps(y*e + f);
			zdest = _mm_set1_ps(y*h + i);
			x = 0;
			unsigned int *dst = (unsigned int *)pDstImage;
			while (x < dstWidth)
			{
				__m128 xmap, ymap, zmap;
				__m128 xFraction, yFraction, one_minus_xFraction, one_minus_yFraction;
				__m128 p0_f, p1_f, p2_f, p3_f;
				__m128i p0, p1, p2, p3;			// pixels in src 
				unsigned char *psrc;

				zmap = _mm_load_ps(&G_x[x]);
				xmap = _mm_load_ps(&A_x[x]);
				zmap = _mm_add_ps(zmap, zdest);
				ymap = _mm_load_ps(&D_x[x]);
				zmap = _mm_div_ps(oneFloat, zmap);
				xmap = _mm_add_ps(xmap, xdest);
				ymap = _mm_add_ps(ymap, ydest);
				xmap = _mm_mul_ps(xmap, zmap);
				ymap = _mm_mul_ps(ymap, zmap);

				// convert to integer with rounding towards zero
				xint.i = _mm_cvttps_epi32(xmap);
				yint.i = _mm_cvttps_epi32(ymap);

				//xFraction = xmap-xint;
				//yFraction = ymap-yint;
				xFraction = _mm_cvtepi32_ps(xint.i);
				yFraction = _mm_cvtepi32_ps(yint.i);
				xFraction = _mm_sub_ps(xmap, xFraction);
				yFraction = _mm_sub_ps(ymap, yFraction);

				//(1-xFraction)
				//(1-yFraction)
				one_minus_xFraction = _mm_sub_ps(oneFloat, xFraction);
				one_minus_yFraction = _mm_sub_ps(oneFloat, yFraction);

				// read pixels from src and re-arrange
				psrc = pSrcImage + (yint.s32[0] * srcImageStrideInBytes + xint.s32[0]);
				M128I(p0).m128i_u32[0] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[0] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				psrc = pSrcImage + (yint.s32[1] * srcImageStrideInBytes + xint.s32[1]);
				M128I(p0).m128i_u32[1] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[1] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				psrc = pSrcImage + (yint.s32[2] * srcImageStrideInBytes + xint.s32[2]);
				M128I(p0).m128i_u32[2] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[2] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				psrc = pSrcImage + (yint.s32[3] * srcImageStrideInBytes + xint.s32[3]);
				M128I(p0).m128i_u32[3] = ((unsigned int *)psrc)[0];
				M128I(p2).m128i_u32[3] = ((unsigned int *)(psrc + srcImageStrideInBytes))[0];

				// get p0, p1, p2, p3 by masking and shifting
				p1 = p0;
				p0 = _mm_and_si128(p0, p0mask);
				p1 = _mm_srli_epi32(p1, 8);
				p3 = p2;
				p2 = _mm_and_si128(p2, p0mask);
				p3 = _mm_srli_epi32(p3, 8);
				p1 = _mm_and_si128(p1, p0mask);
				p3 = _mm_and_si128(p3, p0mask);

				p0_f = _mm_cvtepi32_ps(p0);
				p1_f = _mm_cvtepi32_ps(p1);
				p2_f = _mm_cvtepi32_ps(p2);
				p3_f = _mm_cvtepi32_ps(p3);

				p0_f = _mm_mul_ps(p0_f, one_minus_xFraction);
				p0_f = _mm_mul_ps(p0_f, one_minus_yFraction);
				p1_f = _mm_mul_ps(p1_f, xFraction);
				p1_f = _mm_mul_ps(p1_f, one_minus_yFraction);
				p2_f = _mm_mul_ps(p2_f, one_minus_xFraction);
				p2_f = _mm_mul_ps(p2_f, yFraction);
				p3_f = _mm_mul_ps(p3_f, xFraction);
				p3_f = _mm_mul_ps(p3_f, yFraction);

				p0_f = _mm_add_ps(p0_f, p1_f);
				p2_f = _mm_add_ps(p2_f, p3_f);
				p0_f = _mm_add_ps(p0_f, p2_f);
				p0 = _mm_cvttps_epi32(p0_f);

				// convert to unsigned char and write to dst
				p0 = _mm_packus_epi32(p0, zeromask);
				p0 = _mm_packus_epi16(p0, zeromask);
				*dst++ = M128I(p0).m128i_i32[0];
				x += 4;
			}
			y++;
			pDstImage += dstImageStrideInBytes;
		}
	}
	return AGO_SUCCESS;
}


// 3:1 and 1:3 byte-blends used by the exact 2x bilinear up-sampler.
// Identity:  pavgb(pavgb(a, b), a) == (3a + b + 2) >> 2  (and symmetrically for 1:3),
// which is the OpenVX-conformant rounded weighted average. This collapses the
// previous 6-instruction unpack/multiply/pack into a 2-instruction pavg chain.
static inline __m128i HafCpu_BlendU8_3_1(__m128i a, __m128i b)
{
	return _mm_avg_epu8(_mm_avg_epu8(a, b), a);
}

static inline __m128i HafCpu_BlendU8_1_3(__m128i a, __m128i b)
{
	return _mm_avg_epu8(_mm_avg_epu8(a, b), b);
}

#if USE_AVX
static inline __m256i HafCpu_BlendU8_3_1_256(__m256i a, __m256i b)
{
	return _mm256_avg_epu8(_mm256_avg_epu8(a, b), a);
}

static inline __m256i HafCpu_BlendU8_1_3_256(__m256i a, __m256i b)
{
	return _mm256_avg_epu8(_mm256_avg_epu8(a, b), b);
}
#endif

int HafCpu_ScaleImage_U8_U8_Nearest
(
vx_uint32            dstWidth,
vx_uint32            dstHeight,
vx_uint8           * pDstImage,
vx_uint32            dstImageStrideInBytes,
vx_uint32            srcWidth,
vx_uint32            srcHeight,
vx_uint8           * pSrcImage,
vx_uint32            srcImageStrideInBytes,
ago_scale_matrix_t * matrix
)
{
	int xinc, yinc, ypos, xpos, yoffs, xoffs;// , newDstHeight, newDstWidth;

	// precompute Xmap and Ymap  based on scale factors
	unsigned short *Xmap = (unsigned short *)((vx_uint8*)matrix + sizeof(AgoConfigScaleMatrix));
	unsigned short *Ymap = Xmap + ((dstWidth+15)&~15);
	unsigned int x, y;

	yinc = (int)(FP_MUL * matrix->yscale);		// to convert to fixed point
	xinc = (int)(FP_MUL * matrix->xscale);
	yoffs = (int)(FP_MUL * matrix->yoffset);		// to convert to fixed point
	xoffs = (int)(FP_MUL * matrix->xoffset);
	// generate ymap;
	for (y = 0, ypos = yoffs; y < (int)dstHeight; y++, ypos += yinc)
	{
		int ymap;
		ymap = (ypos >> FP_BITS);
		if (ymap > (int)(srcHeight - 1)){
			ymap = srcHeight - 1;
		}
		if (ymap < 0) ymap = 0;
		Ymap[y] = (unsigned short)ymap;
		
	}
	// generate xmap;
	for (x = 0, xpos = xoffs; x < (int)dstWidth; x++, xpos += xinc)
	{
		int xmap;
		xmap = (xpos >> FP_BITS);
		if (xmap > (int)(srcWidth - 1)){
			xmap = (srcWidth - 1);
		}
		if (xmap < 0) xmap = 0;
		Xmap[x] = (unsigned short)xmap;
	}
	// now do the scaling
	__m128i zeromask = _mm_set1_epi32((int)0);
	if (dstWidth >= 16){
		for (y = 0; y < dstHeight; y++)
		{
			unsigned int yadd = Ymap[y] * srcImageStrideInBytes;
			__m128i syint = _mm_set1_epi32(yadd);
			unsigned int *pdst = (unsigned int *)pDstImage;
			for (x = 0; x <= (dstWidth - 16); x += 16)
			{
				__m128i mapx0, mapx1, mapx2, mapx3;
				mapx0 = _mm_load_si128((__m128i *)&Xmap[x]);
				mapx1 = _mm_load_si128((__m128i *)&Xmap[x + 8]);
				mapx2 = _mm_unpackhi_epi16(mapx0, zeromask);
				mapx0 = _mm_cvtepi16_epi32(mapx0);
				mapx3 = _mm_unpackhi_epi16(mapx1, zeromask);
				mapx1 = _mm_cvtepi16_epi32(mapx1);
				mapx0 = _mm_add_epi32(mapx0, syint);
				mapx2 = _mm_add_epi32(mapx2, syint);
				mapx1 = _mm_add_epi32(mapx1, syint);
				mapx3 = _mm_add_epi32(mapx3, syint);
				// copy to dst
				*pdst++ = pSrcImage[M128I(mapx0).m128i_i32[0]] | (pSrcImage[M128I(mapx0).m128i_i32[1]] << 8) |
					(pSrcImage[M128I(mapx0).m128i_i32[2]] << 16) | (pSrcImage[M128I(mapx0).m128i_i32[3]] << 24);

				*pdst++ = pSrcImage[M128I(mapx2).m128i_i32[0]] | (pSrcImage[M128I(mapx2).m128i_i32[1]] << 8) |
					(pSrcImage[M128I(mapx2).m128i_i32[2]] << 16) | (pSrcImage[M128I(mapx2).m128i_i32[3]] << 24);

				*pdst++ = pSrcImage[M128I(mapx1).m128i_i32[0]] | (pSrcImage[M128I(mapx1).m128i_i32[1]] << 8) |
					(pSrcImage[M128I(mapx1).m128i_i32[2]] << 16) | (pSrcImage[M128I(mapx1).m128i_i32[3]] << 24);

				*pdst++ = pSrcImage[M128I(mapx3).m128i_i32[0]] | (pSrcImage[M128I(mapx3).m128i_i32[1]] << 8) |
					(pSrcImage[M128I(mapx3).m128i_i32[2]] << 16) | (pSrcImage[M128I(mapx3).m128i_i32[3]] << 24);

			}
			for (; x < dstWidth; x++)
				pDstImage[x] = pSrcImage[Xmap[x] + yadd];

			pDstImage += dstImageStrideInBytes;

		}
	}
	else
	{
		for (y = 0; y < dstHeight; y++)
		{
			unsigned int yadd = Ymap[y] * srcImageStrideInBytes;
			x = 0;
			for (; x < dstWidth; x++)
				pDstImage[x] = pSrcImage[Xmap[x] + yadd];
			pDstImage += dstImageStrideInBytes;
		}
	}
	return AGO_SUCCESS;
}

int HafCpu_ScaleImage_U8_U8_Bilinear
(
vx_uint32            dstWidth,
vx_uint32            dstHeight,
vx_uint8           * pDstImage,
vx_uint32            dstImageStrideInBytes,
vx_uint32            srcWidth,
vx_uint32            srcHeight,
vx_uint8           * pSrcImage,
vx_uint32            srcImageStrideInBytes,
ago_scale_matrix_t * matrix
)
{
	int xinc, yinc,xoffs, yoffs;

	unsigned char *pdst = pDstImage;
	yinc = (int)(FP_MUL * matrix->yscale);		// to convert to fixed point
	xinc = (int)(FP_MUL * matrix->xscale);
	yoffs = (int)(FP_MUL * matrix->yoffset);		// to convert to fixed point
	xoffs = (int)(FP_MUL * matrix->xoffset);

	if (xinc == (2 * FP_MUL) && yinc == (2 * FP_MUL) && xoffs == (FP_MUL >> 1) && yoffs == (FP_MUL >> 1))
	{
		// Exact 2x downscale bilinear: average the 2x2 source block into one
		// destination pixel. _mm256_maddubs_epi16(src, ones) returns 16 horizontal
		// pair sums in int16, which we then sum across rows and round-shift.
		// AVX2 takes 32 dst px / iter; the SSE 16 px / iter fallback below
		// handles the remainder (and the whole width when USE_AVX=0).
#if USE_AVX
		const __m256i ones256 = _mm256_set1_epi8(1);
		const __m256i round256 = _mm256_set1_epi16(2);
#endif
		const __m128i ones128 = _mm_set1_epi8(1);
		const __m128i round128 = _mm_set1_epi16(2);
		for (vx_uint32 y = 0; y < dstHeight; y++)
		{
			vx_uint8 *pSrc0 = pSrcImage + (y << 1) * srcImageStrideInBytes;
			vx_uint8 *pSrc1 = pSrc0 + srcImageStrideInBytes;
			vx_uint32 x = 0;
#if USE_AVX
			for (; x + 32 <= dstWidth; x += 32)
			{
				__m256i row0Lo = _mm256_maddubs_epi16(_mm256_loadu_si256((__m256i *)(pSrc0 + (x << 1))), ones256);
				__m256i row0Hi = _mm256_maddubs_epi16(_mm256_loadu_si256((__m256i *)(pSrc0 + (x << 1) + 32)), ones256);
				__m256i row1Lo = _mm256_maddubs_epi16(_mm256_loadu_si256((__m256i *)(pSrc1 + (x << 1))), ones256);
				__m256i row1Hi = _mm256_maddubs_epi16(_mm256_loadu_si256((__m256i *)(pSrc1 + (x << 1) + 32)), ones256);
				row0Lo = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(row0Lo, row1Lo), round256), 2);
				row0Hi = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(row0Hi, row1Hi), round256), 2);
				__m256i packed = _mm256_packus_epi16(row0Lo, row0Hi);
				_mm256_storeu_si256((__m256i *)(pDstImage + x), _mm256_permute4x64_epi64(packed, 0xd8));
			}
#endif
			for (; x + 16 <= dstWidth; x += 16)
			{
				__m128i row0Lo = _mm_maddubs_epi16(_mm_loadu_si128((__m128i *)(pSrc0 + (x << 1))), ones128);
				__m128i row0Hi = _mm_maddubs_epi16(_mm_loadu_si128((__m128i *)(pSrc0 + (x << 1) + 16)), ones128);
				__m128i row1Lo = _mm_maddubs_epi16(_mm_loadu_si128((__m128i *)(pSrc1 + (x << 1))), ones128);
				__m128i row1Hi = _mm_maddubs_epi16(_mm_loadu_si128((__m128i *)(pSrc1 + (x << 1) + 16)), ones128);
				row0Lo = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(row0Lo, row1Lo), round128), 2);
				row0Hi = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(row0Hi, row1Hi), round128), 2);
				_mm_storeu_si128((__m128i *)(pDstImage + x), _mm_packus_epi16(row0Lo, row0Hi));
			}
			for (; x < dstWidth; x++)
			{
				vx_uint8 *pSrc = pSrc0 + (x << 1);
				pDstImage[x] = (vx_uint8)((pSrc[0] + pSrc[1] + pSrc[srcImageStrideInBytes] + pSrc[srcImageStrideInBytes + 1] + 2) >> 2);
			}
			pDstImage += dstImageStrideInBytes;
		}
		return AGO_SUCCESS;
	}

	if (dstWidth == (srcWidth << 1) && dstHeight == (srcHeight << 1) &&
		xinc == (FP_MUL >> 1) && yinc == (FP_MUL >> 1) &&
		xoffs == -(FP_MUL >> 2) && yoffs == -(FP_MUL >> 2))
	{
		// Exact 2x bilinear upscale. Destination rows 2k+1 and 2k+2 share the
		// same source row pair {srcRow k, srcRow k+1}, so the horizontal blends
		// topOdd/topEven/botOdd/botEven are computed once per src-pair and
		// reused for the two destination rows below.
		auto interleaveStore = [](vx_uint8 *dst, __m128i odd, __m128i even) {
			_mm_storeu_si128((__m128i *)(dst), _mm_unpacklo_epi8(odd, even));
			_mm_storeu_si128((__m128i *)(dst + 16), _mm_unpackhi_epi8(odd, even));
		};

		auto firstColScalar = [&](vx_uint8 *pSrc0, vx_uint8 *pSrc1, bool useTop3, bool useBottom3) -> vx_uint8 {
			vx_uint32 sx1 = min((vx_uint32)1, srcWidth - 1);
			vx_uint16 h0 = (pSrc0[0] + 3 * pSrc0[sx1] + 2) >> 2;
			vx_uint16 h1 = (pSrc1[0] + 3 * pSrc1[sx1] + 2) >> 2;
			if (useBottom3) return (vx_uint8)((h0 + 3 * h1 + 2) >> 2);
			if (useTop3) return (vx_uint8)((3 * h0 + h1 + 2) >> 2);
			return (vx_uint8)h0;
		};

		auto tailScalar = [&](vx_uint8 *pSrc0, vx_uint8 *pSrc1, vx_uint32 x, bool useTop3, bool useBottom3) -> vx_uint8 {
			vx_uint32 sx0 = (x - 1) >> 1;
			vx_uint32 sx1 = min(sx0 + 1, srcWidth - 1);
			vx_uint16 h0 = (x & 1) ? ((3 * pSrc0[sx0] + pSrc0[sx1] + 2) >> 2) : ((pSrc0[sx0] + 3 * pSrc0[sx1] + 2) >> 2);
			vx_uint16 h1 = (x & 1) ? ((3 * pSrc1[sx0] + pSrc1[sx1] + 2) >> 2) : ((pSrc1[sx0] + 3 * pSrc1[sx1] + 2) >> 2);
			if (useBottom3) return (vx_uint8)((h0 + 3 * h1 + 2) >> 2);
			if (useTop3) return (vx_uint8)((3 * h0 + h1 + 2) >> 2);
			return (vx_uint8)h0;
		};

		// y=0: degenerate src pair = first source row only. No vertical blending.
		{
			vx_uint8 *pSrc = pSrcImage;
			vx_uint8 *pDst = pDstImage;
			pDst[0] = firstColScalar(pSrc, pSrc, false, false);
			vx_uint32 x = 1;
			for (; x + 31 < dstWidth; x += 32)
			{
				vx_uint32 sx = (x - 1) >> 1;
				__m128i A = _mm_loadu_si128((__m128i *)(pSrc + sx));
				__m128i B = _mm_loadu_si128((__m128i *)(pSrc + sx + 1));
				__m128i Odd = HafCpu_BlendU8_3_1(A, B);
				__m128i Even = HafCpu_BlendU8_1_3(A, B);
				interleaveStore(pDst + x, Odd, Even);
			}
			for (; x < dstWidth; x++) pDst[x] = tailScalar(pSrc, pSrc, x, false, false);
		}

		// Middle rows: emit pairs y = 2k+1, y = 2k+2 from the same source pair.
		const vx_uint32 dstRows = dstHeight;
		vx_uint32 y = 1;
		for (; y + 1 < dstRows; y += 2)
		{
			vx_uint32 sy0 = y >> 1;          // (y - 1) >> 1
			vx_uint32 sy1 = min(sy0 + 1, srcHeight - 1);
			vx_uint8 *pSrc0 = pSrcImage + sy0 * srcImageStrideInBytes;
			vx_uint8 *pSrc1 = pSrcImage + sy1 * srcImageStrideInBytes;
			vx_uint8 *pDst0 = pDstImage + y * dstImageStrideInBytes;       // useTop3 = true
			vx_uint8 *pDst1 = pDst0 + dstImageStrideInBytes;                // useBottom3 = true

			pDst0[0] = firstColScalar(pSrc0, pSrc1, true, false);
			pDst1[0] = firstColScalar(pSrc0, pSrc1, false, true);

			vx_uint32 x = 1;
			for (; x + 31 < dstWidth; x += 32)
			{
				vx_uint32 sx = (x - 1) >> 1;
				__m128i topA = _mm_loadu_si128((__m128i *)(pSrc0 + sx));
				__m128i topB = _mm_loadu_si128((__m128i *)(pSrc0 + sx + 1));
				__m128i botA = _mm_loadu_si128((__m128i *)(pSrc1 + sx));
				__m128i botB = _mm_loadu_si128((__m128i *)(pSrc1 + sx + 1));
				__m128i topOdd = HafCpu_BlendU8_3_1(topA, topB);
				__m128i topEven = HafCpu_BlendU8_1_3(topA, topB);
				__m128i botOdd = HafCpu_BlendU8_3_1(botA, botB);
				__m128i botEven = HafCpu_BlendU8_1_3(botA, botB);
				interleaveStore(pDst0 + x,
					HafCpu_BlendU8_3_1(topOdd, botOdd),
					HafCpu_BlendU8_3_1(topEven, botEven));
				interleaveStore(pDst1 + x,
					HafCpu_BlendU8_1_3(topOdd, botOdd),
					HafCpu_BlendU8_1_3(topEven, botEven));
			}
			for (; x < dstWidth; x++)
			{
				pDst0[x] = tailScalar(pSrc0, pSrc1, x, true, false);
				pDst1[x] = tailScalar(pSrc0, pSrc1, x, false, true);
			}
		}
		for (; y < dstRows; y++)
		{
			bool useTop3 = (y & 1) != 0;
			bool useBottom3 = !useTop3;
			vx_uint32 sy0 = (y - 1) >> 1;
			vx_uint32 sy1 = min(sy0 + 1, srcHeight - 1);
			vx_uint8 *pSrc0 = pSrcImage + sy0 * srcImageStrideInBytes;
			vx_uint8 *pSrc1 = pSrcImage + sy1 * srcImageStrideInBytes;
			vx_uint8 *pDst = pDstImage + y * dstImageStrideInBytes;
			pDst[0] = firstColScalar(pSrc0, pSrc1, useTop3, useBottom3);
			vx_uint32 x = 1;
			for (; x + 31 < dstWidth; x += 32)
			{
				vx_uint32 sx = (x - 1) >> 1;
				__m128i topA = _mm_loadu_si128((__m128i *)(pSrc0 + sx));
				__m128i topB = _mm_loadu_si128((__m128i *)(pSrc0 + sx + 1));
				__m128i botA = _mm_loadu_si128((__m128i *)(pSrc1 + sx));
				__m128i botB = _mm_loadu_si128((__m128i *)(pSrc1 + sx + 1));
				__m128i topOdd = HafCpu_BlendU8_3_1(topA, topB);
				__m128i topEven = HafCpu_BlendU8_1_3(topA, topB);
				__m128i botOdd = HafCpu_BlendU8_3_1(botA, botB);
				__m128i botEven = HafCpu_BlendU8_1_3(botA, botB);
				__m128i outOdd = useTop3 ? HafCpu_BlendU8_3_1(topOdd, botOdd) : HafCpu_BlendU8_1_3(topOdd, botOdd);
				__m128i outEven = useTop3 ? HafCpu_BlendU8_3_1(topEven, botEven) : HafCpu_BlendU8_1_3(topEven, botEven);
				interleaveStore(pDst + x, outOdd, outEven);
			}
			for (; x < dstWidth; x++) pDst[x] = tailScalar(pSrc0, pSrc1, x, useTop3, useBottom3);
		}

		return AGO_SUCCESS;
	}

	// SSE4  version
	int alignW = (dstWidth + 15)&~15;
	unsigned short *Xmap = (unsigned short *)((vx_uint8*)matrix + sizeof(AgoConfigScaleMatrix));
	unsigned short *Xfrac = Xmap + alignW;
	unsigned short *One_min_xf = Xfrac + alignW;

	int xpos = xoffs;
	for (unsigned int x = 0; x < dstWidth; x++, xpos += xinc)
	{
		int xf;
		int xmap = (xpos >> FP_BITS);
		if (xmap >= (int)(srcWidth - 1)){
			Xmap[x] = (unsigned short)(srcWidth - 1);
		}
		Xmap[x] = (xmap<0)? 0: (unsigned short)xmap;
		xf = ((xpos & 0x3ffff)+0x200)>>10;
		Xfrac[x] = xf;
		One_min_xf[x] = (0x100 - xf);
	}

	XMM128 pp1 = { 0 }, pp2 = { 0 };
	const __m128i mask = _mm_set1_epi16((short)0xff);
	const __m128i round = _mm_set1_epi16((short)0x80);
	unsigned int newDstWidth = dstWidth & ~7;	// nearest multiple of 8

	for (int y = 0, ypos = yoffs; y < (int)dstHeight; y++, ypos += yinc)
	{
		int ym, yf, one_min_yf;
		__m128i rxmm0, rxmm7;
		vx_uint8 *pSrc1, *pSrc2;

		ym = (ypos >> FP_BITS);
		yf = ((ypos & 0x3ffff)+0x200)>>10;
		one_min_yf = (0x100 - yf);
		yoffs = ym*srcImageStrideInBytes;
		if (ym < 0){
			ym = yoffs = 0;
			pSrc1 = pSrc2 = pSrcImage;
		}
		else if (ym >= (int)(srcHeight - 1)){
			ym = srcHeight - 1;
			pSrc1 = pSrc2 = pSrcImage + ym*srcImageStrideInBytes;
		}
		else
		{
			pSrc1 = pSrcImage + ym*srcImageStrideInBytes;
			pSrc2 = pSrc1 + srcImageStrideInBytes;
		}
		rxmm0 = _mm_set1_epi16((unsigned short)one_min_yf);
		rxmm7 = _mm_set1_epi16((unsigned short)yf);
		unsigned int x = 0;
		for (; x < newDstWidth; x += 8)
		{
			__m128i mapxy, rxmm1, rxmm2, rxmm3, rxmm4;
			mapxy = _mm_load_si128((__m128i *)&Xmap[x]);		// mapped table [srcx7...src_x3,src_x2,src_x1,src_x0]
			// load pixels for mapxy
			for (int xx = 0; xx < 8; xx++)
			{
				pp1.u16[xx] = ((unsigned short*)&pSrc1[M128I(mapxy).m128i_i16[xx]])[0];
				pp2.u16[xx] = ((unsigned short*)&pSrc2[M128I(mapxy).m128i_i16[xx]])[0];
			}
			// unpack src for p1 and p2
			rxmm1 = _mm_and_si128(pp1.i, mask);		// p1
			pp1.i = _mm_srli_epi16(pp1.i, 8);		// p2
			// unpack pp2 for p3 and p4
			rxmm4 = _mm_and_si128(pp2.i, mask);		// p3
			pp2.i = _mm_srli_epi16(pp2.i, 8);		// p4

			// load xf and 1-xf
			rxmm2 = _mm_load_si128((__m128i *)&Xfrac[x]);			// xf
			rxmm3 = _mm_load_si128((__m128i *)&One_min_xf[x]);		// 1-xf

			// t1 = (unsigned char)((ione_minus_x *p1 + ifraction_x *p2) >> FW_WEIGHT); 
			rxmm1 = _mm_mullo_epi16(rxmm1, rxmm3);	//  ione_minus_xf *p1 	
			pp1.i = _mm_mullo_epi16(pp1.i, rxmm2);	//  ifraction_x  *p2		
			rxmm1 = _mm_add_epi16(rxmm1, pp1.i);
			rxmm1 = _mm_add_epi16(rxmm1, round);
			rxmm1 = _mm_srli_epi16(rxmm1, 8);

			//  t2 = (unsigned char)((ione_minus_x *p3 + ifraction_x *p4) >> FW_WEIGHT); 	
			rxmm4 = _mm_mullo_epi16(rxmm4, rxmm3);	//  ione_minus_x *p3 	
			pp2.i = _mm_mullo_epi16(pp2.i, rxmm2);	//  ifraction_x  *p4		
			rxmm4 = _mm_add_epi16(rxmm4, pp2.i);
			rxmm4 = _mm_add_epi16(rxmm4, round);
			rxmm4 = _mm_srli_epi16(rxmm4, 8);


			// *(pDst + x + y*dstStep) = (unsigned char)((ione_minus_y *t1 + ifraction_y * t2) >> FW_WEIGHT)	
			rxmm1 = _mm_mullo_epi16(rxmm1, rxmm0);	//  ione_minus_y * t1 	
			rxmm4 = _mm_mullo_epi16(rxmm4, rxmm7);	//  ifraction_y  * t2		
			rxmm1 = _mm_add_epi16(rxmm1, rxmm4);
			rxmm1 = _mm_add_epi16(rxmm1, round);
			rxmm1 = _mm_srli_epi16(rxmm1, 8);
			rxmm1 = _mm_packus_epi16(rxmm1, rxmm1);

			_mm_storel_epi64((__m128i *)(pDstImage + x), rxmm1);
		}
		for (x = newDstWidth; x < dstWidth; x++) {
			const unsigned char *p0 = pSrc1 + Xmap[x];
			const unsigned char *p1 = pSrc2 + Xmap[x];
			pDstImage[x] = ((One_min_xf[x] * one_min_yf*p0[0]) + (Xfrac[x] * one_min_yf*p0[1]) + (One_min_xf[x] * yf*p1[0]) + (Xfrac[x] * yf*p1[1]) + 0x8000) >> 16;
		}

		pDstImage += dstImageStrideInBytes;
	}

	return AGO_SUCCESS;
}


int HafCpu_ScaleImage_U8_U8_Bilinear_Replicate
(
vx_uint32            dstWidth,
vx_uint32            dstHeight,
vx_uint8           * pDstImage,
vx_uint32            dstImageStrideInBytes,
vx_uint32            srcWidth,
vx_uint32            srcHeight,
vx_uint8           * pSrcImage,
vx_uint32            srcImageStrideInBytes,
ago_scale_matrix_t * matrix
)
{

	// SSE4  version
	int xinc, yinc, xoffs, yoffs;

	unsigned char *pdst = pDstImage;
	yinc = (int)(FP_MUL * matrix->yscale);		// to convert to fixed point
	xinc = (int)(FP_MUL * matrix->xscale);
	yoffs = (int)(FP_MUL * matrix->yoffset);		// to convert to fixed point
	xoffs = (int)(FP_MUL * matrix->xoffset);
	int alignW = (dstWidth + 15)&~15;
	unsigned short *Xmap = (unsigned short *)((vx_uint8*)matrix + sizeof(AgoConfigScaleMatrix));
	unsigned short *Xfrac = Xmap + alignW;
	unsigned short *One_min_xf = Xfrac + alignW;

	int xpos = xoffs;
	vx_uint32 newDstWidth = 0;
	for (unsigned int x = 0; x < dstWidth; x++, xpos += xinc)
	{
		int xf;
		int xmap = (xpos >> FP_BITS);
		if (xmap >= (int)(srcWidth - 1)){
			if (!newDstWidth) newDstWidth = x - 1;
			Xmap[x] = (unsigned short)(srcWidth - 1);
		}
		else {
			Xmap[x] = (xmap < 0) ? 0 : (unsigned short)xmap;
		}
		xf = ((xpos & 0x3ffff)+0x200)>>10;
		Xfrac[x] = xf;
		One_min_xf[x] = (0x100 - xf);
	}
	if (dstWidth & 7)
	{
		newDstWidth &= ~7;	// nearest multiple of 8
	}

	XMM128 pp1 = { 0 }, pp2 = { 0 };
	const __m128i mask = _mm_set1_epi16((short)0xff);
	const __m128i round = _mm_set1_epi16((short)0x80);
	for (int y = 0, ypos = yoffs; y < (int)dstHeight; y++, ypos += yinc)
	{
		int ym, yf, one_min_yf;
		__m128i rxmm0, rxmm7;
		unsigned int yoffs;
		vx_uint8 *pSrc1, *pSrc2;

		ym = (ypos >> FP_BITS);
		yf = ((ypos & 0x3ffff)+0x200)>>10;
		one_min_yf = (0x100 - yf);
		yoffs = ym*srcImageStrideInBytes;
		if (ym < 0){
			ym = yoffs = 0;
			pSrc1 = pSrc2 = pSrcImage;
		}
		else if (ym >= (int)(srcHeight - 1)){
			ym = srcHeight - 1;
			pSrc1 = pSrc2 = pSrcImage + ym*srcImageStrideInBytes;
		}
		else
		{
			pSrc1 = pSrcImage + ym*srcImageStrideInBytes;
			pSrc2 = pSrc1 + srcImageStrideInBytes;
		}
		rxmm0 = _mm_set1_epi16((unsigned short)one_min_yf);
		rxmm7 = _mm_set1_epi16((unsigned short)yf);
		unsigned int x = 0;
		for (; x < newDstWidth; x += 8)
		{
			__m128i mapxy, rxmm1, rxmm2, rxmm3, rxmm4;
			mapxy = _mm_load_si128((__m128i *)&Xmap[x]);		// mapped table [srcx7...src_x3,src_x2,src_x1,src_x0]

			// load pixels for mapxy
			for (int xx = 0; xx < 8; xx++)
			{
				pp1.u16[xx] = ((unsigned short*)&pSrc1[M128I(mapxy).m128i_i16[xx]])[0];
				pp2.u16[xx] = ((unsigned short*)&pSrc2[M128I(mapxy).m128i_i16[xx]])[0];
			}
			// unpack src for p1 and p2
			rxmm1 = _mm_and_si128(pp1.i, mask);		// p1
			pp1.i = _mm_srli_epi16(pp1.i, 8);		// p2
			// unpack pp2 for p3 and p4
			rxmm4 = _mm_and_si128(pp2.i, mask);		// p3
			pp2.i = _mm_srli_epi16(pp2.i, 8);		// p4

			// load xf and 1-xf
			rxmm2 = _mm_load_si128((__m128i *)&Xfrac[x]);			// xf
			rxmm3 = _mm_load_si128((__m128i *)&One_min_xf[x]);		// 1-xf

			// t1 = (unsigned char)((ione_minus_x *p1 + ifraction_x *p2) >> FW_WEIGHT); 
			rxmm1 = _mm_mullo_epi16(rxmm1, rxmm3);	//  ione_minus_xf *p1 	
			pp1.i = _mm_mullo_epi16(pp1.i, rxmm2);	//  ifraction_x  *p2		
			rxmm1 = _mm_add_epi16(rxmm1, pp1.i);
			rxmm1 = _mm_add_epi16(rxmm1, round);
			rxmm1 = _mm_srli_epi16(rxmm1, 8);

			//  t2 = (unsigned char)((ione_minus_x *p3 + ifraction_x *p4) >> FW_WEIGHT); 	
			rxmm4 = _mm_mullo_epi16(rxmm4, rxmm3);	//  ione_minus_x *p3 	
			pp2.i = _mm_mullo_epi16(pp2.i, rxmm2);	//  ifraction_x  *p4		
			rxmm4 = _mm_add_epi16(rxmm4, pp2.i);
			rxmm4 = _mm_add_epi16(rxmm4, round);
			rxmm4 = _mm_srli_epi16(rxmm4, 8);


			// *(pDst + x + y*dstStep) = (unsigned char)((ione_minus_y *t1 + ifraction_y * t2) >> FW_WEIGHT)	
			rxmm1 = _mm_mullo_epi16(rxmm1, rxmm0);	//  ione_minus_y * t1 	
			rxmm4 = _mm_mullo_epi16(rxmm4, rxmm7);	//  ifraction_y  * t2		
			rxmm1 = _mm_add_epi16(rxmm1, rxmm4);
			rxmm1 = _mm_add_epi16(rxmm1, round);
			rxmm1 = _mm_srli_epi16(rxmm1, 8);
			rxmm1 = _mm_packus_epi16(rxmm1, rxmm1);

			_mm_storel_epi64((__m128i *)(pDstImage + x), rxmm1);
		}
		// todo: if (upscale; recompute x=0, x=dwidth-1)
		if (matrix->xscale < 1){
			unsigned int p0, p1, p2, p3;
			p0 = p1 = pSrc1[0];
			p2 = p3 = pSrc2[0];
			pDstImage[0] = ((One_min_xf[0] * one_min_yf*p0) + (Xfrac[0] * one_min_yf*p1) + (One_min_xf[0] * yf*p2) + (Xfrac[0]*yf*p3) + 0x8000) >> 16;
		}
		x = newDstWidth;
		while (x < dstWidth){
			unsigned int p0, p1, p2, p3;
			const unsigned char *p = pSrc1 + Xmap[x];
			p0 = p[0];
			p1 = (Xmap[x] < (srcWidth - 1)) ? p[1] : p0;
			p = pSrc2 + Xmap[x];
			p2 = p[0];
			p3 = (Xmap[x] < (srcWidth - 1)) ? p[1]: p2;
			pDstImage[x] = ((One_min_xf[x] * one_min_yf*p0) + (Xfrac[x] * one_min_yf*p1) + (One_min_xf[x] * yf*p2) + (Xfrac[x] * yf*p3) + 0x8000) >> 16;
			x++;
		}

		pDstImage += dstImageStrideInBytes;
	}

	return AGO_SUCCESS;
}

int HafCpu_ScaleImage_U8_U8_Bilinear_Constant
(
vx_uint32            dstWidth,
vx_uint32            dstHeight,
vx_uint8           * pDstImage,
vx_uint32            dstImageStrideInBytes,
vx_uint32            srcWidth,
vx_uint32            srcHeight,
vx_uint8           * pSrcImage,
vx_uint32            srcImageStrideInBytes,
ago_scale_matrix_t * matrix,
vx_uint8             border
)
{
	int xinc, yinc, xoffs, yoffs;

	unsigned int sline = srcImageStrideInBytes;
	unsigned char *pdst = pDstImage;
	unsigned char *pSrcLast = pSrcImage + (srcImageStrideInBytes*(srcWidth - 1));
	yinc = (int)(FP_MUL * matrix->yscale);		// to convert to fixed point
	xinc = (int)(FP_MUL * matrix->xscale);
	yoffs = (int)(FP_MUL * matrix->yoffset);		// to convert to fixed point
	xoffs = (int)(FP_MUL * matrix->xoffset);
	int alignW = (dstWidth + 15)&~15;
	unsigned short *Xmap = (unsigned short *)((vx_uint8*)matrix + sizeof(AgoConfigScaleMatrix));
	unsigned short *Xfrac = Xmap + alignW;
	unsigned short *One_min_xf = Xfrac + alignW;
	vx_uint8 *pSrcBorder = (vx_uint8 *)(One_min_xf + alignW);
	memset(pSrcBorder, border, srcWidth);

	int xpos = xoffs;
	vx_uint32 newDstWidth = 0;
	for (unsigned int x = 0; x < dstWidth; x++, xpos += xinc)
	{
		int xf;
		int xmap = (xpos >> FP_BITS);
		if (xmap >= (int)(srcWidth - 1)){
			if (!newDstWidth) newDstWidth = x - 1;
			Xmap[x] = (unsigned short)(srcWidth - 1);
		}
		else {
			Xmap[x] = (xmap < 0) ? 0 : (unsigned short)xmap;
		}
		xf = ((xpos & 0x3ffff)+0x200)>>10;
		Xfrac[x] = xf;
		One_min_xf[x] = (0x100 - xf);
	}
	if (dstWidth & 7)
	{
		newDstWidth &= ~7;	// nearest multiple of 8
	}

	XMM128 pp1 = { 0 }, pp2 = { 0 };
	const __m128i mask = _mm_set1_epi16((short)0xff);
	const __m128i round = _mm_set1_epi16((short)0x80);
	for (int y = 0, ypos = yoffs; y < (int)dstHeight; y++, ypos += yinc)
	{
		int ym, yf, one_min_yf;
		unsigned int yoffs;
		vx_uint8 *pSrc1, *pSrc2;

		ym = (ypos >> FP_BITS);
		yf = ((ypos & 0x3ffff)+0x200)>>10;
		one_min_yf = (0x100 - yf);
		if (ym < 0){
			ym = yoffs = 0;
			pSrc1 = pSrcBorder;
			pSrc2 = pSrcImage;
		}
		else if (ym >= (int)(srcHeight - 1)){
			ym = srcHeight - 1;
			pSrc1 = pSrcImage + ym*srcImageStrideInBytes;
			pSrc2 = pSrcBorder;
			yoffs = ym*srcImageStrideInBytes;
		}
		else
		{
			pSrc1 = pSrcImage + ym*srcImageStrideInBytes;
			pSrc2 = pSrc1 + srcImageStrideInBytes;
			yoffs = ym*srcImageStrideInBytes;
		}

		__m128i rxmm0, rxmm7;
		rxmm0 = _mm_set1_epi16((unsigned short)one_min_yf);
		rxmm7 = _mm_set1_epi16((unsigned short)yf);
		unsigned int x = 0;
		for (; x < newDstWidth; x += 8)
		{
			__m128i mapxy, rxmm1, rxmm2, rxmm3, rxmm4;
			mapxy = _mm_load_si128((__m128i *)&Xmap[x]);		// mapped table [srcx7...src_x3,src_x2,src_x1,src_x0]
			// load pixels for mapxy
			for (int xx = 0; xx < 8; xx++)
			{
				pp1.u16[xx] = ((unsigned short*)&pSrc1[M128I(mapxy).m128i_i16[xx]])[0];
				pp2.u16[xx] = ((unsigned short*)&pSrc2[M128I(mapxy).m128i_i16[xx]])[0];
			}
			// unpack src for p1 and p2
			rxmm1 = _mm_and_si128(pp1.i, mask);		// p1
			pp1.i = _mm_srli_epi16(pp1.i, 8);		// p2
			// unpack pp2 for p3 and p4
			rxmm4 = _mm_and_si128(pp2.i, mask);		// p3
			pp2.i = _mm_srli_epi16(pp2.i, 8);		// p4

			// load xf and 1-xf
			rxmm2 = _mm_load_si128((__m128i *)&Xfrac[x]);			// xf
			rxmm3 = _mm_load_si128((__m128i *)&One_min_xf[x]);		// 1-xf

			// t1 = (unsigned char)((ione_minus_x *p1 + ifraction_x *p2) >> FW_WEIGHT); 
			rxmm1 = _mm_mullo_epi16(rxmm1, rxmm3);	//  ione_minus_xf *p1 	
			pp1.i = _mm_mullo_epi16(pp1.i, rxmm2);	//  ifraction_x  *p2		
			rxmm1 = _mm_add_epi16(rxmm1, pp1.i);
			rxmm1 = _mm_add_epi16(rxmm1, round);
			rxmm1 = _mm_srli_epi16(rxmm1, 8);

			//  t2 = (unsigned char)((ione_minus_x *p3 + ifraction_x *p4) >> FW_WEIGHT); 	
			rxmm4 = _mm_mullo_epi16(rxmm4, rxmm3);	//  ione_minus_x *p3 	
			pp2.i = _mm_mullo_epi16(pp2.i, rxmm2);	//  ifraction_x  *p4		
			rxmm4 = _mm_add_epi16(rxmm4, pp2.i);
			rxmm4 = _mm_add_epi16(rxmm4, round);
			rxmm4 = _mm_srli_epi16(rxmm4, 8);


			// *(pDst + x + y*dstStep) = (unsigned char)((ione_minus_y *t1 + ifraction_y * t2) >> FW_WEIGHT)	
			rxmm1 = _mm_mullo_epi16(rxmm1, rxmm0);	//  ione_minus_y * t1 	
			rxmm4 = _mm_mullo_epi16(rxmm4, rxmm7);	//  ifraction_y  * t2		
			rxmm1 = _mm_add_epi16(rxmm1, rxmm4);
			rxmm1 = _mm_add_epi16(rxmm1, round);
			rxmm1 = _mm_srli_epi16(rxmm1, 8);
			rxmm1 = _mm_packus_epi16(rxmm1, rxmm1);

			_mm_storel_epi64((__m128i *)(pDstImage + x), rxmm1);
		}
		// todo: if (upscale; recompute x=0, x=dwidth-1)
		if (matrix->xscale < 1){
			unsigned int p0, p1, p2, p3;
			p0 = border;
			p1 = (ypos >> 8) < 0 ? border : pSrc1[0];
			p2 = border;
			p3 = pSrc2[0];
			pDstImage[0] = ((One_min_xf[0] * one_min_yf*p0) + (Xfrac[0] * one_min_yf*p1) + (One_min_xf[0] * yf*p2) + (Xfrac[0] * yf*p3) + 0x8000) >> 16;
		}
		x = newDstWidth ;
		while (x < dstWidth){
			unsigned int p0, p1, p2, p3;
			const unsigned char *p = pSrc1 + Xmap[x];
			p0 = p[0];
			p1 = (Xmap[x] < (srcWidth - 1)) ? p[1] : border;
			p = pSrc2 + Xmap[x];
			p2 = p[0];
			p3 = (Xmap[x] < (srcWidth - 1)) ? p[1] : border;
			pDstImage[x] = ((One_min_xf[x] * one_min_yf*p0) + (Xfrac[x] * one_min_yf*p1) + (One_min_xf[x] * yf*p2) + (Xfrac[x] * yf*p3) + 0x8000) >> 16;
			x++;
		}
		pDstImage += dstImageStrideInBytes;
	}
	return AGO_SUCCESS;
}


// upsample 2x2 (used for 4:2:0 to 4:4:4 conversion)
int HafCpu_ScaleUp2x2_U8_U8
(
vx_uint32     dstWidth,
vx_uint32     dstHeight,
vx_uint8    * pDstImage,
vx_uint32     dstImageStrideInBytes,
vx_uint8    * pSrcImage,
vx_uint32     srcImageStrideInBytes
)
{
#if USE_AVX
	if ((dstWidth & 31) == 0)
	{
		const __m256i duplicateBytes = _mm256_set1_epi16(0x0101);
		for (vx_uint32 y = 0; y < dstHeight; y += 2)
		{
			vx_uint8 *src = pSrcImage;
			vx_uint8 *dst = pDstImage;
			vx_uint8 *dstNext = pDstImage + dstImageStrideInBytes;
			for (vx_uint32 x = 0; x < dstWidth; x += 32, src += 16)
			{
				__m128i pixels = _mm_loadu_si128((__m128i *)src);
				__m256i expanded = _mm256_mullo_epi16(_mm256_cvtepu8_epi16(pixels), duplicateBytes);
				_mm256_storeu_si256((__m256i *)(dst + x), expanded);
				_mm256_storeu_si256((__m256i *)(dstNext + x), expanded);
			}
			pDstImage += (dstImageStrideInBytes * 2);
			pSrcImage += srcImageStrideInBytes;
		}
		return AGO_SUCCESS;
	}
#endif

	__m128i pixels1, pixels2;

	unsigned char *pchDst = (unsigned char*)pDstImage;
	unsigned char *pchDstlast = (unsigned char*)pDstImage + dstHeight*dstImageStrideInBytes;
	while (pchDst < pchDstlast)
	{
		__m128i * src = (__m128i*)pSrcImage;
		__m128i * dst = (__m128i*)pchDst;
		__m128i * dstNext = (__m128i*)(pchDst + dstImageStrideInBytes);
		__m128i * dstlast = dst + (dstWidth >> 4);

		bool fallbackToC = false;

		// Fallback to C if image width is not divisible by 16.
		// Or if image width is smaller then 16px.
		if ((dstWidth & 15) > 0)
			fallbackToC = true;

		// Fallback to C if image width requires odd number of vectors to process it.
		// Do not process the last, odd, vector with MSA.
		if (((dstWidth >> 4) % 2) == 1)
		{
			dstlast--;
			fallbackToC = true;
		}

		while (dst < dstlast)
		{
			pixels1 = _mm_loadu_si128(src++);		// src (0-15)
			pixels2 = _mm_unpacklo_epi8(pixels1, pixels1);		// dst (0-15)
			pixels1 = _mm_unpackhi_epi8(pixels1, pixels1);		// dst (16-31)
			_mm_store_si128(dst++, pixels2);
			_mm_store_si128(dst++, pixels1);
			_mm_store_si128(dstNext++, pixels2);
			_mm_store_si128(dstNext++, pixels1);
		}

		if (fallbackToC)
		{
			unsigned char *src = (unsigned char *) pSrcImage;
			unsigned char *dst = (unsigned char *) pchDst;
			unsigned char *dstNext = (unsigned char *) (pchDst + dstImageStrideInBytes);
			unsigned char *dstLast = dst + dstWidth - 1;

			while (dst < dstLast)
			{
				*dst++ = *src;
				*dst++ = *src;
				*dstNext++ = *src;
				*dstNext++ = *src++;
			}
		}

		pchDst += (dstImageStrideInBytes * 2);
		pSrcImage += srcImageStrideInBytes;
	}

	return AGO_SUCCESS;
}

// Map an AREA output coordinate to the first source coordinate it covers.
//
// The general path below builds its Xmap/Ymap by *rounding*
// ((pos + FP_ROUND) >> FP_BITS), which turns the -0.5 offset the AREA scale
// matrix carries (agoKernel_ScaleImage_U8_U8_Area) back into pos * scale. The
// 1:1 and 2:1 fast paths used a plain (int) cast instead, which truncates
// toward zero: (int)(-0.5f + 2) is 1, not 2, so every output row but the first
// was built from the source rows one above the correct pair.
static inline int agoAreaFirstSrcCoord(float offset, int pos)
{
	return (int)floorf(offset + (float)pos + 0.5f);
}

int HafCpu_ScaleImage_U8_U8_Area
(
vx_uint32            dstWidth,
vx_uint32            dstHeight,
vx_uint8           * pDstImage,
vx_uint32            dstImageStrideInBytes,
vx_uint32            srcWidth,
vx_uint32            srcHeight,
vx_uint8           * pSrcImage,
vx_uint32            srcImageStrideInBytes,
ago_scale_matrix_t * matrix
)
{
	if (matrix->xscale == 1.0f && matrix->yscale == 1.0f)
	{
		vx_uint8 *pSrcB = pSrcImage + (dstHeight - 1)*srcImageStrideInBytes;
		// no scaling. Just do a copy from src to dst
		for (unsigned int y = 0; y < dstHeight; y++)
		{
			vx_uint8 *pSrc = pSrcImage + agoAreaFirstSrcCoord(matrix->yoffset, y)*srcImageStrideInBytes + agoAreaFirstSrcCoord(matrix->xoffset, 0);
			// clamp to boundary
			if (pSrc < pSrcImage) pSrc = pSrcImage;
			if (pSrc > pSrcB) pSrc = pSrcB;
			memcpy(pDstImage, pSrc, dstWidth);
			pDstImage += dstImageStrideInBytes;
		}
	} 
	else if (matrix->xscale == 2.0f && matrix->yscale == 2.0f)
	{
		// 2x2 box-average down-scale (ScaleImage Area, half). For each dst pixel
		// out = (a + b + c + d + 2) >> 2 over the source 2x2 block. The even/odd
		// byte split (mask low byte + shift high byte) sums the two horizontal
		// neighbours per 16-bit lane; the two rows are then added. AVX2 handles
		// 16 dst pixels per step, SSE the next 8, scalar the final tail (the old
		// SSE-only loop silently dropped any trailing pixels when dstWidth was
		// not a multiple of 8).
		__m128i zero = _mm_setzero_si128();
		__m128i delta2 = _mm_set1_epi16(2);
		__m128i masklow = _mm_set1_epi16(0x00ff);
#if USE_AVX
		__m256i delta2_256 = _mm256_set1_epi16(2);
		__m256i masklow_256 = _mm256_set1_epi16(0x00ff);
#endif
		vx_uint8 *pSrcB = pSrcImage + (srcHeight - 2)*srcImageStrideInBytes;
		// 2x2 image scaling
		for (unsigned int y = 0; y < dstHeight; y++)
		{
			vx_uint8 *S0 = pSrcImage + agoAreaFirstSrcCoord(matrix->yoffset, y*2)*srcImageStrideInBytes + agoAreaFirstSrcCoord(matrix->xoffset, 0);
			if (S0 < pSrcImage) S0 = pSrcImage;
			if (S0 > pSrcB) S0 = pSrcB;
			vx_uint8 *S1 = S0 + srcImageStrideInBytes;
			vx_uint8 *D = pDstImage;
			unsigned int dx = 0;
#if USE_AVX
			for (; dx + 16 <= dstWidth; dx += 16, S0 += 32, S1 += 32, D += 16)
			{
				__m256i r0 = _mm256_loadu_si256((const __m256i*)S0);
				__m256i r1 = _mm256_loadu_si256((const __m256i*)S1);
				__m256i a0 = _mm256_add_epi16(_mm256_srli_epi16(r0, 8), _mm256_and_si256(r0, masklow_256));
				__m256i a1 = _mm256_add_epi16(_mm256_srli_epi16(r1, 8), _mm256_and_si256(r1, masklow_256));
				__m256i ss = _mm256_add_epi16(_mm256_add_epi16(a0, a1), delta2_256);
				ss = _mm256_srli_epi16(ss, 2);
				__m256i packed = _mm256_packus_epi16(ss, ss);				// per-lane: low 8 bytes valid
				__m128i lo = _mm256_castsi256_si128(packed);				// dst pixels 0..7
				__m128i hi = _mm256_extracti128_si256(packed, 1);			// dst pixels 8..15
				_mm_storeu_si128((__m128i*)D, _mm_unpacklo_epi64(lo, hi));
			}
#endif
			for (; dx + 8 <= dstWidth; dx += 8, S0 += 16, S1 += 16, D += 8)
			{
				__m128i r0 = _mm_loadu_si128((const __m128i*)S0);
				__m128i r1 = _mm_loadu_si128((const __m128i*)S1);

				__m128i s0 = _mm_add_epi16(_mm_srli_epi16(r0, 8), _mm_and_si128(r0, masklow));
				__m128i s1 = _mm_add_epi16(_mm_srli_epi16(r1, 8), _mm_and_si128(r1, masklow));
				s0 = _mm_add_epi16(_mm_add_epi16(s0, s1), delta2);
				s0 = _mm_packus_epi16(_mm_srli_epi16(s0, 2), zero);

				_mm_storel_epi64((__m128i*)D, s0);
			}
			for (; dx < dstWidth; dx++, S0 += 2, S1 += 2, D++)
			{
				int sum = (int)S0[0] + (int)S0[1] + (int)S1[0] + (int)S1[1] + 2;
				*D = (vx_uint8)(sum >> 2);
			}
			pDstImage += dstImageStrideInBytes;
		}
	}
	else if ((srcWidth % dstWidth) != 0 || (srcHeight % dstHeight) != 0)
	{
		// Non-integer ratio: destination pixel (x, y) covers the source box
		// [x * SX, (x + 1) * SX) x [y * SY, (y + 1) * SY) and every source pixel is
		// weighted by its overlap with that box (the same model as the HIP kernel).
		// Vertical pass into a float row of column sums, then a horizontal pass.
		double SX = (double)srcWidth / (double)dstWidth;
		double SY = (double)srcHeight / (double)dstHeight;
		float inv = (float)(1.0 / (SX * SY));
		std::vector<int> ix0(dstWidth), nx(dstWidth);
		std::vector<float> wxFirst(dstWidth), wxLast(dstWidth);
		for (unsigned int x = 0; x < dstWidth; x++)
		{
			double x0 = x * SX, x1 = std::min((x + 1) * SX, (double)srcWidth);
			int i0 = (int)x0, i1 = std::min((int)ceil(x1), (int)srcWidth);
			ix0[x] = i0;
			nx[x] = i1 - i0;
			wxFirst[x] = (float)(std::min(x1, (double)(i0 + 1)) - x0);
			wxLast[x] = (float)(x1 - (double)(i1 - 1));
		}
		std::vector<float> col(srcWidth);
		for (unsigned int y = 0; y < dstHeight; y++)
		{
			double y0 = y * SY, y1 = std::min((y + 1) * SY, (double)srcHeight);
			int iy0 = (int)y0, iy1 = std::min((int)ceil(y1), (int)srcHeight);
			float wyFirst = (float)(std::min(y1, (double)(iy0 + 1)) - y0);
			float wyLast = (float)(y1 - (double)(iy1 - 1));
			for (unsigned int x = 0; x < srcWidth; x++) col[x] = 0.0f;
			for (int sy = iy0; sy < iy1; sy++)
			{
				float wy = (sy == iy0) ? wyFirst : ((sy == iy1 - 1) ? wyLast : 1.0f);
				const vx_uint8 *S = pSrcImage + (size_t)sy * srcImageStrideInBytes;
				for (unsigned int x = 0; x < srcWidth; x++) col[x] += wy * (float)S[x];
			}
			for (unsigned int x = 0; x < dstWidth; x++)
			{
				const float *c = &col[ix0[x]];
				float sum = c[0] * wxFirst[x];
				if (nx[x] > 1)
				{
					for (int i = 1; i < nx[x] - 1; i++) sum += c[i];
					sum += c[nx[x] - 1] * wxLast[x];
				}
				int v = (int)(sum * inv + 0.5f);
				pDstImage[x] = (vx_uint8)(v > 255 ? 255 : v);
			}
			pDstImage += dstImageStrideInBytes;
		}
	}
	else
	{
		int xinc, yinc, xoffs, yoffs, xpos, ypos, x, y;
		// Intermideate buffers to store results between horizontally filtered rows
		int alignWidth = (dstWidth + 15) & ~15;
		vx_uint16 *Xmap = (unsigned short *)((vx_uint8*)matrix + sizeof(ago_scale_matrix_t));
		vx_uint16 *Ymap = Xmap + alignWidth+8;
		__m128i z = _mm_setzero_si128();
		// do generic area scaling
		yinc = (int)(FP_MUL * matrix->yscale);		// to convert to fixed point
		xinc = (int)(FP_MUL * matrix->xscale);
		yoffs = (int)(FP_MUL * matrix->yoffset);		// to convert to fixed point
		xoffs = (int)(FP_MUL * matrix->xoffset);
		int xscale = (int)(matrix->xscale + 0.5);
		int yscale = (int)(matrix->yscale + 0.5);
		float inv_scale = 1.0f / (xscale*yscale);
		int area_div = (int)(FP_MUL * inv_scale);
		// the last row starts a stride, not a width, from the row before it: rows are
		// padded to a multiple of 16 bytes, so using srcWidth here made the bottom
		// clamp point into an earlier row
		vx_uint8 *src_b = pSrcImage + (size_t)srcImageStrideInBytes*(srcHeight - 1);
		//int area_sz = (area + (1 << (FP_BITS - 1))) >> FP_BITS;
		// generate xmap;
		for (x = 0, xpos = xoffs; x <= (int)dstWidth; x++, xpos += xinc)
		{
			int xmap;
			xmap = ((xpos + FP_ROUND) >> FP_BITS);
			if (xmap >(int)(srcWidth - 1)){
				xmap = (srcWidth - 1);
			}
			if (xmap < 0) xmap = 0;
			Xmap[x] = (unsigned short)xmap;
		}
		for (y = 0, ypos = yoffs; y < (int)dstHeight; y++, ypos += yinc)
		{
			int ymap;
			ymap = ((ypos + FP_ROUND )>> FP_BITS);
			if (ymap >(int)(srcHeight - 1)){
				ymap = srcHeight - 1;
			}
			if (ymap < 0) ymap = 0;
			// compute vertical sum and store in intermediate buffer
			vx_uint8 *S0 = pSrcImage + (int)ymap*srcImageStrideInBytes;
			vx_uint8 *D = pDstImage;
			int xLast = (int)Xmap[dstWidth];	// last source column the horizontal pass can read
			for (x = Xmap[0]; x <= (xLast - 7); x += 8)
			{
				__m128i r0 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(S0 + x)), z);
				vx_uint8 *S1 = S0 + srcImageStrideInBytes;
				for (int i = 1; i < yscale; i++){
					if (S1 > src_b)S1 = src_b;
					__m128i r1 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(S1 + x)), z);
					r0 = _mm_add_epi16(r0, r1);
					S1 += srcImageStrideInBytes;
				}
				_mm_store_si128((__m128i*)&Ymap[x], r0);
			}
			// The loop above walks 8 source columns at a time and had no tail, so when the
			// source width was not a multiple of 8 the last source columns were never
			// summed and the last output column added Ymap entries left from an earlier row.
			for (; x <= xLast; x++)
			{
				vx_uint8 *S1 = S0 + srcImageStrideInBytes;
				int sum = S0[x];
				for (int i = 1; i < yscale; i++){
					if (S1 > src_b)S1 = src_b;
					sum += S1[x];
					S1 += srcImageStrideInBytes;
				}
				Ymap[x] = (vx_uint16)sum;
			}
			// do horizontal scaling on intermediate buffer
			for (x = 0; x < (int)dstWidth; x++)
			{
				int x0 = Xmap[x];
				int x1 = x0 + xscale;
				int sum = Ymap[x0];
				while(++x0<x1) {
					sum += Ymap[x0];
				};
				// divide sum by area and copy to dest
				*D++ = (vx_uint8)(((sum*area_div) + (1 << 15)) >> FP_BITS);

			}
			pDstImage += dstImageStrideInBytes;
		}
	}
	return AGO_SUCCESS;
}

int HafCpu_ScaleImage_U8_U8_Area_Constant
(
vx_uint32            dstWidth,
vx_uint32            dstHeight,
vx_uint8           * pDstImage,
vx_uint32            dstImageStrideInBytes,
vx_uint32            srcWidth,
vx_uint32            srcHeight,
vx_uint8           * pSrcImage,
vx_uint32            srcImageStrideInBytes,
ago_scale_matrix_t * matrix,
vx_uint8             border
)
{
	if (matrix->xscale == 1.0f && matrix->yscale == 1.0f)
	{
		vx_uint8 *pSrcB = pSrcImage + (dstHeight - 1)*srcImageStrideInBytes;
		// no scaling. Just do a copy from src to dst
		for (unsigned int y = 0; y < dstHeight; y++)
		{
			vx_uint8 *pSrc = pSrcImage + agoAreaFirstSrcCoord(matrix->yoffset, y)*srcImageStrideInBytes + agoAreaFirstSrcCoord(matrix->xoffset, 0);
			// clamp to boundary
			if ((pSrc < pSrcImage) || (pSrc > pSrcB)){
				memset(pDstImage, border, dstWidth) ;
			}
			else
				memcpy(pDstImage, pSrc, dstWidth);
			pDstImage += dstImageStrideInBytes;
		}
	}
	else if (matrix->xscale == 2.0f && matrix->yscale == 2.0f)
	{
		__m128i zero = _mm_setzero_si128();
		__m128i delta2 = _mm_set1_epi16(2);
		__m128i masklow = _mm_set1_epi16(0x00ff);
		__m128i bound = _mm_set1_epi16(border);
		vx_uint8 *pSrcB = pSrcImage + (srcHeight - 2)*srcImageStrideInBytes;
		// 2x2 image scaling
		for (unsigned int y = 0; y < dstHeight; y++)
		{
			vx_uint8 *S0 = pSrcImage + agoAreaFirstSrcCoord(matrix->yoffset, y*2)*srcImageStrideInBytes + agoAreaFirstSrcCoord(matrix->xoffset, 0);
			if (S0 < pSrcImage) S0 = pSrcImage;
			if (S0 > pSrcB) S0 = pSrcB;
			vx_uint8 *S1 = S0 + srcImageStrideInBytes;
			vx_uint8 *D = pDstImage;
			for (unsigned int dx = 0; dx <= dstWidth - 8; dx += 8, S0 += 16, S1 += 16, D += 8)
			{
				__m128i r0 = _mm_loadu_si128((const __m128i*)S0);
				__m128i r1 = _mm_loadu_si128((const __m128i*)S1);

				__m128i s0 = _mm_add_epi16(_mm_srli_epi16(r0, 8), _mm_and_si128(r0, masklow));
				__m128i s1 = _mm_add_epi16(_mm_srli_epi16(r1, 8), _mm_and_si128(r1, masklow));
				s0 = _mm_add_epi16(_mm_add_epi16(s0, s1), delta2);
				s0 = _mm_packus_epi16(_mm_srli_epi16(s0, 2), zero);

				_mm_storel_epi64((__m128i*)D, s0);
			}
			pDstImage += dstImageStrideInBytes;
		}
	}
	else
	{
		int xinc, yinc, xoffs, yoffs, xpos, ypos, x, y;
		vx_uint16 *Xmap = (unsigned short *)((vx_uint8*)matrix + sizeof(ago_scale_matrix_t));
		vx_uint16 *Ymap = Xmap + dstWidth;
		__m128i z = _mm_setzero_si128();
		// do generic area scaling
		yinc = (int)(FP_MUL * matrix->yscale);		// to convert to fixed point
		xinc = (int)(FP_MUL * matrix->xscale);
		yoffs = (int)(FP_MUL * matrix->yoffset);		// to convert to fixed point
		xoffs = (int)(FP_MUL * matrix->xoffset);
		int xscale = (int)(matrix->xscale + 0.5);
		int yscale = (int)(matrix->yscale + 0.5);
		float inv_scale = 1.0f / (xscale*yscale);
		int area_div = (int)(FP_MUL * inv_scale);
		// the last row starts a stride, not a width, from the row before it: rows are
		// padded to a multiple of 16 bytes, so using srcWidth here made the bottom
		// clamp point into an earlier row
		vx_uint8 *src_b = pSrcImage + (size_t)srcImageStrideInBytes*(srcHeight - 1);
		// generate xmap;
		for (x = 0, xpos = xoffs; x <= (int)dstWidth; x++, xpos += xinc)
		{
			int xmap;
			xmap = ((xpos + FP_ROUND) >> FP_BITS);
			if (xmap >(int)(srcWidth - 1)){
				xmap = (srcWidth - 1);
			}
			if (xmap < 0) xmap = 0;
			Xmap[x] = (unsigned short)xmap;
		}
		for (y = 0, ypos = yoffs; y < (int)dstHeight; y++, ypos += yinc)
		{
			int ymap;
			ymap = ((ypos + FP_ROUND) >> FP_BITS);
			if (ymap >(int)(srcHeight - 1)){
				ymap = srcHeight - 1;
			}
			if (ymap < 0) ymap = 0;
			// compute vertical sum and store in intermediate buffer
			vx_uint8 *S0 = pSrcImage + (int)ymap*srcImageStrideInBytes;
			vx_uint8 *D = pDstImage;
			int xLast = (int)Xmap[dstWidth];	// last source column the horizontal pass can read
			for (x = Xmap[0]; x <= (xLast - 7); x += 8)
			{
				__m128i r0 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(S0 + x)), z);
				vx_uint8 *S1 = S0 + srcImageStrideInBytes;
				for (int i = 1; i < yscale; i++){
					if (S1 > src_b)S1 = src_b;
					__m128i r1 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(S1 + x)), z);
					r0 = _mm_add_epi16(r0, r1);
					S1 += srcImageStrideInBytes;
				}
				_mm_store_si128((__m128i*)&Ymap[x], r0);
			}
			// The loop above walks 8 source columns at a time and had no tail, so when the
			// source width was not a multiple of 8 the last source columns were never
			// summed and the last output column added Ymap entries left from an earlier row.
			for (; x <= xLast; x++)
			{
				vx_uint8 *S1 = S0 + srcImageStrideInBytes;
				int sum = S0[x];
				for (int i = 1; i < yscale; i++){
					if (S1 > src_b)S1 = src_b;
					sum += S1[x];
					S1 += srcImageStrideInBytes;
				}
				Ymap[x] = (vx_uint16)sum;
			}
			// do horizontal scaling on intermediate buffer
			for (x = 0; x < (int)dstWidth; x++)
			{
				int x0 = Xmap[x];
				int x1 = x0 + xscale;
				int sum = Ymap[x0];
				while (++x0<x1) {
					sum += Ymap[x0];
				};
				// divide sum by area and copy to dest
				*D++ = (vx_uint8)(((sum*area_div) + (1 << 15)) >> FP_BITS);

			}
			pDstImage += dstImageStrideInBytes;
		}
	}
	return AGO_SUCCESS;
}

int HafCpu_ScaleImage_U8_U8_Area_Replicate
(
vx_uint32            dstWidth,
vx_uint32            dstHeight,
vx_uint8           * pDstImage,
vx_uint32            dstImageStrideInBytes,
vx_uint32            srcWidth,
vx_uint32            srcHeight,
vx_uint8           * pSrcImage,
vx_uint32            srcImageStrideInBytes,
ago_scale_matrix_t * matrix
)
{
	return HafCpu_ScaleImage_U8_U8_Area(dstWidth, dstHeight, pDstImage, dstImageStrideInBytes, srcWidth, srcHeight, pSrcImage, srcImageStrideInBytes, matrix);
}

/*
Performs a Gaussian blur(3x3) and half scales it
gaussian filter
Kernel			1   2   1 			1		1   2   1
				2   4   2 			2					>>4
				1   2   1     =		1									
*/

int HafCpu_ScaleGaussianHalf_U8_U8_3x3
(
	vx_uint32     dstWidth,
	vx_uint32     dstHeight,
	vx_uint8    * pDstImage,
	vx_uint32     dstImageStrideInBytes,
	vx_uint8    * pSrcImage,
	vx_uint32     srcImageStrideInBytes,
	vx_uint8    * pLocalData
)
{
	unsigned int x, y;
	//	float scale = (float)128 / 180.f;

	pSrcImage += srcImageStrideInBytes;
	__m128i z = _mm_setzero_si128(), mask = _mm_set1_epi32((int)0x0000FFFF);
	vx_uint16 *r0 = (vx_uint16*)(pLocalData + 16);
	unsigned int W = 2 * dstWidth;

	for (y = 0; y < dstHeight; y++)
	{
		const vx_uint8* srow0 = pSrcImage - srcImageStrideInBytes;
		const vx_uint8* srow1 = pSrcImage;
		const vx_uint8* srow2 = pSrcImage + srcImageStrideInBytes;
		vx_uint8* pDst = (vx_uint8*)pDstImage;

		// do vertical convolution
		x = 0;
		for (; x < W; x += 8)
		{
			__m128i s0 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(srow0 + x)), z);
			__m128i s1 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(srow1 + x)), z);
			__m128i s2 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(srow2 + x)), z);
			__m128i t0 = _mm_add_epi16(_mm_add_epi16(s0, s2), _mm_slli_epi16(s1, 1));
			_mm_store_si128((__m128i*)(r0 + x), t0);
		}

		// do horizontal convolution, interleave the results and store them to dst
		x = 0;
		for (; x < W; x += 16, pDst+=8)
		{
			__m128i s0 = _mm_loadu_si128((const __m128i*)(r0 + x - 1));
			__m128i s1 = _mm_loadu_si128((const __m128i*)(r0 + x));
			__m128i s2 = _mm_loadu_si128((const __m128i*)(r0 + x + 1));

			__m128i t0 = _mm_add_epi16(_mm_add_epi16(s0, s2), _mm_slli_epi16(s1, 1));
			s0 = _mm_loadu_si128((const __m128i*)(r0 + x + 7));
			s1 = _mm_loadu_si128((const __m128i*)(r0 + x + 8));
			s2 = _mm_loadu_si128((const __m128i*)(r0 + x + 9));
			s0 = _mm_add_epi16(_mm_add_epi16(s0, s2), _mm_slli_epi16(s1, 1));

			t0 = _mm_packus_epi32(_mm_and_si128(t0, mask), _mm_and_si128(s0, mask));
			t0 = _mm_srli_epi16(t0, 4);
			t0 = _mm_packus_epi16(t0, t0);
			_mm_storel_epi64((__m128i*)pDst, t0);
		}
		pSrcImage += (srcImageStrideInBytes + srcImageStrideInBytes);	// do alternate rows for /2 scaling
		pDstImage += dstImageStrideInBytes;
	}
	return AGO_SUCCESS;
}
