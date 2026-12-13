// ASTC textures of the OpenGL ES 3.2 renderer (gfx_opengl.cpp), Android only (PD_ASTC): every texture fast3d imports
// (gfx_pc.cpp: the N64 formats converted to RGBA) goes up as ASTC LDR, compressed by the app's astc-encoder
// (astcencsources/AstcTextures), with the mipmaps glGenerateMipmap would have made (a box filter), kept in a RAM cache and
// on disk (gfx_astc_cache.h). Opaque textures take the launcher's block size, those with transparency 4x4 with their
// alpha checked (level 0 at most 16 of 255 off, the mip levels' soft alpha 32, and a fully transparent texel decodes
// below 8 on every level: the shaders discard below 8 / 256 and dither alpha by noise, so a transparent texel must stay out; else
// they stay RGBA, recorded so). The framebuffers stay as they are.
//
// The cache's folder comes from SDL3 (SDL_GetAndroidCachePath, from the libSDL3.so sdl2-compat loaded), the switch from
// the launcher (setTextureCacheState, JNA), the block size and quality from the environment (AstcTextures.h).
#pragma once

#include <stdint.h>

#ifdef PD_ASTC

// After the context and glad (gfx_opengl_init): ASTC on when the driver decodes it
void gfx_astc_init(void);

// The bound texture's levels as ASTC: level 0 at 'rgba' (width x height RGBA), with mipmaps every level below it. False:
// upload RGBA as before (ASTC off, the alpha did not survive, the driver refused it).
bool gfx_astc_upload(const uint8_t *rgba, uint32_t width, uint32_t height, bool mipmaps);

#else

inline void gfx_astc_init(void) {
}
inline bool gfx_astc_upload(const uint8_t *, uint32_t, uint32_t, bool) {
    return false;
}

#endif
