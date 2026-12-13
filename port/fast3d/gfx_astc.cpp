// ASTC textures of the OpenGL ES 3.2 renderer (gfx_astc.h). Runs on the render thread, which has the context; the
// encoder's worker threads and the cache's writer thread have their own locks.
#ifdef PD_ASTC

#include "gfx_astc.h"

#include <dlfcn.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "glad/glad.h"
#include "system.h"

#include "AstcTextures.h"
#include "gfx_astc_cache.h"

namespace {

// Bump when what an upload makes of the same texels changes in a way the encoder's revision does not tell: the
// footprints, the alpha check, the mipmaps. Part of every texture's hash.
const uint32_t PD_ASTC_VERSION = 1;

// The largest alpha error a texture with transparency may come out with (of 255): level 0, and the mip levels (box
// filtered, their alpha soft at every edge). Whatever they allow, a fully transparent texel decodes below ALPHA_FLOOR:
// the shaders discard below 8 / 256 (opt_alpha_threshold) and draw by noise as many fragments as alpha says
// (opt_noise), so a transparent texel must stay out.
const int MAX_ALPHA_ERROR = 16;
const int MIP_ALPHA_ERROR = 32;
const int ALPHA_FLOOR = 8;

// The disk cache's limit: the game's textures are small (N64 texture memory), a few tens of MB per block size
const uint64_t DISK_CACHE_BYTES = 256ULL * 1024 * 1024;

const int MAX_LEVELS = 16;

bool s_active = false;

// The launcher's setTextureCacheState (JNA, before the start): the cache is started at its first use, in SDL3's cache
// folder
std::atomic<bool> s_cacheEnabled{false};

// A texture whose alpha did not survive is recorded in the disk cache too, as a 1 byte entry of format 0 under its hash
// mixed with this (an entry of its own: TryGetCached removes an entry of another format), so that no later start
// compresses it again
const uint64_t KEPT_KEY = 0x9e3779b97f4a7c15ULL;
const uint8_t KEPT_MARK = 1;

// the hashes of the textures whose alpha did not survive in this run: not compressed again
std::unordered_set<uint64_t> s_keptUncompressed;

// the render thread's buffers
std::vector<uint8_t> s_astc;
std::vector<uint8_t> s_levels[2];

unsigned s_fromCache = 0, s_compressed = 0, s_uncompressed = 0;

// The app's cache folder from SDL3: sdl2-compat runs on the libSDL3.so it loaded (RTLD_LOCAL), whose functions are not
// SDL2's
std::string SdlCachePath() {
    void *sdl3 = dlopen("libSDL3.so", RTLD_NOW | RTLD_NOLOAD);
    if (sdl3 == nullptr) {
        return std::string();
    }
    typedef const char *(*GetAndroidCachePath)(void);
    GetAndroidCachePath getCachePath = (GetAndroidCachePath)dlsym(sdl3, "SDL_GetAndroidCachePath");
    const char *path = getCachePath != nullptr ? getCachePath() : nullptr;
    std::string result = path != nullptr ? path : "";
    dlclose(sdl3);  // (NOLOAD took a reference of its own)
    return result;
}

bool CacheOn() {
    if (!s_cacheEnabled.load(std::memory_order_acquire)) {
        return false;
    }
    static std::once_flag started;
    std::call_once(started, []() {
        const std::string root = SdlCachePath();
        if (root.empty()) {
            sysLogPrintf(LOG_WARNING, "ASTC texture cache: off, no cache folder from SDL3 (SDL_GetAndroidCachePath)");
            return;
        }
        const std::string dir = root + "/perfect_dark_astc_texture_cache";
        AstcTextureCache::Instance().Init(dir.c_str(), DISK_CACHE_BYTES);
    });
    return AstcTextureCache::Instance().Initialized();
}

uint64_t FnvMix(uint64_t hash, const void *data, size_t size) {
    const uint8_t *bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; i++) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

}  // namespace

extern "C" {

// JNA (the launcher, before the start): the ASTC texture cache on or off ('boolean' arrives as a 32 bit int)
__attribute__((used)) __attribute__((visibility("default")))
void setTextureCacheState(const int enableTextureCache) {
    s_cacheEnabled.store(enableTextureCache != 0, std::memory_order_release);
}

}  // extern "C"

void gfx_astc_init(void) {
    const char *version = (const char *)glGetString(GL_VERSION);
    const char *extensions = (const char *)glGetString(GL_EXTENSIONS);
    int major = 0, minor = 0;
    const bool parsed = version != nullptr && sscanf(version, "OpenGL ES %d.%d", &major, &minor) == 2;
    s_active = parsed && astctex::ContextDecodesASTC(major, minor, true, extensions) &&
               glad_glCompressedTexImage2D != nullptr;
    while (glGetError() != GL_NO_ERROR) {
    }
    sysLogPrintf(LOG_NOTE, "ASTC textures: %s (%s)", s_active ? "on" : "off, the textures go up as RGBA",
                 version != nullptr ? version : "no version string");
    if (s_active) {
        sysLogPrintf(LOG_NOTE, "%s; textures with transparency 4x4, alpha error at most %d (mip levels %d), alpha 0 "
                     "decodes below %d", astctex::Describe(), MAX_ALPHA_ERROR, MIP_ALPHA_ERROR, ALPHA_FLOOR);
    }
}

bool gfx_astc_upload(const uint8_t *rgba, uint32_t width, uint32_t height, bool mipmaps) {
    if (!s_active || rgba == nullptr || width == 0 || height == 0 || width > 16384 || height > 16384) {
        return false;
    }
    const int w0 = (int)width, h0 = (int)height;
    const size_t texels = (size_t)width * height;
    bool transparent = false;
    for (size_t i = 0; i < texels && !transparent; i++) {
        transparent = rgba[i * 4 + 3] != 255;
    }
    // one footprint for every level (GL takes one format for the texture)
    const astctex::Footprint footprint = transparent ? astctex::DetailFootprint() : astctex::WorldFootprint();
    const uint32_t glFormat = astctex::GLFormat(footprint, false);
    int levels = mipmaps ? astctex::FullMipLevels(w0, h0) : 1;
    if (levels > MAX_LEVELS) {
        levels = MAX_LEVELS;
    }
    int levelWidth[MAX_LEVELS], levelHeight[MAX_LEVELS];
    size_t levelSize[MAX_LEVELS];
    size_t total = 0;
    for (int i = 0; i < levels; i++) {
        levelWidth[i] = i == 0 ? w0 : (levelWidth[i - 1] > 1 ? levelWidth[i - 1] / 2 : 1);
        levelHeight[i] = i == 0 ? h0 : (levelHeight[i - 1] > 1 ? levelHeight[i - 1] / 2 : 1);
        levelSize[i] = astctex::LevelSize(levelWidth[i], levelHeight[i], footprint);
        total += levelSize[i];
    }
    // (the levels follow from level 0: it is the texture)
    uint64_t hash = FnvMix(14695981039346656037ULL, rgba, texels * 4);
    const uint32_t parts[] = {PD_ASTC_VERSION, astctex::EncoderRevision(), glFormat, width, height, (uint32_t)levels};
    hash = FnvMix(hash, parts, sizeof(parts));
    if (s_keptUncompressed.count(hash) != 0) {
        return false;
    }

    const bool cached = CacheOn();
    bool have = false;
    if (cached) {
        AstcTextureCache &cache = AstcTextureCache::Instance();
        size_t got = 0;
        have = cache.TryGetFromRamCache(hash, s_astc, &got) && got == total;
        if (!have && cache.TryGetCached(hash, w0, h0, (int)glFormat, levels, s_astc, &got) && got == total) {
            cache.SaveToRamCache(hash, s_astc.data(), total, w0, h0, glFormat);
            have = true;
        }
        if (!have && cache.TryGetCached(hash ^ KEPT_KEY, w0, h0, 0, levels, s_astc, &got) && got == 1) {
            // (kept uncompressed by an earlier start)
            s_keptUncompressed.insert(hash);
            s_uncompressed++;
            return false;
        }
    }
    if (have) {
        s_fromCache++;
    } else {
        s_astc.resize(total);
        size_t offset = 0;
        const uint8_t *level = rgba;
        for (int i = 0; i < levels; i++) {
            if (i > 0) {
                // the next level as glGenerateMipmap makes it: a 2x2 box filter
                std::vector<uint8_t> &next = s_levels[i & 1];
                next.resize((size_t)levelWidth[i] * levelHeight[i] * 4);
                astctex::Downsample(level, levelWidth[i - 1], levelHeight[i - 1], 0, next.data());
                level = next.data();
            }
            bool ok;
            if (transparent) {
                ok = astctex::EncodeCheckedAlpha(level, levelWidth[i], levelHeight[i], 0, astctex::Order::RGBA, footprint,
                                                 i == 0 ? MAX_ALPHA_ERROR : MIP_ALPHA_ERROR, s_astc.data() + offset,
                                                 nullptr, nullptr, ALPHA_FLOOR);
            } else {
                ok = astctex::Encode(level, levelWidth[i], levelHeight[i], 0, astctex::Order::RGBA, footprint,
                                     astctex::Content::Color, true, s_astc.data() + offset);
            }
            if (!ok) {
                // its transparency would not survive (or an error): RGBA, and not tried again in this run nor
                // (recorded) in the next ones
                if (cached) {
                    AstcTextureCache::Instance().SaveToCacheAsync(hash ^ KEPT_KEY, w0, h0, 0, levels, &KEPT_MARK, 1);
                }
                s_keptUncompressed.insert(hash);
                s_uncompressed++;
                return false;
            }
            offset += levelSize[i];
        }
        s_compressed++;
        if (cached) {
            AstcTextureCache::Instance().SaveToRamCache(hash, s_astc.data(), total, w0, h0, glFormat);
            AstcTextureCache::Instance().SaveToCacheAsync(hash, w0, h0, (int)glFormat, levels, s_astc.data(), total);
        }
    }

    while (glGetError() != GL_NO_ERROR) {
    }
    size_t offset = 0;
    for (int i = 0; i < levels; i++) {
        glCompressedTexImage2D(GL_TEXTURE_2D, i, glFormat, levelWidth[i], levelHeight[i], 0, (GLsizei)levelSize[i],
                               s_astc.data() + offset);
        offset += levelSize[i];
    }
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        sysLogPrintf(LOG_WARNING, "ASTC textures: glCompressedTexImage2D of a %ux%u texture, format 0x%04X, failed (GL "
                     "error 0x%04X): the textures go up as RGBA from now on", width, height, glFormat, error);
        s_active = false;
        return false;
    }
    if (((s_fromCache + s_compressed) & 1023) == 0) {
        sysLogPrintf(LOG_NOTE, "ASTC textures: %u from the cache, %u compressed, %u kept uncompressed", s_fromCache,
                     s_compressed, s_uncompressed);
    }
    return true;
}

#endif  // PD_ASTC
