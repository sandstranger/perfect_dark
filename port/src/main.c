#include <stdlib.h>
#include <stdio.h>
#include <PR/ultratypes.h>
#include <PR/ultrasched.h>
#include <PR/os_message.h>

#include "lib/main.h"
#include "bss.h"
#include "data.h"

#include "video.h"
#include "audio.h"
#include "input.h"
#include "fs.h"
#include "romdata.h"
#include "config.h"
#include "mod.h"
#include "system.h"
#include "utils.h"
#if ANDROID
#include <unistd.h>
#include <string.h>
#include "SwappyController.h"
#endif

u32 g_OsMemSize = 0;
s32 g_OsMemSizeMb = 16;
u8 g_Is4Mb = 0;
s8 g_Resetting = false;
OSSched g_Sched;

OSMesgQueue g_MainMesgQueue;
OSMesg g_MainMesgBuf[32];

u8 *g_MempHeap = NULL;
u32 g_MempHeapSize = 0;

u32 g_VmNumTlbMisses = 0;
u32 g_VmNumPageMisses = 0;
u32 g_VmNumPageReplaces = 0;
u8 g_VmShowStats = 0;

s32 g_TickRateDiv = 1;
s32 g_TickExtraSleep = true;

s32 g_SkipIntro = false;

s32 g_FileAutoSelect = -1;

extern s32 g_StageNum;

#if ANDROID
// Given by the launcher through JNA, from its own thread, maybe while the game runs: a new string is published whole
// and read atomically. A replaced one is never freed - the game may still use it (it used to be freed under it).
static char *g_pathToHomeDirectory = nullptr;
static char *g_pathToSDLControllerDB = nullptr;
// In a menu or a cutscene (needToInvokeMouseButtonsEvents): worked out by the game thread every frame, see
// mainAndroidFrame - the launcher's thread read the menus and g_Vars while the game changed them.
static int g_androidMouseButtonsEvents = 0;

static void publishChars(char **target, const char *chars)
{
    char *copy = chars ? strdup(chars) : nullptr; // (strdup(NULL) is undefined)
    __atomic_exchange_n(target, copy, __ATOMIC_ACQ_REL); // (the old one is left to whoever may still hold it)
}

static const char *androidHomeDirectoryOrNull(void)
{
    const char *path = __atomic_load_n(&g_pathToHomeDirectory, __ATOMIC_ACQUIRE);
    return (path && *path) ? path : nullptr;
}

// The game's folder (data, saves) the launcher gave; none: the current one - the game then reports what it cannot find
// (a missing one was chdir(NULL), strlen(NULL) in fsInit).
const char *mainAndroidHomeDirectory(void)
{
    const char *path = androidHomeDirectoryOrNull();
    return path ? path : ".";
}

const char *mainAndroidControllerDBPath(void)
{
    return __atomic_load_n(&g_pathToSDLControllerDB, __ATOMIC_ACQUIRE);
}
#endif

s32 bootGetMemSize(void)
{
	return (s32)g_OsMemSize;
}

void *bootAllocateStack(s32 threadid, s32 size)
{
	static u8 bruh[0x1000];
	return bruh;
}

void bootCreateSched(void)
{
	osCreateMesgQueue(&g_MainMesgQueue, g_MainMesgBuf, ARRAYCOUNT(g_MainMesgBuf));
	if (osTvType == OS_TV_MPAL) {
		osCreateScheduler(&g_Sched, NULL, OS_VI_MPAL_LAN1, 1);
	} else {
		osCreateScheduler(&g_Sched, NULL, OS_VI_NTSC_LAN1, 1);
	}
}

static void gameInit(void)
{
	osMemSize = g_OsMemSizeMb * 1024 * 1024;

	for (s32 i = 0; i < MAX_PLAYERS; ++i) {
		struct extplayerconfig *cfg = g_PlayerExtCfg + i;
		cfg->fovzoommult = cfg->fovzoom ? cfg->fovy / 60.0f : 1.0f;
	}

	if (g_HudCenter == HUDCENTER_NORMAL) {
		g_HudAlignModeL = G_ASPECT_CENTER_EXT;
		g_HudAlignModeR = G_ASPECT_CENTER_EXT;
	} else if (g_HudCenter == HUDCENTER_WIDE) {
		g_HudAlignModeL = G_ASPECT_LEFT_EXT | G_ASPECT_WIDE_EXT;
		g_HudAlignModeR = G_ASPECT_RIGHT_EXT | G_ASPECT_WIDE_EXT;
	}
}

static void cleanup(void)
{
	sysLogPrintf(LOG_NOTE, "shutdown");
	inputSaveBinds();
	configSave(CONFIG_PATH);
	videoShutdown();
	crashShutdown();
	// TODO: actually shut down all subsystems
}

#ifdef ANDROID
int SDL_main(int argc, const char **argv)
#else
int main(int argc, const char **argv)
#endif
{
	sysInitArgs(argc, argv);

#ifndef ANDROID
	if (!sysArgCheck("--no-crash-handler")) {
		crashInit();
	}
#else
    // (the launcher may give it only once this thread runs: waits for it up to 5 seconds)
    for (s32 i = 0; i < 250 && !androidHomeDirectoryOrNull(); ++i) {
        sysSleep(200000); // (20 ms)
    }
    if (!androidHomeDirectoryOrNull()) {
        sysLogPrintf(LOG_ERROR, "no game folder from the launcher (setPathToHomeDirectory)");
    } else if (chdir(mainAndroidHomeDirectory()) != 0) {
        sysLogPrintf(LOG_ERROR, "cannot enter the game folder %s", mainAndroidHomeDirectory());
    }
#endif
	sysInit();
	fsInit();
	configInit();
	videoInit();
	inputInit();
	audioInit();
	romdataInit();

	g_ValidGbcRomFound = romdataCheckGbcRom();

	gameInit();

	if (fsGetModDir()) {
		modConfigLoad(MOD_CONFIG_FNAME);
	}

	atexit(cleanup);

	bootCreateSched();

	g_OsMemSize = osGetMemSize();

	g_MempHeapSize = g_OsMemSize;
	g_MempHeap = sysMemZeroAlloc(g_MempHeapSize);
	if (!g_MempHeap) {
		sysFatalError("Could not alloc %u bytes for memp heap.", g_MempHeapSize);
	}

	sysLogPrintf(LOG_NOTE, "memp heap at %p - %p", g_MempHeap, g_MempHeap + g_MempHeapSize);
	sysLogPrintf(LOG_NOTE, "rom  file at %p - %p", g_RomFile, g_RomFile + g_RomFileSize);

	g_SndDisabled = sysArgCheck("--no-sound");

	g_StageNum = sysArgGetInt("--boot-stage", STAGE_TITLE);

	if (g_StageNum == STAGE_TITLE && (sysArgCheck("--skip-intro") || g_SkipIntro)) {
		// shorthand for --boot-stage 0x26
		g_StageNum = STAGE_CITRAINING;
	} else if (g_StageNum < 0x01 || g_StageNum > 0x5d) {
		// stage num out of range
		g_StageNum = STAGE_TITLE;
	}

	if (g_StageNum != STAGE_TITLE) {
		sysLogPrintf(LOG_NOTE, "boot stage set to 0x%02x", g_StageNum);
	}

	g_FileAutoSelect = sysArgGetInt("--profile", -1);
	if (g_FileAutoSelect >= 0) {
		sysLogPrintf(LOG_NOTE, "player profile set to %d", g_FileAutoSelect);
	}

	mainProc();
#if ANDROID
    // (the launcher's paths are kept: a next start in this process may not give them again)
    DestroySwappy();
#endif
	return 0;
}

PD_CONSTRUCTOR static void gameConfigInit(void)
{
	configRegisterInt("Game.MemorySize", &g_OsMemSizeMb, 4, 2048);
	configRegisterInt("Game.CenterHUD", &g_HudCenter, 0, 2);
	configRegisterInt("Game.MenuMouseControl", &g_MenuMouseControl, 0, 1);
	configRegisterFloat("Game.ScreenShakeIntensity", &g_ViShakeIntensityMult, 0.f, 10.f);
	configRegisterInt("Game.TickRateDivisor", &g_TickRateDiv, 0, 10);
	configRegisterInt("Game.ExtraSleep", &g_TickExtraSleep, 0, 1);
	configRegisterInt("Game.SkipIntro", &g_SkipIntro, 0, 1);
	configRegisterInt("Game.DisableMpDeathMusic", &g_MusicDisableMpDeath, 0, 1);
	configRegisterInt("Game.GEMuzzleFlashes", &g_BgunGeMuzzleFlashes, 0, 1);
	configRegisterInt("Game.MaxExplosions", &g_MaxExplosions, 6, 96);
	for (s32 j = 0; j < MAX_PLAYERS; ++j) {
		const s32 i = j + 1;
		configRegisterFloat(strFmt("Game.Player%d.FovY", i), &g_PlayerExtCfg[j].fovy, 5.f, 175.f);
		configRegisterInt(strFmt("Game.Player%d.FovAffectsZoom", i), &g_PlayerExtCfg[j].fovzoom, 0, 1);
		configRegisterInt(strFmt("Game.Player%d.MouseAimMode", i), &g_PlayerExtCfg[j].mouseaimmode, 0, 1);
		configRegisterFloat(strFmt("Game.Player%d.MouseAimSpeedX", i), &g_PlayerExtCfg[j].mouseaimspeedx, 0.f, 10.f);
		configRegisterFloat(strFmt("Game.Player%d.MouseAimSpeedY", i), &g_PlayerExtCfg[j].mouseaimspeedy, 0.f, 10.f);
		configRegisterFloat(strFmt("Game.Player%d.RadialMenuSpeed", i), &g_PlayerExtCfg[j].radialmenuspeed, 0.f, 10.f);
		configRegisterFloat(strFmt("Game.Player%d.CrosshairSway", i), &g_PlayerExtCfg[j].crosshairsway, 0.f, 10.f);
		configRegisterFloat(strFmt("Game.Player%d.CrosshairEdgeBoundary", i), &g_PlayerExtCfg[j].crosshairedgeboundary, 0.0f, 1.0f);
		configRegisterInt(strFmt("Game.Player%d.CrouchMode", i), &g_PlayerExtCfg[j].crouchmode, 0, CROUCHMODE_TOGGLE_ANALOG);
		configRegisterInt(strFmt("Game.Player%d.ExtendedControls", i), &g_PlayerExtCfg[j].extcontrols, 0, 1);
		configRegisterUInt(strFmt("Game.Player%d.CrosshairColour", i), &g_PlayerExtCfg[j].crosshaircolour, 0, 0xFFFFFFFF);
		configRegisterUInt(strFmt("Game.Player%d.CrosshairSize", i), &g_PlayerExtCfg[j].crosshairsize, 0, 4);
		configRegisterInt(strFmt("Game.Player%d.CrosshairHealth", i), &g_PlayerExtCfg[j].crosshairhealth, 0, CROSSHAIR_HEALTH_ON_WHITE);
		configRegisterInt(strFmt("Game.Player%d.UseKeyReloads", i), &g_PlayerExtCfg[j].usereloads, 0, false);
	}
}

#ifdef ANDROID
__attribute__((used)) __attribute__((visibility("default")))
void onNativeResume() {
}
__attribute__((used)) __attribute__((visibility("default")))
void onNativePause() {
}
// The game thread, every frame (schedEndFrame): what needToInvokeMouseButtonsEvents answers the launcher's thread.
void mainAndroidFrame(void)
{
    const bool inMenu = g_MenuData.count > 0;
    const bool inCutScene = g_Vars.in_cutscene > 0;
    __atomic_store_n(&g_androidMouseButtonsEvents, (inMenu || inCutScene) ? 1 : 0, __ATOMIC_RELAXED);
}

// The JNA calls come from the launcher's thread. Their booleans are 32-bit ints.
__attribute__((used)) __attribute__((visibility("default")))
int needToInvokeMouseButtonsEvents(void){
    return __atomic_load_n(&g_androidMouseButtonsEvents, __ATOMIC_RELAXED);
}

__attribute__((used)) __attribute__((visibility("default")))
int needToShowScreenControls(void) {
    return !needToInvokeMouseButtonsEvents();
}

__attribute__((used)) __attribute__((visibility("default")))
int needToReInitGameControllers(void){
    return 0;
}
__attribute__((used)) __attribute__((visibility("default")))
void setPathToHomeDirectory (const char *pathToHomeDirectory) {
    publishChars(&g_pathToHomeDirectory, pathToHomeDirectory);
}

__attribute__((used)) __attribute__((visibility("default")))
void setPathToSDLControllerDB (const char *pathToSDLControllerDB){
    publishChars(&g_pathToSDLControllerDB, pathToSDLControllerDB);
}
__attribute__((used)) __attribute__((visibility("default")))
void setUseGLES2_0State(int useGLES2_0) {
}
#endif
