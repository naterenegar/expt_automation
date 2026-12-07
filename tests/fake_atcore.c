/* Minimal stand-in for Andor SDK3 atcore, for testing the ctypes driver on Linux.
 * Devices are listed in the env var FAKE_ATCORE_DEVICES, comma separated
 * (e.g. "SimCam,Mosaic3"); empty -> DeviceCount 0.
 * Build: gcc -shared -fPIC -o libfake_atcore.so fake_atcore.c
 */
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#define AT_SUCCESS 0
#define AT_ERR_NONINITIALISED 1
#define AT_ERR_NOTIMPLEMENTED 2
#define AT_ERR_NOTWRITABLE 5
#define AT_ERR_OUTOFRANGE 6
#define AT_ERR_INVALIDHANDLE 12
#define AT_HANDLE_SYSTEM 1
#define MAXDEV 8

static int initialised = 0;
static int ndev = 0;
static char types[MAXDEV][64];
static int open_h[MAXDEV];
static long long frames = 0, seq_events = 0, exposes = 0, frame_index = 0, last_bytes = 0;
static wchar_t opmode[64] = L"Live";

static void load_devices(void) {
    const char *env = getenv("FAKE_ATCORE_DEVICES");
    ndev = 0;
    if (!env || !*env) return;
    char buf[512];
    strncpy(buf, env, sizeof buf - 1);
    buf[sizeof buf - 1] = 0;
    for (char *tok = strtok(buf, ","); tok && ndev < MAXDEV; tok = strtok(NULL, ","))
        strncpy(types[ndev++], tok, 63);
}

static int dev_of(int h) { return (h >= 100 && h < 100 + ndev && open_h[h - 100]) ? h - 100 : -1; }

int AT_InitialiseLibrary(void) { initialised = 1; load_devices(); return AT_SUCCESS; }
int AT_FinaliseLibrary(void) { initialised = 0; return AT_SUCCESS; }

int AT_Open(int idx, int *h) {
    if (!initialised) return AT_ERR_NONINITIALISED;
    if (idx < 0 || idx >= ndev) return AT_ERR_OUTOFRANGE;   /* what the rig reported */
    open_h[idx] = 1;
    *h = 100 + idx;
    return AT_SUCCESS;
}
int AT_Close(int h) { int d = dev_of(h); if (d < 0) return AT_ERR_INVALIDHANDLE; open_h[d] = 0; return 0; }

int AT_GetInt(int h, const wchar_t *f, long long *v) {
    if (h == AT_HANDLE_SYSTEM && !wcscmp(f, L"DeviceCount")) { *v = ndev; return 0; }
    if (dev_of(h) < 0) return AT_ERR_INVALIDHANDLE;
    if (!wcscmp(f, L"SensorWidth")) { *v = 1280; return 0; }
    if (!wcscmp(f, L"SensorHeight")) { *v = 800; return 0; }
    if (!wcscmp(f, L"ImageSizeBytes")) { *v = 1280 * 800; return 0; }
    if (!wcscmp(f, L"FrameMemoryCount")) { *v = frames; return 0; }
    if (!wcscmp(f, L"FakeExposeCount")) { *v = exposes; return 0; }
    if (!wcscmp(f, L"FakeSequenceEvents")) { *v = seq_events; return 0; }
    return AT_ERR_NOTIMPLEMENTED;
}
int AT_SetInt(int h, const wchar_t *f, long long v) {
    if (dev_of(h) < 0) return AT_ERR_INVALIDHANDLE;
    if (!wcscmp(f, L"FrameIndex")) {
        if (!wcscmp(opmode, L"FrameMemory") && v >= frames) return AT_ERR_NOTWRITABLE;
        frame_index = v;
    }
    return 0;
}
int AT_SetFloat(int h, const wchar_t *f, double v) { (void)f; (void)v; return dev_of(h) < 0 ? AT_ERR_INVALIDHANDLE : 0; }
int AT_GetFloat(int h, const wchar_t *f, double *v) { (void)f; *v = 0; return dev_of(h) < 0 ? AT_ERR_INVALIDHANDLE : 0; }
int AT_SetBool(int h, const wchar_t *f, int v) { (void)f; (void)v; return dev_of(h) < 0 ? AT_ERR_INVALIDHANDLE : 0; }
int AT_GetBool(int h, const wchar_t *f, int *v) { (void)f; *v = 0; return dev_of(h) < 0 ? AT_ERR_INVALIDHANDLE : 0; }

int AT_Command(int h, const wchar_t *f) {
    if (dev_of(h) < 0) return AT_ERR_INVALIDHANDLE;
    if (!wcscmp(f, L"UploadFrame")) { if (last_bytes != 1280 * 800) return AT_ERR_NOTWRITABLE; frames++; }
    else if (!wcscmp(f, L"ClearFrameMemory")) { if (seq_events) return AT_ERR_NOTWRITABLE; frames = 0; }
    else if (!wcscmp(f, L"ClearSequenceMemory")) seq_events = 0;
    else if (!wcscmp(f, L"UploadSequenceEvent")) seq_events++;
    else if (!wcscmp(f, L"Expose")) exposes++;
    return 0;
}
int AT_SetEnumString(int h, const wchar_t *f, const wchar_t *v) {
    if (dev_of(h) < 0) return AT_ERR_INVALIDHANDLE;
    if (!wcscmp(f, L"OperationMode")) wcsncpy(opmode, v, 63);
    return 0;
}
int AT_GetString(int h, const wchar_t *f, wchar_t *out, int len) {
    int d = dev_of(h);
    if (d < 0) return AT_ERR_INVALIDHANDLE;
    if (!wcscmp(f, L"DeviceType")) { swprintf(out, len, L"%s", types[d]); return 0; }
    if (!wcscmp(f, L"SerialNumber")) { swprintf(out, len, L"SN%04d", 1234 + d); return 0; }
    return AT_ERR_NOTIMPLEMENTED;
}
int AT_QueueBuffer(int h, unsigned char *p, int n) { (void)p; last_bytes = n; return dev_of(h) < 0 ? AT_ERR_INVALIDHANDLE : 0; }
int AT_Flush(int h) { return dev_of(h) < 0 ? AT_ERR_INVALIDHANDLE : 0; }
