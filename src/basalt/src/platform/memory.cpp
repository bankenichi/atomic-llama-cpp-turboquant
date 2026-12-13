// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file src/platform/memory.cpp. Copyright (c) 2026 Jesús Gulfo. MIT License; see licenses/LICENSE-basalt.
// Changes in this port: only alloc_aligned, free_aligned, lock_resident and unlock_resident (with enable_privilege,
// which lock_resident calls) are taken (see memory.hpp), with the includes they need. On Windows, lock_resident adds
// its 512 MiB margin to the working-set minimum once, not on every call, and unlock_resident lowers the minimum by the
// region again (both marked "port change").
// src/platform/memory.cpp - see include/basalt/platform/memory.hpp.
#include "basalt/platform/memory.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#include <malloc.h>   // _aligned_malloc, _aligned_free, _heapmin
#else
#include <sys/mman.h>
#include <sys/resource.h>
#endif

namespace basalt::platform {

#if defined(_WIN32)
namespace {
/// Enables one privilege in this process's token. A privilege can be assigned to the account and still be absent
/// from the token until the process asks for it, which is the normal state for an interactive one.
void enable_privilege(LPCWSTR name) {
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) return;
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount = 1;
    if (LookupPrivilegeValueW(nullptr, name, &tp.Privileges[0].Luid)) {
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        (void) AdjustTokenPrivileges(tok, FALSE, &tp, 0, nullptr, nullptr);
    }
    CloseHandle(tok);
}
}  // namespace
#endif

LockResult lock_resident(void* p, uint64_t bytes, const LockProgress& progress) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
#if defined(_WIN32)
    enable_privilege(L"SeIncreaseWorkingSetPrivilege");   // to raise this process's working set
    enable_privilege(L"SeLockMemoryPrivilege");          // and to lock pages in it
    HANDLE self = GetCurrentProcess();
    SIZE_T min_ws = 0, max_ws = 0;
    DWORD flags = 0;
    // Locked pages count against the minimum working set, so it has to grow by the region plus room for the rest of
    // the process first: VirtualLock can lock no more pages than that minimum holds. A quota that cannot be raised
    // is reported and the lock tried anyway: whatever the existing quota covers is still worth having.
    std::string quota_note;
    if (!GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &flags)) {
        quota_note = "GetProcessWorkingSetSizeEx failed (error " + std::to_string(GetLastError()) + ")";
    } else {
        const SIZE_T margin = (SIZE_T) 512 << 20;
        // port change: the room for the rest of the process is added once, when the minimum does not hold it yet; added
        // per call, a caller that locks many regions raised a hard minimum of the regions plus 512 MiB each
        const SIZE_T new_min = min_ws + (SIZE_T) bytes + (min_ws < margin ? margin : 0);
        const SIZE_T new_max = max_ws > new_min + margin ? max_ws : new_min + margin;
        // The minimum goes in as the hard limit: only a hard minimum keeps the locked pages from being trimmed back
        // out. The maximum stays soft, so the process can still grow past it.
        if (!SetProcessWorkingSetSizeEx(self, new_min, new_max,
                                        QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE))
            quota_note = "SetProcessWorkingSetSizeEx(" + std::to_string((unsigned long long) (new_min >> 20)) +
                         " MiB) failed (error " + std::to_string(GetLastError()) + ")";
    }
    // Chunked, because one call over the whole region loses everything past the first page that does not fit.
    const uint64_t chunk = progress ? 256ull << 20 : 1ull << 30;
    uint8_t* base = (uint8_t*) p;
    for (uint64_t off = 0; off < bytes; off += chunk) {
        const uint64_t n = bytes - off < chunk ? bytes - off : chunk;
        if (!VirtualLock(base + off, (SIZE_T) n)) {
            r.note = (quota_note.empty() ? "" : quota_note + "; ") + "VirtualLock stopped at " +
                     std::to_string((unsigned long long) (off >> 20)) + " of " +
                     std::to_string((unsigned long long) (bytes >> 20)) + " MiB (error " +
                     std::to_string(GetLastError()) + ")";
            r.ok = off > 0;   // what it did lock stays locked; the rest of the region is merely pageable
            return r;
        }
        r.locked_bytes = off + n;
        if (progress) progress(r.locked_bytes);
    }
    r.ok = true;
    const std::string locked = std::to_string((unsigned long long) (bytes >> 20)) + " MiB";
    r.note = quota_note.empty() ? "locked " + locked + " via working-set minimum + VirtualLock"
                                : quota_note + "; locked " + locked + " with the quota already in place";
    return r;
#else
    // Chunked, so a refusal leaves the exact locked size. The soft locked-memory limit is raised to the hard one the
    // first time it stops a chunk, as other servers do; only a hard limit below the region needs the user.
    const uint64_t chunk = 256ull << 20;
    bool raised = false;
    for (uint64_t off = 0; off < bytes; off += chunk) {
        const uint64_t n = bytes - off < chunk ? bytes - off : chunk;
        int rc = mlock((uint8_t*) p + off, (size_t) n);
        if (rc != 0 && (errno == ENOMEM || errno == EPERM) && !raised) {
            raised = true;
            struct rlimit rl {};
            if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < rl.rlim_max) {
                rl.rlim_cur = rl.rlim_max;
                if (setrlimit(RLIMIT_MEMLOCK, &rl) == 0) rc = mlock((uint8_t*) p + off, (size_t) n);
            }
        }
        if (rc != 0) {
            const int err = errno;
            r.ok = off > 0;   // what it did lock stays locked; the rest of the region is merely pageable
            std::ostringstream o;
            o << "mlock locked " << (r.locked_bytes >> 20) << " of " << (bytes >> 20) << " MiB: ";
            struct rlimit rl {};
            auto mib = [](rlim_t v) { return v == RLIM_INFINITY ? std::string("unlimited") : std::to_string((unsigned long long) (v >> 20)) + " MiB"; };
            if ((err == ENOMEM || err == EPERM) && getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY)
                o << "the locked-memory limit is " << mib(rl.rlim_cur) << " (hard " << mib(rl.rlim_max) << "); set it to at least "
                  << (bytes >> 20) << " MiB plus the engine's other locks: `ulimit -l unlimited`, systemd LimitMEMLOCK=infinity, or memlock in /etc/security/limits.conf";
            else
                o << std::strerror(err);
            r.note = o.str();
            return r;
        }
        r.locked_bytes = off + n;
        if (progress) progress(r.locked_bytes);
    }
    r.ok = true;
    r.note = raised ? "mlock, soft limit raised to the hard limit" : "mlock";
    return r;
#endif
}

void unlock_resident(void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
#if defined(_WIN32)
    const uint64_t chunk = 1ull << 30;
    for (uint64_t off = 0; off < bytes; off += chunk)
        VirtualUnlock((uint8_t*) p + off, (SIZE_T) (bytes - off < chunk ? bytes - off : chunk));
    // port change: the working-set minimum that lock_resident raised by the region comes down by it again, keeping the
    // 512 MiB margin; kept, a process that locks again (a second context) asked for the old regions on top of the new
    // ones. A minimum that does not hold the region and the margin was not raised by lock_resident and is left alone.
    HANDLE self = GetCurrentProcess();
    SIZE_T min_ws = 0, max_ws = 0;
    DWORD flags = 0;
    const SIZE_T margin = (SIZE_T) 512 << 20;
    if (GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &flags) && min_ws >= (SIZE_T) bytes + margin)
        (void) SetProcessWorkingSetSizeEx(self, min_ws - (SIZE_T) bytes, max_ws, flags);
#else
    munlock(p, bytes);
#endif
}

void* alloc_aligned(size_t bytes, size_t alignment) {
    if (bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0) return nullptr;
#if defined(_WIN32)
    return _aligned_malloc(bytes, alignment);
#else
    void* p = nullptr;
    if (posix_memalign(&p, alignment, bytes) != 0) return nullptr;
    return p;
#endif
}

void free_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

}  // namespace basalt::platform
