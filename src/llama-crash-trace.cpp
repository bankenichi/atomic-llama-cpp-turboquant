// fork: LLAMA_CRASH_TRACE=1 prints the stack of a crash (an access violation and the like, first chance) to stderr
// before the process ends, symbolized with the PDBs beside the binaries when there are any, else as module + offset.
// Windows only; a diagnostic switch, off by default (a card run that died without a trace, round L piece 3's smoke:
// the trace found the loan's refill reading a class list at index INT_MIN).
// Written by an AI agent (Claude Opus 5.5).

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#pragma comment(lib, "dbghelp.lib")

namespace {

const char * llama_crash_code_name(DWORD code) {
    switch (code) {
        case EXCEPTION_ACCESS_VIOLATION:      return "access violation";
        case EXCEPTION_ILLEGAL_INSTRUCTION:   return "illegal instruction";
        case EXCEPTION_INT_DIVIDE_BY_ZERO:    return "integer divide by zero";
        case EXCEPTION_STACK_OVERFLOW:        return "stack overflow";
        case EXCEPTION_ARRAY_BOUNDS_EXCEEDED: return "array bounds exceeded";
        case EXCEPTION_IN_PAGE_ERROR:         return "in-page error";
        case EXCEPTION_PRIV_INSTRUCTION:      return "privileged instruction";
        default:                              return nullptr;
    }
}

void llama_crash_where(HANDLE proc, DWORD64 pc, int i) {
    char mod_path[MAX_PATH] = "?";
    HMODULE mod = nullptr;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCSTR) pc, &mod)) {
        GetModuleFileNameA(mod, mod_path, MAX_PATH);
    }
    const char * mod_name = strrchr(mod_path, '\\');
    mod_name = mod_name ? mod_name + 1 : mod_path;

    alignas(SYMBOL_INFO) char sym_buf[sizeof(SYMBOL_INFO) + 512];
    SYMBOL_INFO * sym = (SYMBOL_INFO *) sym_buf;
    memset(sym_buf, 0, sizeof(sym_buf));
    sym->SizeOfStruct = sizeof(SYMBOL_INFO);
    sym->MaxNameLen   = 511;
    DWORD64 disp = 0;
    const bool has_sym = SymFromAddr(proc, pc, &disp, sym) != FALSE;

    IMAGEHLP_LINE64 line = {};
    line.SizeOfStruct = sizeof(line);
    DWORD line_disp = 0;
    const bool has_line = SymGetLineFromAddr64(proc, pc, &line_disp, &line) != FALSE;

    fprintf(stderr, "llama crash trace: #%02d %s+0x%llx", i, mod_name,
            (unsigned long long) (pc - (DWORD64) (uintptr_t) mod));
    if (has_sym) {
        fprintf(stderr, " %s+0x%llx", sym->Name, (unsigned long long) disp);
    }
    if (has_line) {
        const char * f = strrchr(line.FileName, '\\');
        fprintf(stderr, " (%s:%lu)", f ? f + 1 : line.FileName, (unsigned long) line.LineNumber);
    }
    fprintf(stderr, "\n");
}

volatile LONG llama_crash_n = 0;

// first chance (a vectored handler: another component's unhandled-exception filter or handler cannot hide it); an
// exception some code expects and handles is printed too, so the last trace before the end is the one that counts,
// and the first 16 are printed (a process that takes more handled ones loses the crash's trace: raise it then)
LONG WINAPI llama_crash_filter(EXCEPTION_POINTERS * ep) {
    const DWORD  code = ep->ExceptionRecord->ExceptionCode;
    const char * name = llama_crash_code_name(code);
    if (name == nullptr || InterlockedIncrement(&llama_crash_n) > 16) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    fprintf(stderr, "llama crash trace: %s (0x%08lx) at %p, thread %lu\n", name, (unsigned long) code,
            ep->ExceptionRecord->ExceptionAddress, (unsigned long) GetCurrentThreadId());
    if (code == EXCEPTION_ACCESS_VIOLATION && ep->ExceptionRecord->NumberParameters >= 2) {
        const ULONG_PTR kind = ep->ExceptionRecord->ExceptionInformation[0];
        fprintf(stderr, "llama crash trace: %s address 0x%llx\n",
                kind == 0 ? "read of" : kind == 1 ? "write to" : "execute at",
                (unsigned long long) ep->ExceptionRecord->ExceptionInformation[1]);
    }
    fflush(stderr);
    if (code == EXCEPTION_STACK_OVERFLOW) {
        return EXCEPTION_CONTINUE_SEARCH; // no stack left to walk with: the address above is the trace
    }

    HANDLE proc = GetCurrentProcess();
    SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES);
    SymInitialize(proc, nullptr, TRUE);

#if defined(_M_X64) || defined(_M_AMD64)
    CONTEXT ctx = *ep->ContextRecord;
    STACKFRAME64 frame = {};
    frame.AddrPC.Offset    = ctx.Rip;
    frame.AddrPC.Mode      = AddrModeFlat;
    frame.AddrFrame.Offset = ctx.Rbp;
    frame.AddrFrame.Mode   = AddrModeFlat;
    frame.AddrStack.Offset = ctx.Rsp;
    frame.AddrStack.Mode   = AddrModeFlat;
    for (int i = 0; i < 48; ++i) {
        if (!StackWalk64(IMAGE_FILE_MACHINE_AMD64, proc, GetCurrentThread(), &frame, &ctx, nullptr,
                         SymFunctionTableAccess64, SymGetModuleBase64, nullptr) || frame.AddrPC.Offset == 0) {
            break;
        }
        llama_crash_where(proc, frame.AddrPC.Offset, i);
    }
#else
    llama_crash_where(proc, (DWORD64) (uintptr_t) ep->ExceptionRecord->ExceptionAddress, 0);
#endif
    fflush(stderr);
    return EXCEPTION_CONTINUE_SEARCH;
}

// a static initializer: the shared library runs it at load (the fork's builds); a static build may drop this object
struct llama_crash_trace_init {
    llama_crash_trace_init() {
        const char * e = getenv("LLAMA_CRASH_TRACE");
        if (e != nullptr && atoi(e) != 0) {
            AddVectoredExceptionHandler(1, llama_crash_filter);
            fprintf(stderr, "llama crash trace: ON (LLAMA_CRASH_TRACE)\n");
        }
    }
} llama_crash_trace_init_once;

} // namespace

#endif // _WIN32
