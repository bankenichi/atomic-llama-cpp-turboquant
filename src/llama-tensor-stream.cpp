#include "llama-tensor-stream.h"

#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <io.h>
    #include <malloc.h>
#else
    #include <fcntl.h>
    #include <sys/stat.h>
    #include <sys/types.h>
    #include <unistd.h>
#endif

namespace {

// reads are issued in whole blocks of this size at least: the unbuffered paths require sector-aligned offsets,
// lengths and buffers, and 4096 covers 512e and 4Kn drives alike
constexpr size_t STREAM_MIN_ALIGNMENT = 4096;

// adjacent rows are read with one operation up to this length
constexpr size_t STREAM_MAX_READ = 1u << 20;

// per cached row, besides its bytes: the slot's row id and list links (12 bytes) and the hash map's node and bucket
// (about 40-50 bytes with the allocator's overhead); counted against the cache size so that it bounds the real use
constexpr size_t STREAM_CACHE_ROW_OVERHEAD = 64;

constexpr int STREAM_DEFAULT_THREADS = 16;
constexpr int STREAM_MAX_THREADS     = 64;

size_t align_down(size_t x, size_t a) { return x & ~(a - 1); }
size_t align_up  (size_t x, size_t a) { return (x + a - 1) & ~(a - 1); }

struct aligned_deleter {
    void operator()(void * p) const {
#if defined(_WIN32)
        _aligned_free(p);
#else
        free(p);
#endif
    }
};
using aligned_ptr = std::unique_ptr<uint8_t, aligned_deleter>;

aligned_ptr aligned_alloc_bytes(size_t alignment, size_t size) {
#if defined(_WIN32)
    void * p = _aligned_malloc(size, alignment);
#else
    void * p = nullptr;
    if (posix_memalign(&p, alignment, size) != 0) {
        p = nullptr;
    }
#endif
    if (p == nullptr) {
        throw std::runtime_error(format("cannot allocate %zu bytes for streamed reads", size));
    }
    return aligned_ptr((uint8_t *) p);
}

#if defined(_WIN32)
std::string win32_error(DWORD error) {
    LPSTR buf = nullptr;
    const DWORD size = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                      nullptr, error, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR) &buf, 0, nullptr);
    if (!size || !buf) {
        return format("error %lu", (unsigned long) error);
    }
    std::string msg(buf, size);
    LocalFree(buf);
    while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r' || msg.back() == ' ')) {
        msg.pop_back();
    }
    return msg;
}
#endif

// Positioned reads of one file by n_slots threads at once.
// Windows serializes the I/O of a synchronous handle, so every slot has its own handle (reopened from the first);
// a POSIX descriptor serves all slots, since pread() carries its own offset.
struct stream_file {
    std::string path;
    size_t      alignment  = STREAM_MIN_ALIGNMENT;
    bool        unbuffered = false;

#if defined(_WIN32)
    FILE *              fp = nullptr; // opened by ggml_fopen, which takes UTF-8 paths
    std::vector<HANDLE> handles;
#else
    int fd = -1;
#endif

    stream_file(const std::string & path, int n_slots) : path(path) {
#if defined(_WIN32)
        fp = ggml_fopen(path.c_str(), "rb");
        if (fp == nullptr) {
            throw std::runtime_error(format("failed to open %s: %s", path.c_str(), strerror(errno)));
        }
        HANDLE base = (HANDLE) _get_osfhandle(_fileno(fp));

        // unbuffered: the rows never enter the system file cache, so the reads are what the drive does. A volume
        // can accept the flag at open and refuse the reads (as some do with O_DIRECT), so one block is read before
        // relying on it; otherwise the first lookup, inside a decode, would abort.
        std::string why;
        unbuffered = open_handles(base, n_slots, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, why);
        if (unbuffered) {
            query_alignment();
            if (!probe(why)) {
                close_handles();
                unbuffered = false;
            }
        }
        if (!unbuffered) {
            LLAMA_LOG_WARN("%s: unbuffered reads of %s are not available (%s), reading it buffered\n",
                           "llama_tensor_stream", path.c_str(), why.c_str());
            alignment = STREAM_MIN_ALIGNMENT;
            if (!open_handles(base, n_slots, FILE_FLAG_RANDOM_ACCESS, why)) {
                fclose(fp);
                throw std::runtime_error(format("failed to reopen %s: %s", path.c_str(), why.c_str()));
            }
        }
#else
        GGML_UNUSED(n_slots);
#if defined(__linux__) && defined(O_DIRECT)
        fd = open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            // some file systems accept O_DIRECT at open but refuse the reads: probe the first block
            aligned_ptr probe = aligned_alloc_bytes(alignment, alignment);
            if (pread(fd, probe.get(), alignment, 0) < 0) {
                LLAMA_LOG_WARN("%s: direct reads of %s fail (%s), reading it buffered\n", "llama_tensor_stream", path.c_str(), strerror(errno));
                ::close(fd);
                fd = -1;
            } else {
                unbuffered = true;
            }
        }
#endif
        if (fd < 0) {
            fd = open(path.c_str(), O_RDONLY);
            if (fd < 0) {
                throw std::runtime_error(format("failed to open %s: %s", path.c_str(), strerror(errno)));
            }
#if defined(__APPLE__) && defined(F_NOCACHE)
            unbuffered = fcntl(fd, F_NOCACHE, 1) != -1;
#endif
        }
#if defined(POSIX_FADV_RANDOM)
        posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
#endif
    }

    ~stream_file() {
#if defined(_WIN32)
        close_handles();
        if (fp) {
            fclose(fp);
        }
#else
        if (fd >= 0) {
            ::close(fd);
        }
#endif
    }

#if defined(_WIN32)
    void close_handles() {
        for (HANDLE h : handles) {
            CloseHandle(h);
        }
        handles.clear();
    }

    // one handle per slot, reopened from base with these flags; on failure none is left open
    bool open_handles(HANDLE base, int n_slots, DWORD flags, std::string & why) {
        const DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        for (int i = 0; i < n_slots; ++i) {
            HANDLE h = ReOpenFile(base, GENERIC_READ, share, flags);
            if (h == INVALID_HANDLE_VALUE) {
                why = format("opening handle %d of %d: %s", i + 1, n_slots, win32_error(GetLastError()).c_str());
                close_handles();
                return false;
            }
            handles.push_back(h);
        }
        return true;
    }

    // the volume's sector size, when larger than the default block
    void query_alignment() {
#if defined(NTDDI_VERSION) && defined(NTDDI_WIN8) && (NTDDI_VERSION >= NTDDI_WIN8)
        FILE_STORAGE_INFO info{};
        if (GetFileInformationByHandleEx(handles[0], FileStorageInfo, &info, (DWORD) sizeof(info))) {
            const size_t a = std::max<size_t>({
                (size_t) info.LogicalBytesPerSector,
                (size_t) info.PhysicalBytesPerSectorForAtomicity,
                (size_t) info.PhysicalBytesPerSectorForPerformance,
                (size_t) info.FileSystemEffectivePhysicalBytesPerSectorForAtomicity });
            if (a > alignment && (a & (a - 1)) == 0 && a <= (64u << 10)) {
                alignment = a;
            }
        }
#endif
    }

    // read the first block through every handle
    bool probe(std::string & why) const {
        aligned_ptr buf = aligned_alloc_bytes(alignment, alignment);
        for (int i = 0; i < (int) handles.size(); ++i) {
            size_t got = 0;
            std::string err;
            if (!read_at(i, buf.get(), alignment, 0, got, err)) {
                why = format("a test read failed: %s", err.c_str());
                return false;
            }
        }
        return true;
    }
#endif

    // read len bytes at off (both aligned) into buf (aligned); returns the bytes read, fewer only at the end of
    // the file; false and err on a failed read
    bool read_at(int slot, void * buf, size_t len, size_t off, size_t & got, std::string & err) const {
        got = 0;
#if defined(_WIN32)
        HANDLE h = handles[slot];
        while (got < len) {
            const uint64_t pos = off + got;
            OVERLAPPED ov{};
            ov.Offset     = (DWORD) (pos & 0xffffffffu);
            ov.OffsetHigh = (DWORD) (pos >> 32);
            const DWORD chunk = (DWORD) std::min<size_t>(len - got, 1u << 30);
            DWORD n = 0;
            // a synchronous handle with an OVERLAPPED reads at its offset and returns when done
            if (!ReadFile(h, (uint8_t *) buf + got, chunk, &n, &ov)) {
                const DWORD e = GetLastError();
                if (e == ERROR_HANDLE_EOF) {
                    break;
                }
                err = win32_error(e);
                return false;
            }
            got += n;
            if (n < chunk) {
                break; // end of file; the next offset would not be aligned
            }
        }
#else
        GGML_UNUSED(slot);
        while (got < len) {
            const ssize_t n = pread(fd, (uint8_t *) buf + got, len - got, (off_t) (off + got));
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                err = strerror(errno);
                return false;
            }
            if (n == 0) {
                break;
            }
            got += (size_t) n;
            if (unbuffered && (size_t) n % alignment != 0) {
                break; // end of file; the next offset would not be aligned
            }
        }
#endif
        return true;
    }
};

// Bounded LRU cache of rows. Not thread safe: the stream's mutex guards it.
struct row_cache {
    static constexpr size_t CHUNK_ROWS = 1u << 16;

    size_t row_size = 0;
    size_t capacity = 0; // rows

    std::vector<std::unique_ptr<uint8_t[]>> chunks; // the rows' bytes, allocated as the cache fills
    std::vector<int32_t> slot_row;                   // row held by each slot
    std::vector<int32_t> prev, next;                 // LRU list over the slots, head = most recent
    int32_t head = -1;
    int32_t tail = -1;
    std::unordered_map<int32_t, int32_t> slot_of;    // row -> slot

    void init(size_t row_size_, size_t capacity_) {
        row_size = row_size_;
        capacity = std::min<size_t>(capacity_, INT32_MAX);
        slot_of.max_load_factor(1.0f);
        slot_of.reserve(std::min<size_t>(capacity, CHUNK_ROWS));
    }

    size_t size() const { return slot_row.size(); }

    uint8_t * data(int32_t s) {
        return chunks[(size_t) s / CHUNK_ROWS].get() + ((size_t) s % CHUNK_ROWS) * row_size;
    }

    void unlink(int32_t s) {
        if (prev[s] >= 0) { next[prev[s]] = next[s]; } else { head = next[s]; }
        if (next[s] >= 0) { prev[next[s]] = prev[s]; } else { tail = prev[s]; }
    }

    void push_front(int32_t s) {
        prev[s] = -1;
        next[s] = head;
        if (head >= 0) { prev[head] = s; }
        head = s;
        if (tail < 0) { tail = s; }
    }

    // the cached bytes of row, made the most recent; nullptr when absent
    const uint8_t * find(int32_t row) {
        const auto it = slot_of.find(row);
        if (it == slot_of.end()) {
            return nullptr;
        }
        const int32_t s = it->second;
        if (s != head) {
            unlink(s);
            push_front(s);
        }
        return data(s);
    }

    void insert(int32_t row, const uint8_t * src) {
        if (capacity == 0 || slot_of.count(row)) {
            return;
        }
        int32_t s;
        if (size() < capacity) {
            s = (int32_t) size();
            if ((size_t) s % CHUNK_ROWS == 0) {
                chunks.emplace_back(new uint8_t[std::min(CHUNK_ROWS, capacity - (size_t) s) * row_size]);
            }
            slot_row.push_back(row);
            prev.push_back(-1);
            next.push_back(-1);
        } else {
            // evict the least recent row
            s = tail;
            unlink(s);
            slot_of.erase(slot_row[s]);
            slot_row[s] = row;
        }
        memcpy(data(s), src, row_size);
        slot_of[row] = s;
        push_front(s);
    }
};

} // namespace

struct llama_tensor_stream::impl {
    std::string name;
    size_t      offset;
    size_t      row_size;
    int64_t     n_rows;
    config      cfg;
    int         n_threads;

    std::unique_ptr<stream_file> file;
    std::vector<aligned_ptr>     bounce; // one buffer per thread slot
    size_t                       bounce_size = 0;

    mutable std::mutex mutex; // read_rows() and the statistics
    row_cache cache;
    stats     st;
    stats     st_last;        // at the last statistics line
    int64_t   t_last_log_us = 0;

    // one missing row: where it goes in dst
    struct miss {
        int32_t  row;
        uint32_t dst;
    };
    // one read: the aligned span [off, off + len) of the file, which covers misses [first, last)
    struct op {
        size_t off;
        size_t len;
        size_t first;
        size_t last;
    };
    std::vector<miss> misses;
    std::vector<op>   ops;

    // the call being served by the pool
    uint8_t *           cur_dst = nullptr;
    std::atomic<size_t> next_op{0};
    std::mutex          err_mutex;
    std::string         err;

    // the pool: n_threads - 1 helpers, the calling thread is slot 0; each helper waits on its own variable, so a call
    // wakes only the helpers it needs (a decode step with a few missed rows does not wake all of them)
    std::vector<std::thread>                   helpers;
    std::mutex                                 pool_mutex;
    std::unique_ptr<std::condition_variable[]> cv_slot;
    std::condition_variable                    cv_done;
    uint64_t                 generation = 0;
    int                      n_active   = 0; // helpers serving the current call (slots 1..n_active)
    int                      n_running  = 0; // of those, still working
    bool                     quit       = false;

    // reads ahead (prefetch_rows): one thread of the stream's own, started by the first request, reads the requested
    // rows into the cache under `mutex` (read_rows() then waits for it and finds them there). One request waits at a
    // time; a newer one replaces it.
    bool                    pf_enabled = true;
    std::thread             pf_thread;
    std::mutex              pf_mutex;
    std::condition_variable pf_cv;
    std::vector<int32_t>    pf_rows;            // the waiting request
    bool                    pf_pending = false;
    bool                    pf_quit    = false;
    bool                    pf_warned  = false; // a failed read ahead was logged
    std::vector<uint8_t>    pf_buf;             // the worker's rows before they enter the cache

    impl(const std::string & name, const std::string & path, size_t offset, size_t row_size, int64_t n_rows,
         const config & cfg) : name(name), offset(offset), row_size(row_size), n_rows(n_rows), cfg(cfg) {
        GGML_ASSERT(row_size > 0 && n_rows > 0);

        n_threads = cfg.n_threads;
        if (n_threads <= 0) {
            n_threads = STREAM_DEFAULT_THREADS;
            if (const char * env = getenv("LLAMA_LAZY_STREAM_THREADS")) {
                char * end = nullptr;
                const long v = strtol(env, &end, 10);
                if (end == env || *end != '\0' || v < 1 || v > STREAM_MAX_THREADS) {
                    LLAMA_LOG_WARN("%s: LLAMA_LAZY_STREAM_THREADS=%s is not a number from 1 to %d, using %d read threads\n",
                                   "llama_tensor_stream", env, STREAM_MAX_THREADS, n_threads);
                } else {
                    n_threads = (int) v;
                }
            }
        }
        n_threads = std::max(1, std::min(n_threads, STREAM_MAX_THREADS));

        if (const char * env = getenv("LLAMA_LAZY_STREAM_PREFETCH")) {
            if (strcmp(env, "0") == 0 || strcmp(env, "1") == 0) {
                pf_enabled = env[0] == '1';
            } else {
                LLAMA_LOG_WARN("%s: LLAMA_LAZY_STREAM_PREFETCH=%s is neither 0 nor 1, reading ahead stays on\n",
                               "llama_tensor_stream", env);
            }
        }

        file = std::make_unique<stream_file>(path, n_threads);

        // one row's aligned span is at most row_size + 2 blocks long
        bounce_size = std::max(STREAM_MAX_READ, align_up(row_size, file->alignment) + file->alignment);
        for (int i = 0; i < n_threads; ++i) {
            bounce.push_back(aligned_alloc_bytes(file->alignment, bounce_size));
        }

        cache.init(row_size, cfg.cache_size / (row_size + STREAM_CACHE_ROW_OVERHEAD));

        cv_slot.reset(new std::condition_variable[n_threads]);
        try {
            for (int i = 1; i < n_threads; ++i) {
                helpers.emplace_back([this, i] { helper(i); });
            }
        } catch (...) {
            // the destructor does not run for a throwing constructor: the started helpers are joined here
            stop_helpers();
            throw;
        }

        t_last_log_us = ggml_time_us();

        LLAMA_LOG_INFO("%s: %s: %" PRId64 " rows of %zu bytes (%.1f MiB) read on demand, %d read threads, %s reads "
                       "(blocks of %zu bytes), row cache %.1f MiB (%zu rows), reading ahead %s%s\n",
                       "llama_tensor_stream", name.c_str(), n_rows, row_size, (double) n_rows*row_size/1024.0/1024.0, n_threads,
                       file->unbuffered ? "unbuffered" : "buffered", file->alignment,
                       (double) cfg.cache_size/1024.0/1024.0, cache.capacity,
                       !pf_enabled ? "off (LLAMA_LAZY_STREAM_PREFETCH=0)" : cache.capacity == 0 ? "off (no cache)" : "on",
                       cfg.stats_interval > 0 ? format(", statistics every %d s", cfg.stats_interval).c_str() : "");
    }

    ~impl() {
        // the reader ahead first: it uses the helpers
        {
            std::lock_guard<std::mutex> lk(pf_mutex);
            pf_quit = true;
        }
        pf_cv.notify_one();
        if (pf_thread.joinable()) {
            pf_thread.join();
        }
        stop_helpers();
        if (st.n_calls > 0) {
            log_stats("summary", st, stats{}, 0);
        }
    }

    bool prefetch_enabled() {
        std::lock_guard<std::mutex> lk(pf_mutex);
        return pf_enabled && cache.capacity > 0;
    }

    void prefetch_rows(const int32_t * rows, size_t n) {
        if (n == 0 || !prefetch_enabled()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(pf_mutex);
            if (pf_quit) {
                return;
            }
            pf_rows.assign(rows, rows + n);
            pf_pending = true;
            if (!pf_thread.joinable()) {
                try {
                    pf_thread = std::thread([this] { prefetch_worker(); });
                } catch (const std::exception & e) {
                    LLAMA_LOG_WARN("%s: %s: no thread to read ahead (%s), reading on demand only\n",
                                   "llama_tensor_stream", name.c_str(), e.what());
                    pf_enabled = false;
                    pf_pending = false;
                    return;
                }
            }
        }
        pf_cv.notify_one();
    }

    void prefetch_worker() {
        std::vector<int32_t> rows;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(pf_mutex);
                pf_cv.wait(lk, [&] { return pf_quit || pf_pending; });
                if (pf_quit) {
                    return;
                }
                rows.swap(pf_rows);
                pf_pending = false;
            }
            try {
                prefetch_now(rows);
            } catch (const std::exception & e) {
                // an exception would end the process on this thread; reads on demand go on without reading ahead
                LLAMA_LOG_WARN("%s: %s: reading ahead stopped: %s\n", "llama_tensor_stream", name.c_str(), e.what());
                std::lock_guard<std::mutex> lk(pf_mutex);
                pf_enabled = false;
                return;
            }
        }
    }

    // read the rows not in the cache into it (the prefetch thread)
    void prefetch_now(std::vector<int32_t> & rows) {
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        // the request must fit in the cache as a whole: its cached rows are kept (made the most recent) and its
        // missing rows added, so a larger request would evict its own rows
        if (rows.size() > cache.capacity) {
            return;
        }

        std::lock_guard<std::mutex> lk(mutex);
        // the rows already cached become the most recent, so the rows read here do not evict them
        misses.clear();
        for (const int32_t r : rows) {
            if (r < 0 || r >= n_rows) {
                continue; // a prediction, not a lookup: an impossible row is skipped
            }
            if (cache.find(r) == nullptr) {
                misses.push_back({ r, (uint32_t) misses.size() });
            }
        }
        if (misses.empty()) {
            return;
        }
        pf_buf.resize(misses.size() * row_size);
        size_t  n_bytes = 0;
        int64_t t_read  = 0;
        if (!read_misses(pf_buf.data(), n_bytes, t_read)) {
            // a read on demand of the same rows aborts with the error, if it fails again
            if (!pf_warned) {
                LLAMA_LOG_WARN("%s: %s: a read ahead failed: %s\n", "llama_tensor_stream", name.c_str(), err.c_str());
                pf_warned = true;
            }
            err.clear();
            return;
        }
        for (const auto & m : misses) {
            cache.insert(m.row, pf_buf.data() + (size_t) m.dst*row_size);
        }
        st.n_prefetch_calls += 1;
        st.n_prefetch_rows  += misses.size();
        st.n_prefetch_reads += ops.size();
        st.n_prefetch_bytes += n_bytes;
        st.t_prefetch_us    += t_read;
    }

    void stop_helpers() {
        {
            std::lock_guard<std::mutex> lk(pool_mutex);
            quit = true;
        }
        for (int i = 0; i < n_threads; ++i) {
            cv_slot[i].notify_one();
        }
        for (auto & t : helpers) {
            t.join();
        }
        helpers.clear();
    }

    void helper(int slot) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(pool_mutex);
                cv_slot[slot].wait(lk, [&] { return quit || (generation != seen && slot <= n_active); });
                if (quit) {
                    return;
                }
                seen = generation;
            }
            work(slot);
            {
                std::lock_guard<std::mutex> lk(pool_mutex);
                if (--n_running == 0) {
                    cv_done.notify_one();
                }
            }
        }
    }

    void work(int slot) {
        for (size_t k = next_op.fetch_add(1); k < ops.size(); k = next_op.fetch_add(1)) {
            run_op(slot, ops[k]);
        }
    }

    void run_op(int slot, const op & o) {
        uint8_t * buf = bounce[slot].get();
        size_t got = 0;
        std::string e;
        bool ok = file->read_at(slot, buf, o.len, o.off, got, e);
        if (ok) {
            for (size_t m = o.first; m < o.last; ++m) {
                const size_t pos = offset + (size_t) misses[m].row * row_size;
                if (pos + row_size > o.off + got) {
                    ok = false;
                    e = format("the file ends at byte %zu", o.off + got);
                    break;
                }
                memcpy(cur_dst + (size_t) misses[m].dst * row_size, buf + (pos - o.off), row_size);
            }
        }
        if (!ok) {
            std::lock_guard<std::mutex> lk(err_mutex);
            if (err.empty()) {
                err = format("reading %zu bytes at offset %zu of %s: %s", o.len, o.off, file->path.c_str(), e.c_str());
            }
        }
    }

    // read the rows of misses[] from the file into out (row misses[m].dst at out + dst*row_size): sorted in file
    // order, adjacent rows merged into one read of at most bounce_size bytes, the reads spread over the pool.
    // Called with `mutex` held. Returns false and sets err on a failed read.
    bool read_misses(uint8_t * out, size_t & n_bytes, int64_t & t_read) {
        ops.clear();
        n_bytes = 0;
        t_read  = 0;
        if (misses.empty()) {
            return true;
        }
        std::sort(misses.begin(), misses.end(), [](const miss & a, const miss & b) {
            return a.row < b.row || (a.row == b.row && a.dst < b.dst);
        });
        const size_t A = file->alignment;
        for (size_t m = 0; m < misses.size(); ++m) {
            const size_t pos = offset + (size_t) misses[m].row * row_size;
            const size_t lo  = align_down(pos, A);
            const size_t hi  = align_up(pos + row_size, A);
            if (!ops.empty() && lo <= ops.back().off + ops.back().len && hi - ops.back().off <= bounce_size) {
                ops.back().len  = std::max(ops.back().len, hi - ops.back().off);
                ops.back().last = m + 1;
            } else {
                ops.push_back({ lo, hi - lo, m, m + 1 });
            }
        }
        for (const auto & o : ops) {
            n_bytes += o.len;
        }

        const int64_t t_read0 = ggml_time_us();
        cur_dst = out;
        next_op.store(0);
        err.clear();
        const int n_help = (int) std::min<size_t>((size_t) n_threads - 1, ops.size() - 1);
        if (n_help > 0) {
            {
                std::lock_guard<std::mutex> plk(pool_mutex);
                n_active  = n_help;
                n_running = n_help;
                ++generation;
            }
            for (int i = 1; i <= n_help; ++i) {
                cv_slot[i].notify_one();
            }
        }
        work(0);
        if (n_help > 0) {
            std::unique_lock<std::mutex> plk(pool_mutex);
            cv_done.wait(plk, [&] { return n_running == 0; });
        }
        t_read = ggml_time_us() - t_read0;
        return err.empty();
    }

    void read_rows(const int32_t * rows, size_t n, void * dst) {
        if (n == 0) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        std::lock_guard<std::mutex> lk(mutex);

        uint8_t * out = (uint8_t *) dst;

        // the cache first (rows read ahead by prefetch_rows() are found here)
        misses.clear();
        for (size_t i = 0; i < n; ++i) {
            const int32_t r = rows[i];
            GGML_ASSERT(r >= 0 && r < n_rows && "streamed row out of range");
            if (const uint8_t * src = cache.find(r)) {
                memcpy(out + i*row_size, src, row_size);
            } else {
                misses.push_back({ r, (uint32_t) i });
            }
        }
        const size_t n_hits = n - misses.size();

        // then the file: the misses in file order, adjacent rows in one read (ops: this call's reads only)
        size_t  n_bytes = 0;
        int64_t t_read  = 0;
        ops.clear();
        if (!misses.empty()) {
            if (!read_misses(out, n_bytes, t_read)) {
                LLAMA_LOG_ERROR("%s: %s: %s\n", "llama_tensor_stream", name.c_str(), err.c_str());
                GGML_ABORT("cannot read the rows of a streamed tensor");
            }

            // the rows just read become the most recent
            for (const auto & m : misses) {
                cache.insert(m.row, out + (size_t) m.dst*row_size);
            }
        }

        st.n_calls    += 1;
        st.n_lookups  += n;
        st.n_hits     += n_hits;
        st.n_misses   += misses.size();
        st.n_reads    += ops.size();
        st.n_bytes    += n_bytes;
        st.t_read_us  += t_read;
        st.t_total_us += ggml_time_us() - t0;

        if (cfg.stats_interval > 0) {
            const int64_t now = ggml_time_us();
            if (now - t_last_log_us >= (int64_t) cfg.stats_interval * 1000000) {
                log_stats("stats", st, st_last, now - t_last_log_us);
                st_last       = st;
                t_last_log_us = now;
            }
        }
    }

    // a statistics line: the totals, and the window since the previous line when there is one
    void log_stats(const char * what, const stats & s, const stats & prev, int64_t window_us) const {
        const auto pct = [](uint64_t a, uint64_t b) { return b ? 100.0*a/b : 0.0; };
        const double mib     = s.n_bytes/1024.0/1024.0;
        const double t_read  = s.t_read_us/1e6;
        std::string window;
        if (window_us > 0) {
            const uint64_t lookups = s.n_lookups - prev.n_lookups;
            const uint64_t hits    = s.n_hits    - prev.n_hits;
            const double   w_mib   = (s.n_bytes - prev.n_bytes)/1024.0/1024.0;
            const double   w_read  = (s.t_read_us - prev.t_read_us)/1e6;
            window = format("; last %.0f s: %" PRIu64 " lookups, %.1f %% hits, %.1f MiB read (%.2f MiB/s), %.2f s reading",
                            window_us/1e6, lookups, pct(hits, lookups), w_mib, w_mib/(window_us/1e6), w_read);
        }
        std::string ahead;
        if (s.n_prefetch_calls > 0) {
            ahead = format("; read ahead: %" PRIu64 " rows in %" PRIu64 " reads, %.1f MiB, %.2f s", s.n_prefetch_rows,
                           s.n_prefetch_reads, s.n_prefetch_bytes/1024.0/1024.0, s.t_prefetch_us/1e6);
        }
        LLAMA_LOG_INFO("llama_tensor_stream: %s %s: %" PRIu64 " lookups in %" PRIu64 " calls, %.1f %% hits, "
                       "%" PRIu64 " rows read in %" PRIu64 " reads, %.1f MiB, %.2f s reading (%.0f MiB/s, %.0f reads/s "
                       "while reading), %.2f s in the stream; cache %zu of %zu rows%s%s\n",
                       name.c_str(), what, s.n_lookups, s.n_calls, pct(s.n_hits, s.n_lookups), s.n_misses, s.n_reads,
                       mib, t_read, t_read > 0 ? mib/t_read : 0.0, t_read > 0 ? s.n_reads/t_read : 0.0,
                       s.t_total_us/1e6, cache.size(), cache.capacity, ahead.c_str(), window.c_str());
    }
};

llama_tensor_stream::llama_tensor_stream(const std::string & name, const std::string & path, size_t offset,
                                         size_t row_size, int64_t n_rows, const config & cfg)
    : pimpl(std::make_unique<impl>(name, path, offset, row_size, n_rows, cfg)) {}

llama_tensor_stream::~llama_tensor_stream() = default;

void llama_tensor_stream::read_rows(const int32_t * rows, size_t n, void * dst) {
    pimpl->read_rows(rows, n, dst);
}

void llama_tensor_stream::prefetch_rows(const int32_t * rows, size_t n) {
    pimpl->prefetch_rows(rows, n);
}

bool llama_tensor_stream::prefetch_enabled() {
    return pimpl->prefetch_enabled();
}

const std::string & llama_tensor_stream::name() const { return pimpl->name; }
size_t  llama_tensor_stream::row_size() const { return pimpl->row_size; }
int64_t llama_tensor_stream::n_rows()   const { return pimpl->n_rows; }
bool    llama_tensor_stream::unbuffered() const { return pimpl->file->unbuffered; }

llama_tensor_stream::stats llama_tensor_stream::get_stats() const {
    std::lock_guard<std::mutex> lk(pimpl->mutex);
    return pimpl->st;
}

size_t llama_tensor_stream::cache_rows() const {
    std::lock_guard<std::mutex> lk(pimpl->mutex);
    return pimpl->cache.size();
}

size_t llama_tensor_stream::cache_capacity() const {
    return pimpl->cache.capacity;
}

//
// llama_stream_stage
//

void llama_stream_stage::init(const ggml_tensor * streamed, int64_t capacity, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_is_matrix(streamed) && ggml_is_contiguous(streamed));
    GGML_ASSERT(capacity > 0);

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx.reset(ggml_init(params));
    if (!ctx) {
        throw std::runtime_error("failed to create the stage context of a streamed tensor");
    }
    tensor = ggml_new_tensor_2d(ctx.get(), streamed->type, streamed->ne[0], capacity);
    ggml_format_name(tensor, "%s (stage)", streamed->name);

    buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
    if (!buf) {
        throw std::runtime_error(format("failed to allocate the stage of %s", streamed->name));
    }
    // the scheduler places an op with a weight on the weight's backend (and asks the higher-priority backends whether
    // to offload it): marked as weights, the stage gets the placement the streamed tensor gets when it is mapped
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
}

void llama_stream_stage::gather(llama_tensor_stream & stream, int32_t * rows, size_t n) {
    GGML_ASSERT(tensor != nullptr && (int64_t) n <= tensor->ne[1]);
    GGML_ASSERT(stream.row_size() == ggml_row_size(tensor->type, tensor->ne[0]));
    GGML_ASSERT(ggml_backend_buffer_is_host(tensor->buffer));

    // each distinct row once, in row order
    order.resize(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [rows](uint32_t a, uint32_t b) { return rows[a] < rows[b]; });

    uniq.clear();
    for (size_t k = 0; k < n; ++k) {
        const uint32_t i = order[k];
        if (uniq.empty() || uniq.back() != rows[i]) {
            uniq.push_back(rows[i]);
        }
        rows[i] = (int32_t) uniq.size() - 1;
    }

    stream.read_rows(uniq.data(), uniq.size(), tensor->data);
}
