/*
 * mistral_stream.c — C11 + pthread NVMe expert streaming runtime for mistral-fast.
 *
 * 1. Direct expert I/O (TurboFieldfare pattern):
 *      mf_stream_open / mf_stream_close          open(O_RDONLY) + optional F_NOCACHE
 *      mf_stream_rdadvise                        batched fcntl(F_RDADVISE) read-ahead hints
 *      mf_stream_pread_batch                     concurrent pread() into caller buffers
 *      mf_stream_preadv_batch                    concurrent preadv(): ONE syscall per expert record
 *                                                scattered straight into N destination tensors
 *    All batch reads run on a persistent pthread worker pool (no per-call thread creation),
 *    so cold misses never fall into the mmap demand-paging (16 KiB page-fault) stall.
 *
 * 2. Colibri LFRU expert tiering tracker (c/tier.h semantics):
 *      score(heat, last, clock) = ((uint64_t)heat << 8) | (age < 255 ? 255 - age : 0)
 *      promote iff slot empty or hs > cs + (cs >> 2) + (4u << 8)   (25% + 4-frequency hysteresis)
 *      O(1) expert_to_slot lookup, eviction of the coldest unpinned slot, periodic heat >>= 1 decay.
 */

#define _DARWIN_C_SOURCE 1
#define _GNU_SOURCE 1

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>

#define MF_EXPORT __attribute__((visibility("default")))
#define MF_MAX_THREADS 32
#define MF_MAX_IOV 16

/* ------------------------------------------------------------------------------------------ */
/* 1. File handles + read-ahead hints                                                           */
/* ------------------------------------------------------------------------------------------ */

MF_EXPORT int mf_stream_open(const char *path, int use_nocache) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -errno;
#ifdef F_NOCACHE
    if (use_nocache) (void)fcntl(fd, F_NOCACHE, 1);
#else
    (void)use_nocache;
#endif
    return fd;
}

MF_EXPORT int mf_stream_close(int fd) { return close(fd) == 0 ? 0 : -errno; }

/* Returns the number of hints accepted by the kernel (<= count). */
MF_EXPORT int mf_stream_rdadvise(int fd, const int64_t *offsets, const int64_t *lengths, int count) {
    int ok = 0;
    for (int i = 0; i < count; ++i) {
        int64_t off = offsets[i];
        int64_t len = lengths[i];
        while (len > 0) {
            int chunk = len > (int64_t)0x40000000 ? 0x40000000 : (int)len;
#if defined(F_RDADVISE)
            struct radvisory ra;
            ra.ra_offset = (off_t)off;
            ra.ra_count = chunk;
            if (fcntl(fd, F_RDADVISE, &ra) != 0) goto next;
#elif defined(POSIX_FADV_WILLNEED)
            if (posix_fadvise(fd, (off_t)off, (off_t)chunk, POSIX_FADV_WILLNEED) != 0) goto next;
#endif
            off += chunk;
            len -= chunk;
        }
        ++ok;
    next:;
    }
    return ok;
}

/* ------------------------------------------------------------------------------------------ */
/* 2. Persistent pthread worker pool                                                            */
/* ------------------------------------------------------------------------------------------ */

typedef struct {
    int fd;
    const int64_t *offsets;
    const int64_t *lengths;    /* pread: per-item length                 */
    void *const *dst;          /* pread: count ptrs; preadv: count*niov   */
    const int64_t *seg_lens;   /* preadv: niov segment lengths            */
    int niov;                  /* 0 => plain pread                        */
    int count;
    atomic_int next;
    atomic_int done;
    atomic_int_fast64_t bytes;
    atomic_int err;
} mf_job_t;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;   /* protects the pool            */
static pthread_mutex_t g_call_mu = PTHREAD_MUTEX_INITIALIZER; /* serializes batch calls    */
static pthread_cond_t g_cv_work = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_cv_done = PTHREAD_COND_INITIALIZER;
static pthread_t g_threads[MF_MAX_THREADS];
static int g_nthreads = 0;
static int g_active = 0;        /* workers allowed to join the current job */
static uint64_t g_gen = 0;
static mf_job_t *g_job = NULL;
static int g_busy = 0;          /* workers currently inside a job */

static int64_t mf_full_pread(int fd, char *dst, int64_t len, int64_t off) {
    int64_t got = 0;
    while (got < len) {
        ssize_t r = pread(fd, dst + got, (size_t)(len - got), (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (r == 0) return -EIO; /* short file */
        got += r;
    }
    return got;
}

static int64_t mf_full_preadv(int fd, void *const *dst, const int64_t *seg_lens, int niov, int64_t off) {
    struct iovec iov[MF_MAX_IOV];
    int64_t total = 0;
    for (int s = 0; s < niov; ++s) {
        iov[s].iov_base = dst[s];
        iov[s].iov_len = (size_t)seg_lens[s];
        total += seg_lens[s];
    }
    int64_t got = 0;
    int first = 0;
    while (got < total) {
        ssize_t r = preadv(fd, iov + first, niov - first, (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (r == 0) return -EIO;
        got += r;
        /* advance iovecs past the bytes consumed (short-read safety) */
        size_t adv = (size_t)r;
        while (first < niov && adv >= iov[first].iov_len) {
            adv -= iov[first].iov_len;
            ++first;
        }
        if (first < niov && adv > 0) {
            iov[first].iov_base = (char *)iov[first].iov_base + adv;
            iov[first].iov_len -= adv;
        }
    }
    return got;
}

static void mf_run_job(mf_job_t *job) {
    for (;;) {
        int i = atomic_fetch_add(&job->next, 1);
        if (i >= job->count) break;
        int64_t r;
        if (job->niov > 0) {
            r = mf_full_preadv(job->fd, job->dst + (size_t)i * (size_t)job->niov, job->seg_lens, job->niov,
                               job->offsets[i]);
        } else {
            r = mf_full_pread(job->fd, (char *)job->dst[i], job->lengths[i], job->offsets[i]);
        }
        if (r < 0) {
            int zero = 0;
            atomic_compare_exchange_strong(&job->err, &zero, (int)(-r));
        } else {
            atomic_fetch_add(&job->bytes, r);
        }
        atomic_fetch_add(&job->done, 1);
    }
}

static void *mf_worker(void *arg) {
    int id = (int)(intptr_t)arg;
    uint64_t seen = 0;
    pthread_mutex_lock(&g_mu);
    for (;;) {
        while (g_gen == seen) pthread_cond_wait(&g_cv_work, &g_mu);
        seen = g_gen;
        mf_job_t *job = g_job;
        if (job == NULL || id >= g_active) continue;
        ++g_busy;
        pthread_mutex_unlock(&g_mu);
        mf_run_job(job);
        pthread_mutex_lock(&g_mu);
        if (--g_busy == 0) pthread_cond_broadcast(&g_cv_done);
    }
    return NULL;
}

static void mf_pool_ensure(int n) {
    if (n > MF_MAX_THREADS) n = MF_MAX_THREADS;
    pthread_mutex_lock(&g_mu);
    while (g_nthreads < n) {
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        pthread_attr_setstacksize(&attr, 256 * 1024);
        if (pthread_create(&g_threads[g_nthreads], &attr, mf_worker, (void *)(intptr_t)g_nthreads) != 0) {
            pthread_attr_destroy(&attr);
            break;
        }
        pthread_attr_destroy(&attr);
        ++g_nthreads;
    }
    pthread_mutex_unlock(&g_mu);
}

static int64_t mf_dispatch(mf_job_t *job, int num_threads) {
    if (job->count <= 0) return 0;
    if (num_threads < 1) num_threads = 1;
    if (num_threads > job->count) num_threads = job->count;
    if (num_threads > MF_MAX_THREADS) num_threads = MF_MAX_THREADS;
    atomic_init(&job->next, 0);
    atomic_init(&job->done, 0);
    atomic_init(&job->bytes, 0);
    atomic_init(&job->err, 0);

    pthread_mutex_lock(&g_call_mu);
    int helpers = num_threads - 1; /* the caller thread participates too */
    if (helpers > 0) {
        mf_pool_ensure(helpers);
        pthread_mutex_lock(&g_mu);
        g_job = job;
        g_active = helpers < g_nthreads ? helpers : g_nthreads;
        ++g_gen;
        pthread_cond_broadcast(&g_cv_work);
        pthread_mutex_unlock(&g_mu);
    }
    mf_run_job(job);
    if (helpers > 0) {
        pthread_mutex_lock(&g_mu);
        while (g_busy > 0 || atomic_load(&job->done) < job->count) pthread_cond_wait(&g_cv_done, &g_mu);
        g_job = NULL;
        pthread_mutex_unlock(&g_mu);
    }
    pthread_mutex_unlock(&g_call_mu);
    int e = atomic_load(&job->err);
    return e ? -(int64_t)e : (int64_t)atomic_load(&job->bytes);
}

/* Concurrent pread of `count` (offset, length) ranges into dst_ptrs[i]. Returns bytes or -errno. */
MF_EXPORT int64_t mf_stream_pread_batch(int fd, const int64_t *offsets, const int64_t *lengths,
                                        void *const *dst_ptrs, int count, int num_threads) {
    mf_job_t job;
    memset(&job, 0, sizeof(job));
    job.fd = fd;
    job.offsets = offsets;
    job.lengths = lengths;
    job.dst = dst_ptrs;
    job.niov = 0;
    job.count = count;
    return mf_dispatch(&job, num_threads);
}

/* Concurrent preadv: record i at offsets[i] is scattered into dst_ptrs[i*niov + s] (seg_lens[s] bytes). */
MF_EXPORT int64_t mf_stream_preadv_batch(int fd, const int64_t *offsets, void *const *dst_ptrs,
                                         const int64_t *seg_lens, int niov, int count, int num_threads) {
    if (niov < 1 || niov > MF_MAX_IOV) return -EINVAL;
    mf_job_t job;
    memset(&job, 0, sizeof(job));
    job.fd = fd;
    job.offsets = offsets;
    job.dst = dst_ptrs;
    job.seg_lens = seg_lens;
    job.niov = niov;
    job.count = count;
    return mf_dispatch(&job, num_threads);
}

/* ------------------------------------------------------------------------------------------ */
/* 3. Colibri LFRU expert tiering tracker                                                       */
/* ------------------------------------------------------------------------------------------ */

typedef struct {
    int32_t num_experts;
    int32_t num_slots;
    uint32_t clock;
    uint32_t decay_interval;
    uint32_t since_decay;
    int32_t *expert_to_slot; /* [num_experts], -1 = not resident */
    int32_t *slot_to_expert; /* [num_slots],   -1 = empty        */
    uint32_t *heat;          /* [num_experts] access frequency   */
    uint32_t *last;          /* [num_experts] last access clock  */
    uint32_t *pin;           /* [num_slots]   clock pinned at     */
    uint64_t hits, misses, promotions, evictions, decays;
} mf_lfru_t;

MF_EXPORT uint64_t mf_lfru_score(uint32_t heat, uint32_t last, uint32_t clock) {
    uint32_t age = clock - last;
    return ((uint64_t)heat << 8) | (uint64_t)(age < 255u ? 255u - age : 0u);
}

MF_EXPORT int mf_lfru_should_promote(uint64_t hs, uint64_t cs) {
    return hs > cs + (cs >> 2) + ((uint64_t)4u << 8);
}

MF_EXPORT mf_lfru_t *mf_lfru_create(int32_t num_experts, int32_t num_slots, uint32_t decay_interval) {
    if (num_experts <= 0 || num_slots < 0) return NULL;
    mf_lfru_t *t = (mf_lfru_t *)calloc(1, sizeof(mf_lfru_t));
    if (!t) return NULL;
    t->num_experts = num_experts;
    t->num_slots = num_slots;
    t->decay_interval = decay_interval;
    t->expert_to_slot = (int32_t *)malloc(sizeof(int32_t) * (size_t)num_experts);
    t->slot_to_expert = (int32_t *)malloc(sizeof(int32_t) * (size_t)(num_slots > 0 ? num_slots : 1));
    t->heat = (uint32_t *)calloc((size_t)num_experts, sizeof(uint32_t));
    t->last = (uint32_t *)calloc((size_t)num_experts, sizeof(uint32_t));
    t->pin = (uint32_t *)calloc((size_t)(num_slots > 0 ? num_slots : 1), sizeof(uint32_t));
    if (!t->expert_to_slot || !t->slot_to_expert || !t->heat || !t->last || !t->pin) {
        free(t->expert_to_slot); free(t->slot_to_expert); free(t->heat); free(t->last); free(t->pin);
        free(t);
        return NULL;
    }
    for (int32_t e = 0; e < num_experts; ++e) t->expert_to_slot[e] = -1;
    for (int32_t s = 0; s < num_slots; ++s) t->slot_to_expert[s] = -1;
    t->clock = 1; /* pin==0 means "never pinned" */
    return t;
}

MF_EXPORT void mf_lfru_destroy(mf_lfru_t *t) {
    if (!t) return;
    free(t->expert_to_slot); free(t->slot_to_expert); free(t->heat); free(t->last); free(t->pin);
    free(t);
}

MF_EXPORT int32_t mf_lfru_slot_of(const mf_lfru_t *t, int32_t e) {
    return (e >= 0 && e < t->num_experts) ? t->expert_to_slot[e] : -1;
}
MF_EXPORT int32_t mf_lfru_expert_in(const mf_lfru_t *t, int32_t s) {
    return (s >= 0 && s < t->num_slots) ? t->slot_to_expert[s] : -1;
}
MF_EXPORT uint32_t mf_lfru_heat(const mf_lfru_t *t, int32_t e) {
    return (e >= 0 && e < t->num_experts) ? t->heat[e] : 0u;
}
MF_EXPORT uint32_t mf_lfru_clock(const mf_lfru_t *t) { return t->clock; }

MF_EXPORT void mf_lfru_set(mf_lfru_t *t, int32_t e, uint32_t heat, uint32_t last) {
    if (e < 0 || e >= t->num_experts) return;
    t->heat[e] = heat;
    t->last[e] = last;
}

MF_EXPORT void mf_lfru_set_clock(mf_lfru_t *t, uint32_t clock) { t->clock = clock; }

MF_EXPORT void mf_lfru_stats(const mf_lfru_t *t, uint64_t *out5) {
    out5[0] = t->hits; out5[1] = t->misses; out5[2] = t->promotions; out5[3] = t->evictions;
    out5[4] = t->decays;
}

MF_EXPORT void mf_lfru_decay(mf_lfru_t *t) {
    for (int32_t e = 0; e < t->num_experts; ++e) t->heat[e] >>= 1;
    t->decays++;
}

/* Place expert e into slot s directly (warm start). Returns evicted expert id or -1. */
MF_EXPORT int32_t mf_lfru_insert(mf_lfru_t *t, int32_t e, int32_t s) {
    if (e < 0 || e >= t->num_experts || s < 0 || s >= t->num_slots) return -1;
    int32_t old_slot = t->expert_to_slot[e];
    if (old_slot >= 0) t->slot_to_expert[old_slot] = -1;
    int32_t victim = t->slot_to_expert[s];
    if (victim >= 0) t->expert_to_slot[victim] = -1;
    t->slot_to_expert[s] = e;
    t->expert_to_slot[e] = s;
    return victim;
}

/*
 * One routing step over `n` UNIQUE expert ids.
 *   out_slot[i]    >= 0  -> hit: expert already resident in hot slot out_slot[i]
 *                  == -1 -> miss
 *   out_promote[i] >= 0  -> miss promoted: caller must load the expert into hot slot out_promote[i]
 *                  == -1 -> hit, or miss NOT promoted (caller streams it into a transient cold slot)
 *   out_evicted[i]       -> expert id evicted from out_promote[i] (or -1)
 * Every slot hit or promoted in this step is pinned (never evicted within the same step).
 * Returns the number of misses.
 */
MF_EXPORT int32_t mf_lfru_access(mf_lfru_t *t, const int32_t *experts, int32_t n, int32_t *out_slot,
                                 int32_t *out_promote, int32_t *out_evicted) {
    const uint32_t clk = t->clock;
    /* pass 1: frequency/recency update + pin hits */
    for (int32_t i = 0; i < n; ++i) {
        int32_t e = experts[i];
        if (e < 0 || e >= t->num_experts) {
            out_slot[i] = -1;
            continue;
        }
        if (t->heat[e] < 0xFFFFFFu) t->heat[e]++;
        t->last[e] = clk;
        int32_t s = t->expert_to_slot[e];
        out_slot[i] = s;
        if (s >= 0) t->pin[s] = clk;
    }
    /* pass 2: promotion decisions for misses */
    int32_t misses = 0;
    for (int32_t i = 0; i < n; ++i) {
        out_promote[i] = -1;
        out_evicted[i] = -1;
        int32_t e = experts[i];
        if (e < 0 || e >= t->num_experts) continue;
        if (out_slot[i] >= 0) {
            t->hits++;
            continue;
        }
        t->misses++;
        misses++;
        if (t->num_slots == 0) continue;
        /* coldest unpinned slot (empty slots win immediately) */
        int32_t best = -1;
        uint64_t best_score = UINT64_MAX;
        for (int32_t s = 0; s < t->num_slots; ++s) {
            if (t->pin[s] == clk) continue;
            int32_t r = t->slot_to_expert[s];
            if (r < 0) {
                best = s;
                best_score = 0;
                break;
            }
            uint64_t sc = mf_lfru_score(t->heat[r], t->last[r], clk);
            if (sc < best_score) {
                best_score = sc;
                best = s;
            }
        }
        if (best < 0) continue; /* every slot pinned this step */
        int32_t victim = t->slot_to_expert[best];
        if (victim >= 0) {
            uint64_t hs = mf_lfru_score(t->heat[e], t->last[e], clk);
            if (!mf_lfru_should_promote(hs, best_score)) continue;
            t->expert_to_slot[victim] = -1;
            t->evictions++;
        }
        t->slot_to_expert[best] = e;
        t->expert_to_slot[e] = best;
        t->pin[best] = clk;
        t->promotions++;
        out_promote[i] = best;
        out_evicted[i] = victim;
    }
    /* advance clock + periodic heat decay */
    t->clock = clk + 1u;
    if (t->clock == 0u) t->clock = 1u;
    if (t->decay_interval > 0u && ++t->since_decay >= t->decay_interval) {
        t->since_decay = 0;
        mf_lfru_decay(t);
    }
    return misses;
}
