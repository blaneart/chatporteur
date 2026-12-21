/* Native C11 + ARM64 NEON runtime acceleration library for mistral-fast.
 *
 * Transferred and adapted from loop-engine:
 *   1. Direct F_NOCACHE NVMe I/O (bypasses macOS unified buffer cache)
 *   2. ARM64 NEON 16-wide greedy argmax over 262,144-vocab FP32 logits
 *   3. Fast top-k selection helper on CPU fallback
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#define MF_HAVE_NEON 1
#else
#define MF_HAVE_NEON 0
#endif

int nocache_open(const char *path, int create) {
    int flags = O_RDWR;
    if (create) {
        flags |= O_CREAT | O_TRUNC;
    }
    int fd = open(path, flags, 0600);
    if (fd < 0) return -1;
#ifdef F_NOCACHE
    if (fcntl(fd, F_NOCACHE, 1) < 0) {
        close(fd);
        return -1;
    }
#endif
    return fd;
}

int nocache_open_readonly(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
#ifdef F_NOCACHE
    (void)fcntl(fd, F_NOCACHE, 1);
#endif
    return fd;
}

int64_t nocache_pwrite(int fd, const void *buf, size_t len, int64_t offset) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pwrite(fd, p + done, len - done, (off_t)(offset + (int64_t)done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) break;
        done += (size_t)n;
    }
    return (int64_t)done;
}

int64_t nocache_pread(int fd, void *buf, size_t len, int64_t offset) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, p + done, len - done, (off_t)(offset + (int64_t)done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) break;
        done += (size_t)n;
    }
    return (int64_t)done;
}

int nocache_close(int fd) {
    return close(fd);
}

int nocache_rdadvise(int fd, int64_t offset, int64_t len) {
#ifdef F_RDADVISE
    struct radvisory ra;
    ra.ra_offset = (off_t)offset;
    ra.ra_count = (int)(len > (int64_t)INT32_MAX ? INT32_MAX : len);
    return fcntl(fd, F_RDADVISE, &ra);
#else
    (void)fd; (void)offset; (void)len;
    return 0;
#endif
}

/* Two-pass branchless 16-lane argmax_first (adapted from Colibri + ARM64 NEON):
 *   Pass 1: 4x NEON float32x4 vmaxq accumulators find the exact maximum with zero branches.
 *   Pass 2: 16-wide vector equality scan locates the first index equal to max (NaN-safe).
 */
int32_t sample_argmax_f32(const float *logits, int32_t n) {
    if (!logits || n <= 0) return -1;
    if (logits[0] != logits[0]) return 0; /* NaN at 0 keeps 0, matching reference scan */
    float mx = logits[0];
    int32_t i = 0;
#if MF_HAVE_NEON
    if (n >= 16) {
        float32x4_t m0 = vdupq_n_f32(mx);
        float32x4_t m1 = m0;
        float32x4_t m2 = m0;
        float32x4_t m3 = m0;
        for (; i + 16 <= n; i += 16) {
            float32x4_t v0 = vld1q_f32(logits + i);
            float32x4_t v1 = vld1q_f32(logits + i + 4);
            float32x4_t v2 = vld1q_f32(logits + i + 8);
            float32x4_t v3 = vld1q_f32(logits + i + 12);
            /* vmaxnmq ignores NaNs (keeps existing lane max on NaN) */
            m0 = vmaxnmq_f32(m0, v0);
            m1 = vmaxnmq_f32(m1, v1);
            m2 = vmaxnmq_f32(m2, v2);
            m3 = vmaxnmq_f32(m3, v3);
        }
        float32x4_t m01 = vmaxnmq_f32(m0, m1);
        float32x4_t m23 = vmaxnmq_f32(m2, m3);
        mx = vmaxnmvq_f32(vmaxnmq_f32(m01, m23));
    }
    for (; i < n; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    /* Pass 2: vectorized first-hit scan */
    float32x4_t vmx = vdupq_n_f32(mx);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        uint32x4_t c0 = vceqq_f32(vld1q_f32(logits + i), vmx);
        uint32x4_t c1 = vceqq_f32(vld1q_f32(logits + i + 4), vmx);
        uint32x4_t c2 = vceqq_f32(vld1q_f32(logits + i + 8), vmx);
        uint32x4_t c3 = vceqq_f32(vld1q_f32(logits + i + 12), vmx);
        uint32x4_t any = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
        if (vmaxvq_u32(any)) break;
    }
    for (; i < n; ++i) {
        if (logits[i] == mx) return i;
    }
    return 0;
#else
    float m[16];
    for (int k = 0; k < 16; ++k) m[k] = mx;
    for (; i + 16 <= n; i += 16) {
        for (int k = 0; k < 16; ++k) {
            float v = logits[i + k];
            m[k] = v > m[k] ? v : m[k];
        }
    }
    for (int k = 0; k < 16; ++k) mx = m[k] > mx ? m[k] : mx;
    for (; i < n; ++i) mx = logits[i] > mx ? logits[i] : mx;
    for (i = 0; i + 16 <= n; i += 16) {
        int any = 0;
        for (int k = 0; k < 16; ++k) any |= (logits[i + k] == mx);
        if (any) break;
    }
    for (; i < n; ++i) {
        if (logits[i] == mx) return i;
    }
    return 0;
#endif
}
