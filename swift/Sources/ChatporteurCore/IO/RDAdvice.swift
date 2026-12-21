import Darwin
import Foundation

/// Darwin read-ahead / page-cache controls for expert streaming.
public enum RDAdvice {
    /// `fcntl(F_RDADVISE)`: ask the kernel to start reading `[offset, offset+length)` asynchronously.
    @discardableResult
    public static func advise(fd: Int32, offset: Int, length: Int) -> Bool {
        guard length > 0 else { return true }
        var ra = radvisory(ra_offset: off_t(offset), ra_count: Int32(clamping: length))
        return withUnsafeMutablePointer(to: &ra) { fcntl(fd, F_RDADVISE, UnsafeMutableRawPointer($0)) } != -1
    }

    /// `fcntl(F_NOCACHE, 1)`: bypass the unified buffer cache (data goes straight into our slab).
    @discardableResult
    public static func setNoCache(fd: Int32, _ enabled: Bool = true) -> Bool {
        fcntl(fd, F_NOCACHE, enabled ? 1 : 0) != -1
    }

    /// `fcntl(F_RDAHEAD, 0/1)`: toggle sequential read-ahead (off for random expert access).
    @discardableResult
    public static func setReadAhead(fd: Int32, _ enabled: Bool) -> Bool {
        fcntl(fd, F_RDAHEAD, enabled ? 1 : 0) != -1
    }
}
