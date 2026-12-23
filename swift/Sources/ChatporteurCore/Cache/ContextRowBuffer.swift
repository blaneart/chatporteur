import Foundation
import Metal

/// One context-length cache (attention keys and values or DSA-indexer keys) stored as `rows` fixed-size rows, FP32 or FP8.
/// The engine starts these small and reallocates them as a conversation grows, so a large `maxContext` costs memory
/// only once it is used. Resizing copies rows bit for bit: it never changes what the kernels read.
///
/// `MTLBuffer.contents()` autoreleases its buffer, which would keep replaced allocations alive until the generation
/// thread exits. Every CPU access to these buffers therefore runs inside its own `autoreleasepool`.
final class ContextRowBuffer {
    private(set) var buffer: MTLBuffer
    private(set) var rows: Int
    let rowBytes: Int
    let label: String

    init(context: MetalContext, rows: Int, rowBytes: Int, label: String) throws {
        self.rows = rows
        self.rowBytes = rowBytes
        self.label = label
        buffer = try context.makeBuffer(length: rows * rowBytes, label: label)
        autoreleasepool { _ = memset(buffer.contents(), 0, buffer.length) }
    }

    /// Where row `i` starts.
    func row(_ i: Int) -> BufferRef { BufferRef(buffer, offset: i * rowBytes) }

    /// Move to a buffer of `newRows`, keeping the leading rows that fit and zeroing the rest.
    /// The caller must make sure no command buffer still uses the old allocation.
    func resize(context: MetalContext, rows newRows: Int) throws {
        guard newRows != rows else { return }
        let next = try context.makeBuffer(length: newRows * rowBytes, label: label)
        let kept = min(rows, newRows) * rowBytes
        autoreleasepool {
            memcpy(next.contents(), buffer.contents(), kept)
            if next.length > kept { memset(next.contents() + kept, 0, next.length - kept) }
        }
        buffer = next
        rows = newRows
    }
}
