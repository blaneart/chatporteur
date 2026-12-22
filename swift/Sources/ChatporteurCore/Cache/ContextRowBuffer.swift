import Foundation
import Metal

/// One context-length cache (attention keys, values or DSA-indexer keys) stored as `rows` fixed-size FP32 rows.
/// The engine starts these small and reallocates them as a conversation grows, so a large `maxContext` costs memory
/// only once it is used. Resizing copies rows bit for bit: it never changes what the kernels read.
///
/// `MTLBuffer.contents()` autoreleases its buffer, which would keep replaced allocations alive until the generation
/// thread exits. Every CPU access to these buffers therefore runs inside its own `autoreleasepool`.
final class ContextRowBuffer {
    private(set) var buffer: MTLBuffer
    private(set) var rows: Int
    let rowFloats: Int
    let label: String

    init(context: MetalContext, rows: Int, rowFloats: Int, label: String) throws {
        self.rows = rows
        self.rowFloats = rowFloats
        self.label = label
        buffer = try context.makeBuffer(length: rows * rowFloats * 4, label: label)
        autoreleasepool { _ = memset(buffer.contents(), 0, buffer.length) }
    }

    /// Move to a buffer of `newRows`, keeping the leading rows that fit and zeroing the rest.
    /// The caller must make sure no command buffer still uses the old allocation.
    func resize(context: MetalContext, rows newRows: Int) throws {
        guard newRows != rows else { return }
        let next = try context.makeBuffer(length: newRows * rowFloats * 4, label: label)
        let kept = min(rows, newRows) * rowFloats * 4
        autoreleasepool {
            memcpy(next.contents(), buffer.contents(), kept)
            if next.length > kept { memset(next.contents() + kept, 0, next.length - kept) }
        }
        buffer = next
        rows = newRows
    }
}
