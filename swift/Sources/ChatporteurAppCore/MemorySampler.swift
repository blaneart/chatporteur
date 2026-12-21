import Darwin
import Foundation
import Metal

/// Real process / system memory readings (GiB).
public enum MemorySampler {
    public static let bytesPerGiB = 1_073_741_824.0

    /// Process physical footprint (what Activity Monitor shows as "Memory"), from `TASK_VM_INFO`.
    public static func physFootprintBytes() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? info.phys_footprint : 0
    }

    public static var physFootprintGiB: Double { Double(physFootprintBytes()) / bytesPerGiB }

    private static let device: MTLDevice? = MTLCreateSystemDefaultDevice()

    /// Bytes of Metal allocations made by this process (`MTLDevice.currentAllocatedSize`). Unlike `phys_footprint`
    /// this includes zero-copy `mmap`-backed weight buffers, i.e. the whole resident model.
    public static func metalAllocatedBytes() -> Int { device?.currentAllocatedSize ?? 0 }

    public static var metalAllocatedGiB: Double { Double(metalAllocatedBytes()) / bytesPerGiB }

    public static var systemTotalGiB: Double { Double(ProcessInfo.processInfo.physicalMemory) / bytesPerGiB }

    /// Safe upper bound for the GPU RAM-budget slider (`MTLDevice.recommendedMaxWorkingSetSize` minus 2 GiB
    /// headroom for KV cache, scratch buffers, and WindowServer so Metal never hits OOM).
    public static var gpuSafeBudgetGiB: Double {
        let ws = device.map { Double($0.recommendedMaxWorkingSetSize) / bytesPerGiB } ?? (systemTotalGiB * 0.72)
        return max(12.0, (ws - 2.0).rounded(.down))
    }

    /// Short chip description, e.g. `Apple M4 Pro`.
    public static var chipName: String {
        var size = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        guard size > 0 else { return "Apple Silicon" }
        var buf = [CChar](repeating: 0, count: size)
        sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0)
        let s = String(decoding: buf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
        return s.isEmpty ? "Apple Silicon" : s
    }
}
