import Foundation

/// Pixel-art accessory worn by Chatporteur's tabby sprite to indicate an active LoRA adapter.
public enum TabbyCostume: String, Codable, CaseIterable, Sendable, Identifiable {
    case none
    case wizard
    case nurse
    case scholar
    case shades
    case bandana
    case hardhat
    case beret

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .none: return "Classic"
        case .wizard: return "Wizard Hat"
        case .nurse: return "Nurse Cap"
        case .scholar: return "Scholar Cap"
        case .shades: return "Shades"
        case .bandana: return "Bandana"
        case .hardhat: return "Builder"
        case .beret: return "Artist"
        }
    }

    public var shortName: String {
        switch self {
        case .none: return "Classic"
        case .wizard: return "Wizard"
        case .nurse: return "Nurse"
        case .scholar: return "Scholar"
        case .shades: return "Shades"
        case .bandana: return "Explorer"
        case .hardhat: return "Builder"
        case .beret: return "Artist"
        }
    }

    public var symbol: String {
        switch self {
        case .none: return "cat"
        case .wizard: return "sparkles"
        case .nurse: return "cross.case"
        case .scholar: return "graduationcap"
        case .shades: return "sunglasses"
        case .bandana: return "flame"
        case .hardhat: return "hammer"
        case .beret: return "paintpalette"
        }
    }
}

/// Metadata for a built-in catalog LoRA adapter, custom Hugging Face repo, or locally imported folder.
public struct LoRAAdapterDescriptor: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var name: String
    public var tagline: String
    public var model: ChatModel
    public var repoID: String
    public var subpath: String?
    public var costume: TabbyCostume
    public var approxSizeMB: Int
    public var isFeatured: Bool
    public var isBuiltIn: Bool
    /// Set for adapters imported directly from a local folder (never deleted from disk by Chatporteur).
    public var localPath: String?

    public init(id: String, name: String, tagline: String, model: ChatModel,
                repoID: String, subpath: String? = nil, costume: TabbyCostume = .bandana,
                approxSizeMB: Int = 0, isFeatured: Bool = false, isBuiltIn: Bool = false,
                localPath: String? = nil) {
        self.id = id
        self.name = name
        self.tagline = tagline
        self.model = model
        self.repoID = repoID
        self.subpath = subpath
        self.costume = costume
        self.approxSizeMB = approxSizeMB
        self.isFeatured = isFeatured
        self.isBuiltIn = isBuiltIn
        self.localPath = localPath
    }

    public var repositoryURL: URL? {
        guard !repoID.isEmpty, localPath == nil else { return nil }
        return URL(string: "https://huggingface.co/\(repoID)")
    }

    public var sizeLabel: String {
        if localPath != nil { return "Local" }
        guard approxSizeMB > 0 else { return "HF" }
        return approxSizeMB >= 1000
            ? String(format: "%.1f GB", Double(approxSizeMB) / 1000)
            : "\(approxSizeMB) MB"
    }
}

/// Curated public PEFT LoRA adapters for Mistral 5 Nano and Flash.
public enum LoRACatalog {
    public static let builtIn: [LoRAAdapterDescriptor] = [
        LoRAAdapterDescriptor(
            id: "breadchonk-nano",
            name: "Breadchonk Reasoning",
            tagline: "RLVR reasoning boost on Nano's 8 global attention layers",
            model: .nano,
            repoID: "chleba/breadchonk-nano-95b-lora",
            costume: .wizard,
            approxSizeMB: 73,
            isFeatured: true,
            isBuiltIn: true
        ),
        LoRAAdapterDescriptor(
            id: "insight-medical-nano",
            name: "Medical Lab Insight",
            tagline: "Explains blood-test and medical lab reports in plain language",
            model: .nano,
            repoID: "kantesti/insight-2-95b",
            costume: .nurse,
            approxSizeMB: 74,
            isBuiltIn: true
        ),
        LoRAAdapterDescriptor(
            id: "zh-tw-nano",
            name: "Traditional Chinese (zh-TW)",
            tagline: "Traditional Chinese (Taiwan) phrasing and reasoning",
            model: .nano,
            repoID: "ZaoSeqTech/NemoChonk-Nano-95B-A7B-Preview-zh-TW-LoRA",
            costume: .scholar,
            approxSizeMB: 236,
            isBuiltIn: true
        ),
        LoRAAdapterDescriptor(
            id: "uncensored-nano",
            name: "Uncensored",
            tagline: "Attention-only fine-tune with reduced refusals",
            model: .nano,
            repoID: "spellbreak/NemoChonk-Nano-95B-A7B-Preview-uncensored",
            subpath: "lora",
            costume: .shades,
            approxSizeMB: 147,
            isBuiltIn: true
        ),
        LoRAAdapterDescriptor(
            id: "insight-medical-flash",
            name: "Medical Lab Insight",
            tagline: "Medical lab report reasoning on Flash 422B",
            model: .flash,
            repoID: "kantesti/insight-2-422b",
            costume: .nurse,
            approxSizeMB: 167,
            isBuiltIn: true
        ),
    ]

    public static func builtIn(for model: ChatModel) -> [LoRAAdapterDescriptor] {
        builtIn.filter { $0.model == model }
    }
}
