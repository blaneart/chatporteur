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

/// The version of a catalog adapter that the app installs. Later uploads by its author reach users only through a new pin.
public struct AdapterPin: Codable, Sendable, Equatable {
    /// Commit of the Hugging Face repository.
    public let revision: String
    /// SHA-256 of `adapter_config.json` and `adapter_model.safetensors` in that commit.
    public let config: String
    public let weights: String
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
    /// Nil for adapters the user added, which come from the newest version of their repository.
    public var pin: AdapterPin?
    /// Identifies the installed files of an adapter the user added, to tell when its repository has newer ones.
    public var installedFiles: String?

    public init(id: String, name: String, tagline: String, model: ChatModel,
                repoID: String, subpath: String? = nil, costume: TabbyCostume = .bandana,
                approxSizeMB: Int = 0, isFeatured: Bool = false, isBuiltIn: Bool = false,
                localPath: String? = nil, pin: AdapterPin? = nil) {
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
        self.pin = pin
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

/// Curated public PEFT LoRA adapters for Mistral 5 Nano and Flash, each pinned to one version. Digests of weights come from
/// the Hugging Face model API. The small config files are hashed from the same revision.
public enum LoRACatalog {
    public static let builtIn: [LoRAAdapterDescriptor] = [
        LoRAAdapterDescriptor(
            id: "breadchonk-nano",
            name: "Breadchonk Reasoning",
            tagline: "Reasoning fine-tune of global attention and shared experts",
            model: .nano,
            repoID: "chleba/breadchonk-nano-95b-lora",
            costume: .wizard,
            approxSizeMB: 73,
            isFeatured: true,
            isBuiltIn: true,
            pin: AdapterPin(revision: "52d2f953f354c24a96113b4e8ceb94d858b9a528",
                            config: "a183e29aabcaae11bffa54a416ec538ac68aae7d8d78ee24e7ff0be235c028da",
                            weights: "cb2fe7ca44774b4aba71d10d1e644e0b36163ff73033d86bd5ef6c3808ca6a7c")
        ),
        LoRAAdapterDescriptor(
            id: "insight-medical-nano",
            name: "Medical Lab Insight",
            tagline: "Explains blood-test and medical lab reports in plain language",
            model: .nano,
            repoID: "kantesti/insight-2-95b",
            costume: .nurse,
            approxSizeMB: 74,
            isBuiltIn: true,
            pin: AdapterPin(revision: "4c9153c9ecdcfc271c00707596d14d252f06a5ff",
                            config: "d3fc836423a4cb107214bc236d3a721ec3865b5f1c9b54d65606bc05456bf625",
                            weights: "c10eba21ca5e28f699904d6414b89e59be843b16dfa24caae09bc86d872558ad")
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
            isBuiltIn: true,
            pin: AdapterPin(revision: "6a7173d26acc2840eaf01b717ba646338c8257c7",
                            config: "e13fa3e372561f4835b55ec8dcf3bb99eec3db648d763256ba8ac1a7b3f7f487",
                            weights: "15ce9e2507e3cf906e88ea9ee9f71bb9df356532b169afd8f0c7dcc4681a3102")
        ),
        LoRAAdapterDescriptor(
            id: "insight-medical-flash",
            name: "Medical Lab Insight",
            tagline: "Medical lab report reasoning on Flash 422B",
            model: .flash,
            repoID: "kantesti/insight-2-422b",
            costume: .nurse,
            approxSizeMB: 167,
            isBuiltIn: true,
            pin: AdapterPin(revision: "303e907e06b05b848afb8eeb7abf99b9dcd8854f",
                            config: "f47a1e3c3d6ec95852b27fe1774a9265b96a051a276c8b881e784cddcde486cb",
                            weights: "3521e5f677e3f5306389931dda79d1758b4f3bc469d67283e96563f8e99caa62")
        ),
    ]

    public static func builtIn(for model: ChatModel) -> [LoRAAdapterDescriptor] {
        builtIn.filter { $0.model == model }
    }
}
