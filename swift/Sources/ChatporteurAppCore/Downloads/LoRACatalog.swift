import ChatporteurCore
import Foundation

extension ChatModel {
    /// Projection dimensions of the pinned checkpoints, available even before the model is
    /// installed. Equip validates against the config of the actual checkpoint a second time.
    var adapterModelConfig: MistralModelConfig {
        var config = MistralModelConfig()
        if self == .flash {
            config.hiddenSize = 5632
            config.intermediateSize = 22528
            config.numAttentionHeads = 32
            config.linearNumKeyHeads = 40
            config.linearNumValueHeads = 40
            config.moeIntermediateSize = 7168
            config.moeLatentSize = 1536
            config.hybridLayerPattern = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
            config.layerTypes = []
            config.ffnLayerTypes = []
            config.indexTopkPattern = []
            config.finalize()
        }
        return config
    }
}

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
    /// SHA-256 of the config and weights in that commit.
    public let config: String
    public let weights: String
    public var layout: LoRAFileLayout? = nil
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

/// Curated public LoRA adapters for Mistral 5 Nano and Flash, each pinned to one version. Digests of weights come from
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
            id: "math-code-en-nano",
            name: "Math & Code · EN",
            tagline: "English reasoning, mathematics and programming",
            model: .nano,
            repoID: "batschu/NemoChonk-Nano-95B-EN-Reasoning-Math-Code-v3-8k-LoRA",
            costume: .scholar,
            approxSizeMB: 447,
            isBuiltIn: true,
            pin: AdapterPin(revision: "9dbe0736c72434c0227a7d9271854df987868c82",
                            config: "7ce0ed4bf2300e18741ca2039775f1cf862bb753212de7cb1c43cdd450fa0447",
                            weights: "cd027797fde1f45a745f3b6b51067e0da59b2ca4c200bb7d1e17f4fc21cd5f55",
                            layout: .nemo)
        ),
        LoRAAdapterDescriptor(
            id: "math-code-de-nano",
            name: "Math & Code · DE",
            tagline: "German reasoning, mathematics and programming",
            model: .nano,
            repoID: "batschu/NemoChonk-Nano-95B-DE-Reasoning-Math-Code-v3-8k-LoRA",
            costume: .scholar,
            approxSizeMB: 447,
            isBuiltIn: true,
            pin: AdapterPin(revision: "23cbfae9d638b16f5f43ab157f5eb891d22db12c",
                            config: "44e78de94992e3391d470c0da05d76efdc666591ad3e0efdca4985aa7363d7c9",
                            weights: "d35ff803b0675aeec165cfa3658b6a835f3bd4f8f6ec7d3cd922bff18191a925",
                            layout: .nemo)
        ),
        LoRAAdapterDescriptor(
            id: "godot4-de-nano",
            name: "Godot 4 · DE",
            tagline: "GDScript and Godot 4 development in German",
            model: .nano,
            repoID: "batschu/NemoChonk-Nano-95B-DE-Godot4-Reasoning-LoRA",
            costume: .hardhat,
            approxSizeMB: 112,
            isBuiltIn: true,
            pin: AdapterPin(revision: "ea7c5b11239db431ef78a6094cd88947b7b3b4f7",
                            config: "c724561e1c7157ad7610da6474d3786feb5408dc609e329c49a6b9adc2fc890b",
                            weights: "dc16d681d0cb358aa59d270ff544cfbbfa3c8c00460ffc53dc0ca0debb211b62",
                            layout: .nemo)
        ),
        LoRAAdapterDescriptor(
            id: "math-code-en-abliterated-nano",
            name: "Math & Code · EN Open",
            tagline: "English Math & Code with reduced refusals",
            model: .nano,
            repoID: "batschu/NemoChonk-Nano-95B-EN-Reasoning-Math-Code-v3-8k-Abliterated-LoRA",
            costume: .shades,
            approxSizeMB: 454,
            isBuiltIn: true,
            pin: AdapterPin(revision: "c3949914d447aa1dd83e045fe0233454c216f4e5",
                            config: "0627fa1913697fc277257d040531ac522537f35beae57d78175b2724f1506884",
                            weights: "73ce75d6c2ac2ba0b7b721b5e8fc93c4c0f76dc8791a9306578a41ad90e6697d",
                            layout: .nemo)
        ),
        LoRAAdapterDescriptor(
            id: "math-code-de-abliterated-nano",
            name: "Math & Code · DE Open",
            tagline: "German Math & Code with reduced refusals",
            model: .nano,
            repoID: "batschu/NemoChonk-Nano-95B-DE-Reasoning-Math-Code-v3-8k-Abliterated-LoRA",
            costume: .shades,
            approxSizeMB: 454,
            isBuiltIn: true,
            pin: AdapterPin(revision: "3b0ebfc3e8c46471acc1c8c899604b7914db8893",
                            config: "02112dab7e73c7aa701a87feec1702cd37afecfab944fa9468cca1f8ac565c9b",
                            weights: "31b6036e47ef06143fa6a87a25dcdd30fae354cea99451229c621d58f882c01a",
                            layout: .nemo)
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
