import Foundation

/// Only these revision-pinned data files are installed. LFS digests come from the
/// Hugging Face model API. Small files are hashed from the same revision.
struct CheckpointFile: Sendable {
    /// nil for files that don't belong to a chat model.
    let source: ChatModel?
    let url: URL
    let name: String
    let size: Int
    let sha256: String
    /// Where the bytes begin in the file at `url`, and that file's size, when only a part of it is wanted.
    var start = 0
    var wholeSize: Int?

    init(_ source: ChatModel, _ name: String, _ size: Int, _ sha256: String) {
        self.init(source.repository, revision: source.revision, name, size, sha256, source: source)
    }

    init(_ repository: URL, revision: String, _ name: String, _ size: Int, _ sha256: String, source: ChatModel? = nil) {
        self.source = source
        url = repository.appending(path: "resolve/\(revision)/\(name)")
        self.name = name
        self.size = size
        self.sha256 = sha256
    }

    /// `size` bytes of a larger file, saved as `part`.
    init(_ repository: URL, revision: String, _ name: String, part: String, from start: Int, size: Int, of wholeSize: Int, _ sha256: String) {
        source = nil
        url = repository.appending(path: "resolve/\(revision)/\(name)")
        self.name = part
        self.size = size
        self.sha256 = sha256
        self.start = start
        self.wholeSize = wholeSize
    }

    /// The `Range` header for what is missing after `offset` bytes, or nil for all of a file.
    func range(after offset: Int) -> String? {
        if wholeSize != nil { return "bytes=\(start + offset)-\(start + size - 1)" }
        return offset > 0 ? "bytes=\(offset)-" : nil
    }

    /// The `Content-Range` that answers it.
    func contentRange(after offset: Int) -> String {
        "bytes \(start + offset)-\(start + size - 1)/\(wholeSize ?? size)"
    }
}

/// What can be downloaded: each model as the app recommends it, and Nano as Mistral published it.
public enum Checkpoint: String, Sendable, CaseIterable {
    case nano, flash, nanoOriginal

    public var model: ChatModel { self == .flash ? .flash : .nano }

    public var repository: URL {
        self == .nanoOriginal ? URL(string: "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview")! : model.repository
    }

    var revision: String { self == .nanoOriginal ? "001e8a39c5a0559a4da5683056bcc5547f0a2a18" : model.revision }

    var files: [CheckpointFile] { self == .nanoOriginal ? Self.originalFiles : model.files }

    private static let originalFiles: [CheckpointFile] = {
        func file(_ name: String, _ size: Int, _ sha256: String) -> CheckpointFile {
            CheckpointFile(nanoOriginal.repository, revision: nanoOriginal.revision, name, size, sha256)
        }
        return ChatModel.tokenizer + [
            file("LICENSE.md", 3010, "6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b"),
            file("consolidated.safetensors.index.json", 5169469, "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c"),
            file("consolidated-00001-of-00004.safetensors", 19998636842, "f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e"),
            file("consolidated-00002-of-00004.safetensors", 19978548978, "6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e"),
            file("consolidated-00003-of-00004.safetensors", 19998712196, "c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5"),
            file("consolidated-00004-of-00004.safetensors", 3314684526, "259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54"),
        ]
    }()
}

extension ChatModel {
    public var repository: URL {
        URL(string: self == .nano
            ? "https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp"
            : "https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2")!
    }

    var revision: String {
        self == .nano ? "580a22731cc70e0076251d57ccf13ba14d648d85" : "6d6216c972c02ac5249d0a32528d5325f453d226"
    }

    var files: [CheckpointFile] {
        Self.tokenizer + (self == .nano ? Self.nanoFiles : Self.flashFiles)
    }

    // Flash supplies tekken.json. Both Swift checkpoints use this tokenizer.
    fileprivate static let tokenizer = [
        CheckpointFile(.nano, "tokenizer.json", 36285807, "c6663b64469743192f708dfd2e20b3b352027a553043fb8735574b81fe8a36b0"),
        CheckpointFile(.nano, "tokenizer_config.json", 180942, "3540f3962be98c86f7b48b2e45b0509edf534e10d11e417bb87b2258730c88cf"),
        CheckpointFile(.nano, "chat_template.jinja", 3789, "e7f66419f8075f348f368375c02e04c63b2e740fd8e58540e9c9a17459e207d5"),
        CheckpointFile(.nano, "special_tokens_map.json", 96, "9046da57c270c8e74d0f38832b4adce269c9d914ef21d2a0925e7772152dd793"),
    ]

    private static let nanoFiles = [
        CheckpointFile(.nano, "LICENSE.md", 3010, "6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b"),
        CheckpointFile(.nano, "config.json", 62622, "71b4462d7e07aff85bed7ab00c886b54d3e29daf29d18984be6f0fdf858def3f"),
        CheckpointFile(.nano, "model.safetensors.index.json", 178214, "84e6fcab9f74f035a3ab32b699f6e677d9bea29deb2cbf73961c94e560d3e47a"),
        CheckpointFile(.nano, "model-00001-of-00008.safetensors", 5016364477, "d56b9dbfaf8ca953229f435a1263627f0e4191cfbda454b0d3fcd9d844fa85ca"),
        CheckpointFile(.nano, "model-00002-of-00008.safetensors", 5302786416, "cb5e457aea7af172e22a277bb83cf9d2df98bb2abb7afdce2a7b65ea46ea67ad"),
        CheckpointFile(.nano, "model-00003-of-00008.safetensors", 5033168867, "9b3b95cb332b0f877634f65f9017e39c415a06d39f15b2e67c38d2cc62e2cff1"),
        CheckpointFile(.nano, "model-00004-of-00008.safetensors", 5033168880, "b6891fc8c8b99394d20ba681060755747e87566f1994f9dd8d61d1d162574058"),
        CheckpointFile(.nano, "model-00005-of-00008.safetensors", 5033168882, "ca8268c5791750d0f11817eaf1c7dcda3fb9cf64bb294d05deae6182c6f08d43"),
        CheckpointFile(.nano, "model-00006-of-00008.safetensors", 5033168874, "6edc321a0c12705c2e99a5893a9c6068d22a4194b97804c9e336e203e65ca3c8"),
        CheckpointFile(.nano, "model-00007-of-00008.safetensors", 5033168877, "40ab7d4de4d61d7fc850d80e19519b5dae5a95d252068e52d9aa45d7b0bd3d6c"),
        CheckpointFile(.nano, "model-00008-of-00008.safetensors", 3221227228, "f01de0c547bfc4f32985300ace06d37676fe36461d763287cbd02c21b85cadf2"),
    ]

    private static let flashFiles = [
        CheckpointFile(.flash, "LICENSE.md", 3010, "6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b"),
        CheckpointFile(.flash, "config.json", 18443, "c252eed965b4c62b702f324f76cba0333a09258807eccca3ffad98d1600fe809"),
        CheckpointFile(.flash, "model.safetensors.index.json", 162677, "40334216083e748f7d9dad143b5e8505e51bbe43bc617a7f4c4b6de8ae3031b3"),
        CheckpointFile(.flash, "model-00001-of-00040.safetensors", 4065984446, "8f194737bad1d97e105fbdb795bfa90eb57cf4b031efd8aa195e91aa8885a8ea"),
        CheckpointFile(.flash, "model-00002-of-00040.safetensors", 3479323093, "49786a6b74965074715d781f41c6e41636988603b70c80d35293302f7a21420e"),
        CheckpointFile(.flash, "model-00003-of-00040.safetensors", 3451470792, "249be785cf4b35152157479d09fb0dca4465f51abb15bc55e23ca40773086cbd"),
        CheckpointFile(.flash, "model-00004-of-00040.safetensors", 2827503308, "5fb0e8cb32be9349c3662bcbeb241df66d341ab79ad1427bd6a46e67a64457a8"),
        CheckpointFile(.flash, "model-00005-of-00040.safetensors", 2827503296, "e7409ccc73a45690c40ea79ee5e5f9519d369c8b1412027a5566779073095559"),
        CheckpointFile(.flash, "model-00006-of-00040.safetensors", 2827503308, "65a26fefcb0235e69b33154c1851d77c888fb07c815aa4c057c3c9fdb27c9c1c"),
        CheckpointFile(.flash, "model-00007-of-00040.safetensors", 2827503292, "fbf9ab2b731accae71cc9b11d9c8739c8048d73365d964c48ec7d413e8cf557a"),
        CheckpointFile(.flash, "model-00008-of-00040.safetensors", 2827503308, "1ce9e9deb5136c28885c837d737ae3ca694540d3d2e44c8d6e10d672fa874015"),
        CheckpointFile(.flash, "model-00009-of-00040.safetensors", 2827503308, "11819d539b529e303055cf92ed3fde2135b56c09b2ce711040080ed36bbfedee"),
        CheckpointFile(.flash, "model-00010-of-00040.safetensors", 2827503302, "cad43c819ef4e00d994090df83df195394d70a02e33b0020d961bb40370e489b"),
        CheckpointFile(.flash, "model-00011-of-00040.safetensors", 2827503296, "7fb83b11e8c148bd0a48742353ce21e41b87397c710beff91fe325e949768b04"),
        CheckpointFile(.flash, "model-00012-of-00040.safetensors", 2827503296, "f23543ffabd2ee068c2546fbe5f1053431112c861b1ebf0c62f0200b0aec7461"),
        CheckpointFile(.flash, "model-00013-of-00040.safetensors", 2827503308, "beae6d87415f20b5cca000789b917943c1ff882b0697ecd6e91b46cc020fdb95"),
        CheckpointFile(.flash, "model-00014-of-00040.safetensors", 2827503308, "48d55f2347763f549fc0bcd02bf7bd85b57d8adc25a631d4272e28a98671f995"),
        CheckpointFile(.flash, "model-00015-of-00040.safetensors", 2827503308, "a13218ac70563700b0af3ea172c470ee495873c130177e80ed04b7913060f859"),
        CheckpointFile(.flash, "model-00016-of-00040.safetensors", 2827503308, "c4953381f51261829372b59f88bd494aff97d078ce3f4325f10c9f22b0dcf1dd"),
        CheckpointFile(.flash, "model-00017-of-00040.safetensors", 2827503308, "d41fd9b90907113058fe2c27e3db6d070eaaff096e7c81c29766089ba03aaf0b"),
        CheckpointFile(.flash, "model-00018-of-00040.safetensors", 2827503305, "1065252ae7fa321363aaaa18fbe133c16c4dd0f7f3101702fcd50981f34ae10d"),
        CheckpointFile(.flash, "model-00019-of-00040.safetensors", 2827503305, "79ab1672f25bfc034b501cbfda6a7bc2e0179b876b59797c244b44e2fe20c57e"),
        CheckpointFile(.flash, "model-00020-of-00040.safetensors", 2827503296, "1c58ffc2ea53c62700c61064947515fecf0163ea48624b51954038c7e6353ef5"),
        CheckpointFile(.flash, "model-00021-of-00040.safetensors", 2827503308, "7fcaa6974d8333554544e9aa21b0fb07f40c6dfd63e490b6a3bd478bf05f37d5"),
        CheckpointFile(.flash, "model-00022-of-00040.safetensors", 2827503296, "308fa65c2ceef7ce95ba29493770a3b1321406a9ad50e54bd5b4c06af19a4b5b"),
        CheckpointFile(.flash, "model-00023-of-00040.safetensors", 2827503308, "8242464bb0fa81347db523ac4432bf66136c7c97a69d5f26ad74f4ff4a5f4013"),
        CheckpointFile(.flash, "model-00024-of-00040.safetensors", 2827503302, "45378c6f50a2523e10572ba2139fe207f4b8264a4aff273ae20a748357607130"),
        CheckpointFile(.flash, "model-00025-of-00040.safetensors", 2827503308, "5e3afd5ae8b874867adf4747af37be23bd7b6e7fb14407e4870f5878fe9109f0"),
        CheckpointFile(.flash, "model-00026-of-00040.safetensors", 2827503305, "87dea8a31347b3f12c6d536523946fae105e50a437fe46b47c4f55e39bd19056"),
        CheckpointFile(.flash, "model-00027-of-00040.safetensors", 2827503299, "7a94a29033770ce4e6bbb88a62b5d206e2262d534b97966056e32dda57da2c39"),
        CheckpointFile(.flash, "model-00028-of-00040.safetensors", 2827503308, "3e918389079f5185efb05df59fda3d6b63b9b7646ad32cf8d452a57e9481d09f"),
        CheckpointFile(.flash, "model-00029-of-00040.safetensors", 2827503308, "2aa343ababda8b55d1f1465c3d13fa6cec24e402c2b75baba0a89fb66cb3c043"),
        CheckpointFile(.flash, "model-00030-of-00040.safetensors", 2827503308, "fd5c13c93b581701228d24b22d98aeb6eb5ae82977ac68f37a834b6a543b6d55"),
        CheckpointFile(.flash, "model-00031-of-00040.safetensors", 2827503308, "710df5eab9ac9158793eb2a1be1907a60227d9637ad7fe78339a513faad39018"),
        CheckpointFile(.flash, "model-00032-of-00040.safetensors", 2827503308, "ef63940c5c5fcc1966a2abc71d706f19b61b228c37738d620faf826ce24529c9"),
        CheckpointFile(.flash, "model-00033-of-00040.safetensors", 2827503308, "cd58124a5c48c858be090616483dfefecdfaa8fd63566f50122e12db6258133f"),
        CheckpointFile(.flash, "model-00034-of-00040.safetensors", 2827503308, "85425b1588faeb8548360b5b9b890d3525aa64de89125e1b0b5379995580033f"),
        CheckpointFile(.flash, "model-00035-of-00040.safetensors", 2827503305, "9dad1bcb060d515b90a0c95449d7ce293fadacd05648fc438b8800f2503388fc"),
        CheckpointFile(.flash, "model-00036-of-00040.safetensors", 2827503302, "12048a52d06b5b2e950b9e039b2c4d7e0098d68edf5e94ef98b6168a124eed6d"),
        CheckpointFile(.flash, "model-00037-of-00040.safetensors", 2827503290, "3377dae0f8fa70bad82b1882eccfc44cee98d88468aa68857cb5cb19519f5de3"),
        CheckpointFile(.flash, "model-00038-of-00040.safetensors", 2827503302, "63509d73ffbc60618fd934cce760ab4cb54b037b12852327880b4f5990d781b3"),
        CheckpointFile(.flash, "model-00039-of-00040.safetensors", 2827503296, "8acd70c9f655b668650e20a551f8cbed0ba7176cb4481df8cba41ba5fb67828b"),
        CheckpointFile(.flash, "model-00040-of-00040.safetensors", 1410873704, "ecaea07244ac7a75dfaa5f8efa05d49d92f534c858fe839b631e36159b39be80"),
    ]
}
