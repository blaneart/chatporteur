import SwiftUI

/// A small (i) that explains the setting beside it in plain words.
struct InfoButton: View {
    let topic: InfoTopic
    @State private var isShown = false

    init(_ topic: InfoTopic) { self.topic = topic }

    var body: some View {
        Button { isShown.toggle() } label: {
            Image(systemName: "info.circle")
                .font(.system(size: 12)).foregroundStyle(.secondary)
                .frame(width: 18, height: 18).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("What is this?")
        .accessibilityLabel("About \(topic.title)")
        .popover(isPresented: $isShown, arrowEdge: .bottom) { InfoCard(topic: topic) }
    }
}

struct InfoCard: View {
    let topic: InfoTopic

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(topic.title).font(.system(size: 13, weight: .semibold))
            ForEach(topic.paragraphs, id: \.self) { Text(LocalizedStringKey($0)) }
        }
        .font(.system(size: 12))
        .fixedSize(horizontal: false, vertical: true)
        .frame(width: 290, alignment: .leading)
        .padding(14)
    }
}

enum InfoTopic: CaseIterable {
    case adapters, strength, contextWindow, streaming, diskCache, api, temperature, dictation

    var title: String {
        switch self {
        case .adapters: "LoRA adapters"
        case .strength: "Adapter strength"
        case .contextWindow: "Context window"
        case .streaming: "Streaming from the SSD"
        case .diskCache: "Disk session cache"
        case .api: "Local API server"
        case .temperature: "Temperature"
        case .dictation: "Dictation"
        }
    }

    var paragraphs: [String] {
        switch self {
        case .adapters: [
            "An adapter is a small add-on that changes how a model answers. Other people make them, not Chatporteur or Mistral.",
            "**Before you download one,** open its Hugging Face page. Check who made it, what it was trained for and its license.",
            "Chatporteur checks that the files fit the model. For the adapters listed here, it also checks that they are the exact version we picked. It can't tell whether the answers are correct or safe.",
            "Don't rely on an adapter for medical, legal or money decisions.",
        ]
        case .strength: [
            "How strongly the adapter changes the answers. **1×** is what its author trained, **0×** turns it off.",
            "Above 1× the answers can get worse. After a change, the next message takes longer because the model reads the chat again.",
        ]
        case .contextWindow: [
            "How much text the model can take into account at once, counted in tokens. A token is about three quarters of an English word.",
            "Longer chats use more memory and take longer to read. If you aren't sure, keep the default.",
            "Memory is only used as a chat grows. If your Mac runs out before the window is full, the chat stops there.",
        ]
        case .streaming: [
            "Reads parts of the model from the SSD while it answers, so it needs less memory.",
            "**It is much slower.** If your Mac has 48 GB or more, leave this off for Nano. Flash always needs it.",
        ]
        case .diskCache: [
            "Saves what the model has already read, so long chats continue faster after you restart the app.",
            "Turning it off deletes only this saved work. Your conversations stay.",
        ]
        case .api: [
            "Lets other apps on this Mac, such as Claude Code, use the model you loaded.",
            "It has no password: any program on this Mac can send requests while it is on. Other computers can't reach it.",
        ]
        case .temperature: [
            "How varied the answers are. At **0** the model always picks the most likely word, so the same question tends to get the same answer.",
            "Higher values give more variety and more mistakes.",
        ]
        case .dictation: [
            "Types what you say into the message box. It never sends a message for you, and the audio stays on this Mac.",
            "When memory is tight, dictation and the chat model take turns. Words can then appear a few seconds late, but nothing you say is lost.",
        ]
        }
    }
}
