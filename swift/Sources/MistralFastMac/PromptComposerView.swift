import MistralFastAppCore
import SwiftUI

struct PromptComposerView: View {
    @Environment(AppState.self) private var state
    @FocusState private var focused: Bool

    var body: some View {
        @Bindable var state = state
        VStack(spacing: 6) {
            VStack(alignment: .leading, spacing: 8) {
                ZStack(alignment: .topLeading) {
                    // invisible sizing text makes the editor grow with content
                    Text(state.composerText.isEmpty ? " " : state.composerText + " ")
                        .font(.system(size: 14))
                        .lineSpacing(2)
                        .padding(.horizontal, 5).padding(.vertical, 2)
                        .opacity(0)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    if state.composerText.isEmpty {
                        Text(placeholder)
                            .font(.system(size: 14))
                            .foregroundStyle(.tertiary)
                            .padding(.horizontal, 5).padding(.vertical, 2)
                            .allowsHitTesting(false)
                    }
                    TextEditor(text: $state.composerText)
                        .font(.system(size: 14))
                        .lineSpacing(2)
                        .scrollContentBackground(.hidden)
                        .scrollIndicators(.never)
                        .focused($focused)
                        .onKeyPress(.return, phases: .down) { press in
                            if press.modifiers.contains(.shift) || press.modifiers.contains(.option) { return .ignored }
                            if state.canSend { state.sendComposer() }
                            return .handled
                        }
                }
                .frame(minHeight: 22, maxHeight: 200)
                .fixedSize(horizontal: false, vertical: true)

                HStack(spacing: 0) {
                    EffortPill(selection: $state.reasoningEffort)
                    Spacer(minLength: 6)
                    if state.selectedConversation?.messages.isEmpty == false {
                        TabbyView(model: state.selectedModel, placement: .composer, thinking: state.isGenerating)
                    }
                    sendButton
                }
            }
            .padding(.horizontal, 12).padding(.top, 12).padding(.bottom, 7)
            .background(RoundedRectangle(cornerRadius: 13).fill(Theme.surface))
            .overlay(RoundedRectangle(cornerRadius: 13)
                .strokeBorder(focused ? Theme.ember.opacity(0.65) : Theme.separator))
            .frame(maxWidth: Theme.readingWidth + 20)
            .onTapGesture { focused = true }
        }
        .padding(.horizontal, 24)
        .padding(.bottom, 18)
        .padding(.top, 4)
        .onAppear { focused = true }
    }

    private var placeholder: String {
        switch state.loadState {
        case .ready: return "Ask Mistral anything…"
        case .loading: return "Model is loading…"
        default: return "Load a model in the Inspector, then type a message…"
        }
    }

    private var sendButton: some View {
        let busy = state.isGenerating
        return Button {
            if busy { state.stop() } else { state.sendComposer() }
        } label: {
            HStack(spacing: 6) {
                if busy { Image(systemName: "stop.fill").font(.system(size: 10)) }
                Text(busy ? "Stop" : "Send")
            }
            .font(.system(size: 13, weight: .semibold))
            .frame(width: 72, height: 36)
            .background(RoundedRectangle(cornerRadius: 8)
                .fill(busy ? Theme.ink : Color(red: 1, green: 0.51, blue: 0.18)))
            .foregroundStyle(busy ? Theme.paper : Color(red: 0.2, green: 0.1, blue: 0.06))
        }
        .buttonStyle(.plain)
        .disabled(!busy && !state.canSend)
        .help(busy ? "Stop generation (⌘.)" : "Send (↩) · New line (⇧↩)")
    }
}

struct EffortPill: View {
    @Binding var selection: ReasoningEffortLevel

    var body: some View {
        HStack(spacing: 2) {
            Image(systemName: "brain").font(.system(size: 10.5, weight: .semibold)).foregroundStyle(.secondary)
                .padding(.leading, 7).padding(.trailing, 2)
            ForEach(ReasoningEffortLevel.allCases) { e in
                Button { selection = e } label: {
                    Text(e.label)
                        .font(.system(size: 11, weight: selection == e ? .semibold : .medium))
                        .padding(.horizontal, 6).frame(height: 24)
                        .background(RoundedRectangle(cornerRadius: 4).fill(selection == e ? Theme.surface : .clear))
                        .foregroundStyle(selection == e ? Theme.ink : .secondary)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(2)
        .background(RoundedRectangle(cornerRadius: 6).fill(Theme.rail))
        .help("Reasoning effort")
    }
}
