import ChatporteurAppCore
import SwiftUI

struct ConversationSidebarView: View {
    @Environment(AppState.self) private var state
    @State private var renamingID: UUID?
    @State private var renameText = ""

    var body: some View {
        @Bindable var state = state
        VStack(spacing: 0) {
            HStack {
                Spacer()
                ChromeButton(symbol: "sidebar.left", help: "Hide Sidebar (⌘\\)") { state.isSidebarVisible = false }
            }
            .padding(.trailing, 12).frame(height: StatusChromeRow.height)
            Text("Chatporteur")
                .font(.system(size: 19, weight: .semibold)).tracking(-0.7)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 16).padding(.bottom, 18)
            Button { state.newConversation() } label: {
                Label("New chat", systemImage: "plus")
                    .font(.system(size: 13, weight: .medium))
                    .padding(.horizontal, 11)
                    .frame(maxWidth: .infinity, minHeight: 35, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: 6).fill(Theme.ink))
                    .foregroundStyle(Theme.paper)
            }
            .buttonStyle(.plain)
            .help("New Chat (⌘N)")
            .padding(.horizontal, 12).padding(.bottom, 8)
            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                TextField("Search chats", text: $state.searchText).textFieldStyle(.plain)
                if !state.searchText.isEmpty {
                    Button { state.searchText = "" } label: { Image(systemName: "xmark.circle.fill") }
                        .buttonStyle(.plain).foregroundStyle(.secondary)
                }
            }
            .font(.system(size: 12.5))
            .padding(.horizontal, 9).frame(height: 28)
            .padding(.horizontal, 12)
            .padding(.bottom, 8)

            ScrollView {
                LazyVStack(alignment: .leading, spacing: 2, pinnedViews: []) {
                    ForEach(state.groupedConversations, id: \.group) { section in
                        Text(section.group.rawValue)
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(.secondary)
                            .padding(.horizontal, 10).padding(.top, 10).padding(.bottom, 3)
                        ForEach(section.items) { rec in row(rec) }
                    }
                    if state.filteredConversations.isEmpty {
                        Text(state.searchText.isEmpty ? "No conversations yet" : "No matches")
                            .font(.callout).foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity).padding(.top, 30)
                    }
                }
                .padding(.horizontal, 8)
                .padding(.bottom, 12)
            }
            .scrollIndicators(.never)
            HRule().padding(.horizontal, 14)
            Button { state.isInspectorVisible = true } label: {
                HStack {
                    Circle().fill(state.apiServerStatus.isRunning ? Color.green : .secondary).frame(width: 7, height: 7)
                    Text("Local API")
                    Spacer()
                    Text(state.apiServerStatus.port.map { String($0) } ?? "Off")
                }
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(.secondary)
                .padding(16).contentShape(Rectangle())
            }
            .buttonStyle(.plain)
        }
        .background(Theme.rail)
    }

    @ViewBuilder
    private func row(_ rec: ConversationRecord) -> some View {
        if renamingID == rec.id {
            TextField("Title", text: $renameText)
            .onSubmit { state.rename(rec.id, to: renameText); renamingID = nil }
            .textFieldStyle(.roundedBorder)
            .onExitCommand { renamingID = nil }
            .padding(.horizontal, 4).padding(.vertical, 3)
        } else {
            ConversationRow(record: rec, isActive: state.activeTab == .chat && rec.id == state.selectedConversationID,
                            isAnswering: rec.id == state.generatingConversationID,
                            queued: state.queuedMessages(in: rec.id).count,
                            onSelect: { state.select(rec.id) },
                            onRename: { renameText = rec.title; renamingID = rec.id },
                            onDelete: { state.delete(rec.id) })
        }
    }
}

struct ConversationRow: View {
    let record: ConversationRecord
    let isActive: Bool
    let isAnswering: Bool
    let queued: Int
    let onSelect: () -> Void
    let onRename: () -> Void
    let onDelete: () -> Void
    @State private var hovering = false

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: "message").foregroundStyle(isActive ? Theme.accentText : .secondary)
            VStack(alignment: .leading, spacing: 2) {
                Text(record.title)
                    .font(.system(size: 13, weight: isActive ? .semibold : .regular))
                    .lineLimit(1)
                Text("\(record.subtitle) · \(record.updatedAt.formatted(date: .omitted, time: .shortened))")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer(minLength: 4)
            if queued > 0 {
                Label("\(queued)", systemImage: "clock").labelStyle(.titleAndIcon)
                    .font(.system(size: 10.5, weight: .medium)).foregroundStyle(.secondary)
                    .help(queued == 1 ? "1 message waiting to be sent" : "\(queued) messages waiting to be sent")
            }
            if isAnswering {
                StatusDot(color: Theme.ember, pulsing: true).help("Writing a reply").accessibilityLabel("Writing a reply")
            }
            if hovering {
                Menu {
                    Button("Rename…", action: onRename)
                    Button("Delete", role: .destructive, action: onDelete)
                } label: {
                    Image(systemName: "ellipsis").font(.system(size: 12, weight: .semibold)).foregroundStyle(.secondary)
                }
                .menuStyle(.borderlessButton)
                .menuIndicator(.hidden)
                .fixedSize()
            }
        }
        .padding(.horizontal, 10).padding(.vertical, 7)
        .background(RoundedRectangle(cornerRadius: 9, style: .continuous)
            .fill(isActive ? Theme.selection : Color.primary.opacity(hovering ? 0.05 : 0)))
        .contentShape(Rectangle())
        .onTapGesture(perform: onSelect)
        .onHover { hovering = $0 }
        .contextMenu {
            Button("Rename…", action: onRename)
            Divider()
            Button("Delete", role: .destructive, action: onDelete)
        }
    }
}
