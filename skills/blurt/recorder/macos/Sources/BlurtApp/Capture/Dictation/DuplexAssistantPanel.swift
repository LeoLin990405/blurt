// Native floating Full-Duplex Screen-Aware Voice Assistant HUD (custom fork feature).
// Bridges Blurt.app to local `omni_duplex.py serve` (MiniCPM-o 5.5 on :19095, mode="full_duplex")
// and `memfw_bridge.py stage` without touching the interactive Fn dictation hot path.
import AppKit
import BlurtCore
import SwiftUI

@MainActor
final class DuplexAssistantModel: ObservableObject {
    enum Phase: Equatable {
        case idle
        case connecting
        case listening
        case speaking
        case interrupted
        case error(String)
    }

    struct Bubble: Identifiable {
        let id = UUID()
        var text: String
        var interrupted: Bool = false
    }

    @Published var phase: Phase = .idle
    @Published var withScreen: Bool = true
    @Published var recallTopic: String = ""
    @Published var lastMs: Int = 0
    @Published var activeMic: String = ""
    @Published var bubbles: [Bubble] = []
    @Published var recallSnippets: [String] = []
    @Published var noticeText: String?

    private var proc: Process?
    private var stdinHandle: FileHandle?
    private var stdoutHandle: FileHandle?
    private var lineBuf = Data()
    private var activeBubbleIndex: Int?

    var isRunning: Bool { proc != nil }

    var fullTakeaway: String {
        bubbles.map(\.text).filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }.joined(separator: "\n")
    }

    func toggle() {
        if isRunning { stop() } else { start() }
    }

    func start() {
        stop()
        noticeText = nil
        recallSnippets = []
        activeBubbleIndex = nil
        phase = .connecting

        let script = BlurtPaths.scripts.appendingPathComponent("omni_duplex.py")
        guard FileManager.default.fileExists(atPath: script.path) else {
            phase = .error("omni_duplex.py missing")
            return
        }

        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        var args = [script.path, "serve"]
        if withScreen { args.append("--screen") }
        let topic = recallTopic.trimmingCharacters(in: .whitespacesAndNewlines)
        if !topic.isEmpty { args += ["--recall", topic] }
        p.arguments = args

        var env = ProcessInfo.processInfo.environment
        let extraPath = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:\(NSHomeDirectory())/.local/bin"
        env["PATH"] = extraPath + ":" + (env["PATH"] ?? "")
        env["PYTHONPATH"] = BlurtPaths.scripts.path + (env["PYTHONPATH"].map { ":" + $0 } ?? "")
        env["PYTHONUNBUFFERED"] = "1"
        p.environment = env

        let inPipe = Pipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        p.standardInput = inPipe
        p.standardOutput = outPipe
        p.standardError = errPipe

        self.proc = p
        self.stdinHandle = inPipe.fileHandleForWriting
        self.stdoutHandle = outPipe.fileHandleForReading
        self.lineBuf = Data()

        outPipe.fileHandleForReading.readabilityHandler = { [weak self] fh in
            let chunk = fh.availableData
            if chunk.isEmpty {
                fh.readabilityHandler = nil
                return
            }
            Task { @MainActor [weak self] in
                self?.consume(chunk)
            }
        }

        p.terminationHandler = { [weak self] process in
            let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
            let errText = String(decoding: errData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            Task { @MainActor [weak self] in
                guard let self, self.proc === process else { return }
                self.cleanupHandles()
                if case .error = self.phase { return }
                if process.terminationStatus != 0 && !errText.isEmpty {
                    self.phase = .error(String(errText.prefix(160)))
                } else {
                    self.phase = .idle
                }
            }
        }

        do {
            try p.run()
        } catch {
            cleanupHandles()
            phase = .error(error.localizedDescription)
        }
    }

    func sendSnap() {
        guard isRunning, let fh = stdinHandle else { return }
        let line = Data("{\"cmd\":\"snap\"}\n".utf8)
        fh.write(line)
        flashNotice(T("dictation.duplex.snap"))
    }

    func stop() {
        if let fh = stdinHandle {
            let line = Data("{\"cmd\":\"stop\"}\n".utf8)
            fh.write(line)
            try? fh.close()
        }
        stdinHandle = nil
        if let p = proc, p.isRunning {
            p.terminate()
        }
        cleanupHandles()
        if case .error = phase { return }
        phase = .idle
    }

    func copyTakeaway() {
        let txt = fullTakeaway
        guard !txt.isEmpty else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(txt, forType: .string)
        flashNotice(T("dictation.duplex.copied"))
    }

    func stageToMemfw() {
        let txt = fullTakeaway
        guard !txt.isEmpty else { return }
        let title = String(txt.split(separator: "\n").first ?? Substring(txt.prefix(24))).prefix(24)
        let script = BlurtPaths.scripts.appendingPathComponent("memfw_bridge.py")
        guard FileManager.default.fileExists(atPath: script.path) else {
            phase = .error("memfw_bridge.py missing")
            return
        }
        let scriptsDir = BlurtPaths.scripts.path
        Task.detached { [weak self] in
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
            p.arguments = [script.path, "stage", "--title", String(title), "--body", txt, "--kind", "idea_or_todo", "--app", "BlurtDuplex"]
            var env = ProcessInfo.processInfo.environment
            env["PYTHONPATH"] = scriptsDir + (env["PYTHONPATH"].map { ":" + $0 } ?? "")
            p.environment = env
            let out = Pipe()
            p.standardOutput = out
            p.standardError = Pipe()
            do {
                try p.run()
                p.waitUntilExit()
                let ok = p.terminationStatus == 0
                await MainActor.run {
                    if ok { self?.flashNotice(T("dictation.duplex.saved_mem")) }
                    else { self?.phase = .error("memfw stage failed (\(p.terminationStatus))") }
                }
            } catch {
                await MainActor.run { self?.phase = .error(error.localizedDescription) }
            }
        }
    }

    private func cleanupHandles() {
        stdoutHandle?.readabilityHandler = nil
        stdoutHandle = nil
        stdinHandle = nil
        proc = nil
        activeBubbleIndex = nil
    }

    private func flashNotice(_ text: String) {
        noticeText = text
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.2) { [weak self] in
            if self?.noticeText == text { self?.noticeText = nil }
        }
    }

    private func consume(_ chunk: Data) {
        lineBuf.append(chunk)
        while let nl = lineBuf.firstIndex(of: 0x0A) {
            let lineData = lineBuf.subdata(in: lineBuf.startIndex..<nl)
            lineBuf.removeSubrange(lineBuf.startIndex...nl)
            guard !lineData.isEmpty,
                  let obj = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any],
                  let event = obj["event"] as? String else { continue }
            handleEvent(event, obj)
        }
    }

    private func handleEvent(_ event: String, _ obj: [String: Any]) {
        switch event {
        case "ready":
            phase = .listening
            activeMic = obj["mic"] as? String ?? ""
            if let hits = obj["recall"] as? [[String: Any]] {
                recallSnippets = hits.compactMap { h in
                    let t = h["title"] as? String ?? ""
                    let s = h["snippet"] as? String ?? ""
                    return t.isEmpty ? nil : "\(t): \(s.prefix(70))"
                }
            }
        case "state":
            lastMs = obj["ms"] as? Int ?? lastMs
            let state = obj["state"] as? String ?? "listen"
            let txt = (obj["text"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let bargeIn = obj["barge_in"] as? Bool ?? false
            if bargeIn {
                if let idx = activeBubbleIndex, idx < bubbles.count {
                    bubbles[idx].interrupted = true
                }
                activeBubbleIndex = nil
                phase = .interrupted
            } else if state == "speak" && !txt.isEmpty {
                phase = .speaking
                if let idx = activeBubbleIndex, idx < bubbles.count {
                    bubbles[idx].text += txt
                } else {
                    bubbles.append(Bubble(text: txt))
                    activeBubbleIndex = bubbles.count - 1
                }
            } else {
                if state == "listen" { activeBubbleIndex = nil }
                phase = .listening
            }
        case "done":
            activeBubbleIndex = nil
            activeMic = ""
            phase = .idle
        case "error":
            activeBubbleIndex = nil
            phase = .error(obj["error"] as? String ?? "unknown error")
        default:
            break
        }
    }
}

private struct DuplexAssistantView: View {
    @ObservedObject var model: DuplexAssistantModel

    private var statusLabel: String {
        switch model.phase {
        case .idle: return T("dictation.duplex.idle")
        case .connecting: return T("dictation.duplex.connecting")
        case .listening: return T("dictation.duplex.listening")
        case .speaking: return T("dictation.duplex.speaking")
        case .interrupted: return T("dictation.duplex.barge_in")
        case .error(let msg): return msg
        }
    }

    private var statusColor: Color {
        switch model.phase {
        case .idle: return .secondary
        case .connecting: return .orange
        case .listening: return .blue
        case .speaking: return .green
        case .interrupted: return .yellow
        case .error: return .red
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Circle().fill(statusColor).frame(width: 9, height: 9)
                Text(statusLabel).font(.system(size: 13, weight: .semibold)).lineLimit(1)
                if !model.activeMic.isEmpty {
                    Text("· \(model.activeMic)").font(.system(size: 11)).foregroundColor(.secondary).lineLimit(1)
                }
                Spacer()
                if model.lastMs > 0 {
                    Text("\(model.lastMs) ms").font(.system(size: 11, design: .monospaced)).foregroundColor(.secondary)
                }
            }

            HStack(spacing: 8) {
                Toggle(T("dictation.duplex.screen"), isOn: $model.withScreen)
                    .toggleStyle(.checkbox)
                    .disabled(model.isRunning)
                TextField(T("dictation.duplex.recall_placeholder"), text: $model.recallTopic)
                    .textFieldStyle(.roundedBorder)
                    .disabled(model.isRunning)
            }

            if !model.recallSnippets.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(model.recallSnippets, id: \.self) { line in
                        Text("memfw: " + line).font(.system(size: 11)).foregroundColor(.secondary).lineLimit(1)
                    }
                }
                .padding(8)
                .background(Color.primary.opacity(0.05))
                .cornerRadius(8)
            }

            ScrollView {
                if model.bubbles.isEmpty {
                    Text(T("dictation.duplex.empty_hint"))
                        .font(.system(size: 13))
                        .foregroundColor(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(10)
                } else {
                    VStack(alignment: .leading, spacing: 8) {
                        ForEach(model.bubbles) { b in
                            HStack(alignment: .top, spacing: 6) {
                                Text(b.text)
                                    .font(.system(size: 13))
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                if b.interrupted {
                                    Text(T("dictation.duplex.barge_in"))
                                        .font(.system(size: 10, weight: .medium))
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(Color.orange.opacity(0.2))
                                        .cornerRadius(4)
                                }
                            }
                            .padding(10)
                            .background(Color.primary.opacity(0.06))
                            .cornerRadius(10)
                        }
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color.primary.opacity(0.03))
            .cornerRadius(10)

            HStack(spacing: 8) {
                Button(model.isRunning ? T("dictation.duplex.stop") : T("dictation.duplex.start")) {
                    model.toggle()
                }
                .keyboardShortcut(.return, modifiers: [.command])

                if model.isRunning {
                    Button(T("dictation.duplex.snap")) { model.sendSnap() }
                }

                Spacer()

                if let n = model.noticeText {
                    Text(n).font(.system(size: 11)).foregroundColor(.green)
                }

                Button(T("dictation.duplex.copy")) { model.copyTakeaway() }
                    .disabled(model.fullTakeaway.isEmpty)

                Button(T("dictation.duplex.save_mem")) { model.stageToMemfw() }
                    .disabled(model.fullTakeaway.isEmpty)
            }
        }
        .padding(16)
        .frame(width: 460, height: 420)
    }
}

@MainActor
final class DuplexAssistantPanel: NSObject, NSWindowDelegate {
    static let shared = DuplexAssistantPanel()

    private var panel: NSPanel?
    private let model = DuplexAssistantModel()

    func show() {
        if let p = panel {
            p.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }
        let p = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 460, height: 420),
            styleMask: [.titled, .closable, .nonactivatingPanel, .utilityWindow],
            backing: .buffered,
            defer: false
        )
        p.title = T("dictation.duplex.title")
        p.isFloatingPanel = true
        p.level = .floating
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        p.center()
        p.delegate = self
        p.contentView = NSHostingView(rootView: DuplexAssistantView(model: model))
        p.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        self.panel = p
    }

    func toggleFromHotkey() {
        if let p = panel, p.isVisible, !model.isRunning {
            p.orderOut(nil)
            return
        }
        show()
    }

    func stopIfRunning() {
        model.stop()
    }

    func windowWillClose(_ notification: Notification) {
        model.stop()
    }
}
