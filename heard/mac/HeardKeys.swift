// Heard Keys: a small always-on-top button that listens, asks Heard on this Mac what was said,
// and types it into whatever app is in front. It has its own permissions, so Terminal never needs them.
import AppKit
import ApplicationServices
import AVFoundation
import Carbon.HIToolbox

struct Settings: Decodable {
    var on = true, handsFree = false, pause = 2.5
}
struct Reply: Decodable {
    var detail: String?
    var text: String?
    var command: Command?
}
struct Command: Decodable {
    let name: String, does: String, value: String
}

// MARK: Typing into the app in front

enum Typing {
    enum Result { case done, noField, secret, failed, notAllowed }
    static let keys: [String: (Int, CGEventFlags)] = [
        "return": (kVK_Return, []), "tab": (kVK_Tab, []), "space": (kVK_Space, []), "escape": (kVK_Escape, []),
        "delete": (kVK_Delete, []), "delete word": (kVK_Delete, .maskAlternate), "undo": (kVK_ANSI_Z, .maskCommand),
        "copy": (kVK_ANSI_C, .maskCommand), "paste": (kVK_ANSI_V, .maskCommand), "select all": (kVK_ANSI_A, .maskCommand),
        "up": (kVK_UpArrow, []), "down": (kVK_DownArrow, []), "left": (kVK_LeftArrow, []), "right": (kVK_RightArrow, []),
        "page up": (kVK_PageUp, []), "page down": (kVK_PageDown, []), "next app": (kVK_Tab, .maskCommand),
    ]

    private static func read(_ e: AXUIElement, _ name: String) -> CFTypeRef? {
        var v: CFTypeRef?
        return AXUIElementCopyAttributeValue(e, name as CFString, &v) == .success ? v : nil
    }
    private static func field(_ pid: pid_t) -> AXUIElement? {
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.5)
        // Apps built on web technology only describe their text boxes when asked.
        AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
        guard let v = read(app, kAXFocusedUIElementAttribute), CFGetTypeID(v) == AXUIElementGetTypeID() else { return nil }
        return (v as! AXUIElement)
    }
    /// Controls that certainly take no text. An app that doesn't say gets the benefit of the doubt.
    private static let notText: Set<String> = [
        "AXButton", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton", "AXList", "AXOutline", "AXBrowser", "AXMenu",
        "AXMenuItem", "AXMenuBar", "AXSlider", "AXImage", "AXLink", "AXToolbar", "AXTabGroup"]

    private static func post(_ key: Int, _ flags: CGEventFlags, _ text: [UniChar] = []) -> Bool {
        guard let source = CGEventSource(stateID: .privateState) else { return false }
        for down in [true, false] {
            guard let e = CGEvent(keyboardEventSource: source, virtualKey: CGKeyCode(key), keyDown: down) else { return false }
            e.flags = flags
            if !text.isEmpty { e.keyboardSetUnicodeString(stringLength: text.count, unicodeString: text) }
            e.post(tap: .cgSessionEventTap)
        }
        return true
    }

    /// Types real characters. Never a Return or a Tab, so dictation can't send a message or run a command by itself.
    static func type(_ raw: String, into pid: pid_t) -> Result {
        guard AXIsProcessTrusted() else { return .notAllowed }
        guard NSWorkspace.shared.frontmostApplication?.processIdentifier == pid else { return .failed }
        let box = field(pid)
        let kind = box.flatMap { read($0, kAXSubroleAttribute) as? String }, role = box.flatMap { read($0, kAXRoleAttribute) as? String } ?? ""
        guard !IsSecureEventInputEnabled(), kind != kAXSecureTextFieldSubrole else { return .secret }
        guard !notText.contains(role) else { return .noField }
        var text = String(raw.unicodeScalars.map { CharacterSet.controlCharacters.contains($0) || CharacterSet.newlines.contains($0) ? " " : Character($0) })
        if let box, let v = read(box, kAXSelectedTextRangeAttribute), CFGetTypeID(v) == AXValueGetTypeID() {
            var at = CFRange()
            AXValueGetValue(v as! AXValue, .cfRange, &at)
            if at.location > 0 {
                var one = CFRange(location: at.location - 1, length: 1), before: CFTypeRef?
                if let r = AXValueCreate(.cfRange, &one),
                   AXUIElementCopyParameterizedAttributeValue(box, kAXStringForRangeParameterizedAttribute as CFString, r, &before) == .success,
                   let c = (before as? String)?.first, !c.isWhitespace, !"([{\"'“‘/@#".contains(c) { text = " " + text }
            }
        }
        var chunk: [UniChar] = []
        for c in text {
            let units = Array(String(c).utf16)
            if chunk.count + units.count > 20 {
                guard post(0, [], chunk) else { return .failed }
                chunk = []
                usleep(4000)
            }
            chunk += units
        }
        return chunk.isEmpty || post(0, [], chunk) ? .done : .failed
    }

    static func press(_ name: String, in pid: pid_t) -> Result {
        guard AXIsProcessTrusted() else { return .notAllowed }
        guard let (key, flags) = keys[name], NSWorkspace.shared.frontmostApplication?.processIdentifier == pid else { return .failed }
        guard !IsSecureEventInputEnabled() else { return .secret }
        return post(key, flags) ? .done : .failed
    }
}

// MARK: Listening

/// Collects one utterance at a time as 16 kHz mono. The sound stays in memory and is dropped once Heard has answered.
final class Ear {
    private var engine: AVAudioEngine?
    private var converter: AVAudioConverter?
    private let out = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    private var sound: [Float] = [], floor: Float = 0.004, spoken = 0.0, quiet = 0.0
    var pause: Double? // hands-free: finish after this much quiet
    var level: (Float) -> Void = { _ in }
    var finished: ([Float]) -> Void = { _ in }

    func start() throws {
        stop()
        let e = AVAudioEngine(), format = e.inputNode.outputFormat(forBus: 0)
        guard format.sampleRate > 0, let c = AVAudioConverter(from: format, to: out) else { throw NSError(domain: "mic", code: 1) }
        converter = c
        reset()
        e.inputNode.installTap(onBus: 0, bufferSize: 2048, format: format) { [weak self] buffer, _ in
            guard let self, let small = self.shrink(buffer) else { return }
            DispatchQueue.main.async { if self.engine != nil { self.take(small) } }
        }
        try e.start()
        engine = e
    }
    func stop() {
        engine?.inputNode.removeTap(onBus: 0)
        engine?.stop()
        engine = nil
    }
    func reset() { sound = []; spoken = 0; quiet = 0 }
    func finish() -> [Float] { defer { reset() }; return sound }

    private func shrink(_ buffer: AVAudioPCMBuffer) -> [Float]? {
        guard let c = converter, let o = AVAudioPCMBuffer(pcmFormat: out, frameCapacity: AVAudioFrameCount(Double(buffer.frameLength) * 16000 / buffer.format.sampleRate) + 32) else { return nil }
        var given = false
        c.convert(to: o, error: nil) { _, status in
            status.pointee = given ? .noDataNow : .haveData
            defer { given = true }
            return given ? nil : buffer
        }
        return o.floatChannelData.map { Array(UnsafeBufferPointer(start: $0[0], count: Int(o.frameLength))) }
    }
    private func take(_ part: [Float]) {
        guard !part.isEmpty else { return }
        let loud = sqrt(part.reduce(0) { $0 + $1 * $1 } / Float(part.count)), seconds = Double(part.count) / 16000
        level(loud)
        sound += part
        floor = loud < floor ? loud : min(floor * 1.002, 0.05)
        if loud > max(0.01, floor * 3) { spoken += seconds; quiet = 0 } else { quiet += seconds }
        if let pause {
            if spoken < 0.15 && quiet > 0.6 { sound = Array(sound.suffix(9600)); spoken = 0 } // still waiting: keep the last 0.6 s only
            else if (spoken >= 0.15 && quiet > pause) || sound.count > 16000 * 29 { finished(finish()) }
        } else if sound.count > 16000 * 29 { finished(finish()) }
    }
}

func wav(_ x: [Float]) -> Data {
    var d = Data()
    func add<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
    let size = UInt32(x.count * 2)
    d.append(Data("RIFF".utf8)); add(36 + size)
    d.append(Data("WAVEfmt ".utf8)); add(UInt32(16)); add(UInt16(1)); add(UInt16(1))
    add(UInt32(16000)); add(UInt32(32000)); add(UInt16(2)); add(UInt16(16))
    d.append(Data("data".utf8)); add(size)
    for v in x { add(Int16(max(-1, min(1, v)) * 32767)) }
    return d
}

// MARK: The floating button

final class Pill: NSView {
    var press: () -> Void = {}
    var title = "" { didSet { needsDisplay = true; setAccessibilityLabel(title) } }
    var color = NSColor(red: 0.09, green: 0.25, blue: 0.21, alpha: 1) { didSet { needsDisplay = true } }
    var level: CGFloat = 0 { didSet { needsDisplay = true } }
    override init(frame: NSRect) {
        super.init(frame: frame)
        setAccessibilityElement(true)
        setAccessibilityRole(.button)
    }
    required init?(coder: NSCoder) { nil }
    override func accessibilityPerformPress() -> Bool { press(); return true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    private var moved = false
    override func mouseDown(with event: NSEvent) { moved = false }
    override func mouseDragged(with event: NSEvent) { moved = true; window?.performDrag(with: event) }
    override func mouseUp(with event: NSEvent) { if !moved { press() } }
    override func draw(_ dirty: NSRect) {
        let shape = NSBezierPath(roundedRect: bounds.insetBy(dx: 2, dy: 2), xRadius: 26, yRadius: 26)
        color.setFill()
        shape.fill()
        NSColor.white.withAlphaComponent(0.55).setStroke()
        shape.lineWidth = 2
        shape.stroke()
        let r = 7 + min(1, level * 9) * 9
        NSColor(red: 1, green: 0.82, blue: 0.4, alpha: 1).setFill()
        NSBezierPath(ovalIn: NSRect(x: 30 - r, y: bounds.midY - r, width: 2 * r, height: 2 * r)).fill()
        let style = NSMutableParagraphStyle()
        style.lineBreakMode = .byTruncatingTail
        let text = NSAttributedString(string: title, attributes: [.font: NSFont.systemFont(ofSize: 17, weight: .semibold), .foregroundColor: NSColor.white, .paragraphStyle: style])
        let h = text.size().height
        text.draw(in: NSRect(x: 56, y: bounds.midY - h / 2, width: bounds.width - 74, height: h))
    }
}

// MARK: Putting it together

final class Keys: NSObject, NSApplicationDelegate {
    let port: Int
    let ear = Ear(), speaker = AVSpeechSynthesizer()
    var settings = Settings(), listening = false, busy = false, waiting: [([Float], pid_t)] = []
    var panel: NSPanel!, pill: Pill!, hotKey: EventHotKeyRef?, calm: DispatchWorkItem?

    init(port: Int) { self.port = port }
    var base: String { "http://127.0.0.1:\(port)/api/keys" }

    func applicationDidFinishLaunching(_ n: Notification) {
        pill = Pill(frame: NSRect(x: 0, y: 0, width: 330, height: 56))
        pill.press = { [weak self] in self?.toggle() }
        // A panel that never takes the keyboard, so the text box being typed into keeps it.
        panel = NSPanel(contentRect: pill.frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        panel.level = .statusBar
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.contentView = pill
        if let s = NSScreen.main?.visibleFrame { panel.setFrameOrigin(NSPoint(x: s.midX - 165, y: s.minY + 18)) }
        panel.orderFrontRegardless()
        ear.level = { [weak self] in self?.pill.level = CGFloat($0) }
        ear.finished = { [weak self] in self?.send($0) }
        registerHotKey()
        AXIsProcessTrustedWithOptions([kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary)
        AVCaptureDevice.requestAccess(for: .audio) { _ in }
        rest()
        Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in self?.check() }
        check()
    }

    private func registerHotKey() {
        var kind = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        InstallEventHandler(GetApplicationEventTarget(), { _, _, me in
            Unmanaged<Keys>.fromOpaque(me!).takeUnretainedValue().toggle()
            return noErr
        }, 1, &kind, Unmanaged.passUnretained(self).toOpaque(), nil)
        RegisterEventHotKey(UInt32(kVK_Space), UInt32(controlKey | optionKey), EventHotKeyID(signature: 0x48524431, id: 1), GetApplicationEventTarget(), 0, &hotKey)
    }

    /// Follows the page's settings, reports permissions back, and closes when Heard closes.
    private var missed = 0
    private func check() {
        let mic = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        var r = URLRequest(url: URL(string: base + "/check")!, timeoutInterval: 5)
        r.httpMethod = "POST"
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        r.httpBody = try? JSONSerialization.data(withJSONObject: ["mic": mic, "typing": AXIsProcessTrusted(), "listening": listening])
        URLSession.shared.dataTask(with: r) { data, response, _ in
            DispatchQueue.main.async {
                guard let data, (response as? HTTPURLResponse)?.statusCode == 200, let s = try? JSONDecoder().decode(Settings.self, from: data) else {
                    self.missed += 1
                    if self.missed > 4 { NSApp.terminate(nil) }
                    return
                }
                guard s.on else { return NSApp.terminate(nil) }
                self.missed = 0
                self.settings = s
                self.ear.pause = s.handsFree ? s.pause : nil
            }
        }.resume()
    }

    private func show(_ text: String, _ kind: String = "rest", for seconds: Double? = nil) {
        calm?.cancel()
        pill.title = text
        pill.color = kind == "live" ? NSColor(red: 0.72, green: 0.18, blue: 0.11, alpha: 1) : kind == "bad" ? NSColor(red: 0.45, green: 0.1, blue: 0.1, alpha: 1)
            : NSColor(red: 0.09, green: 0.25, blue: 0.21, alpha: 1)
        guard let seconds else { return }
        let work = DispatchWorkItem { [weak self] in self?.rest() }
        calm = work
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds, execute: work)
    }
    private func rest() {
        if listening { show(settings.handsFree ? "Listening. Pause to type" : "Listening. Press to type", "live") }
        else if busy { show("Working it out") }
        else { pill.level = 0; show("Press to talk  ⌃⌥Space") }
    }
    private func fail(_ text: String) {
        show(text, "bad", for: 5)
        NSAccessibility.post(element: pill!, notification: .announcementRequested, userInfo: [.announcement: text])
    }

    func toggle() {
        if listening {
            let last = ear.finish()
            listening = false
            ear.stop()
            if !settings.handsFree || last.count > 8000 { send(last) } else { rest() }
            return
        }
        guard AVCaptureDevice.authorizationStatus(for: .audio) == .authorized else { return fail("Allow the microphone in Settings") }
        do { try ear.start(); listening = true; speaker.stopSpeaking(at: .immediate); rest() } catch { fail("The microphone didn't start") }
    }

    private func send(_ sound: [Float]) {
        if listening && !settings.handsFree { listening = false; ear.stop() }
        guard let pid = NSWorkspace.shared.frontmostApplication?.processIdentifier, sound.count > 4800, waiting.count < 4 else { return rest() }
        waiting.append((sound, pid))
        next()
    }
    /// One at a time and in order, so sentences can't overtake each other.
    private func next() {
        guard !busy, !waiting.isEmpty else { return }
        let (sound, pid) = waiting.removeFirst()
        busy = true
        if !listening { rest() }
        var r = URLRequest(url: URL(string: base + "/act")!, timeoutInterval: 120)
        r.httpMethod = "POST"
        r.httpBody = wav(sound)
        URLSession.shared.dataTask(with: r) { data, _, _ in
            DispatchQueue.main.async {
                self.busy = false
                self.act(data.flatMap { try? JSONDecoder().decode(Reply.self, from: $0) }, pid)
                self.next()
            }
        }.resume()
    }

    private func act(_ reply: Reply?, _ pid: pid_t) {
        guard let reply else { return fail("Heard didn't answer") }
        if let why = reply.detail { return settings.handsFree ? rest() : fail(why) }
        var result = Typing.Result.done, told = "", words = ""
        if let c = reply.command {
            told = c.name
            switch c.does {
            case "press": result = Typing.press(c.value, in: pid)
            case "type": words = c.value; result = Typing.type(words, into: pid)
            case "say": say(c.value)
            case "open":
                guard let app = NSWorkspace.shared.urlForApplication(withBundleIdentifier: c.value) else { return fail("That app isn't on this Mac") }
                NSWorkspace.shared.openApplication(at: app, configuration: .init())
            case "stop": if listening { toggle() }
            default: result = .failed
            }
        } else if let text = reply.text, !text.isEmpty {
            told = text
            words = text
            result = Typing.type(text, into: pid)
        } else { return settings.handsFree ? rest() : fail("I didn't catch that") }
        switch result {
        case .done: show("✓ " + told, listening ? "live" : "rest", for: 2.5)
        case .noField: keep(words, "Click a text box first")
        case .secret: fail("I don't type into password boxes")
        case .failed: keep(words, "The app changed")
        case .notAllowed: keep(words, "Allow typing in Settings")
        }
    }
    /// The words are never lost: if they can't be typed they go on the clipboard.
    private func keep(_ text: String, _ why: String) {
        guard !text.isEmpty else { return fail(why) }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        fail(why + ". Words copied")
    }
    private func say(_ text: String) {
        // Hands-free must not hear the Mac's own voice, so it stops listening until the sentence is over.
        if listening { ear.stop(); speaker.delegate = self }
        speaker.speak(AVSpeechUtterance(string: text))
    }
}
extension Keys: AVSpeechSynthesizerDelegate {
    func speechSynthesizer(_ s: AVSpeechSynthesizer, didFinish u: AVSpeechUtterance) {
        DispatchQueue.main.async { if self.listening { try? self.ear.start() } }
    }
}

guard CommandLine.arguments.count == 2, let port = Int(CommandLine.arguments[1]) else {
    print("Heard opens this for you. Turn it on from the Use page.")
    exit(2)
}
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let keys = Keys(port: port)
app.delegate = keys
app.run()
