// Boolean Spam Bot for macOS: a native window around the demo app.
//
// On launch it starts the project's own Python server (app.py) on a free port,
// shows the page in a WebKit window, and stops the server when the app quits.
// The decisions therefore come from exactly the same code as the experiment.

import Cocoa
import WebKit

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var server: Process?
    private var serverURL: URL?
    private var output = ""        // everything the server printed, shown if it fails
    private var quitting = false

    nonisolated override init() { super.init() }

    /// The project folder, written into Info.plist when the app is built.
    private var projectURL: URL {
        let path = Bundle.main.object(forInfoDictionaryKey: "BSBProjectPath") as? String ?? ""
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        buildMenu()
        buildWindow()
        startServer()
        if #available(macOS 14, *) { NSApp.activate() } else { NSApp.activate(ignoringOtherApps: true) }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ notification: Notification) {
        quitting = true
        server?.terminate()
    }

    // MARK: Window

    private func buildWindow() {
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        webView = WKWebView(frame: .zero, configuration: config)

        let background = NSColor(srgbRed: 0.965, green: 0.976, blue: 0.988, alpha: 1)  // the page's #f6f9fc
        let screen = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let size = NSSize(width: min(1480, screen.width * 0.94), height: min(960, screen.height * 0.94))
        window = NSWindow(contentRect: NSRect(origin: .zero, size: size),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "Boolean Spam Bot"
        window.titlebarAppearsTransparent = true
        window.backgroundColor = background
        window.minSize = NSSize(width: 960, height: 640)
        window.contentView = webView
        window.center()
        window.setFrameAutosaveName("BooleanSpamBotWindow")
        window.makeKeyAndOrderFront(nil)

        show(title: "Starting the bot…", detail: "Loading the rules and the 5,574 test messages.", spinner: true)
    }

    // MARK: The Python server

    private func startServer() {
        let python = projectURL.appendingPathComponent(".venv/bin/python")
        let script = projectURL.appendingPathComponent("app.py")
        guard FileManager.default.isExecutableFile(atPath: python.path),
              FileManager.default.fileExists(atPath: script.path) else {
            show(title: "Can't find the project",
                 detail: "This app runs the bot from \(projectURL.path).\n\nOpen that folder and double-click “Start demo.command” once to set it up, then open this app again.")
            return
        }

        let process = Process()
        process.executableURL = python
        process.arguments = [script.path, "--no-browser", "--port", "0", "--watch-parent"]
        process.currentDirectoryURL = projectURL
        var environment = ProcessInfo.processInfo.environment
        environment["PYTHONUNBUFFERED"] = "1"   // so the address line arrives straight away
        process.environment = environment

        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return }
            Task { @MainActor in self?.received(text) }
        }
        process.terminationHandler = { [weak self] finished in
            let code = finished.terminationStatus
            Task { @MainActor in self?.serverStopped(code: code) }
        }

        do {
            try process.run()
            server = process
        } catch {
            show(title: "Couldn't start the bot", detail: error.localizedDescription)
        }
    }

    private func received(_ text: String) {
        output += text
        guard serverURL == nil,
              let range = output.range(of: #"http://127\.0\.0\.1:\d+"#, options: .regularExpression),
              let url = URL(string: String(output[range])) else { return }
        serverURL = url
        webView.load(URLRequest(url: url))
    }

    private func serverStopped(code: Int32) {
        guard !quitting else { return }
        show(title: "The bot stopped",
             detail: "The Python server exited with code \(code).\n\n" + String(output.suffix(1500)))
    }

    // MARK: Menu actions

    @objc private func reloadPage(_ sender: Any?) {
        if let url = serverURL { webView.load(URLRequest(url: url)) }
    }

    @objc private func zoomIn(_ sender: Any?) { webView.pageZoom = min(2.0, webView.pageZoom + 0.1) }
    @objc private func zoomOut(_ sender: Any?) { webView.pageZoom = max(0.5, webView.pageZoom - 0.1) }
    @objc private func actualSize(_ sender: Any?) { webView.pageZoom = 1.0 }

    private func buildMenu() {
        let bar = NSMenu()

        let app = NSMenu()
        app.addItem(withTitle: "About Boolean Spam Bot", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: "Hide Boolean Spam Bot", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        app.addItem(withTitle: "Hide Others", action: #selector(NSApplication.hideOtherApplications(_:)), keyEquivalent: "h")
            .keyEquivalentModifierMask = [.command, .option]
        app.addItem(withTitle: "Show All", action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: "Quit Boolean Spam Bot", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        add(app, to: bar)

        // The Edit menu is what makes ⌘C, ⌘V and ⌘A work in the chat box.
        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        edit.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "z").keyEquivalentModifierMask = [.command, .shift]
        edit.addItem(.separator())
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        add(edit, to: bar)

        // Zoom is handy on a projector.
        let view = NSMenu(title: "View")
        view.addItem(withTitle: "Reload", action: #selector(reloadPage(_:)), keyEquivalent: "r").target = self
        view.addItem(.separator())
        view.addItem(withTitle: "Actual Size", action: #selector(actualSize(_:)), keyEquivalent: "0").target = self
        view.addItem(withTitle: "Zoom In", action: #selector(zoomIn(_:)), keyEquivalent: "=").target = self
        view.addItem(withTitle: "Zoom Out", action: #selector(zoomOut(_:)), keyEquivalent: "-").target = self
        view.addItem(.separator())
        view.addItem(withTitle: "Enter Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
            .keyEquivalentModifierMask = [.command, .control]
        add(view, to: bar)

        let windows = NSMenu(title: "Window")
        windows.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windows.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        add(windows, to: bar)
        NSApp.windowsMenu = windows

        NSApp.mainMenu = bar
    }

    private func add(_ menu: NSMenu, to bar: NSMenu) {
        let item = NSMenuItem()
        item.submenu = menu
        bar.addItem(item)
    }

    // MARK: Status pages (shown before the bot is ready, or if it fails)

    private func show(title: String, detail: String, spinner: Bool = false) {
        func escape(_ text: String) -> String {
            text.replacingOccurrences(of: "&", with: "&amp;")
                .replacingOccurrences(of: "<", with: "&lt;")
                .replacingOccurrences(of: ">", with: "&gt;")
        }
        let html = """
        <!DOCTYPE html><html><head><meta charset="utf-8"><style>
        html, body { height: 100%; margin: 0; }
        body { display: grid; place-items: center; background: #f6f9fc; color: #0b1c2c;
               font: 15px/1.55 -apple-system, BlinkMacSystemFont, sans-serif; -webkit-font-smoothing: antialiased; }
        .box { text-align: center; max-width: 560px; padding: 24px; }
        .logo { width: 56px; height: 56px; border-radius: 16px; margin: 0 auto 18px; display: grid; place-items: center;
                color: #fff; font: 600 28px -apple-system, sans-serif; background: linear-gradient(140deg, #7dd3fc, #0ea5e9);
                box-shadow: 0 10px 24px -12px rgba(14, 165, 233, .9); }
        h1 { font-size: 20px; font-weight: 650; margin: 0 0 6px; letter-spacing: -.02em; }
        p { margin: 0; color: #44566a; white-space: pre-wrap; overflow-wrap: anywhere; }
        .spin { width: 22px; height: 22px; margin: 22px auto 0; border-radius: 50%; border: 2.5px solid #e0f2fe;
                border-top-color: #0ea5e9; animation: turn .8s linear infinite; }
        @keyframes turn { to { transform: rotate(360deg); } }
        </style></head><body><div class="box"><div class="logo">∧</div>
        <h1>\(escape(title))</h1><p>\(escape(detail))</p>\(spinner ? "<div class=\"spin\"></div>" : "")
        </div></body></html>
        """
        webView.loadHTMLString(html, baseURL: nil)
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
