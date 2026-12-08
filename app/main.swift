// AI Detector.app — native window around the local Python detector server.
// Starts server.py on a free localhost port, shows it in a WKWebView, and
// kills the server (freeing its memory) when the app quits.
import Cocoa
import WebKit

final class AppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate {
    var window: NSWindow!
    var web: WKWebView!
    var server: Process?
    var port: Int = 0
    var logURL: URL!

    var home: URL {
        if let p = Bundle.main.object(forInfoDictionaryKey: "AIDetectorHome") as? String,
           FileManager.default.fileExists(atPath: p + "/server.py") {
            return URL(fileURLWithPath: p)
        }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Downloads/ai-detector")
    }

    func applicationDidFinishLaunching(_ n: Notification) {
        buildMenu()
        web = WKWebView(frame: .zero, configuration: WKWebViewConfiguration())
        web.uiDelegate = self
        web.navigationDelegate = self
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1280, height: 860),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "AI Detector"
        window.contentView = web
        window.setFrameAutosaveName("AIDetectorMain")
        if !window.setFrameUsingName("AIDetectorMain") { window.center() }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        showMessage("Starting…", detail: "Launching the detector engine.")
        startServer()
    }

    // MARK: server
    func freePort() -> Int {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        addr.sin_port = 0
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(fd, $0, len) }
        }
        _ = withUnsafeMutablePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.getsockname(fd, $0, &len) }
        }
        return Int(UInt16(bigEndian: addr.sin_port))
    }

    // Self-contained build: Python, engine and models live inside the .app
    var bundled: URL? {
        guard let res = Bundle.main.resourceURL else { return nil }
        return FileManager.default.fileExists(atPath: res.appendingPathComponent("engine/server.py").path) ? res : nil
    }

    func startServer() {
        let engine = bundled?.appendingPathComponent("engine") ?? home
        let py = bundled?.appendingPathComponent("python/bin/python3") ?? home.appendingPathComponent(".venv/bin/python")
        guard FileManager.default.isExecutableFile(atPath: py.path) else {
            showMessage("Setup needed",
                        detail: "Couldn't find the detector at \(home.path). Run run.sh there once to install it.")
            return
        }
        port = freePort()
        let logs = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs")
        try? FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
        logURL = logs.appendingPathComponent("AI Detector.log")
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        let log = try? FileHandle(forWritingTo: logURL)

        let p = Process()
        p.executableURL = py
        // -s: ignore the user's own site-packages, -B: never write .pyc into the signed bundle
        p.arguments = (bundled != nil ? ["-s", "-B"] : []) + [engine.appendingPathComponent("server.py").path, "--no-browser"]
        p.currentDirectoryURL = engine
        var env = ProcessInfo.processInfo.environment
        env["AIDET_PORT"] = String(port)
        env["AIDET_PARENT_PID"] = String(getpid())
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        if let res = bundled {
            env["AIDET_MODEL_DIR"] = res.appendingPathComponent("models").path
            env["HF_HUB_OFFLINE"] = "1"
            env.removeValue(forKey: "PYTHONPATH")
            env.removeValue(forKey: "PYTHONHOME")
        } else if modelsCached() {
            env["HF_HUB_OFFLINE"] = "1"
        }
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        p.environment = env
        p.standardOutput = log
        p.standardError = log
        p.terminationHandler = { [weak self] proc in
            DispatchQueue.main.async {
                guard let self = self, self.server != nil else { return }
                self.showMessage("The detector stopped",
                                 detail: "Exit code \(proc.terminationStatus). Details: \(self.logURL.path)")
            }
        }
        do { try p.run() } catch {
            showMessage("Couldn't start", detail: error.localizedDescription); return
        }
        server = p
        waitForServer(attempt: 0)
    }

    func modelsCached() -> Bool {
        let hub = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".cache/huggingface/hub")
        return ["models--desklib--ai-text-detector-v1.01", "models--Qwen--Qwen2.5-0.5B",
                "models--Qwen--Qwen2.5-0.5B-Instruct"].allSatisfy {
            FileManager.default.fileExists(atPath: hub.appendingPathComponent($0).path)
        }
    }

    func waitForServer(attempt: Int) {
        let url = URL(string: "http://127.0.0.1:\(port)/api/status")!
        URLSession.shared.dataTask(with: url) { [weak self] data, _, _ in
            DispatchQueue.main.async {
                guard let self = self else { return }
                if data != nil {
                    self.web.load(URLRequest(url: URL(string: "http://127.0.0.1:\(self.port)/")!))
                } else if attempt < 240 {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { self.waitForServer(attempt: attempt + 1) }
                } else {
                    self.showMessage("The detector didn't start", detail: "Details: \(self.logURL.path)")
                }
            }
        }.resume()
    }

    func stopServer() {
        guard let p = server else { return }
        server = nil
        if p.isRunning {
            p.terminate()
            let deadline = Date().addingTimeInterval(3)
            while p.isRunning && Date() < deadline { usleep(50_000) }
            if p.isRunning { kill(p.processIdentifier, SIGKILL) }
        }
    }

    func applicationWillTerminate(_ n: Notification) { stopServer() }
    func applicationShouldTerminateAfterLastWindowClosed(_ s: NSApplication) -> Bool { true }

    // MARK: UI helpers
    func showMessage(_ title: String, detail: String) {
        let html = """
        <html><head><meta name="color-scheme" content="light dark"><style>
        body{font:15px -apple-system;display:flex;height:100vh;margin:0;align-items:center;justify-content:center;
        text-align:center;background:#f6f5f2;color:#1c1b19}
        @media (prefers-color-scheme:dark){body{background:#141413;color:#eceae4}}
        h1{font-size:20px;font-weight:600;margin:0 0 6px} p{opacity:.65;max-width:520px;margin:0 auto}
        </style></head><body><div><h1>\(title)</h1><p>\(detail)</p></div></body></html>
        """
        web.loadHTMLString(html, baseURL: nil)
    }

    // <input type=file> support
    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.beginSheetModal(for: window) { r in completionHandler(r == .OK ? panel.urls : nil) }
    }

    // keep the window on the detector; open anything else in the default browser
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if let u = action.request.url, action.navigationType == .linkActivated, u.host != "127.0.0.1" {
            NSWorkspace.shared.open(u); decisionHandler(.cancel); return
        }
        decisionHandler(.allow)
    }

    func buildMenu() {
        let main = NSMenu()
        let appItem = NSMenuItem(); main.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "About AI Detector",
                        action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Hide AI Detector", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit AI Detector", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu

        // Edit menu is what makes Cmd+C / Cmd+V / Cmd+A work inside the web view
        let editItem = NSMenuItem(); main.addItem(editItem)
        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        edit.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        edit.addItem(.separator())
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = edit

        let winItem = NSMenuItem(); main.addItem(winItem)
        let win = NSMenu(title: "Window")
        win.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        win.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        winItem.submenu = win
        NSApp.mainMenu = main
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
signal(SIGTERM) { _ in DispatchQueue.main.async { NSApp.terminate(nil) } }
app.run()
