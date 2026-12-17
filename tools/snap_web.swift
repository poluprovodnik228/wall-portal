// tools/snap_web.swift
//
// Универсальный скриншотщик веб-страницы на macOS через WKWebView.
//
// Использование:
//   swift tools/snap_web.swift <url> <out.png> [--width 390] [--height 844] [--wait 2.5]
//
// Параметры:
//   <url>       адрес страницы (http://, https:// или file://)
//   <out.png>   путь для готового PNG (родительские папки должны существовать)
//   --width     ширина вьюпорта в точках (по умолчанию 390)
//   --height    высота вьюпорта в точках (по умолчанию 844)
//   --wait      сколько секунд ждать после загрузки страницы, чтобы успели
//               отработать скрипты/шрифты/анимации (по умолчанию 2.5)
//
// Требует только стандартные фреймворки macOS (AppKit + WebKit), запускается
// как обычный swift-скрипт. Окно создаётся вне экрана и не перехватывает фокус.
//
// Коды выхода: 0 — успех, 1 — ошибка аргументов, 2 — страница не загрузилась,
// 3 — не удалось сделать снимок, 4 — не удалось записать PNG.

import AppKit
import WebKit
import Darwin

func usage() -> String {
    return """
    Использование: swift tools/snap_web.swift <url> <out.png> [--width 390] [--height 844] [--wait 2.5]
    """
}

func fail(_ message: String, code: Int32) -> Never {
    FileHandle.standardError.write(("snap_web: " + message + "\n").data(using: .utf8)!)
    exit(code)
}

// --- Разбор аргументов -------------------------------------------------------

var positional: [String] = []
var width = 390.0
var height = 844.0
var waitSeconds = 2.5

let argv = CommandLine.arguments
var idx = 1
while idx < argv.count {
    let arg = argv[idx]
    switch arg {
    case "--width", "--height", "--wait":
        guard idx + 1 < argv.count else { fail("нет значения для \(arg)", code: 1) }
        let value = argv[idx + 1]
        switch arg {
        case "--width":
            guard let v = Double(value), v > 0 else { fail("некорректный --width: \(value)", code: 1) }
            width = v
        case "--height":
            guard let v = Double(value), v > 0 else { fail("некорректный --height: \(value)", code: 1) }
            height = v
        default:
            guard let v = Double(value), v >= 0 else { fail("некорректный --wait: \(value)", code: 1) }
            waitSeconds = v
        }
        idx += 2
    case "-h", "--help":
        print(usage())
        exit(0)
    default:
        positional.append(arg)
        idx += 1
    }
}

guard positional.count == 2 else {
    fail("нужно указать ровно <url> и <out.png>\n" + usage(), code: 1)
}

let urlString = positional[0]
let outputPath = positional[1]

guard let url = URL(string: urlString) else {
    fail("некорректный URL: \(urlString)", code: 1)
}

// --- Приложение и offscreen-окно --------------------------------------------

let app = NSApplication.shared
app.setActivationPolicy(.accessory)

let rect = NSRect(x: 0, y: 0, width: width, height: height)
let window = NSWindow(
    contentRect: rect,
    styleMask: [.borderless],
    backing: .buffered,
    defer: false
)
// Держим окно далеко за пределами экрана и не активируем приложение.
window.setFrameOrigin(NSPoint(x: -20000, y: -20000))
window.isReleasedWhenClosed = false

let configuration = WKWebViewConfiguration()
let webView = WKWebView(frame: rect, configuration: configuration)
window.contentView = webView

// --- Загрузка страницы -------------------------------------------------------

final class NavigationState: NSObject, WKNavigationDelegate {
    var finished = false
    var failed = false
    var error: String?

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        finished = true
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        failed = true
        self.error = error.localizedDescription
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        failed = true
        self.error = error.localizedDescription
    }
}

let navState = NavigationState()
webView.navigationDelegate = navState

// Окно должно существовать в иерархии, но нам не нужен фокус:
// orderFrontRegardless показывает его без активации приложения.
window.orderFrontRegardless()
webView.load(URLRequest(url: url))

func spinRunLoop(timeout: TimeInterval, until condition: () -> Bool) {
    let deadline = Date().addingTimeInterval(timeout)
    while !condition() && Date() < deadline {
        RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.05))
    }
}

// Ждём завершения навигации (не дольше 30 секунд), затем даём странице
// дорисоваться и выполнить скрипты.
spinRunLoop(timeout: 30, until: { navState.finished || navState.failed })

if navState.failed {
    fail("не удалось загрузить \(urlString): \(navState.error ?? "неизвестная ошибка")", code: 2)
}
if !navState.finished {
    fail("таймаут загрузки \(urlString)", code: 2)
}

if waitSeconds > 0 {
    RunLoop.current.run(until: Date().addingTimeInterval(waitSeconds))
}

// --- Снимок и запись PNG -----------------------------------------------------

var snapshotImage: NSImage?
var snapshotError: String?
var snapshotDone = false

webView.takeSnapshot(with: nil) { image, error in
    snapshotImage = image
    snapshotError = error?.localizedDescription
    snapshotDone = true
}

spinRunLoop(timeout: 15, until: { snapshotDone })

guard let image = snapshotImage else {
    fail("не удалось сделать снимок: \(snapshotError ?? "пустое изображение")", code: 3)
}
guard let tiff = image.tiffRepresentation,
      let bitmap = NSBitmapImageRep(data: tiff),
      let png = bitmap.representation(using: .png, properties: [:])
else {
    fail("не удалось конвертировать снимок в PNG", code: 3)
}

do {
    try png.write(to: URL(fileURLWithPath: outputPath))
} catch {
    fail("не удалось записать \(outputPath): \(error.localizedDescription)", code: 4)
}

let size = "\(Int(image.size.width))x\(Int(image.size.height))"
print("snap_web: сохранено \(outputPath) (\(size))")
exit(0)
