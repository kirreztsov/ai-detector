// Draws the 1024x1024 app icon PNG: rounded square, magnifier over text lines.
// Usage: swift icon.swift out.png
import Cocoa

let size: CGFloat = 1024
let img = NSImage(size: NSSize(width: size, height: size))
img.lockFocus()
let ctx = NSGraphicsContext.current!.cgContext

// macOS icon grid: 824pt body inset in 1024 canvas
let body = NSRect(x: 100, y: 100, width: 824, height: 824)
let path = NSBezierPath(roundedRect: body, xRadius: 185, yRadius: 185)
ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: -12), blur: 28, color: NSColor(white: 0, alpha: 0.28).cgColor)
NSColor(calibratedRed: 0.18, green: 0.36, blue: 0.84, alpha: 1).setFill()
path.fill()
ctx.restoreGState()
NSGradient(starting: NSColor(calibratedRed: 0.27, green: 0.47, blue: 0.95, alpha: 1),
           ending: NSColor(calibratedRed: 0.13, green: 0.26, blue: 0.70, alpha: 1))!.draw(in: path, angle: -90)

// paper sheet
let sheet = NSBezierPath(roundedRect: NSRect(x: 250, y: 220, width: 430, height: 560), xRadius: 40, yRadius: 40)
NSColor(white: 1, alpha: 0.96).setFill(); sheet.fill()
// text lines: human (grey) and flagged (coral)
let lines: [(CGFloat, CGFloat, Bool)] = [(690, 330, false), (620, 290, true), (550, 330, true), (480, 250, false), (410, 310, false), (340, 200, false)]
for (y, w, flagged) in lines {
    let r = NSBezierPath(roundedRect: NSRect(x: 300, y: y, width: w, height: 34), xRadius: 17, yRadius: 17)
    (flagged ? NSColor(calibratedRed: 0.93, green: 0.36, blue: 0.27, alpha: 1)
             : NSColor(calibratedWhite: 0.78, alpha: 1)).setFill()
    r.fill()
}
// magnifier
let lens = NSRect(x: 520, y: 300, width: 300, height: 300)
NSColor(white: 1, alpha: 0.25).setFill(); NSBezierPath(ovalIn: lens).fill()
let ring = NSBezierPath(ovalIn: lens.insetBy(dx: 18, dy: 18)); ring.lineWidth = 36
NSColor.white.setStroke(); ring.stroke()
let handle = NSBezierPath()
handle.move(to: NSPoint(x: 775, y: 345)); handle.line(to: NSPoint(x: 865, y: 255))
handle.lineWidth = 56; handle.lineCapStyle = .round; handle.stroke()

img.unlockFocus()
let rep = NSBitmapImageRep(data: img.tiffRepresentation!)!
try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
