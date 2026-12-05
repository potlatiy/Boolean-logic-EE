// Draws the app icon (a white AND gate on a light-blue tile) at every size macOS needs.
// Usage: make_icon <output.iconset folder>, then: iconutil -c icns <folder>

import AppKit

let folder = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)

func color(_ hex: Int, _ alpha: CGFloat = 1) -> NSColor {
    NSColor(srgbRed: CGFloat((hex >> 16) & 0xff) / 255, green: CGFloat((hex >> 8) & 0xff) / 255,
            blue: CGFloat(hex & 0xff) / 255, alpha: alpha)
}

func render(_ pixels: Int) -> Data {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels, bitsPerSample: 8,
                               samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                               bytesPerRow: 0, bitsPerPixel: 0)!
    rep.size = NSSize(width: pixels, height: pixels)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let ctx = NSGraphicsContext.current!.cgContext
    let k = CGFloat(pixels) / 1024          // everything below is drawn on a 1024 grid
    ctx.scaleBy(x: k, y: k)

    // The tile: macOS icon grid (824 × 824, corner radius 185) with a soft shadow
    let tile = NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 185, yRadius: 185)
    NSGraphicsContext.saveGraphicsState()
    let shadow = NSShadow()
    shadow.shadowColor = color(0x0b1c2c, 0.28)
    shadow.shadowOffset = NSSize(width: 0, height: -12)
    shadow.shadowBlurRadius = 28
    shadow.set()
    color(0x38bdf8).setFill()
    tile.fill()
    NSGraphicsContext.restoreGraphicsState()
    NSGradient(starting: color(0x8bdcfd), ending: color(0x0284c7))!.draw(in: tile, angle: -65)

    // Wires: two inputs into the gate, one output with the verdict dot
    color(0xffffff).setStroke()
    color(0xffffff).setFill()
    for y in [437.0, 587.0] {
        let wire = NSBezierPath()
        wire.move(to: NSPoint(x: 250, y: y))
        wire.line(to: NSPoint(x: 420, y: y))
        wire.lineWidth = 34
        wire.lineCapStyle = .round
        wire.stroke()
        NSBezierPath(ovalIn: NSRect(x: 250 - 30, y: y - 30, width: 60, height: 60)).fill()
    }
    let out = NSBezierPath()
    out.move(to: NSPoint(x: 700, y: 512))
    out.line(to: NSPoint(x: 770, y: 512))
    out.lineWidth = 34
    out.lineCapStyle = .round
    out.stroke()
    NSBezierPath(ovalIn: NSRect(x: 770 - 44, y: 512 - 44, width: 88, height: 88)).fill()

    // The AND gate
    let gate = NSBezierPath()
    gate.move(to: NSPoint(x: 400, y: 357))
    gate.line(to: NSPoint(x: 555, y: 357))
    gate.appendArc(withCenter: NSPoint(x: 555, y: 512), radius: 155, startAngle: -90, endAngle: 90, clockwise: false)
    gate.line(to: NSPoint(x: 400, y: 667))
    gate.close()
    gate.fill()

    // ∧ inside the gate
    let glyph = NSAttributedString(string: "∧", attributes: [
        .font: NSFont.systemFont(ofSize: 300, weight: .heavy),
        .foregroundColor: color(0x0284c7),
    ])
    let size = glyph.size()
    glyph.draw(at: NSPoint(x: 528 - size.width / 2, y: 512 - size.height / 2 + 4))

    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

for points in [16, 32, 128, 256, 512] {
    try render(points).write(to: folder.appendingPathComponent("icon_\(points)x\(points).png"))
    try render(points * 2).write(to: folder.appendingPathComponent("icon_\(points)x\(points)@2x.png"))
}
