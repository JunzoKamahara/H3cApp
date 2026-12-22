import Darwin
import Foundation

// Which Host a request to POST /api/uploads or DELETE /api/uploads/{id} may
// carry (GitHub issue #18, v1.1 4.3), checked with the head, before any of
// the body is read, a 100 Continue is sent or room is held. A Host that is
// not well formed is 400; a well-formed one that is not allowed is 403.
// Allowed: loopback and localhost on the port the server listens on; with
// access from other devices on, this Mac's own addresses (read for each
// request, so an old address is not let in) and Bonjour name on that port;
// and, whatever that setting, each name and port registered on this Mac
// for a Tailscale name or a reverse proxy - matched exactly, never by a
// suffix, a wildcard, a DNS answer or a forwarding header. The rest of the
// API keeps its own Host rule (HTTPServer.isForeignHost).

/// A Host header, parsed strictly: a name or an IP and a port.
struct HostHeader: Hashable, Sendable {
    enum Name: Hashable, Sendable {
        case ipv4([UInt8])
        case ipv6([UInt8])
        /// Lowercased, without the one trailing dot an absolute name may have.
        case dns(String)
    }

    let name: Name
    /// From 1 to 65535; 80 when the header gives none.
    let port: Int
    /// Whether the port was written out (a registered host must have one).
    let portGiven: Bool

    /// The form it is compared and kept in: "name:port", an IPv6 in brackets.
    var text: String {
        switch name {
        case .ipv4(let bytes): return bytes.map(String.init).joined(separator: ".") + ":\(port)"
        case .ipv6(let bytes):
            var address = in6_addr()
            withUnsafeMutableBytes(of: &address) { $0.copyBytes(from: bytes) }
            var buffer = [CChar](repeating: 0, count: Int(INET6_ADDRSTRLEN))
            inet_ntop(AF_INET6, &address, &buffer, socklen_t(buffer.count))
            return "[\(String(cString: buffer))]:\(port)"
        case .dns(let host): return "\(host):\(port)"
        }
    }

    /// The header's value, or why it is not one (a 400).
    static func parse(_ raw: String?) -> Result<HostHeader, HostHeaderError> {
        guard let raw, !raw.isEmpty else { return .failure(.missing) }
        // Whitespace inside, a list, user info, a path or query, a
        // percent-encoding: none belongs in a Host.
        let refused = CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: ",@/?#\\%\"'<>"))
        guard raw.unicodeScalars.allSatisfy({ $0.isASCII && !refused.contains($0) && $0.value >= 0x21 }) else {
            return .failure(.malformed)
        }
        var rest = Substring(raw)
        let name: Name
        if rest.hasPrefix("[") {
            guard let close = rest.firstIndex(of: "]") else { return .failure(.malformed) }
            let inner = rest[rest.index(after: rest.startIndex) ..< close]
            var address = in6_addr()
            guard !inner.isEmpty, inner.allSatisfy({ $0.isHexDigit || $0 == ":" || $0 == "." }),
                  inet_pton(AF_INET6, String(inner), &address) == 1 else { return .failure(.malformed) }
            name = .ipv6(withUnsafeBytes(of: &address) { Array($0) })
            rest = rest[rest.index(after: close)...]
            guard rest.isEmpty || rest.hasPrefix(":") else { return .failure(.malformed) }
        } else {
            guard !rest.contains("["), !rest.contains("]") else { return .failure(.malformed) }
            let colons = rest.filter { $0 == ":" }.count
            guard colons <= 1 else { return .failure(.malformed) } // an IPv6 without brackets
            let hostPart = colons == 1 ? rest[..<rest.firstIndex(of: ":")!] : rest
            rest = colons == 1 ? rest[rest.firstIndex(of: ":")!...] : ""
            guard let parsed = parseName(hostPart) else { return .failure(.malformed) }
            name = parsed
        }
        guard rest.hasPrefix(":") else { return .success(HostHeader(name: name, port: 80, portGiven: false)) }
        guard let port = parsePort(rest.dropFirst()) else { return .failure(.badPort) }
        return .success(HostHeader(name: name, port: port, portGiven: true))
    }

    /// A name or a dotted IPv4 address.
    private static func parseName(_ text: Substring) -> Name? {
        var host = text
        if host.hasSuffix(".") { host = host.dropLast() } // an absolute name's one trailing dot
        guard !host.isEmpty, !host.hasPrefix("."), !host.hasSuffix("."), !host.contains(".."),
              host.utf8.allSatisfy({ isNameByte($0) }) else { return nil }
        if host.allSatisfy({ $0.isASCII && ($0.isNumber || $0 == ".") }) {
            // All digits and dots: a whole IPv4 address or nothing.
            let parts = host.split(separator: ".", omittingEmptySubsequences: false)
            guard parts.count == 4 else { return nil }
            var bytes: [UInt8] = []
            for part in parts {
                guard (1 ... 3).contains(part.count), part == "0" || !part.hasPrefix("0"),
                      let value = Int(part), value <= 255 else { return nil }
                bytes.append(UInt8(value))
            }
            return .ipv4(bytes)
        }
        return .dns(host.lowercased())
    }

    private static func isNameByte(_ byte: UInt8) -> Bool {
        (0x30 ... 0x39).contains(byte) || (0x41 ... 0x5A).contains(byte) || (0x61 ... 0x7A).contains(byte)
            || byte == 0x2D || byte == 0x2E || byte == 0x5F // - . _
    }

    /// 1-65535 in plain decimal, without leading zeros.
    private static func parsePort(_ text: Substring) -> Int? {
        guard (1 ... 5).contains(text.count), text.utf8.allSatisfy({ (0x30 ... 0x39).contains($0) }),
              !text.hasPrefix("0"), let value = Int(text), (1 ... 65535).contains(value) else { return nil }
        return value
    }

    var isLoopback: Bool {
        switch name {
        case .ipv4(let bytes): return bytes == [127, 0, 0, 1]
        case .ipv6(let bytes): return bytes == Array(repeating: 0, count: 15) + [1]
        case .dns(let host): return host == "localhost"
        }
    }
}

enum HostHeaderError: Error, Equatable {
    case missing
    case malformed
    case badPort

    var message: String {
        switch self {
        case .missing: return "an upload request needs a Host header"
        case .malformed: return "the Host header is not one name or address and a port"
        case .badPort: return "the Host header's port is not a number from 1 to 65535"
        }
    }
}

/// The Host rule of the upload endpoints.
struct UploadHostPolicy: Sendable {
    /// The names and ports registered on this Mac (Settings > General > API),
    /// each kept as HostHeader.text.
    static let extraHostsKey = "H3cApp.apiUploadHosts"

    /// Whether the server takes requests from other devices.
    let acceptsExternal: Bool
    /// The registered hosts, read for each request.
    var extraHosts: @Sendable () -> [String] = { UploadHostPolicy.savedExtraHosts() }
    /// This Mac's Bonjour names (lowercased), read for each request.
    var ownNames: @Sendable () -> Set<String> = { [] }
    /// This Mac's addresses on its active interfaces, read for each request.
    var ownAddresses: @Sendable () -> Set<HostHeader.Name> = { UploadHostPolicy.interfaceAddresses() }

    /// Whether a request with this Host may upload or delete, when the
    /// server listens on `port`: nil, or the 400 or 403 to answer.
    func refusal(host raw: String?, port: Int) -> HTTPResponse? {
        let host: HostHeader
        switch HostHeader.parse(raw) {
        case .success(let parsed): host = parsed
        case .failure(let error): return .error(400, error.message, code: "bad_host")
        }
        if Set(extraHosts()).contains(host.text) { return nil }
        if host.port == port {
            if host.isLoopback { return nil }
            if acceptsExternal {
                if case .dns(let name) = host.name, ownNames().contains(name) { return nil }
                if ownAddresses().contains(host.name) { return nil }
            }
        }
        return .error(403, "this Host may not upload: use this Mac's own address or register the name and port in H3cApp's API settings",
                      code: "host_not_allowed")
    }

    /// The registered hosts, as kept.
    static func savedExtraHosts(_ defaults: UserDefaults = .standard) -> [String] {
        (defaults.array(forKey: extraHostsKey) as? [String]) ?? []
    }

    /// A host to register, from what the user typed ("name:port", an IPv6
    /// in brackets): the form it is kept in, or nil when it is not one or
    /// has no port.
    static func registrable(_ typed: String) -> String? {
        guard case .success(let host) = HostHeader.parse(typed.trimmingCharacters(in: .whitespaces)),
              host.portGiven else { return nil }
        return host.text
    }

    /// This Mac's IPv4 and IPv6 addresses on interfaces that are up,
    /// loopback aside (it is let in by name).
    static func interfaceAddresses() -> Set<HostHeader.Name> {
        var list: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&list) == 0, let first = list else { return [] }
        defer { freeifaddrs(list) }
        var result: Set<HostHeader.Name> = []
        for entry in sequence(first: first, next: { $0.pointee.ifa_next }) {
            let flags = Int32(entry.pointee.ifa_flags)
            guard let address = entry.pointee.ifa_addr, flags & IFF_UP != 0, flags & IFF_LOOPBACK == 0 else { continue }
            switch Int32(address.pointee.sa_family) {
            case AF_INET:
                address.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { pointer in
                    var value = pointer.pointee.sin_addr
                    result.insert(.ipv4(withUnsafeBytes(of: &value) { Array($0) }))
                }
            case AF_INET6:
                address.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { pointer in
                    var value = pointer.pointee.sin6_addr
                    var bytes = withUnsafeBytes(of: &value) { Array($0) }
                    // The kernel keeps a link-local address's interface in
                    // its second word; a Host never carries it.
                    if bytes[0] == 0xfe, bytes[1] & 0xc0 == 0x80 { bytes[2] = 0; bytes[3] = 0 }
                    result.insert(.ipv6(bytes))
                }
            default:
                break
            }
        }
        return result
    }
}
