// Minimal Swift wrapper over the `eng` C ABI (`include/engine.h`).
//
// The Swift package gets the C header `include/engine.h` from the module CEng. A project that
// takes only this file can use a bridging header.

#if canImport(CEng)
import CEng
#endif

/// Error codes returned by `eng_*` functions, paired with `eng_last_error()`.
public enum NexError: Error, CustomStringConvertible {
    case badArg(String)
    case io(String)
    case badModel(String)
    case unsupported(String)
    case noMemory(String)
    case contextFull(String)
    case cancelled(String)
    case unknown(Int32, String)

    public var description: String {
        switch self {
        case .badArg(let msg):      return "ENG_BAD_ARG: \(msg)"
        case .io(let msg):          return "ENG_IO: \(msg)"
        case .badModel(let msg):    return "ENG_BAD_MODEL: \(msg)"
        case .unsupported(let msg): return "ENG_UNSUPPORTED: \(msg)"
        case .noMemory(let msg):    return "ENG_NO_MEMORY: \(msg)"
        case .contextFull(let msg): return "ENG_CONTEXT_FULL: \(msg)"
        case .cancelled(let msg):   return "ENG_CANCELLED: \(msg)"
        case .unknown(let c, let m): return "ENG_STATUS(\(c)): \(m)"
        }
    }

    static func from(status: eng_status) -> NexError {
        let msg = eng_last_error().map { String(cString: $0) } ?? ""
        switch status {
        case ENG_BAD_ARG:      return .badArg(msg)
        case ENG_IO:           return .io(msg)
        case ENG_BAD_MODEL:    return .badModel(msg)
        case ENG_UNSUPPORTED:  return .unsupported(msg)
        case ENG_NO_MEMORY:    return .noMemory(msg)
        case ENG_CONTEXT_FULL: return .contextFull(msg)
        case ENG_CANCELLED:    return .cancelled(msg)
        default:               return .unknown(Int32(status.rawValue), msg)
        }
    }
}

/// Generation and session parameters mirroring `eng_params`.
public struct NexParams: Sendable {
    public var nCtx: UInt32
    public var nThreads: UInt32
    public var maxTokens: UInt32
    public var temperature: Float
    public var topK: Int32
    public var topP: Float
    public var seed: UInt64
    public var draftMax: UInt32

    public init(
        nCtx: UInt32,
        nThreads: UInt32,
        maxTokens: UInt32,
        temperature: Float,
        topK: Int32,
        topP: Float,
        seed: UInt64,
        draftMax: UInt32
    ) {
        self.nCtx = nCtx
        self.nThreads = nThreads
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.seed = seed
        self.draftMax = draftMax
    }

    /// Returns defaults reported by `eng_default_params()`.
    public static func `default`() -> NexParams {
        let p = eng_default_params()
        return NexParams(
            nCtx: p.n_ctx,
            nThreads: p.n_threads,
            maxTokens: p.max_tokens,
            temperature: p.temperature,
            topK: p.top_k,
            topP: p.top_p,
            seed: p.seed,
            draftMax: p.draft_max
        )
    }

    fileprivate func toC() -> eng_params {
        var p = eng_default_params()
        p.n_ctx = nCtx
        p.n_threads = nThreads
        p.max_tokens = maxTokens
        p.temperature = temperature
        p.top_k = topK
        p.top_p = topP
        p.seed = seed
        p.draft_max = draftMax
        return p
    }
}

/// Loaded model handle (`eng_model *`).
public final class NexModel {
    fileprivate var handle: OpaquePointer?

    /// Loads a model from `path`.
    public init(path: String) throws {
        var out: OpaquePointer?
        let status = path.withCString { eng_model_load($0, &out) }
        guard status == ENG_OK, let loaded = out else {
            throw NexError.from(status: status)
        }
        self.handle = loaded
    }

    deinit {
        if let handle = handle {
            eng_model_free(handle)
        }
    }

    /// Creates a new inference session for this model.
    public func makeSession(params: NexParams? = nil) throws -> NexSession {
        try NexSession(model: self, params: params)
    }
}

/// Inference session handle (`eng_session *`).
///
/// Retains its owning `NexModel` so the model always outlives the session.
public final class NexSession {
    private let model: NexModel
    private var handle: OpaquePointer?

    /// Creates a session backed by `model`. When `params` is `nil`, the C
    /// library's default parameters are used.
    public init(model: NexModel, params: NexParams? = nil) throws {
        guard let modelHandle = model.handle else {
            throw NexError.badArg("model handle is nil")
        }
        var out: OpaquePointer?
        let status: eng_status
        if let params = params {
            var cParams = params.toC()
            status = eng_session_new(modelHandle, &cParams, &out)
        } else {
            status = eng_session_new(modelHandle, nil, &out)
        }
        guard status == ENG_OK, let created = out else {
            throw NexError.from(status: status)
        }
        self.model = model
        self.handle = created
    }

    deinit {
        if let handle = handle {
            eng_session_free(handle)
        }
    }

    /// Runs generation for `prompt`, invoking `onToken` with complete UTF-8
    /// chunks as they arrive. Return `false` from `onToken` to cancel.
    public func generate(
        prompt: String,
        onToken: (String) -> Bool
    ) throws {
        guard let handle = handle else {
            throw NexError.badArg("session handle is nil")
        }

        let status: eng_status = withoutActuallyEscaping(onToken) { escapingOnToken in
            let context = StreamContext(onToken: escapingOnToken)
            let userPtr = Unmanaged.passUnretained(context).toOpaque()

            let cb: eng_token_cb = { text, len, user in
                guard let user = user, let text = text, len > 0 else { return 0 }
                let ctx = Unmanaged<StreamContext>.fromOpaque(user).takeUnretainedValue()
                let bytes = UnsafeRawBufferPointer(start: text, count: len)
                return ctx.push(bytes) ? 0 : 1
            }

            let res = prompt.withCString { cPrompt in
                eng_generate(handle, cPrompt, cb, userPtr)
            }
            if res == ENG_OK {
                context.flushRemainder()
            }
            return res
        }

        if status != ENG_OK {
            throw NexError.from(status: status)
        }
    }

    /// Signals an in-flight `generate` call to stop.
    public func cancel() {
        if let handle = handle {
            eng_cancel(handle)
        }
    }
}

/// Buffers incomplete trailing UTF-8 bytes across token callbacks so callers
/// always receive complete UTF-8 `String` chunks.
private final class StreamContext {
    private let onToken: (String) -> Bool
    private var pending: [UInt8] = []

    init(onToken: @escaping (String) -> Bool) {
        self.onToken = onToken
    }

    func push(_ bytes: UnsafeRawBufferPointer) -> Bool {
        pending.append(contentsOf: bytes)
        let validCount = Self.validUTF8PrefixLength(pending)
        guard validCount > 0 else { return true }

        let chunk = String(decoding: pending[..<validCount], as: UTF8.self)
        pending.removeFirst(validCount)
        return onToken(chunk)
    }

    func flushRemainder() {
        guard !pending.isEmpty else { return }
        let chunk = String(decoding: pending, as: UTF8.self)
        pending.removeAll()
        _ = onToken(chunk)
    }

    /// Returns the largest prefix length that ends on a complete UTF-8 scalar boundary.
    private static func validUTF8PrefixLength(_ bytes: [UInt8]) -> Int {
        let count = bytes.count
        var i = count
        var cont = 0
        // Walk back over up to 3 trailing continuation bytes (10xxxxxx).
        while i > 0 && cont < 3 && (bytes[i - 1] & 0xC0) == 0x80 {
            i -= 1
            cont += 1
        }
        guard i > 0 else { return count }
        let lead = bytes[i - 1]
        let expected: Int
        if lead < 0x80 {
            expected = 1
        } else if (lead & 0xE0) == 0xC0 {
            expected = 2
        } else if (lead & 0xF0) == 0xE0 {
            expected = 3
        } else if (lead & 0xF8) == 0xF0 {
            expected = 4
        } else {
            // Invalid lead byte; emit everything so decoder replaces it.
            return count
        }
        let available = count - (i - 1)
        return available < expected ? (i - 1) : count
    }
}
