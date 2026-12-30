// Minimal Kotlin/JNI wrapper over the `eng` C ABI (`include/engine.h`).
//
// Expects the native shared library `libeng.so` implementing the `external`
// methods declared in `NexNative` below.
package ai.nex.engine

/** Status codes matching `eng_status` in `include/engine.h`. */
enum class NexStatus(val code: Int) {
    OK(0),
    BAD_ARG(1),
    IO(2),
    BAD_MODEL(3),
    UNSUPPORTED(4),
    NO_MEMORY(5),
    CONTEXT_FULL(6),
    CANCELLED(7);

    companion object {
        fun fromCode(code: Int): NexStatus =
            entries.firstOrNull { it.code == code } ?: BAD_ARG
    }
}

/** Exception thrown when a native `eng_*` call returns a non-OK status. */
class NexException(
    val status: NexStatus,
    message: String = "",
) : RuntimeException(if (message.isNotEmpty()) "${status.name}: $message" else status.name)

/** Generation and session parameters mirroring `eng_params`. */
data class NexParams(
    val nCtx: Int,
    val nThreads: Int,
    val maxTokens: Int,
    val temperature: Float,
    val topK: Int,
    val topP: Float,
    val seed: Long,
    val draftMax: Int,
) {
    companion object {
        /** Returns defaults reported by `eng_default_params()`. */
        fun default(): NexParams = NexNative.defaultParams()
    }
}

/**
 * Streaming callback invoked for each generated UTF-8 text chunk.
 * Return `false` to stop generation.
 */
fun interface TokenCallback {
    fun onToken(text: String): Boolean
}

/** Loaded model handle (`eng_model *`). */
class NexModel private constructor(
    internal var handle: Long,
) : AutoCloseable {

    /** Creates a new inference session for this model. */
    fun newSession(params: NexParams? = null): NexSession {
        check(handle != 0L) { "NexModel is closed" }
        val sessionHandle = NexNative.sessionNew(handle, params)
        return NexSession(this, sessionHandle)
    }

    override fun close() {
        val h = handle
        if (h != 0L) {
            handle = 0L
            NexNative.modelFree(h)
        }
    }

    companion object {
        /** Loads a model from [path]. */
        fun load(path: String): NexModel {
            val h = NexNative.modelLoad(path)
            return NexModel(h)
        }
    }
}

/**
 * Inference session handle (`eng_session *`).
 *
 * Keeps a reference to its owning [NexModel] so callers cannot accidentally
 * drop the model reference while the session is alive.
 */
class NexSession internal constructor(
    private val model: NexModel,
    private var handle: Long,
) : AutoCloseable {

    /**
     * Runs generation for [prompt], invoking [callback] with each UTF-8 chunk.
     * Return `false` from [callback] to cancel generation.
     */
    fun generate(prompt: String, callback: TokenCallback) {
        check(handle != 0L) { "NexSession is closed" }
        val code = NexNative.generate(handle, prompt, callback)
        if (code != NexStatus.OK.code) {
            throw NexException(NexStatus.fromCode(code), NexNative.lastError())
        }
    }

    /** Signals an in-flight [generate] call to stop. */
    fun cancel() {
        val h = handle
        if (h != 0L) {
            NexNative.cancel(h)
        }
    }

    override fun close() {
        val h = handle
        if (h != 0L) {
            handle = 0L
            NexNative.sessionFree(h)
        }
    }
}

/** Raw JNI bindings to `libeng`. */
internal object NexNative {
    init {
        System.loadLibrary("eng")
    }

    external fun defaultParams(): NexParams
    external fun modelLoad(path: String): Long
    external fun sessionNew(modelHandle: Long, params: NexParams?): Long
    external fun generate(sessionHandle: Long, prompt: String, callback: TokenCallback): Int
    external fun cancel(sessionHandle: Long)
    external fun sessionFree(sessionHandle: Long)
    external fun modelFree(modelHandle: Long)
    external fun lastError(): String
}
