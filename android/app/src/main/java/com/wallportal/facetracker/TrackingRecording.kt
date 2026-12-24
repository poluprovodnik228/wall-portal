package com.wallportal.facetracker

import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import java.io.File
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit

/** Camera2 result for the same sensor timestamp as the supplied image. */
data class FrameCaptureMetadata(
    val exposureNs: Long = -1,
    val iso: Int = -1,
    val focusDiopters: Float = -1f,
    val afState: Int = -1,
    val aeMode: Int = -1,
    val cropLeft: Int = -1,
    val cropTop: Int = -1,
    val cropRight: Int = -1,
    val cropBottom: Int = -1,
)

/** One opt-in test capture; disk I/O and JPEG encoding stay off camera/inference threads. */
class TrackingRecording(
    parent: File,
    private val onFinished: (File, String) -> Unit,
) {
    val directory = File(parent, "capture-${System.currentTimeMillis()}")
    private val deadlineNs = SystemClock.elapsedRealtimeNanos() + DURATION_MS * 1_000_000L
    private data class Frame(val bitmap: Bitmap, val row: String, val filename: String)

    private val frames = ArrayBlockingQueue<Frame>(4)
    private val observations = ArrayList<String>()
    @Volatile private var accepting = true
    @Volatile private var firstCaptureUs = Long.MAX_VALUE
    @Volatile private var lastCaptureUs = Long.MIN_VALUE
    private var seen = 0
    private var written = 0
    private var dropped = 0

    init {
        check(directory.mkdirs()) { "Не удалось создать каталог теста" }
        Thread(::writeCapture, "tracking-recording").also {
            it.isDaemon = true
            it.start()
        }
    }

    @Synchronized
    fun offer(bitmap: Bitmap, timestampUs: Long, metadata: FrameCaptureMetadata, profile: CaptureProfile) {
        if (!accepting) return
        if (SystemClock.elapsedRealtimeNanos() >= deadlineNs) {
            accepting = false
            return
        }
        seen++
        if (firstCaptureUs == Long.MAX_VALUE) firstCaptureUs = timestampUs
        lastCaptureUs = timestampUs
        if (frames.remainingCapacity() == 0) {
            dropped++
            return
        }
        val filename = "$timestampUs.jpg"
        val row = listOf(timestampUs, filename, bitmap.width, bitmap.height,
            metadata.exposureNs, metadata.iso, metadata.focusDiopters, metadata.afState,
            metadata.aeMode, profile.name, metadata.cropLeft, metadata.cropTop,
            metadata.cropRight, metadata.cropBottom).joinToString("\t")
        val copy = try {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        } catch (_: RuntimeException) {
            null
        }
        if (copy == null) {
            dropped++
        } else if (!frames.offer(Frame(copy, row, filename))) {
            copy.recycle()
            dropped++
        }
    }

    @Synchronized
    fun observe(observation: FaceObservation, candidate: Vec3?, accepted: Vec3?, jump: Boolean, calibrated: Boolean) {
        if (observation.captureTimestampUs !in firstCaptureUs..lastCaptureUs) return
        // A 25 s / 30 fps recording is normally under 750 results. Bound even
        // this small diagnostic buffer in case a camera delivers unexpected FPS.
        if (observations.size < 1800) {
            observations.add(TrackingTrace.row(observation, candidate, accepted, jump, calibrated))
        }
    }

    @Synchronized
    fun stop() {
        accepting = false
    }

    private fun writeCapture() {
        var error: String? = null
        try {
            File(directory, "frames.tsv").bufferedWriter().use { manifest ->
                manifest.appendLine(FRAME_HEADER)
                while (accepting || frames.isNotEmpty()) {
                    if (SystemClock.elapsedRealtimeNanos() >= deadlineNs) stop()
                    val frame = frames.poll(100, TimeUnit.MILLISECONDS) ?: continue
                    try {
                        val file = File(directory, frame.filename)
                        val ok = file.outputStream().buffered().use {
                            frame.bitmap.compress(Bitmap.CompressFormat.JPEG, 96, it)
                        }
                        if (!ok) throw IllegalStateException("JPEG encode failed")
                        manifest.appendLine(frame.row)
                        written++
                    } finally {
                        frame.bitmap.recycle()
                    }
                }
            }
        } catch (e: Exception) {
            error = e.message ?: e.javaClass.simpleName
            Log.e("WallPortalFace", "capture write failed", e)
        } finally {
            stop()
            while (true) (frames.poll() ?: break).bitmap.recycle()
            // The final inference can finish after the final camera image.
            try {
                Thread.sleep(500)
                val lines = synchronized(this) { observations.toList() }
                File(directory, "observations.tsv").bufferedWriter().use { out ->
                    out.appendLine(TrackingTrace.HEADER)
                    lines.forEach { out.appendLine(it) }
                }
                File(directory, "summary.txt").writeText(
                    "camera_frames=$seen\nsaved_frames=$written\nrecording_drops=$dropped\n" +
                        "observations=${lines.size}\nerror=${error.orEmpty()}\n",
                )
            } catch (e: Exception) {
                error = e.message ?: e.javaClass.simpleName
            }
            val status = error?.let { "Ошибка записи: $it" } ?: "Тест записан: $written/$seen кадров"
            Log.i("WallPortalFace", "$status ${directory.name}")
            onFinished(directory, status)
        }
    }

    companion object {
        const val DURATION_MS = 25_000L
        const val FRAME_HEADER = "capture_us\tfile\twidth\theight\texposure_ns\tiso\tfocus_diopters\taf_state\tae_mode\tprofile\tcrop_left\tcrop_top\tcrop_right\tcrop_bottom"
    }
}
