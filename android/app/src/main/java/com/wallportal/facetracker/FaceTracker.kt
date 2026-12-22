package com.wallportal.facetracker

import android.content.Context
import android.graphics.Bitmap
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.roundToInt

data class FaceObservation(
    val faceFound: Boolean,
    val matrix: FloatArray?,
    val landmarks: ByteArray?,
    val captureTimestampUs: Long,
    val timestampMs: Long,
    val inferenceMs: Float,
    val inferenceFps: Float,
    val cameraFps: Float,
)

/**
 * MediaPipe Face Landmarker in LIVE_STREAM mode with one frame in flight.
 * Frames arriving while inference is busy replace a single pending slot, so
 * the tracker always works on the newest available frame and never builds a
 * queue of stale faces.
 */
class FaceTracker(
    private val context: Context,
    private val callback: Callback,
) {
    interface Callback {
        fun onObservation(observation: FaceObservation)
        fun onError(message: String)
    }

    private data class TrackedFrame(
        val bitmap: Bitmap,
        val timestampUs: Long,
        val cameraFps: Float,
        val rotationDegrees: Int,
    )

    private val thread = HandlerThread("face-tracker").also { it.start() }
    private val handler = Handler(thread.looper)
    private val running = AtomicBoolean(false)
    private val scheduled = AtomicBoolean(false)
    private val pending = AtomicReference<TrackedFrame?>(null)
    private val dropped = AtomicLong(0)

    // Only touched on handler thread.
    private var landmarker: FaceLandmarker? = null
    private var inFlight = false
    private var inFlightFrame: TrackedFrame? = null
    private var inFlightImage: MPImage? = null
    private var closeRequested = false
    private var fpsWindowStartMs = 0L
    private var fpsCount = 0
    private var lastInferenceFps = 0f

    @Volatile private var detectStartNs = 0L
    @Volatile private var lastTimestampMs = 0L

    fun droppedFrames(): Long = dropped.get()

    fun isRunning(): Boolean = running.get()

    fun start() {
        if (!running.compareAndSet(false, true)) return
        handler.post {
            closeRequested = false
            initOnTrackerThread()
        }
    }

    /**
     * Takes ownership of [bitmap]. Returns false only when the tracker is not
     * running; the caller must recycle the bitmap in that case.
     */
    fun submit(
        bitmap: Bitmap,
        timestampUs: Long,
        cameraFps: Float,
        rotationDegrees: Int,
    ): Boolean {
        if (!running.get()) return false
        val frame = TrackedFrame(bitmap, timestampUs, cameraFps, rotationDegrees)
        pending.getAndSet(frame)?.let { replaced ->
            if (!replaced.bitmap.isRecycled) replaced.bitmap.recycle()
            dropped.incrementAndGet()
        }
        schedule()
        return true
    }

    private fun schedule() {
        if (!running.get() || inFlight) return
        if (!scheduled.compareAndSet(false, true)) return
        handler.post { processNext() }
    }

    private fun processNext() {
        scheduled.set(false)
        if (!running.get() || inFlight) return
        val lm = landmarker ?: return
        val frame = pending.getAndSet(null) ?: return
        if (frame.bitmap.isRecycled) return

        val mpImage = try {
            BitmapImageBuilder(frame.bitmap).build()
        } catch (e: Throwable) {
            frame.bitmap.recycle()
            callback.onError("MPImage: ${e.message}")
            return
        }
        val timestampMs = frame.timestampUs / 1000L
        inFlight = true
        inFlightFrame = frame
        inFlightImage = mpImage
        detectStartNs = SystemClock.elapsedRealtimeNanos()
        lastTimestampMs = timestampMs
        try {
            val imageOptions = ImageProcessingOptions.builder()
                .setRotationDegrees(frame.rotationDegrees)
                .build()
            lm.detectAsync(mpImage, imageOptions, timestampMs)
        } catch (e: Throwable) {
            inFlight = false
            inFlightFrame = null
            inFlightImage = null
            try {
                mpImage.close()
            } catch (_: Exception) {
            }
            if (!frame.bitmap.isRecycled) frame.bitmap.recycle()
            callback.onError("detectAsync: ${e.message}")
            schedule()
        }
    }

    private fun initOnTrackerThread() {
        if (!running.get() || landmarker != null) return
        val modelMissing = try {
            context.assets.open(MODEL_ASSET).use { }
            false
        } catch (_: Exception) {
            true
        }
        if (modelMissing) {
            running.set(false)
            callback.onError(
                "Нет $MODEL_ASSET в assets — запустите android/tools/download_face_landmarker.sh перед сборкой",
            )
            return
        }
        try {
            landmarker = createLandmarker(Delegate.GPU)
        } catch (gpuError: Throwable) {
            Log.w(TAG, "GPU delegate failed, falling back to CPU: ${gpuError.message}")
            try {
                landmarker = createLandmarker(Delegate.CPU)
            } catch (cpuError: Throwable) {
                running.set(false)
                landmarker = null
                callback.onError("Face Landmarker не создан: ${cpuError.message ?: cpuError.javaClass.simpleName}")
            }
        }
    }

    private fun createLandmarker(delegate: Delegate): FaceLandmarker {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath(MODEL_ASSET)
            .setDelegate(delegate)
            .build()
        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumFaces(1)
            .setMinFaceDetectionConfidence(0.35f)
            .setMinFacePresenceConfidence(0.35f)
            .setMinTrackingConfidence(0.35f)
            .setOutputFaceBlendshapes(false)
            .setOutputFacialTransformationMatrixes(true)
            .setResultListener { result, _ -> onResult(result) }
            .setErrorListener { e -> onError(e) }
            .build()
        return FaceLandmarker.createFromOptions(context, options)
    }

    // Called on MediaPipe's result thread.
    private fun onResult(result: FaceLandmarkerResult) {
        val nowNs = SystemClock.elapsedRealtimeNanos()
        val started = detectStartNs
        val inferenceMs = if (started > 0) {
            ((nowNs - started).coerceAtLeast(0L)) / 1_000_000.0
        } else {
            0.0
        }
        val matrixOptional = result.facialTransformationMatrixes()
        val matrices = if (matrixOptional.isPresent) matrixOptional.get() else emptyList()
        val matrix = if (matrices.isNotEmpty()) matrices[0].copyOf() else null
        val face = result.faceLandmarks().firstOrNull()
        val landmarks = if (face != null) {
            val n = minOf(face.size, 478)
            val out = ByteArray(n * 2)
            for (i in 0 until n) {
                val lm = face[i]
                out[i * 2] = (lm.x().coerceIn(0f, 1f) * 255f).roundToInt().toByte()
                out[i * 2 + 1] = (lm.y().coerceIn(0f, 1f) * 255f).roundToInt().toByte()
            }
            out
        } else {
            null
        }
        val found = face != null && matrix != null
        val timestampMs = result.timestampMs()
        handler.post {
            finish(found, matrix, landmarks, timestampMs, inferenceMs, null)
        }
    }

    // Called on MediaPipe's error thread.
    private fun onError(error: RuntimeException) {
        val nowNs = SystemClock.elapsedRealtimeNanos()
        val started = detectStartNs
        val inferenceMs = if (started > 0) {
            ((nowNs - started).coerceAtLeast(0L)) / 1_000_000.0
        } else {
            0.0
        }
        handler.post {
            finish(false, null, null, lastTimestampMs, inferenceMs, error.message ?: "inference error")
        }
    }

    private fun finish(
        found: Boolean,
        matrix: FloatArray?,
        landmarks: ByteArray?,
        timestampMs: Long,
        inferenceMs: Double,
        error: String?,
    ) {
        val frame = inFlightFrame
        val image = inFlightImage
        inFlightFrame = null
        inFlightImage = null
        inFlight = false
        if (image != null) {
            try {
                image.close()
            } catch (_: Exception) {
            }
        }
        if (frame != null && !frame.bitmap.isRecycled) {
            frame.bitmap.recycle()
        }

        if (error != null && running.get()) {
            callback.onError("Face Landmarker: $error")
        }

        val nowMs = SystemClock.elapsedRealtime()
        if (fpsWindowStartMs == 0L) fpsWindowStartMs = nowMs
        fpsCount += 1
        val elapsed = nowMs - fpsWindowStartMs
        if (elapsed >= 1000L) {
            lastInferenceFps = fpsCount * 1000f / elapsed
            fpsCount = 0
            fpsWindowStartMs = nowMs
        }

        if (frame != null && running.get()) {
            callback.onObservation(
                FaceObservation(
                    faceFound = found,
                    matrix = matrix,
                    landmarks = landmarks,
                    captureTimestampUs = frame.timestampUs,
                    timestampMs = timestampMs,
                    inferenceMs = inferenceMs.toFloat(),
                    inferenceFps = lastInferenceFps,
                    cameraFps = frame.cameraFps,
                ),
            )
        }
        if (closeRequested) {
            closeLandmarker()
            return
        }
        schedule()
    }

    private fun closeLandmarker() {
        val lm = landmarker
        landmarker = null
        if (lm != null) {
            try {
                lm.close()
            } catch (e: Throwable) {
                Log.w(TAG, "close landmarker failed: ${e.message}")
            }
        }
    }

    fun stop() {
        if (!running.getAndSet(false)) return
        handler.post {
            pending.getAndSet(null)?.let { if (!it.bitmap.isRecycled) it.bitmap.recycle() }
            if (inFlight) {
                closeRequested = true
            } else {
                closeLandmarker()
            }
        }
    }

    fun release() {
        stop()
        handler.postDelayed({
            pending.getAndSet(null)?.let { if (!it.bitmap.isRecycled) it.bitmap.recycle() }
            if (!inFlight) closeLandmarker()
            thread.quitSafely()
        }, 500L)
    }

    companion object {
        private const val TAG = "WallPortalFace"
        const val MODEL_ASSET = "face_landmarker.task"
    }
}
