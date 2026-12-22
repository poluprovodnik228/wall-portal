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
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facedetector.FaceDetector
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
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
    /** Magnification of the face crop relative to the full frame (for 3D pose scale). */
    val poseScale: Float,
)

/**
 * Two-stage native tracker:
 *  1) BlazeFace full-range detector finds small/far faces on the full upright frame;
 *  2) Face Landmarker tracks 478 landmarks on a 256 px square crop around the face.
 * A found face is reported from landmarks alone; the transformation matrix is
 * optional and is only needed for the 3D wall pose.
 * Frames are processed synchronously on one background thread; while busy, newer
 * camera frames replace a single pending slot (latest-only, no queue).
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
    )

    private val thread = HandlerThread("face-tracker").also { it.start() }
    private val handler = Handler(thread.looper)
    private val running = AtomicBoolean(false)
    private val scheduled = AtomicBoolean(false)
    private val pending = AtomicReference<TrackedFrame?>(null)
    private val dropped = AtomicLong(0)

    // Only touched on handler thread.
    private var detector: FaceDetector? = null
    private var landmarker: FaceLandmarker? = null
    private var fpsWindowStartMs = 0L
    private var fpsCount = 0
    private var lastInferenceFps = 0f
    private var lastStageLogMs = 0L
    private var lastStageFound = false
    private var lastVideoTimestampMs = 0L

    fun droppedFrames(): Long = dropped.get()

    fun isRunning(): Boolean = running.get()

    fun start() {
        if (!running.compareAndSet(false, true)) return
        handler.post {
            initOnTrackerThread()
        }
    }

    /**
     * Takes ownership of [bitmap]. Returns false only when the tracker is not
     * running; the caller must recycle the bitmap in that case.
     * [rotationDegrees] is kept for API compatibility; frames are already upright.
     */
    fun submit(
        bitmap: Bitmap,
        timestampUs: Long,
        cameraFps: Float,
        @Suppress("UNUSED_PARAMETER") rotationDegrees: Int,
    ): Boolean {
        if (!running.get()) return false
        val frame = TrackedFrame(bitmap, timestampUs, cameraFps)
        pending.getAndSet(frame)?.let { replaced ->
            if (!replaced.bitmap.isRecycled) replaced.bitmap.recycle()
            dropped.incrementAndGet()
        }
        schedule()
        return true
    }

    private fun schedule() {
        if (!running.get()) return
        if (!scheduled.compareAndSet(false, true)) return
        handler.post { processNext() }
    }

    private fun initOnTrackerThread() {
        if (!running.get() || landmarker != null) return
        val missing = listOf(MODEL_ASSET, DETECTOR_MODEL).firstOrNull { asset ->
            try {
                context.assets.open(asset).use { }
                false
            } catch (_: Exception) {
                true
            }
        }
        if (missing != null) {
            running.set(false)
            callback.onError(
                "Нет $missing в assets — запустите android/tools/download_face_landmarker.sh перед сборкой",
            )
            return
        }
        lastVideoTimestampMs = 0L
        try {
            createModels(Delegate.GPU)
        } catch (gpuError: Throwable) {
            Log.w(TAG, "GPU delegate failed, falling back to CPU: ${gpuError.message}")
            closeModels()
            try {
                createModels(Delegate.CPU)
            } catch (cpuError: Throwable) {
                running.set(false)
                closeModels()
                callback.onError("Face tracker не создан: ${cpuError.message ?: cpuError.javaClass.simpleName}")
            }
        }
    }

    private fun createModels(delegate: Delegate) {
        val detectorBase = BaseOptions.builder()
            .setModelAssetPath(DETECTOR_MODEL)
            .setDelegate(delegate)
            .build()
        detector = FaceDetector.createFromOptions(
            context,
            FaceDetector.FaceDetectorOptions.builder()
                .setBaseOptions(detectorBase)
                .setRunningMode(RunningMode.IMAGE)
                .setMinDetectionConfidence(0.15f)
                .setMinSuppressionThreshold(0.25f)
                .build(),
        )
        // Face Landmarker runs on a small 256 px crop; CPU VIDEO mode is
        // synchronous, keeps temporal tracking and avoids GPU-thread issues.
        val lmBase = BaseOptions.builder()
            .setModelAssetPath(MODEL_ASSET)
            .setDelegate(Delegate.CPU)
            .build()
        landmarker = FaceLandmarker.createFromOptions(
            context,
            FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(lmBase)
                .setRunningMode(RunningMode.VIDEO)
                .setNumFaces(1)
                .setMinFaceDetectionConfidence(0.35f)
                .setMinFacePresenceConfidence(0.35f)
                .setMinTrackingConfidence(0.35f)
                .setOutputFaceBlendshapes(false)
                .setOutputFacialTransformationMatrixes(true)
                .build(),
        )
    }

    private fun processNext() {
        scheduled.set(false)
        if (!running.get()) return
        val lm = landmarker
        val det = detector
        val frame = pending.getAndSet(null) ?: return
        val bitmap = frame.bitmap
        if (lm == null || det == null || bitmap.isRecycled) {
            if (!bitmap.isRecycled) bitmap.recycle()
            return
        }
        val startNs = SystemClock.elapsedRealtimeNanos()
        var found = false
        var matrix: FloatArray? = null
        var landmarks: ByteArray? = null
        var poseScale = 1f
        var errorMsg: String? = null
        var stageBox: String = "none"
        var stageLm: String = "not-run"
        try {
            val fullW = bitmap.width
            val fullH = bitmap.height
            val fullImage = BitmapImageBuilder(bitmap).build()
            // Do NOT close fullImage here: MPImage.close() recycles the wrapped
            // bitmap, and we still need it to cut out the face crop below.
            val detections = det.detect(fullImage).detections()
            val box = detections
                .maxByOrNull { it.boundingBox().width() * it.boundingBox().height() }
                ?.boundingBox()
            stageBox = if (box != null) {
                "${box.width().toInt()}x${box.height().toInt()}@${box.centerX().toInt()},${box.centerY().toInt()}"
            } else {
                "dets=${detections.size}"
            }
            if (box != null) {
                val minSide = minOf(fullW, fullH)
                val side = (maxOf(box.width(), box.height()) * 1.9f)
                    .coerceIn(32f, minSide.toFloat())
                    .toInt()
                    .coerceAtLeast(16)
                if (side <= fullW && side <= fullH) {
                    // Keep the crop a full square inside the frame so the face
                    // stays centered even when it is near an image edge.
                    val x0 = (box.centerX() - side / 2f).roundToInt().coerceIn(0, fullW - side)
                    val y0 = (box.centerY() - side / 2f).roundToInt().coerceIn(0, fullH - side)
                    val crop = Bitmap.createBitmap(bitmap, x0, y0, side, side)
                    val scaled = Bitmap.createScaledBitmap(crop, LANDMARK_INPUT_SIZE, LANDMARK_INPUT_SIZE, true)
                    crop.recycle()
                    val frameTsMs = maxOf(frame.timestampUs / 1000L, lastVideoTimestampMs + 1L)
                    lastVideoTimestampMs = frameTsMs
                    val mp: MPImage = BitmapImageBuilder(scaled).build()
                    val result = try {
                        lm.detectForVideo(mp, frameTsMs)
                    } finally {
                        // mp.close() recycles `scaled`.
                        mp.close()
                    }
                    val face = result.faceLandmarks().firstOrNull()
                    val mats = result.facialTransformationMatrixes()
                    val hasMatrix = mats.isPresent && mats.get().isNotEmpty()
                    stageLm = "face=${face?.size ?: 0} mat=$hasMatrix crop=${side}@$x0,$y0"
                    if (face != null && face.isNotEmpty()) {
                        found = true
                        if (hasMatrix) {
                            matrix = mats.get()[0].copyOf()
                        }
                        val n = minOf(face.size, MAX_LANDMARKS)
                        val pts = ByteArray(n * 2)
                        for (i in 0 until n) {
                            val p = face[i]
                            val fx = ((x0 + p.x() * side) / fullW).coerceIn(0f, 1f)
                            val fy = ((y0 + p.y() * side) / fullH).coerceIn(0f, 1f)
                            pts[i * 2] = (fx * 255f).roundToInt().toByte()
                            pts[i * 2 + 1] = (fy * 255f).roundToInt().toByte()
                        }
                        landmarks = pts
                        // The crop was enlarged to fill the landmark input.
                        poseScale = ((fullW.toFloat() / side) + (fullH.toFloat() / side)) * 0.5f
                    }
                }
            }
        } catch (e: Throwable) {
            errorMsg = e.message ?: e.javaClass.simpleName
        }
        val inferenceMs = ((SystemClock.elapsedRealtimeNanos() - startNs).coerceAtLeast(0L)) / 1_000_000.0
        if (!bitmap.isRecycled) bitmap.recycle()
        val nowStage = SystemClock.elapsedRealtime()
        if (running.get() && (nowStage - lastStageLogMs >= 1000L || found != lastStageFound)) {
            lastStageLogMs = nowStage
            lastStageFound = found
            Log.i(
                TAG,
                "stage box=$stageBox lm=[$stageLm] found=$found matrix=${matrix != null} " +
                    "scale=${"%.2f".format(poseScale)} err=${errorMsg ?: ""}",
            )
        }

        if (errorMsg != null && running.get()) {
            callback.onError("Face tracker: $errorMsg")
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
        if (running.get()) {
            callback.onObservation(
                FaceObservation(
                    faceFound = found,
                    matrix = matrix,
                    landmarks = landmarks,
                    captureTimestampUs = frame.timestampUs,
                    timestampMs = frame.timestampUs / 1000L,
                    inferenceMs = inferenceMs.toFloat(),
                    inferenceFps = lastInferenceFps,
                    cameraFps = frame.cameraFps,
                    poseScale = poseScale,
                ),
            )
        }
        schedule()
    }

    private fun closeModels() {
        val d = detector
        detector = null
        try {
            d?.close()
        } catch (e: Throwable) {
            Log.w(TAG, "close detector failed: ${e.message}")
        }
        val lm = landmarker
        landmarker = null
        try {
            lm?.close()
        } catch (e: Throwable) {
            Log.w(TAG, "close landmarker failed: ${e.message}")
        }
        lastVideoTimestampMs = 0L
    }

    fun stop() {
        if (!running.getAndSet(false)) return
        handler.post {
            pending.getAndSet(null)?.let { if (!it.bitmap.isRecycled) it.bitmap.recycle() }
            closeModels()
        }
    }

    fun release() {
        stop()
        handler.postDelayed({
            pending.getAndSet(null)?.let { if (!it.bitmap.isRecycled) it.bitmap.recycle() }
            closeModels()
            thread.quitSafely()
        }, 500L)
    }

    companion object {
        private const val TAG = "WallPortalFace"
        const val MODEL_ASSET = "face_landmarker.task"
        const val DETECTOR_MODEL = "blaze_face_full_range.tflite"
        private const val LANDMARK_INPUT_SIZE = 256
        private const val MAX_LANDMARKS = 478
    }
}
