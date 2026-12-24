package com.wallportal.facetracker

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.RectF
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
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.hypot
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
    /** Face lost; 33-point body fallback is available for the preview. */
    val bodyFound: Boolean = false,
    val bodyLandmarks: ByteArray? = null,
    /** Landmarks are a short visual hold, not a fresh face measurement. */
    val heldFace: Boolean = false,
    /** Capture time of the actual face measurement (may be older than this frame). */
    val measurementTimestampUs: Long = captureTimestampUs,
    /** Body landmarks came from a new Pose inference on this frame. */
    val bodyMeasured: Boolean = false,
    /** The pose's head passed confidence and anatomy checks. */
    val bodyHeadValid: Boolean = false,
    /** Capture time of the actual body measurement (may be older than this frame). */
    val bodyMeasurementTimestampUs: Long = captureTimestampUs,
    /** Filtered face motion in full-frame pixels per second. */
    val faceSpeedPxPerSec: Float = 0f,
    /** Approximate current face size in full-frame pixels. */
    val faceSizePx: Float = 0f,
    /** Validated pose head center in normalized upright image coordinates. */
    val bodyHeadNormX: Float = 0f,
    val bodyHeadNormY: Float = 0f,
    val bodyHeadConfidence: Float = 0f,
    val frameWidth: Int = 0,
    val frameHeight: Int = 0,
    val faceRoi: FaceRoi? = null,
    /** Unclipped full-frame normalized coordinates, before preview quantization. */
    val faceLandmarksFull: FloatArray? = null,
    val detectorSummary: String = "",
)

/**
 * Two-stage native tracker:
 *  1) BlazeFace full-range detector locates a small/far face on the upright frame;
 *  2) Face Landmarker tracks 478 landmarks on a 256 px square crop around it.
 * The crop is reused across frames and the detector is refreshed periodically,
 * so the slower CPU detector does not run on every frame. A short hold keeps the
 * last skeleton visible through a single missed landmark frame.
 * A found face is reported from landmarks alone; the transformation matrix is
 * optional and is only needed for the 3D wall pose.
 */
enum class FaceInputMode { VIDEO, IMAGE, FULL_VIDEO }

class FaceTracker(
    private val context: Context,
    private val callback: Callback,
    private val inputMode: FaceInputMode = FaceInputMode.VIDEO,
) {
    interface Callback {
        fun onObservation(observation: FaceObservation)
        fun onError(message: String)
    }

    private data class TrackedFrame(
        val bitmap: Bitmap,
        val timestampUs: Long,
        val cameraFps: Float,
        val submittedAtNs: Long,
    )

    private data class CropSpec(
        val x0: Int,
        val y0: Int,
        val side: Int,
        val centerX: Float,
        val centerY: Float,
        val score: Float,
    )

    private data class HeldFace(
        val landmarks: ByteArray,
        val matrix: FloatArray?,
        val poseScale: Float,
        val centerX: Float,
        val centerY: Float,
        val measurementTimestampUs: Long = 0L,
    )

    private data class DetectionChoice(
        val crop: CropSpec,
        val candidateCount: Int,
        val summary: String,
    )

    private data class DetectionOutcome(
        val choice: DetectionChoice?,
        val summary: String,
        val rejectedByDistance: Boolean,
    )

    private data class DetRoi(
        val x: Int,
        val y: Int,
        val width: Int,
        val height: Int,
    )

    private val thread = HandlerThread("face-tracker").also { it.start() }
    private val handler = Handler(thread.looper)
    private val running = AtomicBoolean(false)
    private val scheduled = AtomicBoolean(false)
    private val pending = AtomicReference<TrackedFrame?>(null)
    private val dropped = AtomicLong(0)
    private val diagnostics = TrackingCounters()
    private val roiMotion = RoiMotionTracker()

    // Only touched on handler thread.
    private var detector: FaceDetector? = null
    private var landmarker: FaceLandmarker? = null
    private var poseLandmarker: PoseLandmarker? = null
    private var delegateName = "none"
    private var usingGpu = false
    private var fpsWindowStartMs = 0L
    private var fpsCount = 0
    private var lastInferenceFps = 0f
    private var lastStageLogMs = 0L
    private var lastStageFound = false
    private var lastVideoTimestampMs = 0L
    private var lastPoseTimestampMs = 0L
    private var lastPoseRunMs = 0L
    private var lastBodyPose: BodyPoseResult? = null
    private var lastBodyAtMs = 0L
    private var bodyHeadCrop: CropSpec? = null
    private var lastBodyCropAttemptUs = 0L
    private var previousCropWasBody = false
    private var lastBodyHeadValid = false
    private var lastBodyHeadNormX = 0f
    private var lastBodyHeadNormY = 0f
    private var lastBodyHeadConfidence = 0f
    private var lastProcessedCaptureUs = 0L
    private var lastFrameIntervalMs = 0f

    private var activeCrop: CropSpec? = null
    private var lastDetectMs = 0L
    private var lastGood: HeldFace? = null
    private var lastGoodMs = 0L
    private var consecutiveMisses = 0
    private var acquisitionAttempts = 0

    fun droppedFrames(): Long = dropped.get()

    fun isRunning(): Boolean = running.get()

    fun start() {
        if (!running.compareAndSet(false, true)) return
        handler.post {
            initOnTrackerThread()
        }
    }

    /** Process every saved frame on the model's own thread, without camera or transport. */
    fun replay(directory: File, onFinished: (Throwable?) -> Unit) {
        check(running.compareAndSet(false, true)) { "Tracker already running" }
        handler.post {
            var failure: Throwable? = null
            try {
                initOnTrackerThread()
                check(running.get() && landmarker != null) { "Replay model initialization failed" }
                var previousUs = 0L
                for (entry in TrackingReplay.readFrames(directory)) {
                    check(running.get()) { "Replay stopped" }
                    val bitmap = BitmapFactory.decodeFile(entry.file.path)
                        ?: error("Cannot decode ${entry.file.name}")
                    if (bitmap.width != entry.width || bitmap.height != entry.height) {
                        bitmap.recycle()
                        error("Frame dimensions do not match manifest: ${entry.file.name}")
                    }
                    val fps = if (previousUs > 0) 1_000_000f / (entry.timestampUs - previousUs) else 0f
                    previousUs = entry.timestampUs
                    try {
                        processFrame(TrackedFrame(bitmap, entry.timestampUs, fps, SystemClock.elapsedRealtimeNanos()))
                    } finally {
                        if (!bitmap.isRecycled) bitmap.recycle()
                    }
                }
                check(running.get()) { "Replay stopped" }
            } catch (e: Throwable) {
                failure = e
            } finally {
                running.set(false)
                closeModels()
                onFinished(failure)
            }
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
        val frame = TrackedFrame(
            bitmap,
            timestampUs,
            cameraFps,
            SystemClock.elapsedRealtimeNanos(),
        )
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
        lastPoseTimestampMs = 0L
        lastPoseRunMs = 0L
        lastBodyPose = null
        lastBodyAtMs = 0L
        bodyHeadCrop = null
        lastBodyCropAttemptUs = 0L
        previousCropWasBody = false
        lastBodyHeadValid = false
        lastBodyHeadNormX = 0f
        lastBodyHeadNormY = 0f
        lastBodyHeadConfidence = 0f
        activeCrop = null
        roiMotion.reset()
        lastGood = null
        lastGoodMs = 0L
        consecutiveMisses = 0
        lastDetectMs = 0L
        acquisitionAttempts = 0
        lastProcessedCaptureUs = 0L
        lastFrameIntervalMs = 0f
        fpsWindowStartMs = 0L
        fpsCount = 0
        lastInferenceFps = 0f
        diagnostics.reset()
        try {
            createModels(Delegate.GPU)
            delegateName = "GPU"
            usingGpu = true
        } catch (gpuError: Throwable) {
            Log.w(TAG, "GPU delegate init failed, falling back to CPU: ${gpuError.message}")
            closeModels()
            try {
                createModels(Delegate.CPU)
                delegateName = "CPU"
                usingGpu = false
            } catch (cpuError: Throwable) {
                running.set(false)
                closeModels()
                callback.onError("Face tracker не создан: ${cpuError.message ?: cpuError.javaClass.simpleName}")
            }
        }
    }

    private fun createModels(delegate: Delegate) {
        // Detector stays on CPU: the GPU full-range detector produced boxes
        // away from the real face on the OnePlus. The bigger win is the GPU
        // Face Landmarker on the 256 px crop.
        val detectorBase = BaseOptions.builder()
            .setModelAssetPath(DETECTOR_MODEL)
            .setDelegate(Delegate.CPU)
            .build()
        detector = FaceDetector.createFromOptions(
            context,
            FaceDetector.FaceDetectorOptions.builder()
                .setBaseOptions(detectorBase)
                .setRunningMode(RunningMode.IMAGE)
                .setMinDetectionConfidence(0.25f)
                .setMinSuppressionThreshold(0.3f)
                .build(),
        )
        // Face Landmarker runs on a 256 px crop; VIDEO mode keeps temporal
        // tracking. GPU delegate is created and called on this same
        // HandlerThread, as required by MediaPipe.
        val lmBase = BaseOptions.builder()
            .setModelAssetPath(MODEL_ASSET)
            .setDelegate(delegate)
            .build()
        landmarker = FaceLandmarker.createFromOptions(
            context,
            FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(lmBase)
                .setRunningMode(if (inputMode == FaceInputMode.IMAGE) RunningMode.IMAGE else RunningMode.VIDEO)
                .setNumFaces(1)
                .setMinFaceDetectionConfidence(0.2f)
                .setMinFacePresenceConfidence(0.2f)
                .setMinTrackingConfidence(0.2f)
                .setOutputFaceBlendshapes(false)
                .setOutputFacialTransformationMatrixes(true)
                .build(),
        )
        // Optional body fallback. Missing pose model or init failure must not
        // disable face tracking.
        poseLandmarker = try {
            context.assets.open(POSE_MODEL_ASSET).use { }
            val poseBase = BaseOptions.builder()
                .setModelAssetPath(POSE_MODEL_ASSET)
                .setDelegate(Delegate.CPU)
                .build()
            PoseLandmarker.createFromOptions(
                context,
                PoseLandmarker.PoseLandmarkerOptions.builder()
                    .setBaseOptions(poseBase)
                    .setRunningMode(RunningMode.VIDEO)
                    .setNumPoses(1)
                    .setMinPoseDetectionConfidence(0.3f)
                    .setMinPosePresenceConfidence(0.3f)
                    .setMinTrackingConfidence(0.3f)
                    .setOutputSegmentationMasks(false)
                    .build(),
            )
        } catch (e: Throwable) {
            Log.w(TAG, "Pose fallback unavailable: ${e.message ?: e.javaClass.simpleName}")
            null
        }
    }

    /**
     * Convert detector boxes to pixel coordinates. The API already returns
     * pixel units; reject tiny/implausible boxes and pick the highest-confidence
     * one, preferring a box near the face tracked on the previous frame.
     */
    private fun chooseDetection(
        detections: List<com.google.mediapipe.tasks.components.containers.Detection>,
        detWidth: Int,
        detHeight: Int,
        roi: DetRoi,
        margin: Float,
        nowMs: Long,
        ignoreReference: Boolean = false,
    ): DetectionOutcome {
        val scaleX = roi.width.toFloat() / detWidth.coerceAtLeast(1)
        val scaleY = roi.height.toFloat() / detHeight.coerceAtLeast(1)
        val boxes = detections.mapNotNull { d ->
            val raw = d.boundingBox()
            val b = RectF(
                roi.x + raw.left * scaleX,
                roi.y + raw.top * scaleY,
                roi.x + raw.right * scaleX,
                roi.y + raw.bottom * scaleY,
            )
            val score = d.categories().maxOfOrNull { it.score() } ?: 0f
            if (score < MIN_DETECTION_SCORE) return@mapNotNull null
            if (b.width() < MIN_FACE_BOX || b.height() < MIN_FACE_BOX) return@mapNotNull null
            b to score
        }
        val summary = if (boxes.isEmpty()) {
            "dets=${detections.size} none>=$MIN_DETECTION_SCORE"
        } else {
            boxes.joinToString(";") { (b, s) ->
                "${b.width().toInt()}x${b.height().toInt()}@${b.centerX().toInt()},${b.centerY().toInt()}" +
                    " s=${"%.2f".format(s)}"
            }
        }
        if (boxes.isEmpty()) {
            return DetectionOutcome(null, summary, rejectedByDistance = false)
        }

        val ref = if (!ignoreReference && !ReacquisitionPolicy.isGlobalSearch(consecutiveMisses)) {
            lastGood?.takeIf { nowMs - lastGoodMs <= FACE_REFERENCE_MS }
                ?: activeCrop?.let { c -> HeldFace(ByteArray(0), null, 1f, c.centerX, c.centerY) }
        } else {
            null
        }
        val limitFraction = ReacquisitionPolicy.distanceLimitFraction(
            consecutiveMisses,
            ref != null,
        )
        val maxJump = limitFraction?.let { maxOf(MAX_FACE_JUMP_PX, fullFrameH * it) }
        val pool = if (ref != null && maxJump != null) {
            val limited = boxes.filter { (b, _) ->
                hypot((b.centerX() - ref.centerX).toDouble(), (b.centerY() - ref.centerY).toDouble()) <=
                    maxJump
            }
            if (limited.isEmpty()) {
                // No box near the currently tracked face at this search stage.
                return DetectionOutcome(
                    null,
                    "$summary rejected-distance=${boxes.size}>" +
                        "%.0f".format(maxJump),
                    rejectedByDistance = true,
                )
            }
            limited
        } else {
            boxes
        }
        // Far/tilted faces often produce several small overlapping boxes.
        // Cluster nearby boxes and use their union as the face region.
        val groups = mutableListOf<MutableList<Pair<RectF, Float>>>()
        for (item in pool) {
            var target: MutableList<Pair<RectF, Float>>? = null
            for (g in groups) {
                if (g.any { nearBoxes(it.first, item.first) }) {
                    target = g
                    break
                }
            }
            if (target == null) {
                target = mutableListOf()
                groups.add(target)
            }
            target.add(item)
        }
        val group = if (ref != null) {
            groups.minByOrNull { g -> hypot((unionOf(g).centerX() - ref.centerX).toDouble(), (unionOf(g).centerY() - ref.centerY).toDouble()) }!!
        } else {
            groups.maxByOrNull { g -> g.sumOf { it.second.toDouble() } + g.size * 0.05 }!!
        }
        val union = unionOf(group)
        val score = group.maxOf { it.second }
        val minSide = minOf(fullFrameW, fullFrameH)
        val minCrop = (minSide * MIN_CROP_FRACTION).coerceAtLeast(32f)
        val side = (maxOf(union.width(), union.height()) * margin)
            .coerceAtLeast(minCrop)
            .coerceAtMost(minSide.toFloat())
            .toInt()
            .coerceAtLeast(16)
        if (side > minSide) {
            return DetectionOutcome(null, "$summary invalid-crop-side=$side", rejectedByDistance = false)
        }
        val x0 = (union.centerX() - side / 2f).roundToInt().coerceIn(0, fullFrameW - side)
        val y0 = (union.centerY() - side / 2f).roundToInt().coerceIn(0, fullFrameH - side)
        return DetectionOutcome(
            choice = DetectionChoice(
                crop = CropSpec(
                    x0,
                    y0,
                    side,
                    x0 + side * 0.5f,
                    y0 + side * 0.5f,
                    score,
                ),
                candidateCount = boxes.size,
                summary = summary,
            ),
            summary = summary,
            rejectedByDistance = false,
        )
    }

    private fun nearBoxes(a: RectF, b: RectF): Boolean {
        val limit = maxOf(a.width(), a.height(), b.width(), b.height()) * CLUSTER_NEAR_FACTOR
        return kotlin.math.abs(a.centerX() - b.centerX()) <= limit &&
            kotlin.math.abs(a.centerY() - b.centerY()) <= limit
    }

    private fun unionOf(group: List<Pair<RectF, Float>>): RectF {
        var left = Float.MAX_VALUE
        var top = Float.MAX_VALUE
        var right = -Float.MAX_VALUE
        var bottom = -Float.MAX_VALUE
        for ((b, _) in group) {
            left = minOf(left, b.left)
            top = minOf(top, b.top)
            right = maxOf(right, b.right)
            bottom = maxOf(bottom, b.bottom)
        }
        return RectF(left, top, right, bottom)
    }

    private var fullFrameW = 1
    private var fullFrameH = 1

    /**
     * Full-frame detection sees a room-distance face as only a few pixels at
     * the 192 px detector input. Search a square ROI around the tracked face,
     * or the upper square during acquisition, so the face is larger. Fall
     * back to the full frame on alternate acquisition attempts.
     */
    private fun chooseDetectorRoi(
        fullW: Int,
        fullH: Int,
        crop: CropSpec?,
        nowMs: Long,
    ): DetRoi {
        val minSide = minOf(fullW, fullH).coerceAtLeast(32)
        if (!ReacquisitionPolicy.isGlobalSearch(consecutiveMisses)) {
            val last = lastGood?.takeIf { nowMs - lastGoodMs <= FACE_REFERENCE_MS }
            val refX = last?.centerX ?: crop?.centerX
            val refY = last?.centerY ?: crop?.centerY
            if (refX != null && refY != null) {
                val wanted = if (consecutiveMisses == 0) {
                    ((crop?.side ?: 180) * 3f).coerceAtLeast(240f).coerceAtMost(minSide.toFloat())
                } else {
                    // Second miss: cover the whole short side around the last
                    // known face instead of only a small square.
                    minSide.toFloat()
                }
                val side = wanted.roundToInt().coerceAtLeast(32)
                val x0 = (refX - side / 2f).roundToInt().coerceIn(0, fullW - side)
                val y0 = (refY - side / 2f).roundToInt().coerceIn(0, fullH - side)
                return DetRoi(x0, y0, side, side)
            }
        }
        if (fullW == fullH) return DetRoi(0, 0, fullW, fullH)
        // Global acquisition cycles overlapping 62% tiles so a distant face
        // occupies more of the fixed-size detector input, plus a full frame.
        acquisitionAttempts += 1
        if (ReacquisitionPolicy.shouldScanFullFrame(acquisitionAttempts)) {
            return DetRoi(0, 0, fullW, fullH)
        }
        val tileSide = (minSide * 0.62f).roundToInt().coerceAtLeast(64).coerceAtMost(minSide)
        val maxX = (fullW - tileSide).coerceAtLeast(0)
        val maxY = (fullH - tileSide).coerceAtLeast(0)
        val col = ReacquisitionPolicy.tileColumn(acquisitionAttempts)
        val row = ReacquisitionPolicy.tileRow(acquisitionAttempts)
        val x0 = if (maxX == 0) 0 else col * maxX
        val y0 = when (row) {
            0 -> 0
            1 -> maxY / 2
            else -> maxY
        }
        return DetRoi(x0, y0, tileSide, tileSide)
    }

    private fun processNext() {
        scheduled.set(false)
        if (!running.get()) return
        val frame = pending.getAndSet(null) ?: return
        processFrame(frame)
        schedule()
    }

    private fun processFrame(frame: TrackedFrame) {
        val lm = landmarker
        val det = detector
        val bitmap = frame.bitmap
        if (lm == null || det == null || bitmap.isRecycled) {
            if (!bitmap.isRecycled) bitmap.recycle()
            return
        }
        fullFrameW = bitmap.width
        fullFrameH = bitmap.height
        val startNs = SystemClock.elapsedRealtimeNanos()
        val captureMs = frame.timestampUs / 1000L
        if (lastProcessedCaptureUs > 0L && frame.timestampUs > lastProcessedCaptureUs) {
            lastFrameIntervalMs = (frame.timestampUs - lastProcessedCaptureUs) / 1000f
        }
        lastProcessedCaptureUs = frame.timestampUs
        var found = false
        var held = false
        var matrix: FloatArray? = null
        var landmarks: ByteArray? = null
        var faceLandmarksFull: FloatArray? = null
        var usedRoi: FaceRoi? = null
        var measurementTimestampUs = frame.timestampUs
        var poseScale = 1f
        var errorMsg: String? = null
        var stageBox: String = "none"
        var stageLm: String = "not-run"
        var stageBody: String = "off"
        var bodyFound = false
        var bodyMeasured = false
        var bodyHeadValid = false
        var bodyHeadNormX = 0f
        var bodyHeadNormY = 0f
        var bodyHeadConfidence = 0f
        var bodyLandmarks: ByteArray? = null
        var bodyMeasurementTimestampUs = frame.timestampUs
        var detMs = 0f
        var lmMs = 0f
        var prepMs = 0f
        var bodyMs = 0f
        var facePxW = 0f
        var facePxH = 0f
        val waitMs = ((startNs - frame.submittedAtNs).coerceAtLeast(0L)) / 1_000_000f
        if (waitMs > STALE_FRAME_WAIT_MS) diagnostics.record(TrackingLossReason.FRAME_STALE)
        try {
            val fullW = bitmap.width
            val fullH = bitmap.height
            var crop = activeCrop
            var roiMargin = RoiMath.adaptiveMargin(
                roiMotion.speedPxPerSec(),
                roiMotion.currentFaceSize(),
                consecutiveMisses,
            )
            if (crop != null && roiMotion.hasState()) {
                val predicted = roiMotion.predict(frame.timestampUs)
                if (predicted != null) {
                    val predictedRoi = RoiMath.roiFromCenter(
                        predicted.centerX,
                        predicted.centerY,
                        predicted.faceSize,
                        fullW,
                        fullH,
                        roiMargin,
                        MIN_CROP_FRACTION,
                    )
                    if (predictedRoi != null) {
                        crop = CropSpec(
                            predictedRoi.x0,
                            predictedRoi.y0,
                            predictedRoi.side,
                            predictedRoi.x0 + predictedRoi.side * 0.5f,
                            predictedRoi.y0 + predictedRoi.side * 0.5f,
                            crop.score,
                        )
                    }
                }
            }
            val nowMs = captureMs
            val headCrop = bodyHeadCrop
            val bodyUs = lastBodyPose?.timestampUs ?: 0L
            val useBodyCrop = inputMode != FaceInputMode.FULL_VIDEO && headCrop != null &&
                ReacquisitionPolicy.shouldTryBodyCrop(
                    consecutiveMisses, frame.timestampUs, bodyUs, lastBodyCropAttemptUs, previousCropWasBody,
                )
            val bodyRoi = if (useBodyCrop && headCrop != null) {
                lastBodyCropAttemptUs = bodyUs
                RoiMath.roiFromCenter(
                    headCrop.centerX,
                    headCrop.centerY,
                    headCrop.side.toFloat(),
                    fullW,
                    fullH,
                    margin = 1.35f,
                    minCropFraction = 0f,
                )
            } else {
                null
            }
            previousCropWasBody = bodyRoi != null
            val needDetection = inputMode != FaceInputMode.FULL_VIDEO && (bodyRoi != null || crop == null ||
                lastDetectMs == 0L || nowMs - lastDetectMs >= ReacquisitionPolicy.detectorIntervalMs(consecutiveMisses))
            if (needDetection) {
                val detStart = SystemClock.elapsedRealtimeNanos()
                val roi = bodyRoi?.let { DetRoi(it.x0, it.y0, it.side, it.side) }
                    ?: chooseDetectorRoi(fullW, fullH, crop, nowMs)
                val roiBitmap = if (roi.x == 0 && roi.y == 0 && roi.width == fullW && roi.height == fullH) {
                    bitmap
                } else {
                    Bitmap.createBitmap(bitmap, roi.x, roi.y, roi.width, roi.height)
                }
                val detScale = minOf(
                    1f,
                    DETECTOR_MAX_SIDE / roi.width.toFloat(),
                    DETECTOR_MAX_SIDE / roi.height.toFloat(),
                )
                val detW = (roi.width * detScale).roundToInt().coerceAtLeast(1)
                val detH = (roi.height * detScale).roundToInt().coerceAtLeast(1)
                val detBitmap = if (detScale < 0.999f) {
                    Bitmap.createScaledBitmap(roiBitmap, detW, detH, true)
                } else {
                    roiBitmap
                }
                if (roiBitmap !== bitmap && roiBitmap !== detBitmap && !roiBitmap.isRecycled) {
                    roiBitmap.recycle()
                }
                val detImage = BitmapImageBuilder(detBitmap).build()
                // Do NOT close detImage here: MPImage.close() recycles the
                // wrapped bitmap, which we still need for the full-res crop.
                val detections = try {
                    det.detect(detImage).detections()
                } finally {
                    if (detBitmap !== bitmap && !detBitmap.isRecycled) detBitmap.recycle()
                }
                detMs = (SystemClock.elapsedRealtimeNanos() - detStart) / 1_000_000f
                lastDetectMs = nowMs
                val outcome = chooseDetection(
                    detections, detW, detH, roi, roiMargin, nowMs, ignoreReference = bodyRoi != null,
                )
                val choice = outcome.choice
                if (outcome.rejectedByDistance) {
                    diagnostics.record(TrackingLossReason.DETECTION_REJECTED_BY_DISTANCE)
                } else if (detections.isEmpty()) {
                    diagnostics.record(TrackingLossReason.NO_DETECTION)
                }
                val source = if (bodyRoi != null) "body-" else ""
                if (choice != null) {
                    crop = choice.crop
                    if (activeCrop == null || consecutiveMisses > 0) activeCrop = crop
                    stageBox = "${source}roi=${roi.x},${roi.y},${roi.width} det=${detW}x$detH " +
                        "sel=${choice.crop.centerX.toInt()},${choice.crop.centerY.toInt()} " +
                        "s=${"%.2f".format(choice.crop.score)} side=${choice.crop.side} all=[${choice.summary}]"
                } else if (crop == null) {
                    stageBox = "${source}roi=${roi.x},${roi.y},${roi.width} det=${detW}x$detH " +
                        "dets=${detections.size} no-face [${outcome.summary}]"
                } else {
                    stageBox = "${source}roi=${roi.x},${roi.y},${roi.width} det=${detW}x$detH " +
                        "dets=${detections.size} keep-crop [${outcome.summary}]"
                }
            } else {
                stageBox = "cached=${crop?.centerX?.toInt()},${crop?.centerY?.toInt()}"
            }

            val fullVideo = inputMode == FaceInputMode.FULL_VIDEO
            if (crop != null || fullVideo) {
                val side = if (fullVideo) fullW else checkNotNull(crop).side
                val inputH = if (fullVideo) fullH else side
                val x0 = if (fullVideo) 0 else checkNotNull(crop).x0
                val y0 = if (fullVideo) 0 else checkNotNull(crop).y0
                usedRoi = if (fullVideo) null else crop?.let { FaceRoi(x0, y0, side, it.centerX, it.centerY) }
                val prepStart = SystemClock.elapsedRealtimeNanos()
                val scaled = if (fullVideo) bitmap.copy(Bitmap.Config.ARGB_8888, false) else {
                    val faceImage = Bitmap.createBitmap(bitmap, x0, y0, side, side)
                    var resized: Bitmap? = null
                    try {
                        resized = Bitmap.createScaledBitmap(faceImage, LANDMARK_INPUT_SIZE, LANDMARK_INPUT_SIZE, true)
                        if (resized === bitmap) bitmap.copy(Bitmap.Config.ARGB_8888, false) else resized
                    } finally {
                        if (faceImage !== bitmap && faceImage !== resized) faceImage.recycle()
                    }
                }
                prepMs = (SystemClock.elapsedRealtimeNanos() - prepStart) / 1_000_000f
                val frameTsMs = maxOf(frame.timestampUs / 1000L, lastVideoTimestampMs + 1L)
                lastVideoTimestampMs = frameTsMs
                val mp: MPImage = BitmapImageBuilder(scaled).build()
                val lmStart = SystemClock.elapsedRealtimeNanos()
                val result = try {
                    if (inputMode == FaceInputMode.IMAGE) lm.detect(mp) else lm.detectForVideo(mp, frameTsMs)
                } finally {
                    // mp.close() recycles `scaled`.
                    mp.close()
                }
                lmMs = (SystemClock.elapsedRealtimeNanos() - lmStart) / 1_000_000f
                val face = result.faceLandmarks().firstOrNull()
                val mats = result.facialTransformationMatrixes()
                val hasMatrix = mats.isPresent && mats.get().isNotEmpty()
                stageLm = "face=${face?.size ?: 0} mat=$hasMatrix crop=${side}@$x0,$y0"
                if (face != null && face.isNotEmpty()) {
                    found = true
                    consecutiveMisses = 0
                    diagnostics.recordFreshFace()
                    if (hasMatrix) {
                        matrix = mats.get()[0].copyOf()
                    } else {
                        diagnostics.record(TrackingLossReason.POSE_MATRIX_INVALID)
                    }
                    val n = minOf(face.size, MAX_LANDMARKS)
                    val pts = ByteArray(n * 2)
                    val fullPoints = FloatArray(n * 2)
                    val contour = ArrayList<NormalizedPoint>(RoiMath.FACE_CONTOUR_INDICES.size)
                    for (i in 0 until n) {
                        val p = face[i]
                        val fx = (x0 + p.x() * side) / fullW
                        val fy = (y0 + p.y() * inputH) / fullH
                        fullPoints[i * 2] = fx
                        fullPoints[i * 2 + 1] = fy
                        pts[i * 2] = (fx.coerceIn(0f, 1f) * 255f).roundToInt().toByte()
                        pts[i * 2 + 1] = (fy.coerceIn(0f, 1f) * 255f).roundToInt().toByte()
                    }
                    // Keep only the outer contour points for a compact bounds
                    // calculation instead of copying all 478 points.
                    for (index in RoiMath.FACE_CONTOUR_INDICES) {
                        if (index < n) {
                            val p = face[index]
                            contour.add(NormalizedPoint(p.x(), p.y() * inputH / side))
                        }
                    }
                    val bounds = RoiMath.faceBoundsFromContour(contour, x0, y0, side)
                    val centerX = bounds?.centerX ?: ((x0 + (face[0].x()) * side).coerceIn(0f, fullW.toFloat()))
                    val centerY = bounds?.centerY ?: ((y0 + (face[0].y()) * inputH).coerceIn(0f, fullH.toFloat()))
                    if (bounds != null) {
                        facePxW = bounds.width
                        facePxH = bounds.height
                    }
                    landmarks = pts
                    faceLandmarksFull = fullPoints
                    // The crop was enlarged to fill the landmark input.
                    poseScale = if (fullVideo) 1f else ((fullW.toFloat() / side) + (fullH.toFloat() / side)) * 0.5f
                    lastGood = HeldFace(
                        landmarks = pts,
                        matrix = matrix,
                        poseScale = poseScale,
                        centerX = centerX,
                        centerY = centerY,
                        measurementTimestampUs = frame.timestampUs,
                    )
                    lastGoodMs = captureMs
                    if (bounds != null) {
                        if (useBodyCrop) roiMotion.reset()
                        roiMotion.update(
                            bounds.centerX,
                            bounds.centerY,
                            maxOf(bounds.width, bounds.height),
                            frame.timestampUs,
                        )
                    }
                    // Follow the face between detector refreshes. Without this
                    // a fast head movement leaves the old crop behind and the
                    // landmarker keeps running on the background.
                    roiMargin = RoiMath.adaptiveMargin(
                        roiMotion.speedPxPerSec(),
                        roiMotion.currentFaceSize(),
                        consecutiveMisses,
                    )
                    val previousRoi = activeCrop
                    val nextCrop = bounds?.let {
                        RoiMath.roiFromBounds(
                            it,
                            fullW,
                            fullH,
                            roiMargin,
                            MIN_CROP_FRACTION,
                            previousSide = (previousRoi ?: crop)?.side,
                        )
                    }
                    val faceSize = bounds?.let { maxOf(it.width, it.height) } ?: 0f
                    val desiredCrop = nextCrop?.let {
                        CropSpec(
                            it.x0,
                            it.y0,
                            it.side,
                            it.x0 + it.side * 0.5f,
                            it.y0 + it.side * 0.5f,
                            1f,
                        )
                    }
                    if (desiredCrop != null && bounds != null &&
                        RoiMath.shouldUpdateRoi(
                            bounds.centerX,
                            bounds.centerY,
                            faceSize,
                            previousRoi?.let { FaceRoi(it.x0, it.y0, it.side, it.centerX, it.centerY) },
                        )
                    ) {
                        activeCrop = desiredCrop
                        stageLm += " roi=${desiredCrop.side}@${desiredCrop.x0},${desiredCrop.y0}"
                    } else if (previousRoi != null) {
                        stageLm += " keep=${previousRoi.side}@${previousRoi.x0},${previousRoi.y0}"
                    }
                } else {
                    diagnostics.record(TrackingLossReason.LANDMARKER_EMPTY)
                    consecutiveMisses += 1
                    val now = captureMs
                    val last = lastGood
                    val ageMs = now - lastGoodMs
                    if (last != null && ageMs <= SKELETON_HOLD_MS) {
                        // Keep only the 2D skeleton visually steady. A held
                        // result is never a fresh face measurement and must
                        // not send a stale pose or block body fallback.
                        held = true
                        diagnostics.recordHeldFace()
                        landmarks = last.landmarks
                        measurementTimestampUs = last.measurementTimestampUs
                    }
                }
            } else {
                // No face box available. Still allow the held skeleton if the
                // face was found very recently.
                diagnostics.record(TrackingLossReason.FACE_OUTSIDE_ROI)
                val last = lastGood
                val holdNow = captureMs
                val ageMs = holdNow - lastGoodMs
                if (last != null && ageMs <= SKELETON_HOLD_MS) {
                    held = true
                    diagnostics.recordHeldFace()
                    landmarks = last.landmarks
                    measurementTimestampUs = last.measurementTimestampUs
                }
                consecutiveMisses += 1
            }
            if (!found) {
                // Holding an overlay must not keep a failed acquisition crop alive.
                if (ReacquisitionPolicy.isGlobalSearch(consecutiveMisses)) {
                    activeCrop = null
                    roiMotion.reset()
                }
                val poseNow = captureMs
                val pose = poseLandmarker
                var bodyMeasuredThisFrame = false
                if (pose != null && (lastPoseRunMs == 0L || poseNow - lastPoseRunMs >= POSE_INTERVAL_MS)) {
                    lastPoseRunMs = poseNow
                    val bodyStart = SystemClock.elapsedRealtimeNanos()
                    val detected = detectBodyPose(pose, bitmap, frame.timestampUs, fullW, fullH)
                    bodyMs = (SystemClock.elapsedRealtimeNanos() - bodyStart) / 1_000_000f
                    if (detected != null) {
                        lastBodyPose = detected
                        lastBodyAtMs = captureMs
                        bodyMeasuredThisFrame = true
                    } else {
                        bodyHeadCrop = null
                    }
                }
                val heldBody = lastBodyPose
                if (heldBody != null && poseNow - lastBodyAtMs <= BODY_HOLD_MS) {
                    bodyFound = true
                    bodyMeasured = bodyMeasuredThisFrame
                    bodyMeasurementTimestampUs = heldBody.timestampUs
                    bodyLandmarks = heldBody.encoded
                    if (bodyMeasuredThisFrame) {
                        val predictedCrop = bodyCrop(heldBody, fullW, fullH)
                        bodyHeadCrop = predictedCrop
                        lastBodyHeadValid = predictedCrop != null
                        bodyHeadValid = lastBodyHeadValid
                        if (predictedCrop != null) {
                            lastBodyHeadNormX = predictedCrop.centerX / fullW
                            lastBodyHeadNormY = predictedCrop.centerY / fullH
                            lastBodyHeadConfidence = predictedCrop.score
                        }
                        bodyHeadNormX = lastBodyHeadNormX
                        bodyHeadNormY = lastBodyHeadNormY
                        bodyHeadConfidence = lastBodyHeadConfidence
                        diagnostics.recordBodyPose(headValid = bodyHeadValid)
                        if (!bodyHeadValid) {
                            diagnostics.record(TrackingLossReason.BODY_HEAD_INVALID)
                        }
                        if (predictedCrop != null) {
                            stageBody = "body=${heldBody.points.size} fresh crop=${predictedCrop.side}@${predictedCrop.x0},${predictedCrop.y0}"
                        } else {
                            stageBody = "body=${heldBody.points.size} head-invalid"
                        }
                    } else {
                        // Surface the last head-validation result on held body
                        // frames, but still mark them as not freshly measured.
                        bodyHeadValid = lastBodyHeadValid
                        bodyHeadNormX = lastBodyHeadNormX
                        bodyHeadNormY = lastBodyHeadNormY
                        bodyHeadConfidence = lastBodyHeadConfidence
                        stageBody = "body=${heldBody.points.size} held headValid=$bodyHeadValid"
                    }
                } else if (heldBody != null) {
                    stageBody = "stale"
                }
            }
        } catch (e: Throwable) {
            errorMsg = e.message ?: e.javaClass.simpleName
            if (usingGpu) {
                // A runtime GPU failure must not leave tracking permanently
                // broken: rebuild the same models on CPU and retry next frame.
                Log.w(TAG, "GPU runtime failed, falling back to CPU: $errorMsg")
                closeModels()
                try {
                    createModels(Delegate.CPU)
                    delegateName = "CPU"
                    usingGpu = false
                    activeCrop = null
                    roiMotion.reset()
                    lastDetectMs = 0L
                    consecutiveMisses = 0
                } catch (cpuError: Throwable) {
                    running.set(false)
                    closeModels()
                    errorMsg = "$errorMsg; CPU fallback: ${cpuError.message ?: cpuError.javaClass.simpleName}"
                }
            }
        }
        val inferenceMs = ((SystemClock.elapsedRealtimeNanos() - startNs).coerceAtLeast(0L)) / 1_000_000.0
        if (!bitmap.isRecycled) bitmap.recycle()
        val nowStage = SystemClock.elapsedRealtime()
        if (running.get() && (nowStage - lastStageLogMs >= 1000L || found != lastStageFound)) {
            lastStageLogMs = nowStage
            lastStageFound = found
            Log.i(
                TAG,
                "stage delegate=$delegateName full=${fullFrameW}x$fullFrameH " +
                    "frameInterval=${"%.1f".format(lastFrameIntervalMs)}ms " +
                    "wait=${"%.1f".format(waitMs)}ms det=${"%.1f".format(detMs)}ms " +
                    "prep=${"%.0f".format(prepMs)}ms lm=${"%.1f".format(lmMs)}ms " +
                    "bodyMs=${"%.1f".format(bodyMs)}ms box=$stageBox " +
                    "lm=[$stageLm] found=$found held=$held body=[$stageBody] matrix=${matrix != null} " +
                    "facePx=${facePxW.toInt()}x${facePxH.toInt()} " +
                    "drops=${dropped.get()} stats=[${diagnostics.summary()}] " +
                    "scale=${"%.2f".format(poseScale)} err=${errorMsg ?: ""}",
            )
            diagnostics.reset()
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
                    bodyFound = bodyFound,
                    bodyLandmarks = bodyLandmarks,
                    heldFace = held,
                    measurementTimestampUs = measurementTimestampUs,
                    bodyMeasured = bodyMeasured,
                    bodyHeadValid = bodyHeadValid,
                    bodyMeasurementTimestampUs = bodyMeasurementTimestampUs,
                    faceSpeedPxPerSec = roiMotion.speedPxPerSec(),
                    faceSizePx = roiMotion.currentFaceSize(),
                    bodyHeadNormX = bodyHeadNormX,
                    bodyHeadNormY = bodyHeadNormY,
                    bodyHeadConfidence = bodyHeadConfidence,
                    frameWidth = fullFrameW,
                    frameHeight = fullFrameH,
                    faceRoi = usedRoi,
                    faceLandmarksFull = faceLandmarksFull,
                    detectorSummary = stageBox,
                ),
            )
        }
    }

    private fun detectBodyPose(
        pose: PoseLandmarker,
        bitmap: Bitmap,
        timestampUs: Long,
        fullW: Int,
        fullH: Int,
    ): BodyPoseResult? {
        val scale = minOf(1f, DETECTOR_MAX_SIDE / fullW.toFloat(), DETECTOR_MAX_SIDE / fullH.toFloat())
        val w = (fullW * scale).roundToInt().coerceAtLeast(1)
        val h = (fullH * scale).roundToInt().coerceAtLeast(1)
        // Always use a separate bitmap: MPImage.close() recycles the wrapped
        // bitmap, and the original frame is still owned by processNext().
        val resized = Bitmap.createScaledBitmap(bitmap, w, h, true)
        val poseBitmap = if (resized === bitmap) bitmap.copy(Bitmap.Config.ARGB_8888, false) else resized
        val ts = maxOf(timestampUs / 1000L, lastPoseTimestampMs + 1L)
        lastPoseTimestampMs = ts
        val mp = BitmapImageBuilder(poseBitmap).build()
        val result = try {
            pose.detectForVideo(mp, ts)
        } finally {
            mp.close()
        }
        val body = result.landmarks().firstOrNull() ?: return null
        if (body.isEmpty()) return null
        val n = minOf(body.size, MAX_BODY_LANDMARKS)
        val pts = ByteArray(n * 2)
        val points = ArrayList<BodyPoint>(n)
        for (i in 0 until n) {
            val p = body[i]
            val visibility = p.visibility().orElse(null)
            val presence = p.presence().orElse(null)
            points.add(
                BodyPoint(
                    x = p.x(),
                    y = p.y(),
                    z = p.z(),
                    visibility = visibility,
                    presence = presence,
                ),
            )
            pts[i * 2] = (p.x().coerceIn(0f, 1f) * 255f).roundToInt().toByte()
            pts[i * 2 + 1] = (p.y().coerceIn(0f, 1f) * 255f).roundToInt().toByte()
        }
        BodyPoseHead.sanitizePreviewHead(points, pts, fullW, fullH)
        return BodyPoseResult(points, pts, timestampUs)
    }

    /**
     * Body pose provides a coarse head ROI while the face is missing. That
     * both shows a body skeleton and lets the face detector reacquire faster.
     */
    private fun bodyCrop(body: BodyPoseResult, fullW: Int, fullH: Int): CropSpec? {
        val head = BodyPoseHead.validate(body.points, fullW, fullH) ?: return null
        val minSide = minOf(fullW, fullH)
        val side = (head.sizePx * 2.0f)
            .coerceIn(minSide * 0.18f, minSide * 0.45f)
            .toInt()
            .coerceAtLeast(32)
        if (side > fullW || side > fullH) return null
        val x0 = (head.centerX - side / 2f).roundToInt().coerceIn(0, fullW - side)
        val y0 = (head.centerY - side / 2f).roundToInt().coerceIn(0, fullH - side)
        return CropSpec(x0, y0, side, head.centerX, head.centerY, head.confidence)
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
        val pose = poseLandmarker
        poseLandmarker = null
        try {
            pose?.close()
        } catch (e: Throwable) {
            Log.w(TAG, "close pose failed: ${e.message}")
        }
        lastVideoTimestampMs = 0L
        lastPoseTimestampMs = 0L
        lastPoseRunMs = 0L
        lastBodyPose = null
        lastBodyAtMs = 0L
        lastBodyHeadValid = false
        lastBodyHeadNormX = 0f
        lastBodyHeadNormY = 0f
        lastBodyHeadConfidence = 0f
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
        const val POSE_MODEL_ASSET = "pose_landmarker_lite.task"
        private const val LANDMARK_INPUT_SIZE = 256
        private const val MAX_LANDMARKS = 478
        private const val MAX_BODY_LANDMARKS = 33
        private const val POSE_INTERVAL_MS = 150L
        private const val BODY_HOLD_MS = 400L
        private const val SKELETON_HOLD_MS = 600L
        private const val FACE_REFERENCE_MS = 1000L
        private const val MIN_DETECTION_SCORE = 0.30f
        private const val MIN_FACE_BOX = 20f
        private const val MAX_FACE_JUMP_PX = 140f
        private const val MAX_FACE_JUMP_FRACTION = 0.2f
        private const val MIN_CROP_FRACTION = 0.18f
        private const val CLUSTER_NEAR_FACTOR = 1.8f
        private const val DETECTOR_MAX_SIDE = 640
        private const val STALE_FRAME_WAIT_MS = 180f
    }
}
