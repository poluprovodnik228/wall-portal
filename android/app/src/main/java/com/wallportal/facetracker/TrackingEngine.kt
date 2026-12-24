package com.wallportal.facetracker

import android.content.Context
import android.graphics.Bitmap
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facedetector.FaceDetector
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Live far-face tracking pipeline.
 *
 * Three independent workers (face landmarker, face detector, body pose) consume
 * small crops extracted on the GL thread. The face detector searches magnified
 * tiles until the landmarker confirms a face; then the landmarker tracks a
 * stable 256 px crop and the detector pauses. Body pose runs at ~5 Hz off the
 * face path and only seeds the detector / drives the preview fallback.
 */
class TrackingEngine(
    private val context: Context,
    private val callback: Callback,
) {
    interface Callback {
        fun onObservation(observation: FaceObservation)
        fun onError(message: String)
    }

    private data class CropTask(
        val session: Int,
        val timestampUs: Long,
        val timestampNs: Long,
        val frameW: Int,
        val frameH: Int,
        val crop: CropRect,
        val bitmap: Bitmap,
        val bitmapW: Int,
        val bitmapH: Int,
        val source: String,
    )

    private data class BodyTask(
        val session: Int,
        val timestampUs: Long,
        val frameW: Int,
        val frameH: Int,
        val bitmap: Bitmap,
    )

    private data class FaceData(
        val timestampUs: Long,
        val landmarks: ByteArray,
        val landmarksFull: FloatArray,
        val matrix: FloatArray?,
        val poseScale: Float,
        val crop: CropRect,
        val speedPxPerSec: Float,
        val sizePx: Float,
    )

    private data class BodyData(
        val timestampUs: Long,
        val encoded: ByteArray,
        val headValid: Boolean,
        val headNormX: Float,
        val headNormY: Float,
        val headConfidence: Float,
        val headRoi: CropRect?,
    )

    private data class SearchPlan(
        val crop: CropRect,
        val source: String,
    )

    private val lmThread = HandlerThread("face-landmarker").also { it.start() }
    private val lmHandler = Handler(lmThread.looper)
    private val detThread = HandlerThread("face-detector").also { it.start() }
    private val detHandler = Handler(detThread.looper)
    private val bodyThread = HandlerThread("body-pose").also { it.start() }
    private val bodyHandler = Handler(bodyThread.looper)

    private val running = AtomicBoolean(false)
    private val lmBusy = AtomicBoolean(false)
    private val detBusy = AtomicBoolean(false)
    private val bodyBusy = AtomicBoolean(false)
    @Volatile private var sessionId = 0
    @Volatile private var lmReady = false
    @Volatile private var detReady = false
    @Volatile private var bodyReady = false
    @Volatile private var lastCameraFps = 0f
    @Volatile private var lastInferenceFps = 0f
    private val droppedFrames = AtomicLong(0)
    private var lastBodyDispatchUs = 0L // GL thread only

    // Worker-thread-only models/state.
    private var landmarker: FaceLandmarker? = null
    private var lmUsingGpu = false
    private var detector: FaceDetector? = null
    private var poseLandmarker: PoseLandmarker? = null
    private var lastPoseTimestampMs = 0L
    private var lmFpsWindowStartMs = 0L
    private var lmFpsCount = 0
    private var lastLmSuccessUs = 0L
    private val roiMotion = RoiMotionTracker()

    // Shared tracking state (guarded by stateLock).
    private val stateLock = Any()
    private val publishLock = Any()
    private var frameW = 0
    private var frameH = 0
    private var crop: CropRect? = null
    private var locked = false
    private var lmMisses = 2
    private var lastFace: FaceData? = null
    private var lastBody: BodyData? = null
    private var bodyHeadRoi: CropRect? = null
    private var bodyHeadTsUs = 0L
    private var lastDetectorCropTsUs = 0L
    private var tileCursor = 0
    private var detDispatchCount = 0
    private var detectorSummary = "search"
    private var lastDetMs = 0f
    private var lastLmMs = 0f
    private var lastBodyMs = 0f
    private var detTasks = 0
    private var detHits = 0
    private var lmTasksCount = 0
    private var lmFreshCount = 0
    private var lmMissCount = 0
    private var bodyTasksCount = 0
    private var bodyHitCount = 0
    private var lastStageLogMs = 0L

    fun droppedFrames(): Long = droppedFrames.get()

    fun start() {
        if (!running.compareAndSet(false, true)) return
        sessionId += 1
        val session = sessionId
        resetSharedState()
        lmReady = false
        detReady = false
        bodyReady = false
        lmHandler.post { if (running.get() && sessionId == session) initLandmarker(session) }
        detHandler.post { if (running.get() && sessionId == session) initDetector(session) }
        bodyHandler.post { if (running.get() && sessionId == session) initBody(session) }
    }

    fun stop() {
        if (!running.getAndSet(false)) return
        sessionId += 1
        lmReady = false
        detReady = false
        bodyReady = false
        lmHandler.post { closeLandmarker() }
        detHandler.post { closeDetector() }
        bodyHandler.post { closeBody() }
        resetSharedState()
        lastBodyDispatchUs = 0L
    }

    fun release() {
        stop()
        lmHandler.postDelayed({ lmThread.quitSafely() }, 400L)
        detHandler.postDelayed({ detThread.quitSafely() }, 400L)
        bodyHandler.postDelayed({ bodyThread.quitSafely() }, 400L)
    }

    private fun resetSharedState() {
        synchronized(stateLock) {
            frameW = 0
            frameH = 0
            crop = null
            locked = false
            lmMisses = 2
            lastFace = null
            lastBody = null
            bodyHeadRoi = null
            bodyHeadTsUs = 0L
            lastDetectorCropTsUs = 0L
            tileCursor = 0
            detDispatchCount = 0
            detectorSummary = "search"
            lastDetMs = 0f
            lastLmMs = 0f
            lastBodyMs = 0f
            detTasks = 0
            detHits = 0
            lmTasksCount = 0
            lmFreshCount = 0
            lmMissCount = 0
            bodyTasksCount = 0
            bodyHitCount = 0
            lastStageLogMs = 0L
        }
        droppedFrames.set(0)
    }

    // ---- Model lifecycle (each on its worker thread) ----

    private fun initLandmarker(session: Int) {
        lmReady = false
        roiMotion.reset()
        lastLmSuccessUs = 0L
        try {
            createLandmarker(Delegate.GPU)
            lmUsingGpu = true
        } catch (gpuError: Throwable) {
            Log.w(TAG, "GPU landmarker init failed, CPU fallback: ${gpuError.message}")
            closeLandmarker()
            try {
                createLandmarker(Delegate.CPU)
                lmUsingGpu = false
            } catch (cpuError: Throwable) {
                closeLandmarker()
                if (running.get() && sessionId == session) {
                    callback.onError(
                        "Face tracker не создан: ${cpuError.message ?: cpuError.javaClass.simpleName}",
                    )
                }
                return
            }
        }
        if (running.get() && sessionId == session) {
            lmReady = true
            Log.i(TAG, "landmarker ready delegate=${if (lmUsingGpu) "GPU" else "CPU"} mode=IMAGE")
        } else {
            closeLandmarker()
        }
    }

    private fun createLandmarker(delegate: Delegate) {
        val base = BaseOptions.builder()
            .setModelAssetPath(FaceTracker.MODEL_ASSET)
            .setDelegate(delegate)
            .build()
        landmarker = FaceLandmarker.createFromOptions(
            context,
            FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(base)
                // IMAGE mode re-detects the face on every stable crop. Offline
                // replay of the recorded sequences showed it is more tolerant
                // of noisy/dim frames than VIDEO tracking across crop updates.
                .setRunningMode(RunningMode.IMAGE)
                .setNumFaces(1)
                .setMinFaceDetectionConfidence(0.05f)
                .setMinFacePresenceConfidence(0.05f)
                .setMinTrackingConfidence(0.05f)
                .setOutputFaceBlendshapes(false)
                .setOutputFacialTransformationMatrixes(true)
                .build(),
        )
    }

    private fun closeLandmarker() {
        lmReady = false
        val old = landmarker
        landmarker = null
        try {
            old?.close()
        } catch (e: Throwable) {
            Log.w(TAG, "close landmarker failed: ${e.message}")
        }
        lmFpsWindowStartMs = 0L
        lmFpsCount = 0
        roiMotion.reset()
        lastLmSuccessUs = 0L
    }

    private fun initDetector(session: Int) {
        detReady = false
        try {
            val base = BaseOptions.builder()
                .setModelAssetPath(FaceTracker.DETECTOR_MODEL)
                .setDelegate(Delegate.CPU)
                .build()
            detector = FaceDetector.createFromOptions(
                context,
                FaceDetector.FaceDetectorOptions.builder()
                    .setBaseOptions(base)
                    .setRunningMode(RunningMode.IMAGE)
                    .setMinDetectionConfidence(0.25f)
                    .setMinSuppressionThreshold(0.3f)
                    .build(),
            )
            if (running.get() && sessionId == session) {
                detReady = true
                Log.i(TAG, "face detector ready delegate=CPU")
            } else {
                closeDetector()
            }
        } catch (e: Throwable) {
            closeDetector()
            if (running.get() && sessionId == session) {
                callback.onError("Face detector не создан: ${e.message ?: e.javaClass.simpleName}")
            }
        }
    }

    private fun closeDetector() {
        detReady = false
        val old = detector
        detector = null
        try {
            old?.close()
        } catch (e: Throwable) {
            Log.w(TAG, "close detector failed: ${e.message}")
        }
    }

    private fun initBody(session: Int) {
        bodyReady = false
        try {
            context.assets.open(FaceTracker.POSE_MODEL_ASSET).use { }
        } catch (_: Exception) {
            return
        }
        try {
            val base = BaseOptions.builder()
                .setModelAssetPath(FaceTracker.POSE_MODEL_ASSET)
                .setDelegate(Delegate.CPU)
                .build()
            poseLandmarker = PoseLandmarker.createFromOptions(
                context,
                PoseLandmarker.PoseLandmarkerOptions.builder()
                    .setBaseOptions(base)
                    .setRunningMode(RunningMode.VIDEO)
                    .setNumPoses(1)
                    .setMinPoseDetectionConfidence(0.3f)
                    .setMinPosePresenceConfidence(0.3f)
                    .setMinTrackingConfidence(0.3f)
                    .setOutputSegmentationMasks(false)
                    .build(),
            )
            if (running.get() && sessionId == session) {
                bodyReady = true
                lastPoseTimestampMs = 0L
                Log.i(TAG, "pose fallback ready delegate=CPU")
            } else {
                closeBody()
            }
        } catch (e: Throwable) {
            Log.w(TAG, "Pose fallback unavailable: ${e.message ?: e.javaClass.simpleName}")
            closeBody()
        }
    }

    private fun closeBody() {
        bodyReady = false
        val old = poseLandmarker
        poseLandmarker = null
        try {
            old?.close()
        } catch (e: Throwable) {
            Log.w(TAG, "close pose failed: ${e.message}")
        }
        lastPoseTimestampMs = 0L
    }

    // ---- GL thread: extract only the windows the workers need ----

    fun onCameraFrame(frame: CameraFrame) {
        if (!running.get()) return
        val w = frame.uprightWidth
        val h = frame.uprightHeight
        if (w < 32 || h < 32) return
        val tsUs = frame.timestampUs
        lastCameraFps = frame.cameraFps
        synchronized(stateLock) {
            if (frameW != w || frameH != h) {
                frameW = w
                frameH = h
                crop = null
                locked = false
                lmMisses = 2
                lastFace = null
                lastBody = null
                bodyHeadRoi = null
                bodyHeadTsUs = 0L
                lastDetectorCropTsUs = 0L
                tileCursor = 0
                detDispatchCount = 0
                detectorSummary = "search"
                lastBodyDispatchUs = tsUs - BODY_INTERVAL_US
            }
        }
        val session = sessionId

        // 1) Landmark crop (every frame while a crop is available).
        val activeCrop = synchronized(stateLock) { crop }
        if (lmReady && activeCrop != null) {
            if (lmBusy.compareAndSet(false, true)) {
                val bitmap = extractSafely(
                    frame.extractor, activeCrop, LM_INPUT, LM_INPUT,
                )
                if (bitmap != null) {
                    val task = CropTask(
                        session, tsUs, frame.timestampNs, w, h, activeCrop, bitmap,
                        LM_INPUT, LM_INPUT, "track",
                    )
                    lmHandler.post { runLandmarker(task) }
                } else {
                    lmBusy.set(false)
                }
            } else {
                // A ready landmarker crop could not be processed in time.
                droppedFrames.incrementAndGet()
            }
        }

        // 2) Face detector while not freshly locked: magnified tiles / body ROI.
        val needSearch = synchronized(stateLock) { !locked || crop == null }
        if (detReady && needSearch && detBusy.compareAndSet(false, true)) {
            val plan = synchronized(stateLock) { chooseSearchLocked(w, h, tsUs) }
            val bitmap = extractSafely(frame.extractor, plan.crop, DETECT_INPUT, DETECT_INPUT)
            if (bitmap != null) {
                val task = CropTask(
                    session, tsUs, frame.timestampNs, w, h, plan.crop, bitmap,
                    DETECT_INPUT, DETECT_INPUT, plan.source,
                )
                detHandler.post { runDetector(task) }
            } else {
                detBusy.set(false)
            }
        }

        // 3) Body pose at ~5 Hz on its own worker; never blocks the face path.
        if (bodyReady && tsUs - lastBodyDispatchUs >= BODY_INTERVAL_US) {
            if (bodyBusy.compareAndSet(false, true)) {
                lastBodyDispatchUs = tsUs
                val scale = min(1f, BODY_MAX_SIDE / max(w, h).toFloat())
                val bw = (w * scale).roundToInt().coerceAtLeast(16)
                val bh = (h * scale).roundToInt().coerceAtLeast(16)
                val bitmap = try {
                    frame.extractor.extract(0f, 0f, 1f, 1f, bw, bh)
                } catch (_: Throwable) {
                    null
                }
                if (bitmap != null) {
                    val task = BodyTask(session, tsUs, w, h, bitmap)
                    bodyHandler.post { runBody(task) }
                } else {
                    bodyBusy.set(false)
                }
            }
        }
    }

    private fun extractSafely(
        extractor: FrameExtractor,
        crop: CropRect,
        outW: Int,
        outH: Int,
    ): Bitmap? = try {
        extractor.extract(crop.left, crop.top, crop.width, crop.height, outW, outH)
    } catch (_: Throwable) {
        null
    }

    /** Called under stateLock. */
    private fun chooseSearchLocked(w: Int, h: Int, tsUs: Long): SearchPlan {
        detDispatchCount += 1
        val tiles = TrackingPolicy.searchTiles(w, h)
        val bodyRoi = bodyHeadRoi?.takeIf { val age = tsUs - bodyHeadTsUs; age in 0L..BODY_HEAD_TTL_US }
        if (bodyRoi != null && detDispatchCount % 3 != 0) {
            return SearchPlan(bodyRoi, "body-roi")
        }
        if (tiles.isEmpty()) return SearchPlan(CropRect(0f, 0f, 1f, 1f), "full")
        val idx = tileCursor % tiles.size
        tileCursor = (tileCursor + 1) % tiles.size
        return SearchPlan(tiles[idx], "tile ${idx + 1}/${tiles.size}")
    }

    /** Called under stateLock: fresh body-head center in full-frame pixels, if usable. */
    private fun freshBodyHeadCenterLocked(tsUs: Long, frameW: Int, frameH: Int): Pair<Float, Float>? {
        val body = lastBody ?: return null
        if (!body.headValid) return null
        val roi = bodyHeadRoi ?: return null
        val age = tsUs - bodyHeadTsUs
        if (age !in 0L..BODY_HEAD_TTL_US) return null
        return Pair(roi.centerX * frameW, roi.centerY * frameH)
    }

    // ---- Workers ----

    private fun runLandmarker(task: CropTask) {
        try {
            if (!running.get() || task.session != sessionId) return
            val lm = landmarker ?: return
            val startNs = SystemClock.elapsedRealtimeNanos()
            val mp = BitmapImageBuilder(task.bitmap).build()
            val result = try {
                lm.detect(mp)
            } finally {
                try {
                    mp.close()
                } catch (_: Throwable) {
                }
            }
            val inferMs = (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000f
            updateInferenceFps()
            val face = result.faceLandmarks().firstOrNull()
            val mats = result.facialTransformationMatrixes()
            if (face != null && face.isNotEmpty()) {
                val n = min(face.size, MAX_LANDMARKS)
                val pts = ByteArray(n * 2)
                val fullPoints = FloatArray(n * 2)
                for (i in 0 until n) {
                    val p = face[i]
                    val fx = (task.crop.left + p.x() * task.crop.width).coerceIn(0f, 1f)
                    val fy = (task.crop.top + p.y() * task.crop.height).coerceIn(0f, 1f)
                    fullPoints[i * 2] = fx
                    fullPoints[i * 2 + 1] = fy
                    pts[i * 2] = (fx * 255f).roundToInt().toByte()
                    pts[i * 2 + 1] = (fy * 255f).roundToInt().toByte()
                }
                val bounds = contourBounds(face, n, task.crop, task.frameW, task.frameH)
                val bodyCenter = synchronized(stateLock) {
                    freshBodyHeadCenterLocked(task.timestampUs, task.frameW, task.frameH)
                }
                val tooFarFromBody = bounds != null && bodyCenter != null && hypot(
                    (bounds.centerX - bodyCenter.first).toDouble(),
                    (bounds.centerY - bodyCenter.second).toDouble(),
                ) > min(task.frameW, task.frameH) * BODY_FACE_MAX_OFFSET_FRACTION
                if (tooFarFromBody) {
                    // Face-like pattern far from the validated body head (e.g.
                    // text on a T-shirt): drop the crop instead of publishing
                    // a bogus 478-point face/pose.
                    synchronized(stateLock) {
                        if (!running.get() || task.session != sessionId) return
                        locked = false
                        lmMisses = 2
                        crop = null
                        lastLmMs = inferMs
                        lmTasksCount += 1
                        lmMissCount += 1
                        detectorSummary = "rejected far face"
                    }
                    emit(task.timestampUs, faceFreshUs = null, bodyFreshUs = null, inferenceMs = inferMs)
                    return
                }
                val matrix = if (mats.isPresent && mats.get().isNotEmpty()) {
                    mats.get()[0].copyOf()
                } else {
                    null
                }
                val sidePx = task.crop.width * task.frameW
                val poseScale = ((task.frameW / sidePx) + (task.frameH / sidePx)) * 0.5f
                val faceSize = bounds?.let { max(it.width, it.height) } ?: 0f
                if (lastLmSuccessUs == 0L || task.timestampUs - lastLmSuccessUs > 600_000L) {
                    roiMotion.reset()
                }
                lastLmSuccessUs = task.timestampUs
                if (bounds != null) {
                    roiMotion.update(bounds.centerX, bounds.centerY, faceSize, task.timestampUs)
                }
                val data = FaceData(
                    timestampUs = task.timestampUs,
                    landmarks = pts,
                    landmarksFull = fullPoints,
                    matrix = matrix,
                    poseScale = poseScale,
                    crop = task.crop,
                    speedPxPerSec = roiMotion.speedPxPerSec(),
                    sizePx = if (faceSize > 0f) faceSize else roiMotion.currentFaceSize(),
                )
                synchronized(stateLock) {
                    if (!running.get() || task.session != sessionId) return
                    lastFace = data
                    lmMisses = 0
                    locked = true
                    val newCrop = bounds?.let {
                        val box = PixelBox(it.left, it.top, it.right, it.bottom)
                        TrackingPolicy.updatedCropForFace(box, task.crop, task.frameW, task.frameH)
                    }
                    crop = newCrop ?: task.crop
                    lastLmMs = inferMs
                    lmTasksCount += 1
                    lmFreshCount += 1
                    detectorSummary = "tracking face=" +
                        "${bounds?.width?.roundToInt() ?: 0}x${bounds?.height?.roundToInt() ?: 0}"
                }
                emit(task.timestampUs, faceFreshUs = task.timestampUs, bodyFreshUs = null, inferenceMs = inferMs)
            } else {
                synchronized(stateLock) {
                    if (!running.get() || task.session != sessionId) return
                    locked = false
                    lmMisses += 1
                    crop = when {
                        // Let the temporal tracker retry the same crop once,
                        // then widen it before falling back to a fresh scan.
                        lmMisses == 1 -> task.crop
                        lmMisses == 2 -> TrackingPolicy.expandCrop(
                            task.crop, MISS_EXPAND_FACTOR, task.frameW, task.frameH,
                        )
                        else -> null
                    }
                    lastLmMs = inferMs
                    lmTasksCount += 1
                    lmMissCount += 1
                }
                emit(task.timestampUs, faceFreshUs = null, bodyFreshUs = null, inferenceMs = inferMs)
            }
        } catch (e: Throwable) {
            handleLandmarkerError(e)
        } finally {
            if (!task.bitmap.isRecycled) task.bitmap.recycle()
            lmBusy.set(false)
        }
    }

    private fun updateInferenceFps() {
        val nowMs = SystemClock.elapsedRealtime()
        if (lmFpsWindowStartMs == 0L) lmFpsWindowStartMs = nowMs
        lmFpsCount += 1
        val elapsed = nowMs - lmFpsWindowStartMs
        if (elapsed >= 1000L) {
            lastInferenceFps = lmFpsCount * 1000f / elapsed
            lmFpsCount = 0
            lmFpsWindowStartMs = nowMs
        }
    }

    private fun handleLandmarkerError(e: Throwable) {
        Log.w(TAG, "landmarker failed: ${e.message ?: e.javaClass.simpleName}")
        if (!running.get()) return
        if (lmUsingGpu) {
            closeLandmarker()
            try {
                createLandmarker(Delegate.CPU)
                lmUsingGpu = false
                lmReady = true
                synchronized(stateLock) {
                    crop = null
                    locked = false
                    lmMisses = 2
                    lastFace = null
                }
                return
            } catch (cpuError: Throwable) {
                closeLandmarker()
                callback.onError(
                    "Face tracker: ${e.message}; CPU fallback: ${cpuError.message ?: cpuError.javaClass.simpleName}",
                )
            }
        } else {
            closeLandmarker()
            callback.onError("Face tracker: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    private fun contourBounds(
        face: List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>,
        n: Int,
        crop: CropRect,
        frameW: Int,
        frameH: Int,
    ): FaceBoundsPx? {
        var minX = Float.POSITIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY
        var maxX = Float.NEGATIVE_INFINITY
        var maxY = Float.NEGATIVE_INFINITY
        var used = 0
        for (index in RoiMath.FACE_CONTOUR_INDICES) {
            if (index >= n) continue
            val p = face[index]
            if (!p.x().isFinite() || !p.y().isFinite()) continue
            val px = (crop.left + p.x() * crop.width) * frameW
            val py = (crop.top + p.y() * crop.height) * frameH
            minX = minOf(minX, px)
            minY = minOf(minY, py)
            maxX = maxOf(maxX, px)
            maxY = maxOf(maxY, py)
            used += 1
        }
        if (used < 8 || maxX - minX < 2f || maxY - minY < 2f) return null
        return FaceBoundsPx(minX, minY, maxX, maxY)
    }

    private fun runDetector(task: CropTask) {
        try {
            if (!running.get() || task.session != sessionId) return
            val det = detector ?: return
            val startNs = SystemClock.elapsedRealtimeNanos()
            val mp = BitmapImageBuilder(task.bitmap).build()
            val result = try {
                det.detect(mp)
            } finally {
                try {
                    mp.close()
                } catch (_: Throwable) {
                }
            }
            val inferMs = (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000f
            val bodyFilter = synchronized(stateLock) {
                freshBodyHeadCenterLocked(task.timestampUs, task.frameW, task.frameH)
            }
            val maxBodyOffset = min(task.frameW, task.frameH) * BODY_FACE_MAX_OFFSET_FRACTION
            val detections = result.detections()
            var best: DetectionCandidate? = null
            for (d in detections) {
                val bb = d.boundingBox()
                val score = d.categories().maxOfOrNull { it.score() } ?: 0f
                val candidate = TrackingPolicy.detectionCandidate(
                    bb.left / task.bitmapW.toFloat(),
                    bb.top / task.bitmapH.toFloat(),
                    bb.right / task.bitmapW.toFloat(),
                    bb.bottom / task.bitmapH.toFloat(),
                    score,
                    task.crop,
                    task.frameW,
                    task.frameH,
                )
                if (candidate == null) continue
                if (bodyFilter != null) {
                    val dist = hypot(
                        (candidate.box.centerX - bodyFilter.first).toDouble(),
                        (candidate.box.centerY - bodyFilter.second).toDouble(),
                    )
                    // A face cannot be far from a freshly validated body head.
                    if (dist > maxBodyOffset) continue
                }
                if (best == null || candidate.score > best.score) best = candidate
            }
            synchronized(stateLock) {
                if (!running.get() || task.session != sessionId) return
                detTasks += 1
                lastDetMs = inferMs
                if (best != null) {
                    detHits += 1
                    val current = crop
                    var apply = current == null
                    if (current != null) {
                        val curSidePx = current.width * task.frameW
                        val curCx = current.centerX * task.frameW
                        val curCy = current.centerY * task.frameH
                        val dist = hypot(
                            (best.box.centerX - curCx).toDouble(),
                            (best.box.centerY - curCy).toDouble(),
                        )
                        if (dist > curSidePx * 0.4f ||
                            task.timestampUs - lastDetectorCropTsUs > DETECT_CROP_HOLD_US
                        ) {
                            apply = true
                        }
                    }
                    if (apply) {
                        crop = TrackingPolicy.cropForDetection(best.box, task.frameW, task.frameH)
                        lastDetectorCropTsUs = task.timestampUs
                        // A newly detected crop gets a fresh landmarker chance
                        // (and one expanded retry on its first miss).
                        lmMisses = 0
                    }
                    detectorSummary = "${task.source} box=" +
                        "${best.box.width.roundToInt()}x${best.box.height.roundToInt()}" +
                        "@${best.box.centerX.roundToInt()},${best.box.centerY.roundToInt()}" +
                        " s=${"%.2f".format(best.score)} ${if (apply) "applied" else "hold"}"
                } else {
                    detectorSummary = "${task.source} dets=${detections.size} miss"
                }
            }
        } catch (e: Throwable) {
            Log.w(TAG, "detector failed: ${e.message ?: e.javaClass.simpleName}")
        } finally {
            if (!task.bitmap.isRecycled) task.bitmap.recycle()
            detBusy.set(false)
        }
    }

    private fun runBody(task: BodyTask) {
        try {
            if (!running.get() || task.session != sessionId) return
            val pose = poseLandmarker ?: return
            val startNs = SystemClock.elapsedRealtimeNanos()
            val mp = BitmapImageBuilder(task.bitmap).build()
            val result = try {
                val tsMs = max(task.timestampUs / 1000L, lastPoseTimestampMs + 1L)
                lastPoseTimestampMs = tsMs
                pose.detectForVideo(mp, tsMs)
            } finally {
                try {
                    mp.close()
                } catch (_: Throwable) {
                }
            }
            val inferMs = (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000f
            val body = result.landmarks().firstOrNull()
            if (body.isNullOrEmpty()) {
                synchronized(stateLock) {
                    if (!running.get() || task.session != sessionId) return
                    bodyTasksCount += 1
                    lastBodyMs = inferMs
                    bodyHeadRoi = null
                    bodyHeadTsUs = 0L
                    lastBody = lastBody?.takeIf { val age = task.timestampUs - it.timestampUs; age in 0L..BODY_HOLD_US }
                }
                emitBodyIfNeeded(task.timestampUs, bodyFreshUs = null, inferenceMs = inferMs)
                return
            }
            val n = min(body.size, MAX_BODY_LANDMARKS)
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
            BodyPoseHead.sanitizePreviewHead(points, pts, task.frameW, task.frameH)
            val head = BodyPoseHead.validate(points, task.frameW, task.frameH)
            val headRoi = head?.let {
                TrackingPolicy.bodyHeadRoi(it.centerX, it.centerY, it.sizePx, task.frameW, task.frameH)
            }
            val data = BodyData(
                timestampUs = task.timestampUs,
                encoded = pts,
                headValid = head != null,
                headNormX = if (head != null) head.centerX / task.frameW else 0f,
                headNormY = if (head != null) head.centerY / task.frameH else 0f,
                headConfidence = head?.confidence ?: 0f,
                headRoi = headRoi,
            )
            synchronized(stateLock) {
                if (!running.get() || task.session != sessionId) return
                bodyTasksCount += 1
                bodyHitCount += 1
                lastBodyMs = inferMs
                lastBody = data
                if (headRoi != null) {
                    bodyHeadRoi = headRoi
                    bodyHeadTsUs = task.timestampUs
                } else {
                    bodyHeadRoi = null
                    bodyHeadTsUs = 0L
                }
            }
            emitBodyIfNeeded(task.timestampUs, bodyFreshUs = task.timestampUs, inferenceMs = inferMs)
        } catch (e: Throwable) {
            Log.w(TAG, "pose failed: ${e.message ?: e.javaClass.simpleName}")
        } finally {
            if (!task.bitmap.isRecycled) task.bitmap.recycle()
            bodyBusy.set(false)
        }
    }

    private fun emitBodyIfNeeded(nowUs: Long, bodyFreshUs: Long?, inferenceMs: Float) {
        val faceHealthy = synchronized(stateLock) {
            val face = lastFace
            locked && face != null && (nowUs - face.timestampUs) in 0L..FACE_SKIP_BODY_US
        }
        if (!faceHealthy) {
            emit(nowUs, faceFreshUs = null, bodyFreshUs = bodyFreshUs, inferenceMs = inferenceMs)
        }
    }

    // ---- Single serialized observation stream ----

    private fun emit(
        nowUs: Long,
        faceFreshUs: Long?,
        bodyFreshUs: Long?,
        inferenceMs: Float,
    ) {
        val observation = synchronized(stateLock) {
            if (!running.get()) return
            buildObservationLocked(nowUs, faceFreshUs, bodyFreshUs, inferenceMs)
        }
        synchronized(publishLock) {
            if (!running.get()) return
            callback.onObservation(observation)
        }
        logStageMaybe()
    }

    private fun buildObservationLocked(
        nowUs: Long,
        faceFreshUs: Long?,
        bodyFreshUs: Long?,
        inferenceMs: Float,
    ): FaceObservation {
        val face = lastFace
        val faceFresh = faceFreshUs != null && face != null && face.timestampUs == faceFreshUs
        val held = !faceFresh && face != null && (nowUs - face.timestampUs) in 0L..FACE_HOLD_US
        val faceVisible = faceFresh || held
        val body = lastBody
        val bodyFresh = bodyFreshUs != null && body != null && body.timestampUs == bodyFreshUs
        val bodyVisible = !faceVisible && body != null && (nowUs - body.timestampUs) in 0L..BODY_HOLD_US
        val bodyHeadVisible = bodyVisible && body?.headValid == true
        val measurementUs = when {
            faceFresh -> face!!.timestampUs
            held -> face!!.timestampUs
            else -> nowUs
        }
        val faceRoi = if (faceVisible && face != null && frameW > 0 && frameH > 0) {
            FaceRoi(
                x0 = (face.crop.left * frameW).roundToInt(),
                y0 = (face.crop.top * frameH).roundToInt(),
                side = (face.crop.width * frameW).roundToInt(),
                centerX = face.crop.centerX * frameW,
                centerY = face.crop.centerY * frameH,
            )
        } else {
            null
        }
        return FaceObservation(
            faceFound = faceFresh,
            matrix = if (faceFresh) face?.matrix else null,
            landmarks = if (faceVisible) face?.landmarks else null,
            captureTimestampUs = nowUs,
            timestampMs = nowUs / 1000L,
            inferenceMs = inferenceMs,
            inferenceFps = lastInferenceFps,
            cameraFps = lastCameraFps,
            poseScale = if (faceFresh) face?.poseScale ?: 1f else 1f,
            bodyFound = bodyVisible,
            bodyLandmarks = if (bodyVisible) body?.encoded else null,
            heldFace = held,
            measurementTimestampUs = measurementUs,
            bodyMeasured = bodyVisible && bodyFresh,
            bodyHeadValid = bodyHeadVisible,
            bodyMeasurementTimestampUs = if (bodyVisible) body!!.timestampUs else nowUs,
            faceSpeedPxPerSec = if (faceVisible) face?.speedPxPerSec ?: 0f else 0f,
            faceSizePx = if (faceVisible) face?.sizePx ?: 0f else 0f,
            bodyHeadNormX = if (bodyHeadVisible) body!!.headNormX else 0f,
            bodyHeadNormY = if (bodyHeadVisible) body!!.headNormY else 0f,
            bodyHeadConfidence = if (bodyHeadVisible) body!!.headConfidence else 0f,
            frameWidth = frameW,
            frameHeight = frameH,
            faceRoi = faceRoi,
            faceLandmarksFull = if (faceFresh) face?.landmarksFull else null,
            detectorSummary = detectorSummary,
        )
    }

    private fun logStageMaybe() {
        val nowMs = SystemClock.elapsedRealtime()
        val line = synchronized(stateLock) {
            if (nowMs - lastStageLogMs < 1000L) return@synchronized null
            lastStageLogMs = nowMs
            val face = lastFace
            val body = lastBody
            val cropText = crop?.let {
                "side=${(it.width * frameW).roundToInt()}" +
                    "@${(it.centerX * frameW).roundToInt()},${(it.centerY * frameH).roundToInt()}"
            } ?: "none"
            val text = "stage engine full=${frameW}x${frameH} crop=$cropText " +
                "locked=${locked && face != null} " +
                "det=$detTasks hit=$detHits lm=$lmTasksCount fresh=$lmFreshCount miss=$lmMissCount " +
                "body=$bodyTasksCount hit=$bodyHitCount head=${body?.headValid == true} " +
                "ms[det=${"%.1f".format(lastDetMs)} lm=${"%.1f".format(lastLmMs)} body=${"%.1f".format(lastBodyMs)}] " +
                "inf=${"%.1f".format(lastInferenceFps)}/s drops=${droppedFrames.get()} " +
                "summary=$detectorSummary"
            detTasks = 0
            detHits = 0
            lmTasksCount = 0
            lmFreshCount = 0
            lmMissCount = 0
            bodyTasksCount = 0
            bodyHitCount = 0
            text
        }
        if (line != null) Log.i(TAG, line)
    }

    companion object {
        private const val TAG = "WallPortalFace"
        private const val LM_INPUT = 256
        private const val DETECT_INPUT = 256
        private const val BODY_MAX_SIDE = 480
        private const val MAX_LANDMARKS = 478
        private const val MAX_BODY_LANDMARKS = 33
        private const val BODY_INTERVAL_US = 200_000L
        private const val BODY_HOLD_US = 400_000L
        private const val FACE_HOLD_US = 350_000L
        private const val FACE_SKIP_BODY_US = 120_000L
        private const val BODY_HEAD_TTL_US = 1_000_000L
        private const val DETECT_CROP_HOLD_US = 600_000L
        private const val MISS_EXPAND_FACTOR = 1.3f
        private const val BODY_FACE_MAX_OFFSET_FRACTION = 0.12f
    }
}
