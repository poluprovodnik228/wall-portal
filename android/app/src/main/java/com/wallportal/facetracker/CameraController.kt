package com.wallportal.facetracker

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Rect
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.Surface
import android.view.WindowManager
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

/** One camera frame; [extractor] is valid only during the listener callback on the camera/GL thread. */
data class CameraFrame(
    val timestampUs: Long,
    val timestampNs: Long,
    val uprightWidth: Int,
    val uprightHeight: Int,
    val cameraFps: Float,
    val metadata: FrameCaptureMetadata,
    val extractor: FrameExtractor,
)

/**
 * Camera2 -> SurfaceTexture -> GLES frame source.
 *
 * The full-resolution frame stays on the GPU. Consumers ask [CameraFrame.extractor]
 * for small upright windows (face crops, body frame, preview), so the CPU never
 * reads or copies a full 1440p frame per tick.
 */
class CameraController(
    private val context: Context,
    private val listener: Listener,
) {
    interface Listener {
        fun onCameraFrame(frame: CameraFrame)
        fun onCameraStatus(text: String)
    }

    enum class Lens(val label: String) {
        MAIN("основная"),
        FRONT("фронтальная"),
    }

    private val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val thread = HandlerThread("camera2-face").also { it.start() }
    private val handler = Handler(thread.looper)
    private val running = AtomicBoolean(false)

    private var desiredLens = Lens.MAIN
    private var cameraDevice: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var glReader: GlPreviewReader? = null
    private var requestedCameraId: String? = null
    @Volatile private var streamSize: Size? = null
    @Volatile private var frameRotationDegrees = 0
    @Volatile private var sensorCrop: Rect? = null

    @Volatile private var captureProfile = CaptureProfile.AUTO
    @Volatile private var stableFocus = false
    @Volatile private var preferHighResolution = true
    private data class FaceMotion(val speedPxPerSec: Float, val sizePx: Float, val captureUs: Long)
    @Volatile private var faceMotion: FaceMotion? = null

    @Volatile private var activeChars: CameraCharacteristics? = null
    private var activeFpsRange: android.util.Range<Int>? = null
    private var repeatingBuilder: CaptureRequest.Builder? = null

    private var manualHardwareSupported = false
    private var manualAeEnabled = false
    private var manualExposureMinNs = 1_000_000L
    private var manualExposureMaxNs = 33_000_000L
    private var manualIsoMin = 100
    private var manualIsoMax = 6400
    private var desiredIso = 3200
    private var activeExposureTargetNs = 0L
    private var lastManualAeNs = 0L

    @Volatile private var exposureNs = 0L
    @Volatile private var iso = 0
    @Volatile private var smoothedCameraFps = 0f
    @Volatile private var captureToArrivalMs = -1f
    private var frameIntervalMs = -1f
    private var lastFrameTsNs = 0L
    private var diagFrames = 0
    private var diagWindowStartNs = 0L

    // Capture callback and frame delivery share the camera handler thread.
    private val captureMetadata = LinkedHashMap<Long, FrameCaptureMetadata>()
    private var pendingLumaTimestampNs = 0L
    private var pendingRawLuma = 0f

    fun selectLens(lens: Lens) {
        desiredLens = lens
    }

    fun start(lens: Lens) {
        desiredLens = lens
        running.set(true)
        handler.post { openCamera(lens) }
    }

    fun stop() {
        running.set(false)
        handler.post { closeInternal() }
    }

    fun release() {
        stop()
        handler.postDelayed({ thread.quitSafely() }, 300L)
    }

    fun resolution(): String = glReader?.let { "${it.uprightWidth}x${it.uprightHeight}" } ?: "-"

    fun exposureMs(): Float = if (exposureNs > 0) exposureNs / 1_000_000f else -1f

    fun isoValue(): Int = iso

    fun cameraFps(): Float = smoothedCameraFps

    fun captureToArrivalMs(): Float = captureToArrivalMs

    fun activeLens(): Lens = desiredLens

    fun captureProfile(): CaptureProfile = captureProfile

    fun manualAeSupported(): Boolean = manualHardwareSupported

    fun manualAeActive(): Boolean = manualAeEnabled && captureProfile.usesManualControl

    fun setProfile(profile: CaptureProfile) {
        if (captureProfile == profile) return
        captureProfile = profile
        handler.post {
            if (manualAeEnabled) {
                desiredIso = ManualAePolicy.initialIso(profile, manualIsoMin, manualIsoMax)
                lastManualAeNs = 0L
                activeExposureTargetNs = 0L
            }
            rebuildRepeatingRequest()
            reportStatus("Камера: режим ${profileStatusText()}")
        }
    }

    fun stableFocusEnabled(): Boolean = stableFocus

    fun setStableFocus(enabled: Boolean) {
        if (stableFocus == enabled) return
        stableFocus = enabled
        handler.post {
            rebuildRepeatingRequest()
            reportStatus("Камера: фокус ${if (enabled) "стабильный" else "авто"}")
        }
    }

    fun highResolutionEnabled(): Boolean = preferHighResolution

    fun setHighResolution(enabled: Boolean) {
        if (preferHighResolution == enabled) return
        preferHighResolution = enabled
        handler.post {
            if (running.get()) openCamera(desiredLens)
            reportStatus("Камера: режим ${profileStatusText()}")
        }
    }

    fun updateFaceMotion(speedPxPerSec: Float, sizePx: Float, captureUs: Long) {
        faceMotion = FaceMotion(speedPxPerSec, sizePx, captureUs)
    }

    /** Upright-stream intrinsics for metric face PnP; safe to call from worker threads. */
    fun currentIntrinsics(): CameraIntrinsics? = currentUprightIntrinsics()

    @SuppressLint("MissingPermission")
    private fun openCamera(lens: Lens) {
        closeInternal()
        if (!running.get()) return
        val wantedFacing = when (lens) {
            Lens.MAIN -> CameraCharacteristics.LENS_FACING_BACK
            Lens.FRONT -> CameraCharacteristics.LENS_FACING_FRONT
        }
        try {
            val id = manager.cameraIdList.firstOrNull { candidate ->
                manager.getCameraCharacteristics(candidate).get(CameraCharacteristics.LENS_FACING) == wantedFacing
            }
            if (id == null) {
                reportStatus("${lens.label.replaceFirstChar { it.uppercase() }} камера не найдена")
                return
            }
            requestedCameraId = id
            manager.openCamera(id, stateCallback, handler)
        } catch (e: Throwable) {
            reportStatus("Не удалось открыть камеру: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    private val stateCallback = object : CameraDevice.StateCallback() {
        override fun onOpened(camera: CameraDevice) {
            if (!running.get() || requestedCameraId != camera.id) {
                try {
                    camera.close()
                } catch (_: Exception) {
                }
                return
            }
            cameraDevice = camera
            try {
                createCaptureSession(camera)
            } catch (e: Throwable) {
                reportStatus("Ошибка настройки камеры: ${e.message ?: e.javaClass.simpleName}")
                closeInternal()
            }
        }

        override fun onDisconnected(camera: CameraDevice) {
            if (cameraDevice === camera) {
                reportStatus("Камера отключена")
                closeInternal()
            }
        }

        override fun onError(camera: CameraDevice, error: Int) {
            if (cameraDevice === camera) {
                reportStatus("Ошибка камеры: $error")
                closeInternal()
            }
        }
    }

    private fun computeRotationDegrees(chars: CameraCharacteristics): Int {
        val sensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        val facing = chars.get(CameraCharacteristics.LENS_FACING)
        val displayRotation = try {
            @Suppress("DEPRECATION")
            val windowManager = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
            @Suppress("DEPRECATION")
            val rotation = windowManager.defaultDisplay.rotation
            when (rotation) {
                Surface.ROTATION_90 -> 90
                Surface.ROTATION_180 -> 180
                Surface.ROTATION_270 -> 270
                else -> 0
            }
        } catch (_: Throwable) {
            0
        }
        return if (facing == CameraCharacteristics.LENS_FACING_FRONT) {
            (sensorOrientation + displayRotation) % 360
        } else {
            (sensorOrientation - displayRotation + 360) % 360
        }
    }

    private fun logCameraCapabilities(
        id: String,
        chars: CameraCharacteristics,
        fpsRanges: List<android.util.Range<Int>>,
    ) {
        val exposure = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        val sensitivity = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
        val afModes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)?.toList()
        val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)?.toList()
        val physicalIds = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            try {
                chars.physicalCameraIds.toList()
            } catch (_: Throwable) {
                emptyList()
            }
        } else {
            emptyList()
        }
        val intrinsics = chars.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
            ?.joinToString(",") { "%.2f".format(it) }
        val distortion = chars.get(CameraCharacteristics.LENS_DISTORTION)
            ?.joinToString(",") { "%.4f".format(it) }
        Log.i(
            TAG,
            "caps id=$id facing=${chars.get(CameraCharacteristics.LENS_FACING)} " +
                "hw=${chars.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)} " +
                "caps=$caps physical=$physicalIds " +
                "exposureNs=${exposure?.lower}-${exposure?.upper} " +
                "iso=${sensitivity?.lower}-${sensitivity?.upper} " +
                "af=$afModes fps=$fpsRanges " +
                "focal=${chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.contentToString()} " +
                "sensor=${chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)} " +
                "active=${chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)} " +
                "intrinsics=$intrinsics distortion=$distortion",
        )
    }

    private fun readManualAeCapabilities(chars: CameraCharacteristics) {
        val capabilities = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
        val exposure = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        val sensitivity = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
        manualHardwareSupported = capabilities?.contains(
            CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR,
        ) == true && exposure != null && sensitivity != null
        if (exposure != null) {
            manualExposureMinNs = exposure.lower.coerceAtLeast(1L)
            manualExposureMaxNs = exposure.upper.coerceAtLeast(manualExposureMinNs)
        }
        if (sensitivity != null) {
            manualIsoMin = sensitivity.lower.coerceAtLeast(1)
            manualIsoMax = sensitivity.upper.coerceAtLeast(manualIsoMin)
        }
    }

    private fun requestedExposureNs(frameDurationNs: Long): Long? {
        val profile = captureProfile
        val target = when {
            profile.adaptive -> activeExposureTargetNs.takeIf { it > 0L }
                ?: AdaptiveExposurePolicy.REST_EXPOSURE_NS
            else -> profile.exposureNs ?: return null
        }
        return ManualAePolicy.clampExposureNs(
            target,
            manualExposureMinNs,
            manualExposureMaxNs,
            frameDurationNs,
        )
    }

    private fun configureCaptureRequest(
        request: CaptureRequest.Builder,
        chars: CameraCharacteristics,
        fpsRange: android.util.Range<Int>,
        manualAllowed: Boolean,
    ) {
        request.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
        request.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange)
        configureAf(request, chars)
        val frameDurationNs = 1_000_000_000L / fpsRange.upper.coerceAtLeast(1)
        val exposureNs = if (manualAllowed) requestedExposureNs(frameDurationNs) else null
        if (exposureNs != null) {
            activeExposureTargetNs = exposureNs
            request.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            request.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposureNs)
            request.set(CaptureRequest.SENSOR_SENSITIVITY, desiredIso)
            request.set(CaptureRequest.SENSOR_FRAME_DURATION, frameDurationNs)
        } else {
            activeExposureTargetNs = 0L
            request.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
        }
    }

    private fun configureAf(request: CaptureRequest.Builder, chars: CameraCharacteristics) {
        val afModes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: return
        val minFocusDistance = chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
        if (stableFocus && minFocusDistance > 0f) {
            // Fixed focus near the ~2 m interaction distance: the continuous AF
            // on this device settled near 3.3 m and made the face soft.
            request.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
            request.set(CaptureRequest.LENS_FOCUS_DISTANCE, minOf(0.5f, minFocusDistance))
            return
        }
        if (afModes.contains(CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)) {
            request.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
        } else if (afModes.contains(CaptureRequest.CONTROL_AF_MODE_AUTO)) {
            request.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO)
        }
    }

    private fun profileStatusText(): String = when {
        !manualHardwareSupported -> "авто"
        !captureProfile.usesManualControl -> "авто"
        !manualAeEnabled -> "авто (${captureProfile.label} недоступно)"
        captureProfile.adaptive -> "адаптивная выдержка"
        else -> "выд. ${captureProfile.label}"
    }

    private fun rebuildRepeatingRequest() {
        val builder = repeatingBuilder ?: return
        val chars = activeChars ?: return
        val fpsRange = activeFpsRange ?: return
        val s = session ?: return
        try {
            configureCaptureRequest(builder, chars, fpsRange, manualAeEnabled)
            s.setRepeatingRequest(builder.build(), captureCallback, handler)
        } catch (e: Throwable) {
            Log.w(TAG, "repeating request update failed: ${e.message}")
        }
    }

    private fun createCaptureSession(camera: CameraDevice) {
        val chars = manager.getCameraCharacteristics(camera.id)
        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?: throw IllegalStateException("нет SCALER_STREAM_CONFIGURATION_MAP")
        val normalRanges = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?.toList()
            .orEmpty()
        frameRotationDegrees = computeRotationDegrees(chars)
        logCameraCapabilities(camera.id, chars, normalRanges)
        readManualAeCapabilities(chars)
        desiredIso = ManualAePolicy.initialIso(captureProfile, manualIsoMin, manualIsoMax)
        lastManualAeNs = 0L
        val size = chooseGlSize(map)
            ?: throw IllegalStateException("нет подходящего размера SurfaceTexture")
        val fpsRange = chooseNormalFpsRange(normalRanges)
        Log.i(
            TAG,
            "camera ${camera.id} (${desiredLens.label}) rotation=$frameRotationDegrees " +
                "size=${size.width}x${size.height} fps=$fpsRange highRes=$preferHighResolution",
        )
        val gl = GlPreviewReader(
            size.width,
            size.height,
            frameRotationDegrees,
            handler,
            object : GlPreviewReader.Listener {
                override fun onCameraFrame(timestampNs: Long) {
                    handleGlFrame(timestampNs)
                }
            },
        )
        gl.onLuma = { tsNs, rawLuma -> onGlLuma(tsNs, rawLuma) }
        glReader = gl
        streamSize = size
        activeChars = chars
        activeFpsRange = fpsRange
        manualAeEnabled = manualHardwareSupported
        if (manualAeEnabled) {
            desiredIso = ManualAePolicy.initialIso(captureProfile, manualIsoMin, manualIsoMax)
            lastManualAeNs = 0L
        }
        createNormalGlSession(camera, chars, gl.cameraSurface, size, fpsRange)
    }

    private fun chooseGlSize(map: android.hardware.camera2.params.StreamConfigurationMap): Size? {
        val sizes = try {
            map.getOutputSizes(android.graphics.SurfaceTexture::class.java)?.toList().orEmpty()
        } catch (_: Throwable) {
            emptyList()
        }
        if (sizes.isEmpty()) return null
        val preferred = if (preferHighResolution) {
            listOf(
                Size(1920, 1440),
                Size(1440, 1080),
                Size(1280, 960),
                Size(1280, 720),
                Size(960, 540),
                Size(720, 480),
                Size(640, 480),
            )
        } else {
            listOf(Size(1280, 720), Size(1280, 960), Size(960, 540), Size(720, 480), Size(640, 480))
        }
        val chosen = preferred.firstOrNull { p -> sizes.any { it.width == p.width && it.height == p.height } }
        Log.i(
            TAG,
            "normal GL sizes=${sizes.joinToString(",") { "${it.width}x${it.height}" }} " +
                "highRes=$preferHighResolution chosen=${chosen?.let { "${it.width}x${it.height}" }}",
        )
        return chosen
    }

    private fun createNormalGlSession(
        camera: CameraDevice,
        chars: CameraCharacteristics,
        surface: Surface,
        size: Size,
        fpsRange: android.util.Range<Int>,
    ) {
        camera.createCaptureSession(
            listOf(surface),
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    if (!running.get() || cameraDevice !== camera) {
                        try {
                            s.close()
                        } catch (_: Exception) {
                        }
                        return
                    }
                    session = s
                    try {
                        val request = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                        request.addTarget(surface)
                        repeatingBuilder = request
                        configureCaptureRequest(request, chars, fpsRange, manualAeEnabled)
                        s.setRepeatingRequest(request.build(), captureCallback, handler)
                        val fpsText = if (fpsRange.lower == fpsRange.upper) {
                            "фикс. ${fpsRange.lower} FPS"
                        } else {
                            "${fpsRange.lower}-${fpsRange.upper} FPS"
                        }
                        reportStatus(
                            "Камера: ${desiredLens.label} ${size.width}x${size.height} · " +
                                "обычный GL $fpsText · ${profileStatusText()}",
                        )
                    } catch (e: Throwable) {
                        reportStatus("Не удалось запустить камеру: ${e.message ?: e.javaClass.simpleName}")
                        closeInternal()
                    }
                }

                override fun onConfigureFailed(s: CameraCaptureSession) {
                    reportStatus("Не удалось настроить сессию камеры")
                    closeInternal()
                }
            },
            handler,
        )
    }

    private fun chooseNormalFpsRange(ranges: List<android.util.Range<Int>>): android.util.Range<Int> {
        if (ranges.isEmpty()) return android.util.Range(15, 30)
        val fixed = ranges.filter { it.lower == it.upper && it.upper <= 30 }
            .maxByOrNull { it.upper }
        if (fixed != null) return fixed
        val capped = ranges.filter { it.upper <= 30 }
        return capped.maxWithOrNull(
            compareBy<android.util.Range<Int>> { it.upper }.thenBy { it.lower },
        ) ?: ranges.minByOrNull { it.upper } ?: android.util.Range(15, 30)
    }

    private fun currentUprightIntrinsics(): CameraIntrinsics? {
        val chars = activeChars ?: return null
        val size = streamSize ?: return null
        fun rectArray(r: Rect?): IntArray? =
            r?.let { intArrayOf(it.left, it.top, it.right, it.bottom) }
        val active = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        val pre = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            chars.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
        } else {
            null
        }
        val crop = sensorCrop?.let { intArrayOf(it.left, it.top, it.right, it.bottom) }
        val physical = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        val focal = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
        return CameraIntrinsicsMath.fromUprightFrame(
            calibration = chars.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION),
            activeArray = rectArray(active),
            preCorrectionArray = rectArray(pre),
            cropRegion = crop,
            focalLengthMm = focal,
            physicalWidthMm = physical?.width,
            physicalHeightMm = physical?.height,
            streamWidth = size.width,
            streamHeight = size.height,
            rotationDegrees = frameRotationDegrees,
        )
    }

    private fun updateFps(timestampNs: Long): Float {
        if (lastFrameTsNs > 0L && timestampNs > lastFrameTsNs) {
            frameIntervalMs = (timestampNs - lastFrameTsNs) / 1_000_000f
            val instant = 1000f / frameIntervalMs.coerceAtLeast(0.1f)
            smoothedCameraFps = if (smoothedCameraFps <= 0f) instant
            else smoothedCameraFps * 0.8f + instant * 0.2f
        }
        lastFrameTsNs = timestampNs
        return smoothedCameraFps
    }

    private fun handleGlFrame(timestampNs: Long) {
        val gl = glReader ?: return
        val arrivalNs = SystemClock.elapsedRealtimeNanos()
        captureToArrivalMs = ((arrivalNs - timestampNs) / 1_000_000f).coerceAtLeast(0f)
        val fps = updateFps(timestampNs)
        if (diagWindowStartNs == 0L) diagWindowStartNs = arrivalNs
        diagFrames += 1
        val diagElapsed = arrivalNs - diagWindowStartNs
        if (diagElapsed >= 1_000_000_000L) {
            val intr = currentUprightIntrinsics()
            val intrText = intr?.let {
                "${it.fx.roundToInt()}x${it.fy.roundToInt()}@${it.cx.roundToInt()},${it.cy.roundToInt()}" +
                    " ${it.width}x${it.height}"
            } ?: "-"
            val crop = sensorCrop
            Log.i(
                TAG,
                "cam fps=${"%.1f".format(diagFrames * 1_000_000_000f / diagElapsed)} " +
                    "interval=${"%.1f".format(frameIntervalMs)}ms " +
                    "captureToArrival=${"%.1f".format(captureToArrivalMs)}ms " +
                    "exposure=${"%.1f".format(exposureMs())}ms iso=$iso " +
                    "size=${gl.uprightWidth}x${gl.uprightHeight} mode=normal-gl " +
                    "intr=$intrText crop=${crop?.left ?: 0},${crop?.top ?: 0},${crop?.right ?: 0},${crop?.bottom ?: 0} " +
                    "gl=${"%.1f".format(gl.lastExtractMs())}ms readPixels=${"%.1f".format(gl.lastReadMs())}ms " +
                    "gain=${"%.2f".format(gl.currentGain())} luma=${"%.0f".format(gl.lastLuma())}",
            )
            diagFrames = 0
            diagWindowStartNs = arrivalNs
        }
        val metadata = captureMetadata[timestampNs] ?: FrameCaptureMetadata()
        val frame = CameraFrame(
            timestampUs = timestampNs / 1000L,
            timestampNs = timestampNs,
            uprightWidth = gl.uprightWidth,
            uprightHeight = gl.uprightHeight,
            cameraFps = fps,
            metadata = metadata,
            extractor = gl,
        )
        try {
            listener.onCameraFrame(frame)
        } finally {
            captureMetadata.remove(timestampNs)
        }
    }

    private fun onGlLuma(timestampNs: Long, rawLuma: Float) {
        if (!manualAeEnabled || !captureProfile.usesManualControl) return
        val metadata = captureMetadata[timestampNs]
        if (metadata != null) {
            pendingLumaTimestampNs = 0L
            updateManualExposure(timestampNs, metadata, rawLuma)
        } else {
            pendingLumaTimestampNs = timestampNs
            pendingRawLuma = rawLuma
        }
    }

    private fun updateManualExposure(timestampNs: Long, metadata: FrameCaptureMetadata, rawLuma: Float) {
        val profile = captureProfile
        if (!manualAeEnabled || !profile.usesManualControl ||
            metadata.aeMode != CaptureRequest.CONTROL_AE_MODE_OFF ||
            metadata.exposureNs <= 0L || metadata.iso <= 0 || !rawLuma.isFinite() || rawLuma <= 1f
        ) return
        val nowNs = SystemClock.elapsedRealtimeNanos()
        if (nowNs - lastManualAeNs < 120_000_000L) return
        lastManualAeNs = nowNs
        val frameNs = 1_000_000_000L / (activeFpsRange?.upper?.coerceAtLeast(1) ?: 30)
        val motion = faceMotion?.takeIf { timestampNs / 1000L - it.captureUs in 0L..250_000L }
        val requestedNs = if (profile.adaptive) {
            AdaptiveExposurePolicy.chooseExposureNs(
                motion?.speedPxPerSec ?: 0f, motion?.sizePx ?: 0f, rawLuma,
                metadata.exposureNs, metadata.iso, manualIsoMax,
                manualExposureMinNs, manualExposureMaxNs, frameNs,
            )
        } else {
            requestedExposureNs(frameNs) ?: return
        }
        val nextExposure = if (kotlin.math.abs(requestedNs - activeExposureTargetNs) >
            maxOf(500_000L, activeExposureTargetNs / 20L)
        ) requestedNs else activeExposureTargetNs
        if (nextExposure <= 0L) return
        val nextIso = ManualAePolicy.adjustIso(
            metadata.iso, rawLuma, ManualAePolicy.TARGET_LUMA, manualIsoMin, manualIsoMax,
            exposureRatio = metadata.exposureNs.toDouble() / nextExposure,
        )
        if (nextExposure != activeExposureTargetNs ||
            kotlin.math.abs(nextIso - desiredIso) > maxOf(10, desiredIso / 20)
        ) {
            desiredIso = nextIso
            activeExposureTargetNs = nextExposure
            rebuildRepeatingRequest()
        }
    }

    private val captureCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(
            session: CameraCaptureSession,
            request: CaptureRequest,
            result: TotalCaptureResult,
        ) {
            if (session !== this@CameraController.session) return
            val e = result.get(CaptureResult.SENSOR_EXPOSURE_TIME)
            if (e != null) exposureNs = e
            val s = result.get(CaptureResult.SENSOR_SENSITIVITY)
            if (s != null) iso = s
            val crop = result.get(CaptureResult.SCALER_CROP_REGION)
            if (crop != null) sensorCrop = Rect(crop)
            result.get(CaptureResult.SENSOR_TIMESTAMP)?.let { ts ->
                val metadata = FrameCaptureMetadata(
                    exposureNs = e ?: -1L,
                    iso = s ?: -1,
                    focusDiopters = result.get(CaptureResult.LENS_FOCUS_DISTANCE) ?: -1f,
                    afState = result.get(CaptureResult.CONTROL_AF_STATE) ?: -1,
                    aeMode = result.get(CaptureResult.CONTROL_AE_MODE) ?: -1,
                    cropLeft = crop?.left ?: -1,
                    cropTop = crop?.top ?: -1,
                    cropRight = crop?.right ?: -1,
                    cropBottom = crop?.bottom ?: -1,
                )
                if (ts == pendingLumaTimestampNs) {
                    pendingLumaTimestampNs = 0L
                    updateManualExposure(ts, metadata, pendingRawLuma)
                } else {
                    captureMetadata[ts] = metadata
                    if (captureMetadata.size > 32) captureMetadata.remove(captureMetadata.keys.first())
                }
            }
        }
    }

    private fun closeInternal() {
        try {
            session?.close()
        } catch (_: Exception) {
        }
        session = null
        try {
            cameraDevice?.close()
        } catch (_: Exception) {
        }
        cameraDevice = null
        try {
            glReader?.release()
        } catch (_: Throwable) {
        }
        glReader = null
        requestedCameraId = null
        streamSize = null
        sensorCrop = null
        activeChars = null
        activeFpsRange = null
        repeatingBuilder = null
        manualAeEnabled = false
        activeExposureTargetNs = 0L
        faceMotion = null
        pendingLumaTimestampNs = 0L
        lastManualAeNs = 0L
        frameIntervalMs = -1f
        lastFrameTsNs = 0L
        smoothedCameraFps = 0f
        captureToArrivalMs = -1f
        diagFrames = 0
        diagWindowStartNs = 0L
        captureMetadata.clear()
    }

    private fun reportStatus(text: String) {
        listener.onCameraStatus(text)
    }

    companion object {
        private const val TAG = "WallPortalFace"
    }
}
