package com.wallportal.facetracker

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.media.ImageReader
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

/**
 * Camera2 + ImageReader YUV_420_888 capture for the native face tracker.
 * No preview surface is attached: the activity can stay black so the phone
 * does not light the projection wall. Each frame is converted on the camera
 * handler thread and handed to the tracker as the newest frame only.
 */
class CameraController(
    private val context: Context,
    private val listener: Listener,
) {
    interface Listener {
        /** Takes ownership of [bitmap]. */
        fun onCameraFrame(bitmap: Bitmap, timestampUs: Long, cameraFps: Float, rotationDegrees: Int, metadata: FrameCaptureMetadata)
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
    private var imageReader: ImageReader? = null
    private var requestedCameraId: String? = null
    private var activeSize: Size? = null
    private var cropLeft = 0
    private var cropTop = 0
    private var cropRight = 0
    private var cropBottom = 0
    private var lastFrameTsNs = 0L
    private var pixelBuffer = IntArray(0)
    private var frameRotationDegrees = 0
    private var allowGl = true
    private var glReader: GlPreviewReader? = null

    @Volatile private var captureProfile = CaptureProfile.AUTO
    @Volatile private var stableFocus = false
    @Volatile private var preferHighResolution = false
    private data class FaceMotion(val speedPxPerSec: Float, val sizePx: Float, val captureUs: Long)
    @Volatile private var faceMotion: FaceMotion? = null
    private var activeExposureTargetNs = 0L
    private var manualHardwareSupported = false
    private var manualAeEnabled = false
    private var manualExposureMinNs = 1_000_000L
    private var manualExposureMaxNs = 33_000_000L
    private var manualIsoMin = 100
    private var manualIsoMax = 6400
    private var desiredIso = 3200
    private var lastManualAeNs = 0L
    private var activeChars: CameraCharacteristics? = null
    private var activeFpsRange: android.util.Range<Int>? = null
    private var repeatingBuilder: CaptureRequest.Builder? = null

    @Volatile private var exposureNs = 0L
    @Volatile private var iso = 0
    @Volatile private var smoothedCameraFps = 0f
    @Volatile private var captureToArrivalMs = -1f
    @Volatile private var frameIntervalMs = -1f
    private var diagFrames = 0
    private var diagWindowStartNs = 0L
    // Both the capture callback and frame delivery run on the camera handler.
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
        handler.postDelayed({ thread.quitSafely() }, 200L)
    }

    fun resolution(): String = activeSize?.let { "${it.width}x${it.height}" } ?: "-"

    fun exposureMs(): Float = if (exposureNs > 0) exposureNs / 1_000_000f else -1f

    fun isoValue(): Int = iso

    fun cameraFps(): Float = smoothedCameraFps

    /** Sensor timestamp to ImageReader delivery on this device (camera pipeline age). */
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

    @SuppressLint("MissingPermission")
    private fun openCamera(lens: Lens, allowGl: Boolean = true) {
        closeInternal()
        this.allowGl = allowGl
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
                closeInternal()
                reportStatus("Камера отключена")
            } else {
                try {
                    camera.close()
                } catch (_: Exception) {
                }
            }
        }

        override fun onError(camera: CameraDevice, error: Int) {
            if (cameraDevice === camera || requestedCameraId == camera.id) {
                closeInternal()
                reportStatus("Ошибка камеры: $error")
            } else {
                try {
                    camera.close()
                } catch (_: Exception) {
                }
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
        map: android.hardware.camera2.params.StreamConfigurationMap,
        fpsRanges: List<android.util.Range<Int>>,
    ) {
        val exposure = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        val sensitivity = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
        val afModes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)?.toList()
        val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)?.toList()
        val yuvSizes = try {
            map.getOutputSizes(ImageFormat.YUV_420_888)?.toList().orEmpty()
        } catch (_: Throwable) {
            emptyList()
        }
        val surfaceSizes = try {
            map.getOutputSizes(SurfaceTexture::class.java)?.toList().orEmpty()
        } catch (_: Throwable) {
            emptyList()
        }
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
                "af=$afModes " +
                "fps=$fpsRanges " +
                "focal=${chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.contentToString()} " +
                "sensor=${chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)} " +
                "active=${chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)} " +
                "intrinsics=$intrinsics distortion=$distortion " +
                "yuv=${yuvSizes.take(12).joinToString(",") { "${it.width}x${it.height}" }} " +
                "surface=${surfaceSizes.take(12).joinToString(",") { "${it.width}x${it.height}" }}",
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
            // Camera2 ignores manual SENSOR_* keys while AE_MODE is ON, so the
            // same repeating builder can switch back to automatic exposure.
            request.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
        }
    }

    private fun profileStatusText(): String = when {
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
        Log.i(
            TAG,
            "camera ${camera.id} (${desiredLens.label}) normalFps=$normalRanges rotation=$frameRotationDegrees allowGl=$allowGl",
        )
        logCameraCapabilities(camera.id, chars, map, normalRanges)
        readManualAeCapabilities(chars)
        desiredIso = ManualAePolicy.initialIso(captureProfile, manualIsoMin, manualIsoMax)
        lastManualAeNs = 0L
        // Tracking does not need 60 FPS: constrained high-speed sessions on
        // this OnePlus force 640x480 with 4 ms exposure and ISO 5000-6400,
        // which smears a room-distance face. Use a normal 30 FPS session
        // instead; a 720p SurfaceTexture + GL readback keeps AF/AE quality
        // while still giving one upright bitmap per frame.
        if (allowGl && desiredLens == Lens.MAIN) {
            try {
                if (startGlNormal(camera, chars, map, normalRanges)) return
            } catch (e: Throwable) {
                Log.w(TAG, "normal GL init failed: ${e.message}")
                glReader?.release()
                glReader = null
            }
        }
        val sizes = map.getOutputSizes(ImageFormat.YUV_420_888)?.toList().orEmpty()
        if (sizes.isEmpty()) throw IllegalStateException("нет размеров YUV_420_888")
        val size = chooseSize(sizes)
        val fpsRange = chooseNormalFpsRange(normalRanges)
        createNormalSession(camera, chars, size, fpsRange)
    }

    private fun makeReader(size: Size): ImageReader {
        val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 2)
        reader.setOnImageAvailableListener({ r -> onImageAvailable(r) }, handler)
        imageReader?.close()
        imageReader = reader
        activeSize = size
        return reader
    }

    private fun configureAf(request: CaptureRequest.Builder, chars: CameraCharacteristics) {
        val afModes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: return
        val minFocusDistance = chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
        if (stableFocus && minFocusDistance > 0f) {
            // Fixed focus near a 1.5 m interaction distance: avoid hunting onto
            // a hand or the background while the user moves around.
            request.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
            request.set(CaptureRequest.LENS_FOCUS_DISTANCE, minOf(0.67f, minFocusDistance))
            return
        }
        if (afModes.contains(CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)) {
            request.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
        } else if (afModes.contains(CaptureRequest.CONTROL_AF_MODE_AUTO)) {
            request.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO)
        }
    }

    private fun createNormalSession(
        camera: CameraDevice,
        chars: CameraCharacteristics,
        size: Size,
        fpsRange: android.util.Range<Int>,
    ) {
        val reader = makeReader(size)
        camera.createCaptureSession(
            listOf<Surface>(reader.surface),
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
                        request.addTarget(reader.surface)
                        activeChars = chars
                        activeFpsRange = fpsRange
                        manualAeEnabled = false
                        repeatingBuilder = request
                        configureCaptureRequest(request, chars, fpsRange, manualAllowed = false)
                        s.setRepeatingRequest(request.build(), captureCallback, handler)
                        val fpsText = if (fpsRange.lower == fpsRange.upper) {
                            "фикс. ${fpsRange.lower} FPS"
                        } else {
                            "${fpsRange.lower}-${fpsRange.upper} FPS"
                        }
                        reportStatus(
                            "Камера: ${desiredLens.label} ${size.width}x${size.height} · обычный режим " +
                                "$fpsText · ${profileStatusText()}",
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

    private fun chooseGlSize(
        map: android.hardware.camera2.params.StreamConfigurationMap,
    ): Size? {
        val sizes = try {
            map.getOutputSizes(SurfaceTexture::class.java)?.toList().orEmpty()
        } catch (_: Throwable) {
            emptyList()
        }
        if (sizes.isEmpty()) return null
        val preferred = if (preferHighResolution) {
            listOf(
                Size(1920, 1080),
                Size(1440, 1080),
                Size(1280, 960),
                Size(1280, 720),
                Size(960, 540),
                Size(720, 480),
                Size(640, 480),
            )
        } else {
            listOf(Size(1280, 720), Size(960, 540), Size(720, 480), Size(640, 480))
        }
        val chosen = preferred.firstOrNull { p -> sizes.any { it.width == p.width && it.height == p.height } }
        Log.i(
            TAG,
            "normal GL sizes=${sizes.joinToString(",") { "${it.width}x${it.height}" }} " +
                "highRes=$preferHighResolution chosen=${chosen?.let { "${it.width}x${it.height}" }}",
        )
        return chosen
    }

    private fun startGlNormal(
        camera: CameraDevice,
        chars: CameraCharacteristics,
        map: android.hardware.camera2.params.StreamConfigurationMap,
        normalRanges: List<android.util.Range<Int>>,
    ): Boolean {
        val size = chooseGlSize(map) ?: return false
        val fpsRange = chooseNormalFpsRange(normalRanges)
        val gl = GlPreviewReader(
            size.width,
            size.height,
            frameRotationDegrees,
            handler,
            object : GlPreviewReader.Listener {
                override fun onGlFrame(timestampNs: Long, bitmap: Bitmap) {
                    deliverFrame(timestampNs, bitmap, SystemClock.elapsedRealtimeNanos(), 0)
                }
            },
        )
        glReader = gl
        activeSize = size
        createNormalGlSession(camera, chars, gl.cameraSurface, size, fpsRange)
        return true
    }

    private fun createNormalGlSession(
        camera: CameraDevice,
        chars: CameraCharacteristics,
        surface: Surface,
        size: Size,
        fpsRange: android.util.Range<Int>,
    ) {
        camera.createCaptureSession(
            listOf<Surface>(surface),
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
                        activeChars = chars
                        activeFpsRange = fpsRange
                        manualAeEnabled = manualHardwareSupported
                        if (manualAeEnabled) {
                            desiredIso = ManualAePolicy.initialIso(captureProfile, manualIsoMin, manualIsoMax)
                            lastManualAeNs = 0L
                        }
                        repeatingBuilder = request
                        configureCaptureRequest(request, chars, fpsRange, manualAeEnabled)
                        s.setRepeatingRequest(request.build(), captureCallback, handler)
                        reportStatus(
                            "Камера: ${desiredLens.label} ${size.width}x${size.height} · " +
                                "обычный GL ${fpsRange.lower}-${fpsRange.upper} FPS · ${profileStatusText()}",
                        )
                    } catch (e: Throwable) {
                        fallbackToYuv("normal GL request: ${e.message ?: e.javaClass.simpleName}")
                    }
                }

                override fun onConfigureFailed(s: CameraCaptureSession) {
                    fallbackToYuv("normal GL configure failed")
                }
            },
            handler,
        )
    }

    private fun fallbackToYuv(reason: String) {
        Log.w(TAG, "falling back to normal YUV 30 FPS: $reason")
        val lens = desiredLens
        closeInternal()
        if (!running.get()) return
        reportStatus("Normal GL 720p недоступен ($reason) — обычный YUV 30 FPS")
        openCamera(lens, allowGl = false)
    }

    private fun currentUprightIntrinsics(): CameraIntrinsics? {
        val chars = activeChars ?: return null
        val size = activeSize ?: return null
        fun rectArray(r: android.graphics.Rect?): IntArray? =
            r?.let { intArrayOf(it.left, it.top, it.right, it.bottom) }
        val active = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        val pre = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            chars.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
        } else {
            null
        }
        val crop = if (cropRight > cropLeft && cropBottom > cropTop) {
            intArrayOf(cropLeft, cropTop, cropRight, cropBottom)
        } else {
            null
        }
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

    private fun deliverFrame(
        timestampNs: Long,
        bitmap: Bitmap,
        arrivalNs: Long,
        rotationDegrees: Int,
    ) {
        // GL frames are already upright. The YUV fallback is raw sensor
        // orientation, so rotate it here once; every downstream consumer
        // (MediaPipe, preview, debug landmarks) then shares upright frames.
        val upright = if (rotationDegrees % 360 != 0) {
            try {
                val m = Matrix()
                m.postRotate(rotationDegrees.toFloat())
                Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, m, true).also {
                    if (!bitmap.isRecycled) bitmap.recycle()
                }
            } catch (_: Throwable) {
                bitmap
            }
        } else {
            bitmap
        }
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
            Log.i(
                TAG,
                "cam fps=${"%.1f".format(diagFrames * 1_000_000_000f / diagElapsed)} " +
                    "interval=${"%.1f".format(frameIntervalMs)}ms " +
                    "captureToArrival=${"%.1f".format(captureToArrivalMs)}ms " +
                    "exposure=${"%.1f".format(exposureMs())}ms iso=$iso " +
                    "size=${upright.width}x${upright.height} " +
                    "mode=${if (glReader != null) "normal-gl" else "normal-yuv"} " +
                    "intr=$intrText crop=$cropLeft,$cropTop,$cropRight,$cropBottom " +
                    "gl=${"%.1f".format(glReader?.lastGlMs() ?: 0f)}ms " +
                    "readPixels=${"%.1f".format(glReader?.lastReadPixelsMs() ?: 0f)}ms " +
                    "copy=${"%.1f".format(glReader?.lastCopyMs() ?: 0f)}ms " +
                    "gain=${"%.2f".format(glReader?.currentGain() ?: 1f)} " +
                    "luma=${"%.0f".format(glReader?.lastLuma() ?: -1f)}",
            )
            diagFrames = 0
            diagWindowStartNs = arrivalNs
        }
        val metadata = captureMetadata.remove(timestampNs)
        if (manualAeEnabled && captureProfile.usesManualControl) {
            val rawLuma = glReader?.lastRawLuma() ?: 0f
            if (metadata != null) {
                pendingLumaTimestampNs = 0L
                updateManualExposure(timestampNs, metadata, rawLuma)
            } else {
                pendingLumaTimestampNs = timestampNs
                pendingRawLuma = rawLuma
            }
        }
        listener.onCameraFrame(upright, timestampNs / 1000L, fps, 0, metadata ?: FrameCaptureMetadata())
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
            if (crop != null) {
                cropLeft = crop.left
                cropTop = crop.top
                cropRight = crop.right
                cropBottom = crop.bottom
            }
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
                // Camera2 can return the result before or after GL delivers its frame.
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

    private fun onImageAvailable(reader: ImageReader) {
        if (!running.get()) {
            try {
                reader.acquireLatestImage()?.close()
            } catch (_: Exception) {
            }
            return
        }
        val image = try {
            reader.acquireLatestImage()
        } catch (_: Exception) {
            null
        } ?: return
        try {
            val timestampNs = image.timestamp
            val arrivalNs = SystemClock.elapsedRealtimeNanos()
            val pixelCount = image.width * image.height
            if (pixelBuffer.size != pixelCount) pixelBuffer = IntArray(pixelCount)
            val bitmap = YuvConverter.toBitmap(image, pixelBuffer)
            deliverFrame(timestampNs, bitmap, arrivalNs, frameRotationDegrees)
        } catch (e: Throwable) {
            Log.w(TAG, "camera frame conversion failed: ${e.message}")
        } finally {
            try {
                image.close()
            } catch (_: Exception) {
            }
        }
    }

    private fun updateFps(timestampNs: Long): Float {
        val previous = lastFrameTsNs
        if (previous != 0L && timestampNs > previous) {
            val dt = timestampNs - previous
            if (dt in 1_000_000L..2_000_000_000L) {
                frameIntervalMs = dt / 1_000_000f
                val instant = 1_000_000_000f / dt.toFloat()
                smoothedCameraFps = if (smoothedCameraFps <= 0f) {
                    instant
                } else {
                    smoothedCameraFps * 0.9f + instant * 0.1f
                }
            }
        }
        lastFrameTsNs = timestampNs
        return smoothedCameraFps
    }

    private fun chooseSize(sizes: List<Size>): Size {
        // 640x480 keeps per-frame YUV conversion and Face Landmarker fast enough
        // to process every 30 FPS frame on the phone; 1280x720 was the bottleneck
        // (7-15 FPS with growing capture-to-send age). Larger sizes remain as a
        // fallback only when the small ones are not offered.
        val preferred = listOf(Size(640, 480), Size(720, 480), Size(960, 540), Size(1280, 720))
        preferred.firstOrNull { p -> sizes.any { it.width == p.width && it.height == p.height } }?.let {
            return it
        }
        val maxArea = 1280L * 720L
        return sizes.filter { it.width.toLong() * it.height <= maxArea }
            .maxByOrNull { it.width.toLong() * it.height }
            ?: sizes.maxByOrNull { it.width.toLong() * it.height }
            ?: throw IllegalStateException("нет подходящего размера камеры")
    }

    private fun chooseNormalFpsRange(ranges: List<android.util.Range<Int>>): android.util.Range<Int> {
        if (ranges.isEmpty()) return android.util.Range(15, 30)
        // Tracking is tuned for 30 FPS: prefer fixed [30,30] so low light does
        // not silently drop to 15, and never select a 60 FPS normal mode.
        val fixed = ranges.filter { it.lower == it.upper && it.upper <= 30 }
            .maxByOrNull { it.upper }
        if (fixed != null) return fixed
        val capped = ranges.filter { it.upper <= 30 }
        return capped.maxWithOrNull(
            compareBy<android.util.Range<Int>> { it.upper }.thenBy { it.lower },
        ) ?: ranges.minByOrNull { it.upper } ?: android.util.Range(15, 30)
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
            imageReader?.close()
        } catch (_: Exception) {
        }
        imageReader = null
        try {
            glReader?.release()
        } catch (_: Throwable) {
        }
        glReader = null
        activeSize = null
        cropLeft = 0
        cropTop = 0
        cropRight = 0
        cropBottom = 0
        requestedCameraId = null
        lastFrameTsNs = 0L
        smoothedCameraFps = 0f
        activeChars = null
        activeFpsRange = null
        repeatingBuilder = null
        manualAeEnabled = false
        activeExposureTargetNs = 0L
        faceMotion = null
        pendingLumaTimestampNs = 0L
        lastManualAeNs = 0L
        frameIntervalMs = -1f
        captureMetadata.clear()
        captureToArrivalMs = -1f
    }

    private fun reportStatus(text: String) {
        listener.onCameraStatus(text)
    }

    companion object {
        private const val TAG = "WallPortalFace"
    }
}

/**
 * YUV_420_888 (NV12/NV21/YV12-style planes) to ARGB_8888 conversion.
 * Rows are copied out of the direct ByteBuffers in bulk and two output rows
 * share one chroma row, avoiding a JNI/bounds-checked get() per pixel.
 */
object YuvConverter {
    fun toBitmap(image: Image, reusable: IntArray? = null): Bitmap {
        val width = image.width
        val height = image.height
        if (width <= 0 || height <= 0) throw IllegalArgumentException("empty camera frame")
        val planes = image.planes
        if (planes.size < 3) throw IllegalArgumentException("YUV image has ${planes.size} planes")

        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]
        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val yRowStride = yPlane.rowStride
        val uRowStride = uPlane.rowStride
        val vRowStride = vPlane.rowStride
        val yPixelStride = yPlane.pixelStride
        val uPixelStride = uPlane.pixelStride
        val vPixelStride = vPlane.pixelStride

        val yRowBytes = ((width - 1) * yPixelStride + 1).coerceAtLeast(1)
        val uvCols = (width + 1) / 2
        val uRowBytes = ((uvCols - 1) * uPixelStride + 1).coerceAtLeast(1)
        val vRowBytes = ((uvCols - 1) * vPixelStride + 1).coerceAtLeast(1)
        val yRow0 = ByteArray(yRowBytes)
        val yRow1 = ByteArray(yRowBytes)
        val uRow = ByteArray(uRowBytes)
        val vRow = ByteArray(vRowBytes)

        val pixels = if (reusable != null && reusable.size >= width * height) {
            reusable
        } else {
            IntArray(width * height)
        }

        var row = 0
        while (row < height) {
            val hasSecond = row + 1 < height
            readRow(yBuf, row * yRowStride, yRow0, yRowBytes)
            if (hasSecond) readRow(yBuf, (row + 1) * yRowStride, yRow1, yRowBytes)
            val uvRow = row / 2
            readRow(uBuf, uvRow * uRowStride, uRow, uRowBytes)
            readRow(vBuf, uvRow * vRowStride, vRow, vRowBytes)
            val out0 = row * width
            val out1 = (row + 1) * width

            var col = 0
            while (col < width) {
                val uvCol = col / 2
                val u = (uRow[uvCol * uPixelStride].toInt() and 0xff) - 128
                val v = (vRow[uvCol * vPixelStride].toInt() and 0xff) - 128
                val rc = (1436 * v) shr 10
                val gc = -((352 * u + 731 * v) shr 10)
                val bc = (1815 * u) shr 10

                val y0 = yRow0[col * yPixelStride].toInt() and 0xff
                pixels[out0 + col] = argb(y0, rc, gc, bc)
                if (hasSecond) {
                    val y1 = yRow1[col * yPixelStride].toInt() and 0xff
                    pixels[out1 + col] = argb(y1, rc, gc, bc)
                }

                val next = col + 1
                if (next < width) {
                    val y0b = yRow0[next * yPixelStride].toInt() and 0xff
                    pixels[out0 + next] = argb(y0b, rc, gc, bc)
                    if (hasSecond) {
                        val y1b = yRow1[next * yPixelStride].toInt() and 0xff
                        pixels[out1 + next] = argb(y1b, rc, gc, bc)
                    }
                }
                col += 2
            }
            row += 2
        }
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        bitmap.setPixels(pixels, 0, width, 0, 0, width, height)
        return bitmap
    }

    private fun readRow(buf: java.nio.ByteBuffer, base: Int, dst: ByteArray, len: Int) {
        val available = (buf.limit() - base).coerceAtMost(len)
        if (available > 0) buf.get(base, dst, 0, available)
    }

    private fun argb(y: Int, rc: Int, gc: Int, bc: Int): Int {
        val r = clamp(y + rc)
        val g = clamp(y + gc)
        val b = clamp(y + bc)
        return (0xff shl 24) or (r shl 16) or (g shl 8) or b
    }

    private fun clamp(v: Int): Int = when {
        v < 0 -> 0
        v > 255 -> 255
        else -> v
    }
}
