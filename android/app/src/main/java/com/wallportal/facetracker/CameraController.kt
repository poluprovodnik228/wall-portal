package com.wallportal.facetracker

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraConstrainedHighSpeedCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.Surface
import android.view.WindowManager
import java.util.concurrent.atomic.AtomicBoolean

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
        fun onCameraFrame(bitmap: Bitmap, timestampUs: Long, cameraFps: Float, rotationDegrees: Int)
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
    private var lastFrameTsNs = 0L
    private var pixelBuffer = IntArray(0)
    private var frameRotationDegrees = 0
    private var allowHighSpeed = true
    private var glReader: GlPreviewReader? = null

    @Volatile private var exposureNs = 0L
    @Volatile private var iso = 0
    @Volatile private var smoothedCameraFps = 0f
    @Volatile private var captureToArrivalMs = -1f
    private var diagFrames = 0
    private var diagWindowStartNs = 0L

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

    @SuppressLint("MissingPermission")
    private fun openCamera(lens: Lens, allowHighSpeed: Boolean = true) {
        closeInternal()
        this.allowHighSpeed = allowHighSpeed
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
            "camera ${camera.id} (${desiredLens.label}) normalFps=$normalRanges rotation=$frameRotationDegrees allowHighSpeed=$allowHighSpeed",
        )
        // OnePlus 12 exposes 60 FPS only through a constrained high-speed
        // session whose surfaces must be preview/encoder surfaces. YUV
        // ImageReader is rejected; SurfaceTexture + GLES readback is the
        // public path. Fall back to fixed 30 FPS YUV if anything fails.
        if (allowHighSpeed && desiredLens == Lens.MAIN) {
            val choice = chooseHighSpeedChoice(map)
            if (choice != null) {
                try {
                    val gl = GlPreviewReader(
                        choice.size.width,
                        choice.size.height,
                        frameRotationDegrees,
                        handler,
                        object : GlPreviewReader.Listener {
                            override fun onGlFrame(timestampNs: Long, bitmap: Bitmap) {
                                deliverFrame(timestampNs, bitmap, SystemClock.elapsedRealtimeNanos(), 0)
                            }
                        },
                    )
                    glReader = gl
                    activeSize = choice.size
                    createHighSpeedSession(camera, chars, gl.cameraSurface, choice.size, choice.range)
                    return
                } catch (e: Throwable) {
                    Log.w(TAG, "GL high-speed init failed: ${e.message}")
                    glReader?.release()
                    glReader = null
                }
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
                        request.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
                        request.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                        request.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange)
                        configureAf(request, chars)
                        s.setRepeatingRequest(request.build(), captureCallback, handler)
                        val fpsText = if (fpsRange.lower == fpsRange.upper) {
                            "фикс. ${fpsRange.lower} FPS"
                        } else {
                            "${fpsRange.lower}-${fpsRange.upper} FPS"
                        }
                        reportStatus(
                            "Камера: ${desiredLens.label} ${size.width}x${size.height} · обычный режим $fpsText",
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

    private data class HighSpeedChoice(val size: Size, val range: android.util.Range<Int>)

    private fun chooseHighSpeedChoice(
        map: android.hardware.camera2.params.StreamConfigurationMap,
    ): HighSpeedChoice? {
        val highSizes = map.getHighSpeedVideoSizes()?.toList().orEmpty()
        if (highSizes.isEmpty()) return null
        val preferred = listOf(Size(640, 480), Size(720, 480), Size(1280, 720), Size(1920, 1080))
        for (p in preferred) {
            val actual = highSizes.firstOrNull { it.width == p.width && it.height == p.height } ?: continue
            val ranges = map.getHighSpeedVideoFpsRangesFor(actual)?.toList().orEmpty()
            val chosen = ranges
                .filter { it.lower <= 60 && it.upper >= 60 }
                .minWithOrNull(
                    compareBy<android.util.Range<Int>> { it.upper }.thenByDescending { it.lower },
                )
            Log.i(TAG, "high-speed candidate ${actual.width}x${actual.height} ranges=$ranges chosen=$chosen")
            if (chosen != null) return HighSpeedChoice(actual, chosen)
        }
        return null
    }

    private fun createHighSpeedSession(
        camera: CameraDevice,
        chars: CameraCharacteristics,
        surface: Surface,
        size: Size,
        fpsRange: android.util.Range<Int>,
    ) {
        camera.createConstrainedHighSpeedCaptureSession(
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
                        val highSpeed = s as CameraConstrainedHighSpeedCaptureSession
                        val request = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                        request.addTarget(surface)
                        request.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
                        request.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange)
                        // Keep high-speed AE (forced 10 ms manual exposure dropped
                        // the stream to 30 FPS on this HAL); GlPreviewReader applies
                        // a gain in the shader to brighten dim frames for MediaPipe.
                        request.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                        configureAf(request, chars)
                        val burst = highSpeed.createHighSpeedRequestList(request.build())
                        highSpeed.setRepeatingBurst(burst, captureCallback, handler)
                        reportStatus(
                            "Камера: ${desiredLens.label} ${size.width}x${size.height} · " +
                                "high-speed GL ${fpsRange.lower}-${fpsRange.upper} FPS",
                        )
                    } catch (e: Throwable) {
                        fallbackToNormal("high-speed request: ${e.message ?: e.javaClass.simpleName}")
                    }
                }

                override fun onConfigureFailed(s: CameraCaptureSession) {
                    fallbackToNormal("high-speed configure failed")
                }
            },
            handler,
        )
    }

    private fun fallbackToNormal(reason: String) {
        Log.w(TAG, "falling back to YUV 30 FPS: $reason")
        val lens = desiredLens
        closeInternal()
        if (!running.get()) return
        reportStatus("High-speed 60 недоступен ($reason) — обычный 30 FPS")
        openCamera(lens, allowHighSpeed = false)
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
            Log.i(
                TAG,
                "cam fps=${"%.1f".format(diagFrames * 1_000_000_000f / diagElapsed)} " +
                    "captureToArrival=${"%.1f".format(captureToArrivalMs)}ms " +
                    "exposure=${"%.1f".format(exposureMs())}ms iso=$iso " +
                    "size=${upright.width}x${upright.height} highSpeed=${glReader != null} " +
                    "gain=${"%.2f".format(glReader?.currentGain() ?: 1f)} " +
                    "luma=${"%.0f".format(glReader?.lastLuma() ?: -1f)}",
            )
            diagFrames = 0
            diagWindowStartNs = arrivalNs
        }
        listener.onCameraFrame(upright, timestampNs / 1000L, fps, 0)
    }

    private val captureCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(
            session: CameraCaptureSession,
            request: CaptureRequest,
            result: TotalCaptureResult,
        ) {
            val e = result.get(CaptureResult.SENSOR_EXPOSURE_TIME)
            if (e != null) exposureNs = e
            val s = result.get(CaptureResult.SENSOR_SENSITIVITY)
            if (s != null) iso = s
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
        // Prefer a fixed range (e.g. [30,30]) so low light cannot silently drop
        // the camera to 15 FPS. Never pick fixed rates above 60 here.
        val fixed = ranges.filter { it.lower == it.upper && it.upper <= 60 }
            .maxByOrNull { it.upper }
        if (fixed != null) return fixed
        val capped = ranges.filter { it.upper <= 60 }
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
        requestedCameraId = null
        lastFrameTsNs = 0L
        smoothedCameraFps = 0f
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
