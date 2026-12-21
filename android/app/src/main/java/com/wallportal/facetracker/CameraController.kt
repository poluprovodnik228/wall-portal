package com.wallportal.facetracker

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Size
import android.view.Surface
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
        fun onCameraFrame(bitmap: Bitmap, timestampUs: Long, cameraFps: Float)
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

    @Volatile private var exposureNs = 0L
    @Volatile private var iso = 0
    @Volatile private var smoothedCameraFps = 0f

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

    fun activeLens(): Lens = desiredLens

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

    private fun createCaptureSession(camera: CameraDevice) {
        val chars = manager.getCameraCharacteristics(camera.id)
        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?: throw IllegalStateException("нет SCALER_STREAM_CONFIGURATION_MAP")
        val sizes = map.getOutputSizes(ImageFormat.YUV_420_888)?.toList().orEmpty()
        if (sizes.isEmpty()) throw IllegalStateException("нет размеров YUV_420_888")
        val size = chooseSize(sizes)
        val fpsRange = chooseFpsRange(chars)

        val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 2)
        reader.setOnImageAvailableListener({ r -> onImageAvailable(r) }, handler)
        imageReader = reader
        activeSize = size

        val afModes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)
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
                        if (afModes != null) {
                            if (afModes.contains(CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)) {
                                request.set(
                                    CaptureRequest.CONTROL_AF_MODE,
                                    CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO,
                                )
                            } else if (afModes.contains(CaptureRequest.CONTROL_AF_MODE_AUTO)) {
                                request.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO)
                            }
                        }
                        s.setRepeatingRequest(request.build(), captureCallback, handler)
                        reportStatus(
                            "Камера: ${desiredLens.label} ${size.width}x${size.height} · " +
                                "AE range ${fpsRange.lower}-${fpsRange.upper} FPS",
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
            val fps = updateFps(timestampNs)
            val bitmap = YuvConverter.toBitmap(image)
            listener.onCameraFrame(bitmap, timestampNs / 1000L, fps)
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
        val preferred = listOf(Size(1280, 720), Size(960, 540), Size(640, 480))
        preferred.firstOrNull { p -> sizes.any { it.width == p.width && it.height == p.height } }?.let {
            return it
        }
        val maxArea = 1280L * 720L
        return sizes.filter { it.width.toLong() * it.height <= maxArea }
            .maxByOrNull { it.width.toLong() * it.height }
            ?: sizes.maxByOrNull { it.width.toLong() * it.height }
            ?: throw IllegalStateException("нет подходящего размера камеры")
    }

    private fun chooseFpsRange(chars: CameraCharacteristics): android.util.Range<Int> {
        val ranges = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?.toList()
            .orEmpty()
        if (ranges.isEmpty()) return android.util.Range(15, 30)
        // Prefer 60 FPS with the smallest upper bound above 60, and among equal
        // upper bounds the largest minimum (e.g. [60,60] over [30,60]).
        val atLeast60 = ranges.filter { it.upper >= 60 }
            .minWithOrNull(compareBy<android.util.Range<Int>> { it.upper }.thenByDescending { it.lower })
        return atLeast60 ?: ranges.maxByOrNull { it.upper } ?: android.util.Range(15, 30)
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

/** Minimal YUV_420_888 (NV12/NV21/YV12-style planes) to ARGB_8888 conversion. */
object YuvConverter {
    fun toBitmap(image: Image): Bitmap {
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

        val pixels = IntArray(width * height)
        var out = 0
        for (row in 0 until height) {
            val yRow = row * yRowStride
            val uvRow = row / 2
            val uRowBase = uvRow * uRowStride
            val vRowBase = uvRow * vRowStride
            for (col in 0 until width) {
                val y = yBuf.get(yRow + col * yPixelStride).toInt() and 0xff
                val uvCol = col / 2
                val u = (uBuf.get(uRowBase + uvCol * uPixelStride).toInt() and 0xff) - 128
                val v = (vBuf.get(vRowBase + uvCol * vPixelStride).toInt() and 0xff) - 128
                val r = clamp(y + ((1436 * v) shr 10))
                val g = clamp(y - ((352 * u + 731 * v) shr 10))
                val b = clamp(y + ((1815 * u) shr 10))
                pixels[out++] = (0xff shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        bitmap.setPixels(pixels, 0, width, 0, 0, width, height)
        return bitmap
    }

    private fun clamp(v: Int): Int = when {
        v < 0 -> 0
        v > 255 -> 255
        else -> v
    }
}
