package com.wallportal.facetracker

data class CameraIntrinsics(
    val fx: Float,
    val fy: Float,
    val cx: Float,
    val cy: Float,
    val width: Int,
    val height: Int,
) {
    fun isValid(): Boolean =
        fx.isFinite() && fy.isFinite() && cx.isFinite() && cy.isFinite() &&
            fx > 0f && fy > 0f && width > 0 && height > 0 &&
            cx in 0f..width.toFloat() && cy in 0f..height.toFloat()
}

/**
 * Converts Camera2 calibration (pre-correction sensor pixels) to the upright
 * stream bitmap consumed by MediaPipe. Camera2 exposes intrinsics in sensor
 * orientation, while GL/YUV frames are rotated and cropped to the active stream.
 */
object CameraIntrinsicsMath {
    private data class RectF4(val left: Float, val top: Float, val right: Float, val bottom: Float) {
        val width: Float get() = right - left
        val height: Float get() = bottom - top
    }

    private fun rect(values: IntArray?): RectF4? {
        if (values == null || values.size < 4) return null
        val r = RectF4(values[0].toFloat(), values[1].toFloat(), values[2].toFloat(), values[3].toFloat())
        return r.takeIf { it.left.isFinite() && it.top.isFinite() && it.width > 0f && it.height > 0f }
    }

    fun fromUprightFrame(
        calibration: FloatArray?,
        activeArray: IntArray?,
        preCorrectionArray: IntArray?,
        cropRegion: IntArray?,
        focalLengthMm: Float?,
        physicalWidthMm: Float?,
        physicalHeightMm: Float?,
        streamWidth: Int,
        streamHeight: Int,
        rotationDegrees: Int,
    ): CameraIntrinsics? {
        if (streamWidth <= 0 || streamHeight <= 0) return null
        val active = rect(activeArray) ?: return null
        val pre = rect(preCorrectionArray) ?: active

        var fxPre = Float.NaN
        var fyPre = Float.NaN
        var cxPre = (pre.left + pre.right) * 0.5f
        var cyPre = (pre.top + pre.bottom) * 0.5f
        val reported = calibration?.takeIf { it.size >= 5 }
        val reportedValid = reported != null &&
            reported[0].isFinite() && reported[1].isFinite() &&
            reported[2].isFinite() && reported[3].isFinite() &&
            reported[0] > 0f && reported[1] > 0f &&
            !(reported[2] == 0f && reported[3] == 0f) &&
            reported[2] in pre.left..pre.right && reported[3] in pre.top..pre.bottom
        if (reportedValid) {
            fxPre = reported!![0]
            fyPre = reported[1]
            cxPre = reported[2]
            cyPre = reported[3]
        } else {
            val focal = focalLengthMm?.takeIf { it.isFinite() && it > 0f }
            val sensorW = physicalWidthMm?.takeIf { it.isFinite() && it > 0f }
            val sensorH = physicalHeightMm?.takeIf { it.isFinite() && it > 0f }
            if (focal != null && sensorW != null && sensorH != null) {
                fxPre = focal / sensorW * pre.width
                fyPre = focal / sensorH * pre.height
            } else if (reported != null && reported[0].isFinite() && reported[1].isFinite() &&
                reported[0] > 0f && reported[1] > 0f
            ) {
                fxPre = reported[0]
                fyPre = reported[1]
            }
        }
        if (!fxPre.isFinite() || !fyPre.isFinite() || fxPre <= 0f || fyPre <= 0f) return null

        val activeScaleX = active.width / pre.width
        val activeScaleY = active.height / pre.height
        val fxActive = fxPre * activeScaleX
        val fyActive = fyPre * activeScaleY
        val cxActive = (cxPre - pre.left) * activeScaleX
        val cyActive = (cyPre - pre.top) * activeScaleY

        val crop = rect(cropRegion) ?: RectF4(0f, 0f, active.width, active.height)
        if (crop.left < 0f || crop.top < 0f ||
            crop.right > active.width || crop.bottom > active.height
        ) return null
        val scaleX = streamWidth / crop.width
        val scaleY = streamHeight / crop.height
        val fxRaw = fxActive * scaleX
        val fyRaw = fyActive * scaleY
        val cxRaw = (cxActive - crop.left) * scaleX
        val cyRaw = (cyActive - crop.top) * scaleY

        val rotation = ((rotationDegrees % 360) + 360) % 360
        val result = when (rotation) {
            0 -> CameraIntrinsics(fxRaw, fyRaw, cxRaw, cyRaw, streamWidth, streamHeight)
            90 -> CameraIntrinsics(fyRaw, fxRaw, streamHeight - cyRaw, cxRaw, streamHeight, streamWidth)
            180 -> CameraIntrinsics(fxRaw, fyRaw, streamWidth - cxRaw, streamHeight - cyRaw, streamWidth, streamHeight)
            270 -> CameraIntrinsics(fyRaw, fxRaw, cyRaw, streamWidth - cxRaw, streamHeight, streamWidth)
            else -> return null
        }
        return result.takeIf { it.isValid() }
    }
}
