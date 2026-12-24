package com.wallportal.facetracker

/**
 * Chooses a sensor exposure for the adaptive tracking profile. Fast facial
 * motion shortens exposure to limit blur. Use the same frame's luma and
 * sensor settings to estimate how much ISO that shutter speed would need.
 */
object AdaptiveExposurePolicy {
    private const val MIN_EXPOSURE_NS = 2_000_000L
    const val REST_EXPOSURE_NS = 16_666_667L

    fun chooseExposureNs(
        faceSpeedPxPerSec: Float,
        faceSizePx: Float,
        rawLuma: Float,
        measuredExposureNs: Long,
        currentIso: Int,
        maxIso: Int,
        minSensorNs: Long,
        maxSensorNs: Long,
        frameDurationNs: Long,
    ): Long {
        val speed = if (faceSpeedPxPerSec.isFinite()) faceSpeedPxPerSec.coerceAtLeast(0f) else 0f
        val size = if (faceSizePx.isFinite() && faceSizePx > 1f) faceSizePx else 90f
        val allowedBlurPx = (size * 0.04f).coerceIn(2.5f, 5.0f)
        val restExposureNs = minOf(frameDurationNs, REST_EXPOSURE_NS)
        val motionExposureNs = (if (speed > 20f) {
            (allowedBlurPx / speed * 1_000_000_000f).toLong()
        } else {
            restExposureNs
        }).coerceIn(minOf(MIN_EXPOSURE_NS, restExposureNs), restExposureNs)
        var targetNs = motionExposureNs
        if (rawLuma.isFinite() && rawLuma > 1f && measuredExposureNs > 0L &&
            maxIso > 0 && currentIso > 0
        ) {
            val load = measuredExposureNs.toDouble() * currentIso * (ManualAePolicy.TARGET_LUMA / rawLuma)
            val noiseLimitedNs = (load / (maxIso * 0.65)).toLong()
            targetNs = maxOf(targetNs, minOf(noiseLimitedNs, motionExposureNs * 2, restExposureNs))
        }
        return ManualAePolicy.clampExposureNs(targetNs, minSensorNs, maxSensorNs, frameDurationNs)
    }
}
