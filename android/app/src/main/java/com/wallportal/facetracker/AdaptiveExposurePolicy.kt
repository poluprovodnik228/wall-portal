package com.wallportal.facetracker

/**
 * Chooses a sensor exposure for the adaptive tracking profile. Fast facial
 * motion shortens exposure to limit blur; when ISO is already near its ceiling
 * and the image is still dark, exposure is allowed to grow back to preserve a
 * usable face signal.
 */
object AdaptiveExposurePolicy {
    private const val MIN_EXPOSURE_NS = 2_000_000L

    fun chooseExposureNs(
        faceSpeedPxPerSec: Float,
        faceSizePx: Float,
        rawLuma: Float,
        currentIso: Int,
        maxIso: Int,
        minSensorNs: Long,
        maxSensorNs: Long,
        frameDurationNs: Long,
    ): Long {
        val speed = if (faceSpeedPxPerSec.isFinite()) faceSpeedPxPerSec.coerceAtLeast(0f) else 0f
        val size = if (faceSizePx.isFinite() && faceSizePx > 1f) faceSizePx else 90f
        val allowedBlurPx = (size * 0.04f).coerceIn(2.5f, 5.0f)
        // Even at rest stay at 1/120 s or shorter so a sudden movement does not
        // start with a full-frame-duration blurred image. Low light may extend
        // this below when ISO is already saturated.
        val restExposureNs = minOf(frameDurationNs, 8_333_333L)
        val motionExposureNs = if (speed > 20f) {
            (allowedBlurPx / speed * 1_000_000_000f).toLong()
        } else {
            restExposureNs
        }
        var targetNs = motionExposureNs.coerceIn(MIN_EXPOSURE_NS, frameDurationNs)
        if (rawLuma.isFinite() && rawLuma > 1f && rawLuma < 45f &&
            maxIso > 0 && currentIso >= (maxIso * 0.95f).toInt()
        ) {
            val boost = (70f / rawLuma).coerceIn(1f, 2f)
            targetNs = (targetNs * boost).toLong()
        }
        return ManualAePolicy.clampExposureNs(targetNs, minSensorNs, maxSensorNs, frameDurationNs)
    }
}
