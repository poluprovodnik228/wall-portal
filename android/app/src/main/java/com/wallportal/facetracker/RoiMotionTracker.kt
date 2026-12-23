package com.wallportal.facetracker

data class PredictedRoi(
    val centerX: Float,
    val centerY: Float,
    val faceSize: Float,
)

/**
 * Lightweight constant-velocity predictor for the face crop. Measurements use
 * camera capture timestamps so frame pacing or a dropped frame cannot turn
 * into imaginary velocity. It predicts only the search region, never the
 * portal's eye position.
 */
class RoiMotionTracker(
    private val velocityBlend: Float = 0.55f,
    private val maxPredictionSec: Float = 0.12f,
    private val resetGapSec: Float = 0.5f,
) {
    private var centerX = 0f
    private var centerY = 0f
    private var faceSize = 0f
    private var velocityX = 0f
    private var velocityY = 0f
    private var lastTimestampUs = 0L
    private var hasMeasurement = false

    fun hasState(): Boolean = hasMeasurement

    fun speedPxPerSec(): Float = kotlin.math.hypot(velocityX.toDouble(), velocityY.toDouble()).toFloat()

    fun currentFaceSize(): Float = faceSize

    fun reset() {
        velocityX = 0f
        velocityY = 0f
        faceSize = 0f
        lastTimestampUs = 0L
        hasMeasurement = false
    }

    fun update(centerX: Float, centerY: Float, size: Float, timestampUs: Long) {
        if (!centerX.isFinite() || !centerY.isFinite() || !size.isFinite() || size <= 0f) {
            return
        }
        if (hasMeasurement && lastTimestampUs > 0L && timestampUs > lastTimestampUs) {
            val dtSec = (timestampUs - lastTimestampUs) / 1_000_000f
            if (dtSec in 0.001f..resetGapSec) {
                val instantVx = (centerX - this.centerX) / dtSec
                val instantVy = (centerY - this.centerY) / dtSec
                if (instantVx.isFinite() && instantVy.isFinite()) {
                    velocityX += (instantVx - velocityX) * velocityBlend
                    velocityY += (instantVy - velocityY) * velocityBlend
                }
            } else {
                velocityX = 0f
                velocityY = 0f
            }
        }
        this.centerX = centerX
        this.centerY = centerY
        // Slightly smooth the size so one noisy contour frame does not pulse
        // the crop input size.
        this.faceSize = if (faceSize <= 0f) size else faceSize + (size - faceSize) * 0.5f
        lastTimestampUs = timestampUs
        hasMeasurement = true
    }

    fun predict(timestampUs: Long): PredictedRoi? {
        if (!hasMeasurement || lastTimestampUs <= 0L) return null
        val dtSec = ((timestampUs - lastTimestampUs).coerceAtLeast(0L) / 1_000_000f)
            .coerceAtMost(maxPredictionSec)
        return PredictedRoi(
            centerX = centerX + velocityX * dtSec,
            centerY = centerY + velocityY * dtSec,
            faceSize = faceSize,
        )
    }
}
