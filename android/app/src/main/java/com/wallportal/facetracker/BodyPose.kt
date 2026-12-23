package com.wallportal.facetracker

/**
 * One MediaPipe Pose landmark. Coordinates are kept in raw normalized image
 * space (they may leave [0, 1] near frame edges). Confidence is optional because
 * some models/variants do not populate visibility or presence.
 */
data class BodyPoint(
    val x: Float,
    val y: Float,
    val z: Float,
    val visibility: Float?,
    val presence: Float?,
) {
    val inFrame: Boolean
        get() = x.isFinite() && y.isFinite() && x in 0f..1f && y in 0f..1f

    val confidence: Float?
        get() = listOfNotNull(visibility, presence).minOrNull()

    val confident: Boolean
        get() = x.isFinite() && y.isFinite() && z.isFinite() && inFrame &&
            (confidence ?: 0f) >= 0.5f
}

data class BodyPoseResult(
    val points: List<BodyPoint>,
    /** Byte-quantized coordinates for the preview debug packet only. */
    val encoded: ByteArray,
    val timestampUs: Long,
)
