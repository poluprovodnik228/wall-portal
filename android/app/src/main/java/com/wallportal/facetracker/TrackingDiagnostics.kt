package com.wallportal.facetracker

/**
 * Reasons a frame did not produce a fresh face measurement. These are
 * diagnostic events rather than a single mutually exclusive state: a frame can
 * miss the detector and then also fail to run the landmarker.
 */
enum class TrackingLossReason {
    NO_DETECTION,
    DETECTION_REJECTED_BY_DISTANCE,
    FACE_OUTSIDE_ROI,
    LANDMARKER_EMPTY,
    LANDMARK_GEOMETRY_INVALID,
    POSE_MATRIX_INVALID,
    POSE_JUMP_REJECTED,
    BODY_HEAD_INVALID,
    FRAME_STALE,
}

/**
 * Small windowed counter used by the tracker diagnostics log. It intentionally
 * keeps no image data and can be reset after every aggregate log line.
 */
class TrackingCounters {
    private val events = IntArray(TrackingLossReason.entries.size)
    var freshFace = 0
        private set
    var heldFace = 0
        private set
    var bodyPose = 0
        private set
    var bodyHeadValid = 0
        private set

    fun record(reason: TrackingLossReason) {
        events[reason.ordinal] += 1
    }

    fun recordFreshFace() {
        freshFace += 1
    }

    fun recordHeldFace() {
        heldFace += 1
    }

    fun recordBodyPose(headValid: Boolean) {
        bodyPose += 1
        if (headValid) bodyHeadValid += 1
    }

    fun count(reason: TrackingLossReason): Int = events[reason.ordinal]

    fun reset() {
        events.fill(0)
        freshFace = 0
        heldFace = 0
        bodyPose = 0
        bodyHeadValid = 0
    }

    fun summary(): String = buildString {
        append("fresh=").append(freshFace)
        append(" held=").append(heldFace)
        append(" body=").append(bodyPose).append('/').append(bodyHeadValid)
        for (reason in TrackingLossReason.entries) {
            val value = events[reason.ordinal]
            if (value > 0) append(' ').append(reason.name).append('=').append(value)
        }
    }
}
