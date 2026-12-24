package com.wallportal.facetracker

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.roundToInt

data class BodyHead(
    val centerX: Float,
    val centerY: Float,
    val sizePx: Float,
    val shoulderWidth: Float,
    val confidence: Float,
)

/**
 * Anatomical sanity checks for the head landmarks reported by Pose Landmarker.
 * Hands and hips never participate in the head center. The checks are
 * deliberately generous for tilting/bending, but reject a confident-looking
 * point that is actually below the shoulders or far from the torso axis.
 */
object BodyPoseHead {
    private val HEAD_IDS = intArrayOf(0, 2, 5, 7, 8)
    private const val MIN_CONFIDENCE = 0.5f

    fun validate(points: List<BodyPoint>, fullW: Int, fullH: Int): BodyHead? {
        if (fullW <= 0 || fullH <= 0 || points.size < 25) return null
        val nose = points[0]
        val eyeLeft = points[2]
        val eyeRight = points[5]
        val shoulderLeft = points[11]
        val shoulderRight = points[12]
        if (!nose.confident && !(eyeLeft.confident && eyeRight.confident)) return null
        if (!shoulderLeft.confident || !shoulderRight.confident) return null

        val confidentHead = ArrayList<BodyPoint>(HEAD_IDS.size)
        for (index in HEAD_IDS) {
            val point = points[index]
            if (point.confident) confidentHead.add(point)
        }
        if (confidentHead.size < 3) return null

        val sLeftX = shoulderLeft.x * fullW
        val sLeftY = shoulderLeft.y * fullH
        val sRightX = shoulderRight.x * fullW
        val sRightY = shoulderRight.y * fullH
        val shoulderWidth = hypot((sRightX - sLeftX).toDouble(), (sRightY - sLeftY).toDouble())
            .toFloat()
        if (!shoulderWidth.isFinite() || shoulderWidth < maxOf(fullW, fullH) * 0.015f) return null
        val shoulderMidX = (sLeftX + sRightX) * 0.5f
        val shoulderMidY = (sLeftY + sRightY) * 0.5f

        val hipLeft = points[23]
        val hipRight = points[24]
        var upX: Float
        var upY: Float
        if (hipLeft.confident && hipRight.confident) {
            val hipMidX = (hipLeft.x + hipRight.x) * 0.5f * fullW
            val hipMidY = (hipLeft.y + hipRight.y) * 0.5f * fullH
            val torsoX = shoulderMidX - hipMidX
            val torsoY = shoulderMidY - hipMidY
            val torsoLen = hypot(torsoX.toDouble(), torsoY.toDouble()).toFloat()
            if (!torsoLen.isFinite() || torsoLen < shoulderWidth * 0.25f) return null
            upX = torsoX / torsoLen
            upY = torsoY / torsoLen
        } else {
            // Hips are outside the frame or hidden: use the upright image
            // direction as the fallback torso axis.
            upX = 0f
            upY = -1f
        }

        var headX = 0f
        var headY = 0f
        var minX = Float.POSITIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY
        var maxX = Float.NEGATIVE_INFINITY
        var maxY = Float.NEGATIVE_INFINITY
        var confidenceSum = 0f
        for (p in confidentHead) {
            val px = p.x * fullW
            val py = p.y * fullH
            headX += px
            headY += py
            minX = minOf(minX, px)
            minY = minOf(minY, py)
            maxX = maxOf(maxX, px)
            maxY = maxOf(maxY, py)
            confidenceSum += p.confidence ?: 0f
        }
        headX /= confidentHead.size
        headY /= confidentHead.size
        val confidence = confidenceSum / confidentHead.size
        if (!confidence.isFinite() || confidence < MIN_CONFIDENCE) return null

        val relX = headX - shoulderMidX
        val relY = headY - shoulderMidY
        val along = relX * upX + relY * upY
        val lateral = abs(relX * -upY + relY * upX)
        if (along < shoulderWidth * 0.05f || along > shoulderWidth * 1.6f) return null
        if (lateral > shoulderWidth * 0.9f) return null

        val headSpan = maxOf(maxX - minX, maxY - minY)
        if (!headSpan.isFinite() || headSpan < maxOf(4f, shoulderWidth * 0.08f) ||
            headSpan > shoulderWidth * 1.1f
        ) {
            return null
        }
        return BodyHead(
            centerX = headX.coerceIn(0f, fullW.toFloat()),
            centerY = headY.coerceIn(0f, fullH.toFloat()),
            sizePx = headSpan,
            shoulderWidth = shoulderWidth,
            confidence = confidence,
        )
    }

    /** Keep low-confidence head points in the preview from expanding the head square. */
    fun sanitizePreviewHead(points: List<BodyPoint>, encoded: ByteArray, fullW: Int, fullH: Int) {
        if (encoded.size < points.size * 2) return
        val head = validate(points, fullW, fullH) ?: return
        val x = (head.centerX / fullW * 255f).roundToInt().coerceIn(0, 255).toByte()
        val y = (head.centerY / fullH * 255f).roundToInt().coerceIn(0, 255).toByte()
        for (index in HEAD_IDS) {
            if (index < points.size && !points[index].confident) {
                encoded[index * 2] = x
                encoded[index * 2 + 1] = y
            }
        }
    }
}
