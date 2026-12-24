package com.wallportal.facetracker

import kotlin.math.max
import kotlin.math.roundToInt

data class NormalizedPoint(val x: Float, val y: Float)

data class FaceBoundsPx(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
) {
    val width: Float get() = right - left
    val height: Float get() = bottom - top
    val centerX: Float get() = (left + right) * 0.5f
    val centerY: Float get() = (top + bottom) * 0.5f
}

data class FaceRoi(
    val x0: Int,
    val y0: Int,
    val side: Int,
    val centerX: Float,
    val centerY: Float,
)

/**
 * Pure geometry for the tracker's face crop. Keeping this independent from
 * MediaPipe makes crop updates easy to test on synthetic landmark sets.
 */
object RoiMath {
    // Outer face contour from the canonical MediaPipe face-mesh topology. These
    // points cover the forehead, cheeks, jaw and chin without being dominated
    // by the dense mouth or eye clusters.
    val FACE_CONTOUR_INDICES: IntArray = intArrayOf(
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    )

    fun faceBounds(
        points: List<NormalizedPoint>,
        cropX: Int,
        cropY: Int,
        cropSide: Int,
    ): FaceBoundsPx? {
        val contour = ArrayList<NormalizedPoint>(FACE_CONTOUR_INDICES.size)
        for (index in FACE_CONTOUR_INDICES) {
            val point = points.getOrNull(index) ?: continue
            contour.add(point)
        }
        return faceBoundsFromContour(contour, cropX, cropY, cropSide)
    }

    /** Bounds from already selected contour points, avoiding a full 478-point copy per frame. */
    fun faceBoundsFromContour(
        contour: List<NormalizedPoint>,
        cropX: Int,
        cropY: Int,
        cropSide: Int,
    ): FaceBoundsPx? {
        var minX = Float.POSITIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY
        var maxX = Float.NEGATIVE_INFINITY
        var maxY = Float.NEGATIVE_INFINITY
        var used = 0
        for (point in contour) {
            if (!point.x.isFinite() || !point.y.isFinite()) continue
            val px = cropX + point.x * cropSide
            val py = cropY + point.y * cropSide
            minX = minOf(minX, px)
            minY = minOf(minY, py)
            maxX = maxOf(maxX, px)
            maxY = maxOf(maxY, py)
            used += 1
        }
        if (used < 8 || maxX - minX < 2f || maxY - minY < 2f) return null
        return FaceBoundsPx(minX, minY, maxX, maxY)
    }

    /**
     * Larger search margin while the face moves quickly or after a miss, and
     * tighter margin at rest so the landmarker gets a bigger face crop.
     */
    fun adaptiveMargin(
        speedPxPerSec: Float,
        faceSize: Float,
        consecutiveMisses: Int = 0,
    ): Float {
        val sizesPerSec = if (faceSize.isFinite() && faceSize > 1f && speedPxPerSec.isFinite()) {
            (speedPxPerSec / faceSize).coerceAtLeast(0f)
        } else {
            0f
        }
        val base = when {
            sizesPerSec <= 1.0f -> 1.7f
            sizesPerSec <= 4.0f -> 1.7f + (sizesPerSec - 1.0f) / 3.0f * 0.7f
            else -> (2.4f + (sizesPerSec - 4.0f) * 0.12f).coerceAtMost(3.5f)
        }
        return (base + consecutiveMisses.coerceIn(0, 3) * 0.25f).coerceIn(1.6f, 3.8f)
    }

    /**
     * Square crop around [bounds] with a margin multiplier. The side is kept
     * inside the frame and never below [minCropFraction] of the short side.
     * When [previousSide] is supplied, limit sudden crop resizes so a tighter
     * mesh bound cannot collapse the input and reset temporal tracking.
     */
    fun roiFromBounds(
        bounds: FaceBoundsPx,
        fullW: Int,
        fullH: Int,
        margin: Float,
        minCropFraction: Float,
        previousSide: Int? = null,
    ): FaceRoi? {
        if (fullW < 16 || fullH < 16) return null
        val minSide = minOf(fullW, fullH)
        val minCrop = max(minSide * minCropFraction, 32f)
        val wanted = max(bounds.width, bounds.height) * margin
        var side = wanted.coerceAtLeast(minCrop).coerceAtMost(minSide.toFloat())
            .roundToInt().coerceAtLeast(16).coerceAtMost(minSide)
        if (previousSide != null && previousSide > 0) {
            val lower = (previousSide * 0.65f).roundToInt().coerceAtLeast(16)
            val upper = (previousSide * 1.35f).roundToInt().coerceAtMost(minSide)
            side = side.coerceIn(lower, upper.coerceAtLeast(lower))
        }
        if (side > fullW || side > fullH) return null
        val cx = bounds.centerX.coerceIn(0f, fullW.toFloat())
        val cy = bounds.centerY.coerceIn(0f, fullH.toFloat())
        val x0 = (cx - side / 2f).roundToInt().coerceIn(0, fullW - side)
        val y0 = (cy - side / 2f).roundToInt().coerceIn(0, fullH - side)
        return FaceRoi(x0, y0, side, cx, cy)
    }

    /**
     * Keep a far-face crop still until the face actually approaches an edge or
     * changes size; moving the crop every frame resets temporal trackers.
     */
    fun shouldUpdateRoi(
        faceCenterX: Float,
        faceCenterY: Float,
        faceSize: Float,
        previous: FaceRoi?,
        maxOffsetFraction: Float = 0.15f,
        minFaceRatio: Float = 0.22f,
        maxFaceRatio: Float = 0.62f,
    ): Boolean {
        if (previous == null) return true
        if (!faceCenterX.isFinite() || !faceCenterY.isFinite() ||
            !faceSize.isFinite() || faceSize <= 0f || previous.side <= 0
        ) return false
        val side = previous.side.toFloat()
        val ratio = faceSize / side
        val offsetX = kotlin.math.abs(faceCenterX - previous.centerX) / side
        val offsetY = kotlin.math.abs(faceCenterY - previous.centerY) / side
        return ratio < minFaceRatio || ratio > maxFaceRatio ||
            offsetX > maxOffsetFraction || offsetY > maxOffsetFraction
    }

    /**
     * Square crop around a predicted/filtered center and face size. Used when
     * tracking a crop between fresh landmark measurements.
     */
    fun roiFromCenter(
        centerX: Float,
        centerY: Float,
        faceSize: Float,
        fullW: Int,
        fullH: Int,
        margin: Float,
        minCropFraction: Float,
    ): FaceRoi? {
        if (!centerX.isFinite() || !centerY.isFinite() || !faceSize.isFinite()) return null
        if (fullW < 16 || fullH < 16 || faceSize <= 0f) return null
        val minSide = minOf(fullW, fullH)
        val minCrop = max(minSide * minCropFraction, 32f)
        val side = (faceSize * margin).coerceAtLeast(minCrop).coerceAtMost(minSide.toFloat())
            .roundToInt().coerceAtLeast(16).coerceAtMost(minSide)
        if (side > fullW || side > fullH) return null
        val cx = centerX.coerceIn(0f, fullW.toFloat())
        val cy = centerY.coerceIn(0f, fullH.toFloat())
        val x0 = (cx - side / 2f).roundToInt().coerceIn(0, fullW - side)
        val y0 = (cy - side / 2f).roundToInt().coerceIn(0, fullH - side)
        return FaceRoi(x0, y0, side, cx, cy)
    }
}
