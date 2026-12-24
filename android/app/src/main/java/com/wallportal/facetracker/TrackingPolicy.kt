package com.wallportal.facetracker

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** Upright full-frame rectangle in normalized [0..1] coordinates. */
data class CropRect(
    val left: Float,
    val top: Float,
    val width: Float,
    val height: Float,
) {
    val right: Float get() = left + width
    val bottom: Float get() = top + height
    val centerX: Float get() = left + width * 0.5f
    val centerY: Float get() = top + height * 0.5f
}

/** Axis-aligned box in full-frame upright pixels. */
data class PixelBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
) {
    val width: Float get() = right - left
    val height: Float get() = bottom - top
    val centerX: Float get() = (left + right) * 0.5f
    val centerY: Float get() = (top + bottom) * 0.5f
    val span: Float get() = max(width, height)
}

data class DetectionCandidate(val box: PixelBox, val score: Float)

/**
 * Pure geometry for the far-face tracker.
 *
 * The main camera is mounted to see the whole room, so at 2-3 m a face is only
 * ~50-100 px wide. The detector must search magnified square tiles, and the
 * landmarker must receive a crop in which the face fills a substantial part of
 * the 256 px input. All crops are square in *pixels*, not in normalized frame
 * coordinates, because the upright stream is portrait.
 */
object TrackingPolicy {
    const val CROP_MARGIN = 3.2f
    const val MIN_CROP_PX = 48f
    const val MAX_CROP_FRACTION = 0.92f
    const val MIN_DETECTION_SCORE = 0.35f
    const val MIN_FACE_PX = 12f
    const val SEARCH_TILE_FRACTION = 0.65f
    const val SEARCH_TILE_STEP_FRACTION = 0.65f
    const val ROI_OFFSET_DEADBAND = 0.16f
    const val ROI_MIN_FACE_RATIO = 0.20f
    const val ROI_MAX_FACE_RATIO = 0.62f
    const val ROI_MAX_SHRINK = 0.88f
    const val ROI_MAX_GROW = 1.35f

    /**
     * Convert a detector box (normalized inside the detector input crop) to a
     * full-frame pixel box. Tiny and low-confidence boxes are rejected.
     */
    fun detectionCandidate(
        boxLeft: Float,
        boxTop: Float,
        boxRight: Float,
        boxBottom: Float,
        score: Float,
        crop: CropRect,
        frameW: Int,
        frameH: Int,
    ): DetectionCandidate? {
        if (frameW <= 0 || frameH <= 0) return null
        if (!score.isFinite() || score < MIN_DETECTION_SCORE) return null
        if (!boxLeft.isFinite() || !boxTop.isFinite() || !boxRight.isFinite() || !boxBottom.isFinite()) {
            return null
        }
        if (boxRight <= boxLeft || boxBottom <= boxTop) return null
        val left = (crop.left + boxLeft * crop.width).coerceIn(0f, 1f) * frameW
        val top = (crop.top + boxTop * crop.height).coerceIn(0f, 1f) * frameH
        val right = (crop.left + boxRight * crop.width).coerceIn(0f, 1f) * frameW
        val bottom = (crop.top + boxBottom * crop.height).coerceIn(0f, 1f) * frameH
        if (right - left < MIN_FACE_PX || bottom - top < MIN_FACE_PX) return null
        return DetectionCandidate(PixelBox(left, top, right, bottom), score)
    }

    /** Square crop in pixels, clamped to stay inside the frame. */
    fun centeredCrop(cx: Float, cy: Float, sidePx: Float, frameW: Int, frameH: Int): CropRect {
        val minSide = min(frameW, frameH).toFloat().coerceAtLeast(1f)
        val side = sidePx.coerceIn(1f, minSide)
        val left = (cx - side * 0.5f).coerceIn(0f, frameW - side)
        val top = (cy - side * 0.5f).coerceIn(0f, frameH - side)
        return CropRect(left / frameW, top / frameH, side / frameW, side / frameH)
    }

    /** Initial crop from a detector box: the face fills ~45% of the square. */
    fun cropForDetection(box: PixelBox, frameW: Int, frameH: Int): CropRect {
        val minSide = min(frameW, frameH).toFloat()
        val side = (box.span * CROP_MARGIN)
            .coerceIn(MIN_CROP_PX, minSide * MAX_CROP_FRACTION)
            .coerceAtMost(minSide)
        return centeredCrop(box.centerX, box.centerY, side, frameW, frameH)
    }

    /**
     * Returns a new crop only when the face leaves the central deadband or its
     * relative size changes. Keeping the crop still lets the landmarker focus
     * on landmarks instead of re-detecting every frame.
     */
    fun updatedCropForFace(
        faceBox: PixelBox,
        current: CropRect,
        frameW: Int,
        frameH: Int,
    ): CropRect? {
        val curSide = current.width * frameW
        if (!curSide.isFinite() || curSide <= 1f) return null
        val curCx = current.centerX * frameW
        val curCy = current.centerY * frameH
        val offsetX = abs(faceBox.centerX - curCx) / curSide
        val offsetY = abs(faceBox.centerY - curCy) / curSide
        val ratio = faceBox.span / curSide
        if (offsetX <= ROI_OFFSET_DEADBAND && offsetY <= ROI_OFFSET_DEADBAND &&
            ratio in ROI_MIN_FACE_RATIO..ROI_MAX_FACE_RATIO
        ) {
            return null
        }
        val minSide = min(frameW, frameH).toFloat()
        var wanted = faceBox.span * CROP_MARGIN
        wanted = wanted.coerceIn(curSide * ROI_MAX_SHRINK, curSide * ROI_MAX_GROW)
        wanted = wanted.coerceIn(MIN_CROP_PX, minSide * MAX_CROP_FRACTION).coerceAtMost(minSide)
        return centeredCrop(faceBox.centerX, faceBox.centerY, wanted, frameW, frameH)
    }

    /**
     * Overlapping square tiles that cover the whole upright frame. A distant
     * face is magnified enough for the 192 px detector input. Tiles closer to
     * the upper-center (where a standing person's face usually is) come first.
     */
    fun searchTiles(frameW: Int, frameH: Int): List<CropRect> {
        if (frameW < 32 || frameH < 32) return emptyList()
        val minSide = min(frameW, frameH).toFloat()
        val side = (minSide * SEARCH_TILE_FRACTION).roundToInt()
            .coerceIn(32, minSide.toInt())
        val step = (side * SEARCH_TILE_STEP_FRACTION).roundToInt().coerceAtLeast(1)
        fun positions(span: Int): List<Int> {
            if (span <= side) return listOf(0)
            val maxStart = span - side
            val intervals = ceil(maxStart.toFloat() / step).toInt().coerceAtLeast(1)
            return (0..intervals)
                .map { i -> (maxStart * i / intervals) }
                .distinct()
        }
        val tiles = ArrayList<CropRect>()
        for (y in positions(frameH)) {
            for (x in positions(frameW)) {
                tiles.add(
                    CropRect(
                        x.toFloat() / frameW,
                        y.toFloat() / frameH,
                        side.toFloat() / frameW,
                        side.toFloat() / frameH,
                    ),
                )
            }
        }
        val expectedX = frameW * 0.5f
        val expectedY = frameH * 0.32f
        return tiles.sortedBy { t ->
            hypot(
                (t.centerX * frameW - expectedX).toDouble(),
                (t.centerY * frameH - expectedY).toDouble(),
            )
        }
    }

    /**
     * Expand a failed landmark crop before dropping it. Without this, a
     * detector box that repeats with the same size would retry the same crop
     * forever when a moving face is slightly clipped by its edge.
     */
    fun expandCrop(crop: CropRect, factor: Float, frameW: Int, frameH: Int): CropRect {
        val minSide = min(frameW, frameH).toFloat()
        val sidePx = (crop.width * frameW * factor)
            .coerceIn(MIN_CROP_PX, minSide * MAX_CROP_FRACTION)
        return centeredCrop(crop.centerX * frameW, crop.centerY * frameH, sidePx, frameW, frameH)
    }

    /**
     * Detector seed around a validated body-pose head. BodyPoseHead's span
     * covers only confident nose/eye/ear points and can be much smaller than
     * the whole face, so keep a generous minimum window around the head.
     */
    fun bodyHeadRoi(
        centerX: Float,
        centerY: Float,
        headSpanPx: Float,
        frameW: Int,
        frameH: Int,
    ): CropRect? {
        if (frameW < 32 || frameH < 32) return null
        if (!centerX.isFinite() || !centerY.isFinite() || !headSpanPx.isFinite() || headSpanPx <= 0f) {
            return null
        }
        val minSide = min(frameW, frameH).toFloat()
        val side = max(headSpanPx * 4.0f, minSide * 0.28f)
            .coerceIn(minSide * 0.20f, minSide * 0.50f)
        return centeredCrop(centerX, centerY, side, frameW, frameH)
    }

    /** Map a point normalized inside [crop] to full-frame normalized coordinates. */
    fun mapPoint(
        localX: Float,
        localY: Float,
        crop: CropRect,
    ): Pair<Float, Float> {
        val x = (crop.left + localX * crop.width).coerceIn(0f, 1f)
        val y = (crop.top + localY * crop.height).coerceIn(0f, 1f)
        return x to y
    }
}
