package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RoiMathTest {
    @Test
    fun contourBoundsUseFullFrameCoordinates() {
        val points = MutableList(478) { NormalizedPoint(0.5f, 0.5f) }
        points[10] = NormalizedPoint(0.2f, 0.2f)
        points[152] = NormalizedPoint(0.8f, 0.9f)
        points[234] = NormalizedPoint(0.3f, 0.5f)
        points[454] = NormalizedPoint(0.7f, 0.6f)

        val bounds = RoiMath.faceBounds(points, cropX = 100, cropY = 50, cropSide = 300)
        assertNotNull(bounds)
        bounds!!
        assertEquals(160f, bounds.left, 0.01f)
        assertEquals(340f, bounds.right, 0.01f)
        assertEquals(110f, bounds.top, 0.01f)
        assertEquals(320f, bounds.bottom, 0.01f)
        assertEquals(250f, bounds.centerX, 0.01f)
        assertEquals(215f, bounds.centerY, 0.01f)
    }

    @Test
    fun roiTracksFaceNearEdgeAndClampsToFrame() {
        val bounds = FaceBoundsPx(left = 10f, top = 20f, right = 60f, bottom = 100f)
        val roi = RoiMath.roiFromBounds(
            bounds,
            fullW = 480,
            fullH = 640,
            margin = 2.0f,
            minCropFraction = 0.18f,
        )
        assertNotNull(roi)
        roi!!
        assertEquals(160, roi.side)
        assertTrue(roi.x0 >= 0)
        assertTrue(roi.x0 + roi.side <= 480)
        assertTrue(roi.y0 >= 0)
        assertTrue(roi.y0 + roi.side <= 640)
    }

    @Test
    fun roiNeverShrinksBelowMinimum() {
        val bounds = FaceBoundsPx(left = 200f, top = 200f, right = 202f, bottom = 202f)
        val roi = RoiMath.roiFromBounds(bounds, 480, 640, 2.2f, 0.18f)!!
        assertEquals((480f * 0.18f).toInt(), roi.side)
    }

    @Test
    fun cropResizeIsLimitedBetweenConsecutiveMeshResults() {
        val tiny = FaceBoundsPx(left = 240f, top = 630f, right = 281f, bottom = 670f)
        val shrunk = RoiMath.roiFromBounds(tiny, 720, 1280, 1.7f, 0.18f, previousSide = 267)!!
        assertEquals(174, shrunk.side)

        val large = FaceBoundsPx(left = 60f, top = 250f, right = 660f, bottom = 850f)
        val grown = RoiMath.roiFromBounds(large, 720, 1280, 2.0f, 0.18f, previousSide = 200)!!
        assertEquals(270, grown.side)
        val capped = RoiMath.roiFromBounds(large, 720, 1280, 2.0f, 0.18f, previousSide = 700)!!
        assertEquals(720, capped.side)
    }

    @Test
    fun marginGrowsWithFaceMotionAndMisses() {
        val slow = RoiMath.adaptiveMargin(speedPxPerSec = 0f, faceSize = 100f)
        val medium = RoiMath.adaptiveMargin(speedPxPerSec = 250f, faceSize = 100f)
        val fast = RoiMath.adaptiveMargin(speedPxPerSec = 1200f, faceSize = 100f)
        assertTrue(slow < medium)
        assertTrue(medium < fast)
        assertTrue(fast <= 3.8f)
        assertTrue(RoiMath.adaptiveMargin(1200f, 100f, 3) >= fast)
    }

    @Test
    fun roiStaysFixedForSmallMovesAndResizesOutsideDeadband() {
        val roi = FaceRoi(x0 = 100, y0 = 200, side = 200, centerX = 200f, centerY = 300f)
        assertFalse(RoiMath.shouldUpdateRoi(215f, 310f, 80f, roi))
        assertTrue(RoiMath.shouldUpdateRoi(240f, 300f, 80f, roi))
        assertTrue(RoiMath.shouldUpdateRoi(200f, 300f, 140f, roi))
        assertTrue(RoiMath.shouldUpdateRoi(200f, 300f, 30f, roi))
        assertTrue(RoiMath.shouldUpdateRoi(200f, 300f, 80f, null))
    }

    @Test
    fun invalidGeometryReturnsNull() {
        val points = List(478) { NormalizedPoint(Float.NaN, 0f) }
        assertNull(RoiMath.faceBounds(points, 0, 0, 300))
        assertNull(
            RoiMath.roiFromCenter(
                Float.NaN,
                200f,
                100f,
                480,
                640,
                margin = 2f,
                minCropFraction = 0.18f,
            ),
        )
    }
}
