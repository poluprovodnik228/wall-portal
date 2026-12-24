package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.max
import kotlin.math.min

class TrackingPolicyTest {
    @Test
    fun detectionBoxMapsFromCropToFullFramePixels() {
        val crop = CropRect(0.25f, 0.5f, 0.5f, 0.375f) // 720x720 px in a 1440x1920 frame
        val candidate = TrackingPolicy.detectionCandidate(
            boxLeft = 0.25f, boxTop = 0.25f, boxRight = 0.5f, boxBottom = 0.5f,
            score = 0.8f, crop = crop, frameW = 1440, frameH = 1920,
        )
        assertNotNull(candidate)
        candidate!!
        assertEquals(0.25f * 1440 + 0.25f * 0.5f * 1440, candidate.box.left, 0.01f)
        assertEquals(0.5f * 1920 + 0.25f * 0.375f * 1920, candidate.box.top, 0.01f)
        assertEquals(180f, candidate.box.width, 0.01f)
        assertEquals(180f, candidate.box.height, 0.01f)
        assertEquals(180f * TrackingPolicy.CROP_MARGIN / 1440f, TrackingPolicy.cropForDetection(candidate.box, 1440, 1920).width, 0.002f)

        assertNull(
            TrackingPolicy.detectionCandidate(
                0.25f, 0.25f, 0.5f, 0.5f, score = 0.2f,
                crop = crop, frameW = 1440, frameH = 1920,
            ),
        )
    }

    @Test
    fun cropStaysSquareInPixelsAndInsideFrame() {
        val nearEdge = TrackingPolicy.centeredCrop(50f, 1900f, sidePx = 300f, frameW = 1440, frameH = 1920)
        assertEquals(300f, nearEdge.width * 1440f, 0.01f)
        assertEquals(300f, nearEdge.height * 1920f, 0.01f)
        assertTrue(nearEdge.left >= 0f && nearEdge.top >= 0f)
        assertTrue(nearEdge.right <= 1.0001f && nearEdge.bottom <= 1.0001f)
        assertEquals(0f, nearEdge.left, 0.0001f)
        assertEquals((1920f - 300f) / 1920f, nearEdge.top, 0.0001f)

        val tile = TrackingPolicy.searchTiles(1440, 1920).first()
        val tilePxW = tile.width * 1440f
        val tilePxH = tile.height * 1920f
        assertEquals(tilePxW, tilePxH, 0.01f)
    }

    @Test
    fun landmarkerCropMovesOnlyOutsideDeadbandWithBoundedResize() {
        val current = TrackingPolicy.centeredCrop(700f, 700f, sidePx = 220f, frameW = 1440, frameH = 1920)
        // Same face inside the central deadband: keep crop still.
        assertNull(
            TrackingPolicy.updatedCropForFace(
                PixelBox(660f, 640f, 750f, 760f), current, 1440, 1920,
            ),
        )
        // Face moved away: recenter, but do not shrink/grow more than allowed.
        val moved = TrackingPolicy.updatedCropForFace(
            PixelBox(900f, 600f, 1030f, 760f), current, 1440, 1920,
        )
        assertNotNull(moved)
        moved!!
        val sidePx = moved.width * 1440f
        assertTrue(sidePx <= 220f * TrackingPolicy.ROI_MAX_GROW + 1f)
        assertTrue(sidePx >= 220f * TrackingPolicy.ROI_MAX_SHRINK - 1f)
        assertEquals(965f / 1440f, moved.centerX, 0.01f)

        val tooSmall = TrackingPolicy.updatedCropForFace(
            PixelBox(690f, 680f, 710f, 720f), current, 1440, 1920,
        )
        assertNotNull(tooSmall)
        assertTrue(tooSmall!!.width * 1440f >= 220f * TrackingPolicy.ROI_MAX_SHRINK - 1f)
    }

    @Test
    fun searchTilesCoverEveryCornerOfPortraitFrame() {
        val frameW = 1440
        val frameH = 1920
        val tiles = TrackingPolicy.searchTiles(frameW, frameH)
        assertTrue(tiles.size >= 4)
        val probes = listOf(
            0f to 0f, (frameW - 1).toFloat() to 0f,
            0f to (frameH - 1).toFloat(), (frameW - 1).toFloat() to (frameH - 1).toFloat(),
            frameW / 2f to frameH / 2f,
            frameW * 0.1f to frameH * 0.9f, frameW * 0.9f to frameH * 0.1f,
        )
        for ((x, y) in probes) {
            assertTrue(
                "probe $x,$y not covered",
                tiles.any { t ->
                    x >= t.left * frameW && x <= t.right * frameW &&
                        y >= t.top * frameH && y <= t.bottom * frameH
                },
            )
        }
        // Upper-center tiles are searched first.
        val first = tiles.first()
        assertTrue(first.centerX in 0.25f..0.75f)
        assertTrue(first.centerY < 0.55f)
    }

    @Test
    fun bodyHeadRoiIsClampedAndCentered() {
        // Nose/eye span can be much smaller than a face; the ROI keeps a wide
        // minimum window so the face detector is not fed a clipped face.
        val roi = TrackingPolicy.bodyHeadRoi(720f, 600f, 80f, 1440, 1920)!!
        val sidePx = roi.width * 1440f
        assertEquals(1440f * 0.28f, sidePx, 0.5f)
        assertEquals(720f / 1440f, roi.centerX, 0.001f)
        assertEquals(600f / 1920f, roi.centerY, 0.001f)
        assertNull(TrackingPolicy.bodyHeadRoi(Float.NaN, 10f, 100f, 1440, 1920))
        val huge = TrackingPolicy.bodyHeadRoi(720f, 960f, 1000f, 1440, 1920)!!
        assertTrue(huge.width * 1440f <= min(1440, 1920) * 0.5f + 1f)
    }

    @Test
    fun failedLandmarkCropExpandsOnceAroundSameCenter() {
        val base = TrackingPolicy.centeredCrop(700f, 800f, 200f, 1440, 1920)
        val wider = TrackingPolicy.expandCrop(base, 1.3f, 1440, 1920)
        assertEquals(260f, wider.width * 1440f, 0.1f)
        assertEquals(700f / 1440f, wider.centerX, 0.001f)
        assertEquals(800f / 1920f, wider.centerY, 0.001f)
    }

    @Test
    fun pointMappingMatchesCropWindow() {
        val crop = CropRect(0.25f, 0.5f, 0.5f, 0.375f)
        val (x, y) = TrackingPolicy.mapPoint(0.5f, 0.25f, crop)
        assertEquals(0.5f, x, 0.0001f)
        assertEquals(0.5f + 0.25f * 0.375f, y, 0.0001f)
    }
}
