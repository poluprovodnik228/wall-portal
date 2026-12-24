package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

class BodyPoseHeadTest {
    private fun pose(
        nose: BodyPoint = point(0.5f, 0.25f),
        leftEye: BodyPoint = point(0.46f, 0.25f),
        rightEye: BodyPoint = point(0.54f, 0.25f),
        leftEar: BodyPoint = point(0.42f, 0.27f),
        rightEar: BodyPoint = point(0.58f, 0.27f),
        leftShoulder: BodyPoint = point(0.35f, 0.5f),
        rightShoulder: BodyPoint = point(0.65f, 0.5f),
        leftHip: BodyPoint = point(0.4f, 0.8f),
        rightHip: BodyPoint = point(0.6f, 0.8f),
    ): List<BodyPoint> {
        val points = MutableList(25) { point(0.5f, 0.9f) }
        points[0] = nose
        points[2] = leftEye
        points[5] = rightEye
        points[7] = leftEar
        points[8] = rightEar
        points[11] = leftShoulder
        points[12] = rightShoulder
        points[23] = leftHip
        points[24] = rightHip
        return points
    }

    private fun point(x: Float, y: Float, v: Float = 0.9f) =
        BodyPoint(x, y, 0f, visibility = v, presence = v)

    @Test
    fun acceptsHeadAboveShoulders() {
        val head = BodyPoseHead.validate(pose(), 720, 1280)
        assertNotNull(head)
        head!!
        assertEquals(0.5f * 720f, head.centerX, 1f)
        assertEquals(0.258f * 1280f, head.centerY, 2f)
    }

    @Test
    fun rejectsHeadLandmarksAtHipLevel() {
        val bad = pose(
            nose = point(0.5f, 0.85f),
            leftEye = point(0.46f, 0.85f),
            rightEye = point(0.54f, 0.85f),
            leftEar = point(0.42f, 0.86f),
            rightEar = point(0.58f, 0.86f),
        )
        assertNull(BodyPoseHead.validate(bad, 720, 1280))
    }

    @Test
    fun rejectsLowConfidenceHead() {
        val low = pose(
            nose = point(0.5f, 0.25f, 0.2f),
            leftEye = point(0.46f, 0.25f, 0.2f),
            rightEye = point(0.54f, 0.25f, 0.2f),
            leftEar = point(0.42f, 0.27f, 0.2f),
            rightEar = point(0.58f, 0.27f, 0.2f),
        )
        assertNull(BodyPoseHead.validate(low, 720, 1280))
    }

    @Test
    fun lowConfidenceHeadPointDoesNotExpandPreviewSquare() {
        val points = pose(leftEar = point(0f, 0.95f, 0.1f))
        val encoded = ByteArray(points.size * 2)
        for (i in points.indices) {
            encoded[i * 2] = (points[i].x * 255f).toInt().toByte()
            encoded[i * 2 + 1] = (points[i].y * 255f).toInt().toByte()
        }
        BodyPoseHead.sanitizePreviewHead(points, encoded, 100, 100)
        // 7 = left ear (bad point), 0 = confident nose remains unchanged.
        assertEquals(133.toByte(), encoded[7 * 2])
        assertEquals(65.toByte(), encoded[7 * 2 + 1])
        assertEquals((0.5f * 255f).toInt().toByte(), encoded[0])
    }

    @Test
    fun rejectsHeadFarToTheSideOfShoulders() {
        val far = pose(
            nose = point(0.05f, 0.25f),
            leftEye = point(0.01f, 0.25f),
            rightEye = point(0.09f, 0.25f),
            leftEar = point(0.0f, 0.27f),
            rightEar = point(0.1f, 0.27f),
        )
        assertNull(BodyPoseHead.validate(far, 720, 1280))
    }
}
