package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Test

class TrackingTraceTest {
    @Test
    fun heldMeasurementKeepsItsOwnTimeAndIsNotFresh() {
        val o = FaceObservation(false, null, null, 200_000, 200, 8f, 20f, 30f, 1f,
            heldFace = true, measurementTimestampUs = 100_000, detectorSummary = "a\tb")
        val row = TrackingTrace.HEADER.split('\t').zip(TrackingTrace.row(o, null, null, false, false).split('\t')).toMap()
        assertEquals("200000", row["capture_us"])
        assertEquals("100000", row["face_measurement_us"])
        assertEquals("false", row["fresh_face"])
        assertEquals("true", row["held_face"])
        assertEquals("a b", row["detector"])
        assertEquals("", row["accepted_xyz"])
    }
}
