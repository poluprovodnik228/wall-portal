package com.wallportal.facetracker

import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class TrackingReplayTest {
    @get:Rule val folder = TemporaryFolder()

    @Test
    fun preservesGapsInCaptureTimeline() {
        val root = folder.root
        for (ts in listOf(100_000L, 200_000L, 233_333L)) File(root, "$ts.jpg").createNewFile()
        File(root, "frames.tsv").writeText(TrackingRecording.FRAME_HEADER + "\n" +
            listOf(100_000, 200_000, 233_333).joinToString("\n") { "$it\t$it.jpg\t720\t1280\t8333333\t6000\t-1\t-1\t0\tAUTO\t0\t0\t4096\t3072" })
        assertEquals(listOf(100_000L, 200_000L, 233_333L), TrackingReplay.readFrames(root).map { it.timestampUs })
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsEscapingCapturePath() {
        File(folder.root, "frames.tsv").writeText(TrackingRecording.FRAME_HEADER + "\n100000\t../100000.jpg\t720\t1280\t1\t1\t-1\t-1\t0\tAUTO\t0\t0\t4096\t3072")
        TrackingReplay.readFrames(folder.root)
    }
}
