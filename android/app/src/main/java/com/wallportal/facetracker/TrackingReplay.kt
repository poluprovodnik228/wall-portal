package com.wallportal.facetracker

import java.io.File

object TrackingReplay {
    data class Frame(val timestampUs: Long, val file: File, val width: Int, val height: Int)

    fun readFrames(directory: File): List<Frame> = File(directory, "frames.tsv").bufferedReader().useLines { lines ->
        val rows = lines.iterator()
        require(rows.hasNext() && rows.next() == TrackingRecording.FRAME_HEADER) { "Invalid frames.tsv header" }
        val result = ArrayList<Frame>()
        var previousUs = 0L
        while (rows.hasNext()) {
            val row = rows.next().split('\t')
            require(row.size == 14 && result.size < 1800) { "Invalid or oversized frame manifest" }
            val ts = row[0].toLong()
            val width = row[2].toInt()
            val height = row[3].toInt()
            require(ts > previousUs && width in 16..4096 && height in 16..4096) { "Invalid frame timestamp or size" }
            require(row[1] == "$ts.jpg") { "Invalid frame filename" }
            val file = File(directory, row[1])
            require(file.isFile && file.canonicalFile.parentFile == directory.canonicalFile) { "Missing or invalid frame file" }
            result.add(Frame(ts, file, width, height))
            previousUs = ts
        }
        require(result.isNotEmpty()) { "Empty recording" }
        result
    }
}
