package com.wallportal.facetracker

/** Tab-separated, capture-clock trace shared by live capture and deterministic replay. */
object TrackingTrace {
    const val HEADER = "capture_us\tface_measurement_us\tbody_measurement_us\tfresh_face\theld_face" +
        "\tbody\tbody_measured\thead_valid\tcandidate_xyz\taccepted_xyz\tjump_rejected\tcalibrated" +
        "\tinference_ms\twidth\theight\tface_roi\tdetector\tface_xy\tbody_xy\tmatrix"

    fun row(o: FaceObservation, candidate: Vec3?, accepted: Vec3?, jump: Boolean, calibrated: Boolean): String {
        fun xyz(v: Vec3?) = v?.let { "${it.x},${it.y},${it.z}" }.orEmpty()
        val encoded = o.bodyLandmarks?.joinToString(",") { (it.toInt() and 255).toString() }.orEmpty()
        return listOf(
            o.captureTimestampUs, o.measurementTimestampUs, o.bodyMeasurementTimestampUs,
            o.faceFound, o.heldFace, o.bodyFound, o.bodyMeasured, o.bodyHeadValid,
            xyz(candidate), xyz(accepted), jump, calibrated, o.inferenceMs, o.frameWidth, o.frameHeight,
            o.faceRoi?.let { "${it.x0},${it.y0},${it.side}" }.orEmpty(),
            o.detectorSummary.replace('\t', ' ').replace('\n', ' '),
            o.faceLandmarksFull?.joinToString(",").orEmpty(), encoded,
            o.matrix?.joinToString(",").orEmpty(),
        ).joinToString("\t")
    }
}
