package com.wallportal.facetracker

import android.app.Activity
import android.content.Context
import android.os.Bundle
import android.util.Log
import android.widget.TextView
import java.io.File

/** ADB-only benchmark entry point; no camera, network or live pose publication. */
class ReplayActivity : Activity() {
    private var tracker: FaceTracker? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val status = TextView(this).apply { text = "Tracking replay (camera off)" }
        setContentView(status)
        try {
            val name = intent.getStringExtra("session") ?: error("Missing session name")
            require(name.matches(Regex("capture-[0-9]+"))) { "Invalid session name" }
            val parent = File(filesDir, "tracking-tests").canonicalFile
            val directory = File(parent, name).canonicalFile
            require(directory.parentFile == parent && directory.isDirectory) { "Recording not found" }
            val mode = FaceInputMode.valueOf(intent.getStringExtra("mode") ?: "VIDEO")
            val prefs = getSharedPreferences("calibration", Context.MODE_PRIVATE)
            val config = MainActivity.readCalibration(prefs)
            val calibrated = prefs.getBoolean("calibrated", false)
            val gate = PoseGate()
            val trace = File(directory, "replay-${mode.name.lowercase()}.tsv")
            val partial = File(directory, "${trace.name}.partial")
            val writer = partial.bufferedWriter()
            writer.appendLine(TrackingTrace.HEADER)
            var count = 0
            tracker = FaceTracker(this, object : FaceTracker.Callback {
                override fun onObservation(observation: FaceObservation) {
                    val pose = try {
                        CoordinateCalibration.measureFace(observation, config)
                    } catch (_: IllegalArgumentException) {
                        null
                    }
                    val decision = gate.evaluate(pose?.takeIf(CoordinateCalibration::inWallBounds), observation.timestampMs)
                    writer.appendLine(TrackingTrace.row(observation, pose, decision.accepted, decision.rejectedJump, calibrated))
                    count++
                }

                override fun onError(message: String) {
                    Log.w("WallPortalReplay", message)
                }
            }, mode).also { replay ->
                replay.replay(directory) { failure ->
                    val message = try {
                        writer.close()
                        if (failure != null) throw failure
                        check(partial.renameTo(trace)) { "Failed to save replay results" }
                        "Replay $mode completed: $count frames, ${trace.name}"
                    } catch (e: Throwable) {
                        "Replay $mode failed: ${e.message}"
                    }
                    Log.i("WallPortalReplay", message)
                    runOnUiThread {
                        if (!isDestroyed) {
                            status.text = message
                            finish()
                        }
                    }
                }
            }
        } catch (e: Exception) {
            Log.e("WallPortalReplay", "Cannot start replay", e)
            finish()
        }
    }

    override fun onDestroy() {
        tracker?.release()
        super.onDestroy()
    }
}
