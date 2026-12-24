package com.wallportal.facetracker

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.SharedPreferences
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.text.InputType
import android.view.Gravity
import android.view.WindowManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.roundToInt

class MainActivity : Activity() {
    private lateinit var prefs: SharedPreferences
    private lateinit var statusView: TextView
    private lateinit var startButton: Button
    private lateinit var cameraButton: Button
    private lateinit var exposureButton: Button
    @Volatile private var preferredProfile = CaptureProfile.AUTO

    private lateinit var camXField: EditText
    private lateinit var camYField: EditText
    private lateinit var camZField: EditText
    private lateinit var offsetXField: EditText
    private lateinit var offsetYField: EditText
    private lateinit var offsetZField: EditText
    private lateinit var scaleField: EditText
    private lateinit var invertXBox: CheckBox
    private lateinit var invertYBox: CheckBox
    private lateinit var invertZBox: CheckBox
    private lateinit var stableFocusBox: CheckBox
    private lateinit var highResolutionBox: CheckBox
    @Volatile private var preferredStableFocus = false
    @Volatile private var preferredHighResolution = true

    private val tcp = PoseTcpClient()
    private var camera: CameraController? = null
    private var engine: TrackingEngine? = null
    private val trackerRunning = AtomicBoolean(false)
    private val sequence = AtomicInteger(0)
    private val debugSequence = AtomicInteger(0)
    private val previewSequence = AtomicInteger(0)
    @Volatile private var lastDebugSentUs = 0L
    private var lastFaceLogMs = 0L
    private var lastFaceLogFound = false
    private var lastPreviewNs = 0L
    private var resumeTrackingOnStart = false
    private data class PreviewFrame(val bitmap: Bitmap, val captureTsUs: Long)
    private val previewLatest = LatestValue<PreviewFrame>()
    private val previewRunning = AtomicBoolean(false)
    private var previewThread: Thread? = null
    @Volatile private var recording: TrackingRecording? = null
    private var recordButton: Button? = null

    @Volatile private var calibration = CalibrationConfig()
    @Volatile private var calibrated = false
    @Volatile private var latestPose = Vec3(0f, 0f, 2f)
    private var lastAcceptedFacePose: Vec3? = null
    private val poseGate = PoseGate()
    private val eyeSmoother = PoseSmoother()
    private var poseRejectedJump = 0
    private var poseRejectedRange = 0
    private var poseMatrixMissing = 0
    private var poseMatrixInvalid = 0
    @Volatile private var uiFaceFound = false
    @Volatile private var uiInferenceMs = 0f
    @Volatile private var uiInferenceFps = 0f
    @Volatile private var uiCaptureToSendMs = -1f
    @Volatile private var uiLastX = 0f
    @Volatile private var uiLastY = 0f
    @Volatile private var uiLastZ = 2f
    @Volatile private var uiLastSequence = 0
    @Volatile private var latestCameraStatus = "камера не запущена"
    @Volatile private var latestError: String? = null

    private val uiHandler = Handler(Looper.getMainLooper())
    private val uiTick = object : Runnable {
        override fun run() {
            updateStatus()
            uiHandler.postDelayed(this, 250L)
        }
    }

    private val faceCallback = object : TrackingEngine.Callback {
        override fun onObservation(observation: FaceObservation) {
            if (!trackerRunning.get()) return
            if (observation.faceFound) {
                camera?.updateFaceMotion(
                    observation.faceSpeedPxPerSec, observation.faceSizePx, observation.captureTimestampUs,
                )
            }
            val cfg = calibration
            val isCalibrated = calibrated
            val hasLandmarks = observation.faceFound &&
                observation.landmarks != null &&
                observation.landmarks!!.isNotEmpty()
            val hasBody = !hasLandmarks &&
                observation.bodyFound &&
                observation.bodyLandmarks != null &&
                observation.bodyLandmarks!!.isNotEmpty()
            val hasHeldFace = !hasLandmarks &&
                observation.heldFace &&
                observation.landmarks != null &&
                observation.landmarks!!.isNotEmpty()
            val hasMatrix = observation.matrix != null
            var convertStartNs = 0L
            val pose = if (hasLandmarks && hasMatrix) {
                convertStartNs = SystemClock.elapsedRealtimeNanos()
                try {
                    val intrinsics = camera?.currentIntrinsics()
                    CoordinateCalibration.measureFacePnp(observation, cfg, intrinsics)
                        ?: CoordinateCalibration.measureFace(observation, cfg)
                } catch (_: Throwable) {
                    poseMatrixInvalid += 1
                    null
                }
            } else {
                if (hasLandmarks && !hasMatrix) poseMatrixMissing += 1
                null
            }
            val poseConvertMs = if (convertStartNs != 0L) {
                (SystemClock.elapsedRealtimeNanos() - convertStartNs) / 1_000_000f
            } else {
                0f
            }
            val poseNowMs = observation.timestampMs
            val rangeCandidate = pose?.takeIf(CoordinateCalibration::inWallBounds)
            if (pose != null && rangeCandidate == null) poseRejectedRange += 1
            val candidatePose = rangeCandidate?.let { eyeSmoother.update(it, poseNowMs) }
            val gateDecision = poseGate.evaluate(candidatePose, poseNowMs)
            val validPose = gateDecision.accepted
            if (gateDecision.rejectedJump) poseRejectedJump += 1
            val geometryValid = validPose != null
            recording?.observe(observation, candidatePose, validPose, gateDecision.rejectedJump, isCalibrated)
            if (validPose != null) {
                latestPose = validPose
                lastAcceptedFacePose = validPose
            }
            val outPose = validPose ?: latestPose
            val flags = (if (geometryValid) PosePacket.FLAG_FACE_VALID else 0) or
                (if (isCalibrated) PosePacket.FLAG_CALIBRATED else 0) or
                (if (hasLandmarks) PosePacket.FLAG_FACE_MEASURED else 0) or
                (if (hasBody) PosePacket.FLAG_BODY_VALID else 0) or
                (if (hasBody && observation.bodyHeadValid) PosePacket.FLAG_BODY_HEAD_VALID else 0) or
                (
                    if (!geometryValid && hasBody && lastAcceptedFacePose != null) {
                        PosePacket.FLAG_POSITION_HELD
                    } else {
                        0
                    }
                    )
            var faceEyeNormX = 0f
            var faceEyeNormY = 0f
            if (hasLandmarks) {
                val lm = observation.landmarks
                if (lm != null && lm.size >= 2 * 363) {
                    var ex = 0f
                    var ey = 0f
                    for (idx in intArrayOf(33, 133, 362, 263)) {
                        ex += (lm[idx * 2].toInt() and 0xff) / 255f
                        ey += (lm[idx * 2 + 1].toInt() and 0xff) / 255f
                    }
                    faceEyeNormX = ex / 4f
                    faceEyeNormY = ey / 4f
                }
            }
            val packetYaw = when {
                hasLandmarks -> faceEyeNormX
                hasBody && observation.bodyHeadValid -> observation.bodyHeadNormX
                else -> 0f
            }
            val packetPitch = when {
                hasLandmarks -> faceEyeNormY
                hasBody && observation.bodyHeadValid -> observation.bodyHeadNormY
                else -> 0f
            }
            val packetRoll = if (hasBody && observation.bodyHeadValid) {
                observation.bodyHeadConfidence
            } else {
                0f
            }
            val nowUs = SystemClock.elapsedRealtimeNanos() / 1000L
            val seq = sequence.incrementAndGet()
            // Keep the capture timestamp tied to the measurement that produced
            // this position. A held body/fallback frame must not look like a
            // new face pose captured at this frame's time.
            val packetCaptureTsUs = when {
                geometryValid -> observation.captureTimestampUs
                hasBody -> observation.bodyMeasurementTimestampUs
                hasHeldFace -> observation.measurementTimestampUs
                else -> observation.captureTimestampUs
            }
            val packet = PosePacket(
                sequence = seq,
                captureTsUs = packetCaptureTsUs,
                sendTsUs = nowUs,
                flags = flags,
                x = outPose.x,
                y = outPose.y,
                z = outPose.z,
                yaw = packetYaw,
                pitch = packetPitch,
                roll = packetRoll,
                inferenceUs = (observation.inferenceMs * 1000f).roundToInt().coerceAtLeast(0),
                cameraFpsX10 = (observation.cameraFps * 10f).roundToInt().coerceIn(0, 65535),
                inferenceFpsX10 = (observation.inferenceFps * 10f).roundToInt().coerceIn(0, 65535),
            )
            tcp.sendLatest(packet)
            if (nowUs - lastDebugSentUs >= 80_000L) {
                lastDebugSentUs = nowUs
                // Face mesh has priority; when the face is missing the body
                // skeleton is sent so the laptop can show a fallback and keep
                // the eye position briefly predicted.
                val debugFlags = when {
                    hasLandmarks -> PosePacket.DEBUG_FLAG_FACE
                    hasBody -> {
                        var f = PosePacket.DEBUG_FLAG_BODY
                        if (observation.bodyHeadValid) f = f or PosePacket.DEBUG_FLAG_BODY_HEAD_VALID
                        if (!observation.bodyMeasured) f = f or PosePacket.DEBUG_FLAG_HELD
                        f
                    }
                    hasHeldFace -> PosePacket.DEBUG_FLAG_FACE or PosePacket.DEBUG_FLAG_HELD
                    else -> 0
                }
                val debugPoints = when {
                    hasLandmarks -> observation.landmarks
                    hasBody -> observation.bodyLandmarks
                    hasHeldFace -> observation.landmarks
                    else -> null
                }
                val debugTsUs = when {
                    hasLandmarks || hasHeldFace -> observation.measurementTimestampUs
                    hasBody -> observation.bodyMeasurementTimestampUs
                    else -> observation.captureTimestampUs
                }
                tcp.sendDebug(
                    PosePacket.encodeDebug(
                        debugSequence.incrementAndGet(),
                        debugTsUs,
                        debugFlags,
                        debugPoints,
                    ),
                )
            }

            uiFaceFound = hasLandmarks
            uiInferenceMs = observation.inferenceMs
            uiInferenceFps = observation.inferenceFps
            uiCaptureToSendMs = if (observation.captureTimestampUs in 1..nowUs) {
                (nowUs - observation.captureTimestampUs) / 1000f
            } else {
                -1f
            }
            uiLastX = outPose.x
            uiLastY = outPose.y
            uiLastZ = outPose.z
            uiLastSequence = seq
            val nowMs = SystemClock.elapsedRealtime()
            if (nowMs - lastFaceLogMs >= 1000L || hasLandmarks != lastFaceLogFound) {
                lastFaceLogMs = nowMs
                lastFaceLogFound = hasLandmarks
                android.util.Log.i(
                    "WallPortalFace",
                    "face found=$hasLandmarks landmarks=${(observation.landmarks?.size ?: 0) / 2} " +
                        "held=$hasHeldFace " +
                        "body=$hasBody bodyMeasured=${observation.bodyMeasured} " +
                        "bodyHeadValid=${observation.bodyHeadValid} " +
                        "bodyPoints=${(observation.bodyLandmarks?.size ?: 0) / 2} " +
                        "matrix=$hasMatrix poseValid=$geometryValid calibrated=$isCalibrated " +
                        "poseConvert=${"%.2f".format(poseConvertMs)}ms " +
                        "poseReject=[jump=$poseRejectedJump range=$poseRejectedRange " +
                        "noMatrix=$poseMatrixMissing badMatrix=$poseMatrixInvalid] " +
                        "inference=${"%.1f".format(observation.inferenceMs)}ms " +
                        "inferenceFps=${"%.1f".format(observation.inferenceFps)} " +
                        "cameraFps=${"%.1f".format(observation.cameraFps)}",
                )
                poseRejectedJump = 0
                poseRejectedRange = 0
                poseMatrixMissing = 0
                poseMatrixInvalid = 0
            }
        }

        override fun onError(message: String) {
            latestError = message
            runOnUiThread { updateStatus() }
        }
    }

    private val cameraListener = object : CameraController.Listener {
        override fun onCameraFrame(frame: CameraFrame) {
            if (!trackerRunning.get()) return
            engine?.onCameraFrame(frame)
            recording?.let { rec ->
                val scale = minOf(1f, 960f / maxOf(frame.uprightWidth, frame.uprightHeight).toFloat())
                val rw = (frame.uprightWidth * scale).roundToInt().coerceAtLeast(16)
                val rh = (frame.uprightHeight * scale).roundToInt().coerceAtLeast(16)
                val bitmap = try {
                    frame.extractor.extract(0f, 0f, 1f, 1f, rw, rh)
                } catch (_: Throwable) {
                    null
                }
                if (bitmap != null) {
                    try {
                        rec.offer(bitmap, frame.timestampUs, frame.metadata, preferredProfile)
                    } finally {
                        bitmap.recycle()
                    }
                }
            }
            // Low-rate preview for the laptop; also measures luma for exposure feedback.
            val nowNs = SystemClock.elapsedRealtimeNanos()
            if (nowNs - lastPreviewNs >= 120_000_000L) {
                lastPreviewNs = nowNs
                try {
                    val scale = minOf(1f, 480f / maxOf(frame.uprightWidth, frame.uprightHeight).toFloat())
                    val pw = (frame.uprightWidth * scale).roundToInt().coerceAtLeast(16)
                    val ph = (frame.uprightHeight * scale).roundToInt().coerceAtLeast(16)
                    val preview = frame.extractor.extract(0f, 0f, 1f, 1f, pw, ph, computeLuma = true)
                    if (preview != null) {
                        val old = previewLatest.swap(PreviewFrame(preview, frame.timestampUs))
                        if (old != null && !old.bitmap.isRecycled) old.bitmap.recycle()
                    }
                } catch (_: Throwable) {
                }
            }
        }

        override fun onCameraStatus(text: String) {
            latestCameraStatus = text
            runOnUiThread { updateStatus() }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        window.statusBarColor = Color.BLACK
        prefs = getSharedPreferences("calibration", Context.MODE_PRIVATE)
        loadCalibration()
        buildUi()
        camera = CameraController(this, cameraListener)
        camera?.setProfile(preferredProfile)
        camera?.setStableFocus(preferredStableFocus)
        camera?.setHighResolution(preferredHighResolution)
        startPreviewThread()
        uiHandler.post(uiTick)
    }

    private fun startPreviewThread() {
        if (!previewRunning.compareAndSet(false, true)) return
        previewThread = Thread({
            while (previewRunning.get()) {
                val frame = try {
                    previewLatest.take(100)
                } catch (_: InterruptedException) {
                    null
                } ?: continue
                try {
                    val out = ByteArrayOutputStream()
                    val w = frame.bitmap.width
                    val h = frame.bitmap.height
                    val ok = frame.bitmap.compress(Bitmap.CompressFormat.JPEG, 55, out)
                    if (!frame.bitmap.isRecycled) frame.bitmap.recycle()
                    if (ok) {
                        val jpeg = out.toByteArray()
                        tcp.sendPreview(
                            PosePacket.encodePreview(
                                previewSequence.incrementAndGet(),
                                frame.captureTsUs,
                                w,
                                h,
                                jpeg,
                            ),
                        )
                    }
                } catch (_: Throwable) {
                    if (!frame.bitmap.isRecycled) frame.bitmap.recycle()
                }
            }
        }, "preview-jpeg").also {
            it.isDaemon = true
            it.start()
        }
    }

    private fun stopPreviewThread() {
        previewRunning.set(false)
        previewThread?.interrupt()
        previewThread = null
    }

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(28, 28, 28, 28)
            setBackgroundColor(Color.BLACK)
        }

        root.addView(TextView(this).apply {
            text = "Wall Portal · Face Tracker"
            textSize = 18f
            setTextColor(Color.rgb(210, 220, 210))
            typeface = Typeface.DEFAULT_BOLD
        })
        root.addView(TextView(this).apply {
            text = "OnePlus 12 / Camera2 + MediaPipe Face Landmarker · USB ADB"
            textSize = 10f
            setTextColor(Color.rgb(120, 130, 120))
            setPadding(0, 4, 0, 10)
        })

        val buttons = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        startButton = Button(this).apply {
            text = "Старт"
            setOnClickListener { if (trackerRunning.get()) stopAll() else startAll() }
        }
        cameraButton = Button(this).apply {
            text = "Камера: основная"
            setOnClickListener { toggleLens() }
        }
        exposureButton = Button(this).apply {
            text = "Выд.: ${preferredProfile.label}"
            setOnClickListener { cycleExposureProfile() }
        }
        buttons.addView(startButton, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        buttons.addView(cameraButton, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        buttons.addView(exposureButton, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        root.addView(buttons)

        if (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0) {
            recordButton = Button(this).apply {
                text = "Запись теста (25 с)"
                setOnClickListener { startRecording() }
            }.also { root.addView(it) }
        }

        root.addView(sectionLabel("Калибровка (метры, центр портала = 0,0,0; Z — к зрителю)"))
        camXField = numberField()
        camYField = numberField()
        camZField = numberField()
        root.addView(fieldRow("Камера X / Y / Z", listOf(camXField, camYField, camZField)))
        offsetXField = numberField()
        offsetYField = numberField()
        offsetZField = numberField()
        root.addView(fieldRow("Смещение X / Y / Z", listOf(offsetXField, offsetYField, offsetZField)))
        scaleField = numberField()
        root.addView(fieldRow("Масштаб", listOf(scaleField)))

        val invertRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        invertXBox = CheckBox(this).apply { text = "Инверт X"; setTextColor(Color.rgb(170, 180, 170)) }
        invertYBox = CheckBox(this).apply { text = "Инверт Y"; setTextColor(Color.rgb(170, 180, 170)) }
        invertZBox = CheckBox(this).apply { text = "Инверт Z"; setTextColor(Color.rgb(170, 180, 170)) }
        invertRow.addView(invertXBox)
        invertRow.addView(invertYBox)
        invertRow.addView(invertZBox)
        root.addView(invertRow)

        stableFocusBox = CheckBox(this).apply {
            text = "Стабильный фокус (~2 м)"
            setTextColor(Color.rgb(170, 180, 170))
            setOnCheckedChangeListener { _, checked ->
                preferredStableFocus = checked
                prefs.edit().putBoolean("stableFocus", checked).apply()
                camera?.setStableFocus(checked)
            }
        }
        root.addView(stableFocusBox)

        highResolutionBox = CheckBox(this).apply {
            text = "Высокое разрешение (1440p, ~2 м)"
            setTextColor(Color.rgb(170, 180, 170))
            setOnCheckedChangeListener { _, checked ->
                preferredHighResolution = checked
                prefs.edit().putBoolean("highResolution", checked).apply()
                camera?.setHighResolution(checked)
            }
        }
        root.addView(highResolutionBox)

        root.addView(Button(this).apply {
            text = "Сохранить калибровку"
            setOnClickListener { saveCalibrationFromFields() }
        })

        root.addView(TextView(this).apply {
            text = "Подключение: adb reverse tcp:3445 tcp:3445 · затем «Лицо (USB)» в Wall Portal"
            textSize = 10f
            setTextColor(Color.rgb(130, 140, 130))
            setPadding(0, 6, 0, 8)
        })

        statusView = TextView(this).apply {
            typeface = Typeface.MONOSPACE
            textSize = 11.5f
            setTextColor(Color.rgb(170, 185, 170))
            setLineSpacing(0f, 1.12f)
            setTextIsSelectable(true)
        }
        root.addView(statusView)

        fillFields()
        setContentView(root)
    }

    private fun sectionLabel(text: String): TextView = TextView(this).apply {
        this.text = text
        textSize = 10.5f
        setTextColor(Color.rgb(130, 140, 130))
        setPadding(0, 10, 0, 4)
    }

    private fun numberField(): EditText = EditText(this).apply {
        inputType = InputType.TYPE_CLASS_NUMBER or
            InputType.TYPE_NUMBER_FLAG_DECIMAL or
            InputType.TYPE_NUMBER_FLAG_SIGNED
        textSize = 12f
        setTextColor(Color.rgb(210, 220, 210))
        setHintTextColor(Color.rgb(100, 110, 100))
        setSingleLine(true)
        setPadding(8, 6, 8, 6)
    }

    private fun fieldRow(label: String, fields: List<EditText>): LinearLayout {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 2, 0, 2)
        }
        row.addView(TextView(this).apply {
            text = label
            textSize = 10.5f
            setTextColor(Color.rgb(150, 160, 150))
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.25f))
        fields.forEach { field ->
            row.addView(field, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = 4
            })
        }
        return row
    }

    private fun loadCalibration() {
        calibration = readCalibration(prefs)
        calibrated = prefs.getBoolean("calibrated", false)
        preferredProfile = CaptureProfile.fromName(prefs.getString("captureProfile", null))
        preferredStableFocus = prefs.getBoolean("stableFocus", false)
        preferredHighResolution = prefs.getBoolean("highResolution", true)
    }

    private fun fillFields() {
        val cfg = calibration
        camXField.setText(formatNumber(cfg.cameraX))
        camYField.setText(formatNumber(cfg.cameraY))
        camZField.setText(formatNumber(cfg.cameraZ))
        offsetXField.setText(formatNumber(cfg.offsetX))
        offsetYField.setText(formatNumber(cfg.offsetY))
        offsetZField.setText(formatNumber(cfg.offsetZ))
        scaleField.setText(formatNumber(cfg.scale))
        invertXBox.isChecked = cfg.invertX
        invertYBox.isChecked = cfg.invertY
        invertZBox.isChecked = cfg.invertZ
        stableFocusBox.isChecked = preferredStableFocus
        highResolutionBox.isChecked = preferredHighResolution
    }

    private fun formatNumber(v: Float): String = String.format(Locale.US, "%.4f", v).trimEnd('0').trimEnd('.')

    private fun parseField(field: EditText, name: String): Float {
        val raw = field.text.toString().trim().replace(',', '.')
        val value = raw.toFloatOrNull()
            ?: throw IllegalArgumentException("«$name»: введите число")
        if (!value.isFinite()) throw IllegalArgumentException("«$name»: не число")
        return value
    }

    private fun saveCalibrationFromFields() {
        try {
            val cfg = CalibrationConfig(
                cameraX = parseField(camXField, "Камера X"),
                cameraY = parseField(camYField, "Камера Y"),
                cameraZ = parseField(camZField, "Камера Z"),
                offsetX = parseField(offsetXField, "Смещение X"),
                offsetY = parseField(offsetYField, "Смещение Y"),
                offsetZ = parseField(offsetZField, "Смещение Z"),
                scale = parseField(scaleField, "Масштаб"),
                invertX = invertXBox.isChecked,
                invertY = invertYBox.isChecked,
                invertZ = invertZBox.isChecked,
            )
            require(cfg.cameraZ in 0f..10f) { "Камера Z должна быть от 0 до 10 м" }
            require(cfg.cameraX in -10f..10f && cfg.cameraY in -10f..10f) { "Камера X/Y вне диапазона ±10 м" }
            require(cfg.offsetX in -5f..5f && cfg.offsetY in -5f..5f && cfg.offsetZ in -5f..5f) {
                "Смещения вне диапазона ±5 м"
            }
            require(cfg.scale in 0.001f..1f) { "Масштаб должен быть 0.001…1.0" }
            require(CoordinateCalibration.isFinite(cfg)) { "Некорректные параметры калибровки" }
            prefs.edit()
                .putFloat("cameraX", cfg.cameraX)
                .putFloat("cameraY", cfg.cameraY)
                .putFloat("cameraZ", cfg.cameraZ)
                .putFloat("offsetX", cfg.offsetX)
                .putFloat("offsetY", cfg.offsetY)
                .putFloat("offsetZ", cfg.offsetZ)
                .putFloat("scale", cfg.scale)
                .putBoolean("invertX", cfg.invertX)
                .putBoolean("invertY", cfg.invertY)
                .putBoolean("invertZ", cfg.invertZ)
                .putBoolean("calibrated", true)
                .apply()
            calibration = cfg
            calibrated = true
            latestError = null
            Toast.makeText(this, "Калибровка сохранена", Toast.LENGTH_SHORT).show()
            updateStatus()
        } catch (e: IllegalArgumentException) {
            latestError = e.message ?: "Ошибка калибровки"
            Toast.makeText(this, latestError, Toast.LENGTH_LONG).show()
            updateStatus()
        }
    }

    private fun startAll() {
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), REQUEST_CAMERA)
            return
        }
        if (!trackerRunning.compareAndSet(false, true)) return
        latestError = null
        eyeSmoother.reset()
        poseGate.reset()
        val tracker = engine ?: TrackingEngine(this, faceCallback).also { engine = it }
        tracker.start()
        tcp.start()
        camera?.setProfile(preferredProfile)
        camera?.setStableFocus(preferredStableFocus)
        camera?.setHighResolution(preferredHighResolution)
        camera?.start(camera?.activeLens() ?: CameraController.Lens.MAIN)
        startButton.text = "Стоп"
        updateStatus()
    }

    private fun stopAll() {
        recording?.stop()
        if (!trackerRunning.getAndSet(false)) return
        eyeSmoother.reset()
        poseGate.reset()
        camera?.stop()
        engine?.stop()
        tcp.stop()
        startButton.text = "Старт"
        latestCameraStatus = "камера остановлена"
        updateStatus()
    }

    private fun toggleLens() {
        val cam = camera ?: return
        val next = if (cam.activeLens() == CameraController.Lens.MAIN) {
            CameraController.Lens.FRONT
        } else {
            CameraController.Lens.MAIN
        }
        cameraButton.text = if (next == CameraController.Lens.MAIN) "Камера: основная" else "Камера: фронтальная"
        eyeSmoother.reset()
        poseGate.reset()
        if (trackerRunning.get()) {
            cam.start(next)
        } else {
            cam.selectLens(next)
        }
    }

    private fun cycleExposureProfile() {
        val next = (camera?.captureProfile() ?: preferredProfile).next()
        preferredProfile = next
        prefs.edit().putString("captureProfile", next.name).apply()
        camera?.setProfile(next)
        exposureButton.text = "Выд.: ${next.label}"
        updateStatus()
    }

    private fun startRecording() {
        if (recording != null || !trackerRunning.get()) return
        try {
            recording = TrackingRecording(File(filesDir, "tracking-tests")) { _, status ->
                recording = null
                runOnUiThread {
                    if (!isDestroyed) {
                        recordButton?.text = "Запись теста (25 с)"
                        recordButton?.isEnabled = trackerRunning.get()
                        Toast.makeText(this, status, Toast.LENGTH_LONG).show()
                    }
                }
            }
            recordButton?.text = "Запись…"
            recordButton?.isEnabled = false
        } catch (e: Exception) {
            latestError = e.message
            updateStatus()
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CAMERA) {
            if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
                startAll()
            } else {
                latestError = "Нет разрешения на камеру"
                updateStatus()
            }
        }
    }

    private fun updateStatus() {
        val cam = camera
        val tcpStatus = tcp.status()
        val dropped = engine?.droppedFrames() ?: 0L
        val calibrationText = if (calibrated) "сохранена" else "не сохранена"
        if (::exposureButton.isInitialized && cam != null) {
            exposureButton.text = "Выд.: ${cam.captureProfile().label}"
        }
        recordButton?.isEnabled = trackerRunning.get() && recording == null
        val text = buildString {
            append("Камера: ").append(if (trackerRunning.get()) "работает" else "остановлена")
            append(" · выд. режим ").append(cam?.captureProfile()?.label ?: preferredProfile.label)
            if (cam != null && cam.captureProfile().usesManualControl && !cam.manualAeActive()) {
                append(" (авто)")
            }
            append(" · ").append(cam?.resolution() ?: "-")
            append(" · ").append(fpsText(cam?.cameraFps() ?: 0f)).append(" FPS")
            append(" · выд. ").append(msText(cam?.exposureMs() ?: -1f)).append(" мс")
            append(" · ISO ").append(cam?.isoValue() ?: 0)
            append(" · конвейер ").append(msText(cam?.captureToArrivalMs() ?: -1f)).append(" мс\n")
            append("Лицо: ").append(if (uiFaceFound) "найдено" else "не найдено")
            append(" · калибровка: ").append(calibrationText).append('\n')
            append("Детект: ").append(msText(uiInferenceMs))
            append(" мс · ").append(fpsText(uiInferenceFps)).append("/с")
            append(" · пропущено кадров ").append(dropped).append('\n')
            append("USB: ").append(if (tcpStatus.connected) "подключено" else "нет связи")
            append(" · отправлено ").append(tcpStatus.sent)
            append(" · перезаписано ").append(tcpStatus.overwritten)
            append(" · переподкл. ").append(tcpStatus.reconnects)
            append(" · RTT ").append(msText(tcpStatus.rttMs)).append(" мс\n")
            append("Поза: X ").append(metersText(uiLastX))
            append(" Y ").append(metersText(uiLastY))
            append(" Z ").append(metersText(uiLastZ))
            append(" · capture→send ").append(msText(uiCaptureToSendMs))
            append(" мс · seq ").append(uiLastSequence).append('\n')
            append("Состояние: ").append(latestCameraStatus).append('\n')
            latestError?.let { append("Ошибка: ").append(it).append('\n') }
        }
        if (statusView.text.toString() != text) statusView.text = text
    }

    private fun msText(v: Float): String =
        if (!v.isFinite() || v < 0f) "—" else String.format(Locale.US, "%.1f", v)

    private fun fpsText(v: Float): String =
        if (!v.isFinite() || v <= 0f) "—" else String.format(Locale.US, "%.1f", v)

    private fun metersText(v: Float): String =
        if (!v.isFinite()) "—" else String.format(Locale.US, "%.3f", v)

    override fun onPause() {
        super.onPause()
        // Camera2 reports ERROR_CAMERA_DISABLED when the activity is in the
        // background on this ROM. Release the camera cleanly and remember to
        // resume when the user returns, instead of leaving a dead stream.
        if (trackerRunning.get()) {
            resumeTrackingOnStart = true
            stopAll()
        }
    }

    override fun onResume() {
        super.onResume()
        if (resumeTrackingOnStart && !trackerRunning.get()) {
            resumeTrackingOnStart = false
            startAll()
        }
    }

    override fun onDestroy() {
        uiHandler.removeCallbacks(uiTick)
        resumeTrackingOnStart = false
        trackerRunning.set(false)
        recording?.stop()
        stopPreviewThread()
        previewLatest.take(0)?.let { if (!it.bitmap.isRecycled) it.bitmap.recycle() }
        camera?.release()
        engine?.release()
        tcp.stop()
        super.onDestroy()
    }

    companion object {
        private const val REQUEST_CAMERA = 1001

        internal fun readCalibration(prefs: SharedPreferences) = CalibrationConfig(
            cameraX = prefs.getFloat("cameraX", 0f),
            cameraY = prefs.getFloat("cameraY", 0f),
            cameraZ = prefs.getFloat("cameraZ", 2f),
            offsetX = prefs.getFloat("offsetX", 0f),
            offsetY = prefs.getFloat("offsetY", 0f),
            offsetZ = prefs.getFloat("offsetZ", 0f),
            scale = prefs.getFloat("scale", 0.01f),
            invertX = prefs.getBoolean("invertX", false),
            invertY = prefs.getBoolean("invertY", false),
            invertZ = prefs.getBoolean("invertZ", false),
        )
    }
}
