package com.wallportal.facetracker

import android.graphics.Bitmap
import android.graphics.SurfaceTexture
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.os.Handler
import android.util.Log
import android.view.Surface
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min

/**
 * Synchronous crop extraction from the current camera frame. Only valid on the
 * camera/GL thread inside [CameraController.Listener.onCameraFrame].
 */
interface FrameExtractor {
    fun extract(
        left: Float,
        top: Float,
        width: Float,
        height: Float,
        outW: Int,
        outH: Int,
        computeLuma: Boolean = false,
    ): Bitmap?
}

/**
 * Camera2 SurfaceTexture -> GLES reader that keeps the full-resolution frame on
 * the GPU and reads back only the small windows requested by the tracker
 * (256 px crops for the detector/landmarker, one downscaled frame for body
 * pose, preview and optional recording). This avoids per-frame full-frame
 * glReadPixels and Bitmap churn.
 */
class GlPreviewReader(
    private val width: Int,
    private val height: Int,
    rotationDegrees: Int,
    handler: Handler,
    private val listener: Listener,
) : FrameExtractor {
    interface Listener {
        /** Called on the GL thread after the external camera texture was updated. */
        fun onCameraFrame(timestampNs: Long)
    }

    private val rotation = ((rotationDegrees % 360) + 360) % 360
    val uprightWidth = if (rotation == 90 || rotation == 270) height else width
    val uprightHeight = if (rotation == 90 || rotation == 270) width else height

    private var eglDisplay: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var eglContext: EGLContext = EGL14.EGL_NO_CONTEXT
    private var eglSurface: EGLSurface = EGL14.EGL_NO_SURFACE
    private var oesTexture = 0
    private var rawFbo = 0
    private var rawTexture = 0
    private var scratchFbo = 0
    private var scratchTexture = 0
    private var scratchW = 0
    private var scratchH = 0
    private var rawProgram = 0
    private var extractProgram = 0
    private var aPos = -1
    private var aTex = -1
    private var uMatrix = -1
    private var uTexture = -1
    private var uGain = -1
    private var aExtractUv = -1
    private var uExtractTexture = -1
    private var uRotation = -1
    private var uCrop = -1
    private var surfaceTexture: SurfaceTexture? = null
    private var surface: Surface? = null
    private val released = AtomicBoolean(false)
    private var currentGain = 1.0f
    @Volatile private var lastLuma = 0f
    @Volatile private var lastRawLuma = 0f
    @Volatile private var lastExtractMs = 0f
    @Volatile private var lastReadMs = 0f
    @Volatile private var currentTimestampNs = 0L
    private var bytes: ByteBuffer? = null

    /** Called on the GL thread when a full-frame extraction measures luma. */
    var onLuma: ((timestampNs: Long, rawLuma: Float) -> Unit)? = null

    private val matrix = FloatArray(16)
    private val positions: FloatBuffer = ByteBuffer.allocateDirect(8 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
        .apply { put(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)); position(0) }
    private val texCoords: FloatBuffer = ByteBuffer.allocateDirect(8 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
        .apply { put(floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f)); position(0) }
    private val outCoords: FloatBuffer = ByteBuffer.allocateDirect(8 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
        .apply { put(floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f)); position(0) }

    val cameraSurface: Surface
        get() = surface ?: throw IllegalStateException("GL reader is closed")

    fun currentGain(): Float = currentGain
    fun lastLuma(): Float = lastLuma
    fun lastRawLuma(): Float = lastRawLuma
    fun lastExtractMs(): Float = lastExtractMs
    fun lastReadMs(): Float = lastReadMs

    init {
        try {
            initGl(handler)
        } catch (e: Throwable) {
            release()
            throw e
        }
    }

    private fun initGl(handler: Handler) {
        eglDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        if (eglDisplay == EGL14.EGL_NO_DISPLAY) throw IllegalStateException("no EGL display")
        val version = IntArray(2)
        if (!EGL14.eglInitialize(eglDisplay, version, 0, version, 1)) {
            throw IllegalStateException("eglInitialize failed")
        }
        val configAttribs = intArrayOf(
            EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_RED_SIZE, 8,
            EGL14.EGL_GREEN_SIZE, 8,
            EGL14.EGL_BLUE_SIZE, 8,
            EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_NONE,
        )
        val configs = arrayOfNulls<EGLConfig>(1)
        val numConfigs = IntArray(1)
        if (!EGL14.eglChooseConfig(eglDisplay, configAttribs, 0, configs, 0, 1, numConfigs, 0) ||
            numConfigs[0] < 1 || configs[0] == null
        ) {
            throw IllegalStateException("no EGL config")
        }
        val contextAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE)
        eglContext = EGL14.eglCreateContext(eglDisplay, configs[0], EGL14.EGL_NO_CONTEXT, contextAttribs, 0)
        if (eglContext == EGL14.EGL_NO_CONTEXT) throw IllegalStateException("eglCreateContext failed")
        val pbufferAttribs = intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE)
        eglSurface = EGL14.eglCreatePbufferSurface(eglDisplay, configs[0], pbufferAttribs, 0)
        if (eglSurface == EGL14.EGL_NO_SURFACE) throw IllegalStateException("eglCreatePbufferSurface failed")
        if (!EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)) {
            throw IllegalStateException("eglMakeCurrent failed")
        }

        rawProgram = buildProgram(RAW_VERTEX_SHADER, RAW_FRAGMENT_SHADER)
        aPos = GLES20.glGetAttribLocation(rawProgram, "aPos")
        aTex = GLES20.glGetAttribLocation(rawProgram, "aTex")
        uMatrix = GLES20.glGetUniformLocation(rawProgram, "uMatrix")
        uTexture = GLES20.glGetUniformLocation(rawProgram, "sTexture")
        uGain = GLES20.glGetUniformLocation(rawProgram, "uGain")
        if (aPos < 0 || aTex < 0 || uMatrix < 0 || uTexture < 0 || uGain < 0) {
            throw IllegalStateException("raw shader locations missing")
        }

        extractProgram = buildProgram(ROT_VERTEX_SHADER, EXTRACT_FRAGMENT_SHADER)
        aExtractUv = GLES20.glGetAttribLocation(extractProgram, "aUv")
        uExtractTexture = GLES20.glGetUniformLocation(extractProgram, "sTexture")
        uRotation = GLES20.glGetUniformLocation(extractProgram, "uRotation")
        uCrop = GLES20.glGetUniformLocation(extractProgram, "uCrop")
        if (aExtractUv < 0 || uExtractTexture < 0 || uRotation < 0 || uCrop < 0) {
            throw IllegalStateException("extract shader locations missing")
        }

        val textures = IntArray(1)
        GLES20.glGenTextures(1, textures, 0)
        oesTexture = textures[0]
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)

        rawTexture = createFboTexture(width, height)
        rawFbo = createFbo(rawTexture)
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)

        val st = SurfaceTexture(oesTexture)
        st.setDefaultBufferSize(width, height)
        st.setOnFrameAvailableListener({ onFrameAvailable() }, handler)
        surfaceTexture = st
        surface = Surface(st)
    }

    private fun createFboTexture(w: Int, h: Int): Int {
        val ids = IntArray(1)
        GLES20.glGenTextures(1, ids, 0)
        val tex = ids[0]
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex)
        GLES20.glTexImage2D(
            GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0,
            GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null,
        )
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        return tex
    }

    private fun createFbo(tex: Int): Int {
        val ids = IntArray(1)
        GLES20.glGenFramebuffers(1, ids, 0)
        val fbo = ids[0]
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
        GLES20.glFramebufferTexture2D(
            GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0,
            GLES20.GL_TEXTURE_2D, tex, 0,
        )
        val status = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER)
        if (status != GLES20.GL_FRAMEBUFFER_COMPLETE) {
            throw IllegalStateException("FBO incomplete: 0x${Integer.toHexString(status)}")
        }
        return fbo
    }

    private fun ensureScratch(w: Int, h: Int) {
        if (scratchTexture == 0) {
            scratchTexture = createFboTexture(w, h)
            scratchFbo = createFbo(scratchTexture)
            scratchW = w
            scratchH = h
            return
        }
        if (scratchW != w || scratchH != h) {
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, scratchTexture)
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0,
                GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null,
            )
            scratchW = w
            scratchH = h
        }
    }

    private fun buildProgram(vertex: String, fragment: String): Int {
        val vs = compileShader(GLES20.GL_VERTEX_SHADER, vertex)
        val fs = compileShader(GLES20.GL_FRAGMENT_SHADER, fragment)
        val p = GLES20.glCreateProgram()
        GLES20.glAttachShader(p, vs)
        GLES20.glAttachShader(p, fs)
        GLES20.glLinkProgram(p)
        val link = IntArray(1)
        GLES20.glGetProgramiv(p, GLES20.GL_LINK_STATUS, link, 0)
        GLES20.glDeleteShader(vs)
        GLES20.glDeleteShader(fs)
        if (link[0] == 0) {
            val log = GLES20.glGetProgramInfoLog(p)
            GLES20.glDeleteProgram(p)
            throw IllegalStateException("GL link failed: $log")
        }
        return p
    }

    private fun compileShader(type: Int, source: String): Int {
        val shader = GLES20.glCreateShader(type)
        GLES20.glShaderSource(shader, source)
        GLES20.glCompileShader(shader)
        val ok = IntArray(1)
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES20.glGetShaderInfoLog(shader)
            GLES20.glDeleteShader(shader)
            throw IllegalStateException("GL shader compile failed: $log")
        }
        return shader
    }

    private fun onFrameAvailable() {
        if (released.get()) return
        val st = surfaceTexture ?: return
        try {
            st.updateTexImage()
            st.getTransformMatrix(matrix)
            val timestampNs = st.timestamp

            // Pass 1: OES camera texture -> raw landscape texture (kept on GPU).
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, rawFbo)
            GLES20.glViewport(0, 0, width, height)
            GLES20.glClearColor(0f, 0f, 0f, 1f)
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
            GLES20.glUseProgram(rawProgram)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
            GLES20.glUniform1i(uTexture, 0)
            GLES20.glUniform1f(uGain, currentGain)
            GLES20.glUniformMatrix4fv(uMatrix, 1, false, matrix, 0)
            GLES20.glEnableVertexAttribArray(aPos)
            GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, 0, positions)
            GLES20.glEnableVertexAttribArray(aTex)
            GLES20.glVertexAttribPointer(aTex, 2, GLES20.GL_FLOAT, false, 0, texCoords)
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
            GLES20.glDisableVertexAttribArray(aPos)
            GLES20.glDisableVertexAttribArray(aTex)

            currentTimestampNs = timestampNs
            listener.onCameraFrame(timestampNs)
        } catch (e: Throwable) {
            Log.w(TAG, "GL frame failed: ${e.message}")
        } finally {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        }
    }

    override fun extract(
        left: Float,
        top: Float,
        width: Float,
        height: Float,
        outW: Int,
        outH: Int,
        computeLuma: Boolean,
    ): Bitmap? {
        if (released.get()) return null
        if (outW !in 16..1024 || outH !in 16..1024) return null
        if (!left.isFinite() || !top.isFinite() || !width.isFinite() || !height.isFinite()) return null
        if (width <= 0f || height <= 0f) return null
        val l = left.coerceIn(0f, 1f)
        val t = top.coerceIn(0f, 1f)
        val r = (left + width).coerceIn(0f, 1f)
        val b = (top + height).coerceIn(0f, 1f)
        if (r - l <= 0.0001f || b - t <= 0.0001f) return null
        try {
            ensureScratch(outW, outH)
            val startNs = System.nanoTime()
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, scratchFbo)
            GLES20.glViewport(0, 0, outW, outH)
            GLES20.glUseProgram(extractProgram)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, rawTexture)
            GLES20.glUniform1i(uExtractTexture, 0)
            GLES20.glUniform1i(uRotation, rotation)
            GLES20.glUniform4f(uCrop, l, t, r - l, b - t)
            GLES20.glEnableVertexAttribArray(aExtractUv)
            GLES20.glVertexAttribPointer(aExtractUv, 2, GLES20.GL_FLOAT, false, 0, outCoords)
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
            GLES20.glDisableVertexAttribArray(aExtractUv)

            val need = outW * outH * 4
            var buf = bytes
            if (buf == null || buf.capacity() < need) {
                buf = ByteBuffer.allocateDirect(need).order(ByteOrder.nativeOrder())
                bytes = buf
            }
            buf.position(0)
            val readStartNs = System.nanoTime()
            GLES20.glReadPixels(0, 0, outW, outH, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buf)
            val readEndNs = System.nanoTime()
            if (computeLuma) {
                val luma = sampleLuma(buf, outW, outH)
                lastLuma = luma
                val raw = luma / currentGain.coerceAtLeast(0.05f)
                lastRawLuma = raw
                val desired = (currentGain * TARGET_LUMA / luma.coerceAtLeast(8f)).coerceIn(1.0f, 3.5f)
                // Never darken a frame the camera already exposed correctly: a
                // software gain below 1 only lowered face contrast/noise margin.
                currentGain = (currentGain * 0.7f + desired * 0.3f).coerceIn(1.0f, 3.5f)
                onLuma?.invoke(currentTimestampNs, raw)
            }
            val bitmap = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            buf.position(0)
            bitmap.copyPixelsFromBuffer(buf)
            val endNs = System.nanoTime()
            lastReadMs = (readEndNs - readStartNs) / 1_000_000f
            lastExtractMs = (endNs - startNs) / 1_000_000f
            return bitmap
        } catch (e: Throwable) {
            Log.w(TAG, "GL extract failed: ${e.message}")
            return null
        } finally {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        }
    }

    private fun sampleLuma(buf: ByteBuffer, w: Int, h: Int): Float {
        val step = max(1, min(w, h) / 48)
        var sum = 0L
        var count = 0
        var y = 0
        while (y < h) {
            val row = y * w * 4
            var x = 0
            while (x < w) {
                val i = row + x * 4
                if (i + 2 < buf.limit()) {
                    val r = buf.get(i).toInt() and 0xff
                    val g = buf.get(i + 1).toInt() and 0xff
                    val b = buf.get(i + 2).toInt() and 0xff
                    sum += (r * 77 + g * 150 + b * 29) shr 8
                    count += 1
                }
                x += step
            }
            y += step
        }
        return if (count > 0) sum.toFloat() / count else 0f
    }

    fun release() {
        if (!released.compareAndSet(false, true)) return
        try {
            surfaceTexture?.setOnFrameAvailableListener(null)
            surfaceTexture?.release()
        } catch (_: Throwable) {
        }
        surfaceTexture = null
        try {
            surface?.release()
        } catch (_: Throwable) {
        }
        surface = null
        try {
            if (eglDisplay != EGL14.EGL_NO_DISPLAY && eglContext != EGL14.EGL_NO_CONTEXT) {
                EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)
            }
            if (rawProgram != 0) GLES20.glDeleteProgram(rawProgram)
            if (extractProgram != 0) GLES20.glDeleteProgram(extractProgram)
            val tex = IntArray(3)
            tex[0] = oesTexture
            tex[1] = rawTexture
            tex[2] = scratchTexture
            GLES20.glDeleteTextures(3, tex, 0)
            val fbos = intArrayOf(rawFbo, scratchFbo)
            GLES20.glDeleteFramebuffers(2, fbos, 0)
            EGL14.eglMakeCurrent(
                eglDisplay, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT,
            )
            if (eglSurface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(eglDisplay, eglSurface)
            if (eglContext != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(eglDisplay, eglContext)
            if (eglDisplay != EGL14.EGL_NO_DISPLAY) EGL14.eglTerminate(eglDisplay)
        } catch (e: Throwable) {
            Log.w(TAG, "GL release failed: ${e.message}")
        }
        eglDisplay = EGL14.EGL_NO_DISPLAY
        eglContext = EGL14.EGL_NO_CONTEXT
        eglSurface = EGL14.EGL_NO_SURFACE
        oesTexture = 0
        rawTexture = 0
        scratchTexture = 0
        scratchFbo = 0
        rawProgram = 0
        extractProgram = 0
        scratchW = 0
        scratchH = 0
        bytes = null
    }

    companion object {
        private const val TAG = "WallPortalFace"
        private const val TARGET_LUMA = 120f
        private const val RAW_VERTEX_SHADER = """
            attribute vec4 aPos;
            attribute vec2 aTex;
            uniform mat4 uMatrix;
            varying vec2 vTex;
            void main() {
                // Negate Y so raw FBO row 0 is the top row of the image.
                gl_Position = vec4(aPos.x, -aPos.y, 0.0, 1.0);
                vTex = (uMatrix * vec4(aTex, 0.0, 1.0)).xy;
            }
        """
        private const val RAW_FRAGMENT_SHADER = """
            #extension GL_OES_EGL_image_external : require
            precision mediump float;
            uniform samplerExternalOES sTexture;
            uniform float uGain;
            varying vec2 vTex;
            void main() {
                vec3 c = texture2D(sTexture, vTex).rgb * uGain;
                gl_FragColor = vec4(min(c, vec3(1.0)), 1.0);
            }
        """
        private const val ROT_VERTEX_SHADER = """
            attribute vec2 aUv;
            varying vec2 vUv;
            void main() {
                vUv = aUv;
                // aUv.y = 0 (top) must land at GL bottom so readPixels row 0 is top.
                gl_Position = vec4(aUv.x * 2.0 - 1.0, aUv.y * 2.0 - 1.0, 0.0, 1.0);
            }
        """
        private const val EXTRACT_FRAGMENT_SHADER = """
            #ifdef GL_FRAGMENT_PRECISION_HIGH
            precision highp float;
            #else
            precision mediump float;
            #endif
            uniform sampler2D sTexture;
            uniform int uRotation;
            uniform vec4 uCrop;
            varying vec2 vUv;
            void main() {
                vec2 p = uCrop.xy + vUv * uCrop.zw;
                vec2 uv = p;
                if (uRotation == 90) {
                    uv = vec2(p.y, 1.0 - p.x);
                } else if (uRotation == 270) {
                    uv = vec2(1.0 - p.y, p.x);
                } else if (uRotation == 180) {
                    uv = vec2(1.0 - p.x, 1.0 - p.y);
                }
                gl_FragColor = texture2D(sTexture, uv);
            }
        """
    }
}
