package com.wallportal.facetracker

import android.os.SystemClock
import android.util.Log
import java.io.IOException
import java.net.InetSocketAddress
import java.net.Socket
import java.net.SocketTimeoutException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

data class TcpStatus(
    val connected: Boolean,
    val sent: Long,
    val overwritten: Long,
    val reconnects: Long,
    val rttMs: Float,
    val lastError: String?,
)

/**
 * USB/ADB pose sender: one background writer thread, one latest-value slot,
 * no queue. The host listener is reachable via `adb reverse tcp:3445 tcp:3445`.
 */
class PoseTcpClient(
    private val host: String = "127.0.0.1",
    private val port: Int = 3445,
) {
    private val latest = LatestValue<PosePacket>()
    private val latestDebug = LatestValue<ByteArray>()
    private val latestPreview = LatestValue<ByteArray>()
    private val running = AtomicBoolean(false)
    private val sent = AtomicLong(0)
    private val overwritten = AtomicLong(0)
    private val reconnects = AtomicLong(0)

    @Volatile private var thread: Thread? = null
    @Volatile private var socket: Socket? = null
    @Volatile private var connected = false
    @Volatile private var rttMs = -1f
    @Volatile private var lastError: String? = null

    fun status(): TcpStatus = TcpStatus(
        connected = connected,
        sent = sent.get(),
        overwritten = overwritten.get(),
        reconnects = reconnects.get(),
        rttMs = rttMs,
        lastError = lastError,
    )

    fun start() {
        if (!running.compareAndSet(false, true)) return
        thread = Thread({ runLoop() }, "pose-tcp").also {
            it.isDaemon = true
            it.start()
        }
    }

    fun stop() {
        running.set(false)
        closeSocket()
        thread?.interrupt()
        thread = null
    }

    fun sendLatest(packet: PosePacket) {
        if (latest.set(packet)) {
            overwritten.incrementAndGet()
        }
    }

    fun sendDebug(frame: ByteArray) {
        latestDebug.set(frame)
    }

    fun sendPreview(frame: ByteArray) {
        latestPreview.set(frame)
    }

    @Synchronized
    private fun closeSocket() {
        connected = false
        val s = socket
        socket = null
        try {
            s?.close()
        } catch (_: Exception) {
        }
    }

    private fun runLoop() {
        var pingSeq = (SystemClock.elapsedRealtime() / 1000L % 100000L).toInt()
        var lastPingUs = 0L
        while (running.get()) {
            if (socket == null) {
                try {
                    val s = Socket()
                    s.tcpNoDelay = true
                    s.connect(InetSocketAddress(host, port), 300)
                    socket = s
                    connected = true
                    lastError = null
                    reconnects.incrementAndGet()
                } catch (e: Exception) {
                    connected = false
                    lastError = e.message ?: e.javaClass.simpleName
                    try {
                        Thread.sleep(250)
                    } catch (_: InterruptedException) {
                    }
                    continue
                }
            }
            val s = socket ?: continue
            try {
                val packet = latest.take(50)
                val debugFrame = latestDebug.take(0)
                val previewFrame = latestPreview.take(0)
                val out = s.getOutputStream()
                if (packet != null) {
                    out.write(packet.encode())
                    sent.incrementAndGet()
                }
                if (debugFrame != null) {
                    out.write(debugFrame)
                }
                if (previewFrame != null) {
                    out.write(previewFrame)
                }
                if (packet != null || debugFrame != null || previewFrame != null) {
                    out.flush()
                }
                val nowUs = SystemClock.elapsedRealtimeNanos() / 1000L
                if (nowUs - lastPingUs >= PING_INTERVAL_US) {
                    pingSeq += 1
                    sendPing(s, pingSeq)
                    lastPingUs = nowUs
                }
            } catch (e: Exception) {
                lastError = e.message ?: e.javaClass.simpleName
                Log.w(TAG, "pose tcp error: ${e.message ?: e.javaClass.simpleName}")
                closeSocket()
            }
        }
        closeSocket()
    }

    private fun sendPing(s: Socket, sequence: Int) {
        val t0 = SystemClock.elapsedRealtimeNanos() / 1000L
        val out = s.getOutputStream()
        out.write(PosePacket.encodePing(sequence, t0))
        out.flush()

        val previousTimeout = s.soTimeout
        s.soTimeout = 60
        try {
            val buf = ByteArray(PosePacket.PONG_FRAME_LEN)
            val input = s.getInputStream()
            var off = 0
            while (off < buf.size) {
                val n = input.read(buf, off, buf.size - off)
                if (n < 0) throw IOException("pong EOF")
                off += n
            }
            val pong = PosePacket.decodePong(buf)
            if (pong != null && pong.clientSendUs == t0) {
                val t3 = SystemClock.elapsedRealtimeNanos() / 1000L
                rttMs = ((t3 - t0) / 1000.0).toFloat().coerceAtLeast(0f)
            } else {
                Log.w(
                    TAG,
                    "bad pong seq=$sequence decode=${pong != null} " +
                        "echo=${pong?.clientSendUs} sent=$t0",
                )
            }
        } catch (_: SocketTimeoutException) {
            // Close so a partial pong cannot desynchronise the binary stream.
            throw IOException("pong timeout")
        } finally {
            try {
                s.soTimeout = previousTimeout
            } catch (_: Exception) {
            }
        }
    }

    companion object {
        private const val TAG = "WallPortalFace"
        private const val PING_INTERVAL_US = 2_000_000L
    }
}
