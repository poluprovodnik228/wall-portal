package com.wallportal.facetracker

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class PosePacketTest {
    private fun sample() = PosePacket(
        sequence = 42,
        captureTsUs = 1_000_000L,
        sendTsUs = 1_003_500L,
        flags = PosePacket.FLAG_FACE_VALID or PosePacket.FLAG_CALIBRATED,
        x = -0.125f,
        y = 0.25f,
        z = 1.75f,
        yaw = 1.5f,
        pitch = -2.5f,
        roll = 3.25f,
        inferenceUs = 12_345,
        cameraFpsX10 = 600,
        inferenceFpsX10 = 587,
    )

    @Test
    fun encodeMatchesRustGoldenLayout() {
        val bytes = sample().encode()
        assertEquals(PosePacket.FRAME_LEN, bytes.size)
        assertArrayEquals("WPF1".toByteArray(Charsets.US_ASCII), bytes.copyOfRange(0, 4))
        assertEquals(1, bytes[4].toInt())
        assertEquals(PosePacket.TYPE_POSE, bytes[5].toInt())
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        buf.position(6)
        assertEquals(56, buf.short.toInt() and 0xffff)
        assertEquals(42, buf.int)
        assertEquals(1_000_000L, buf.long)
        assertEquals(1_003_500L, buf.long)
        assertEquals(3, buf.int)
        assertEquals(-0.125f, buf.float, 0f)
        assertEquals(0.25f, buf.float, 0f)
        assertEquals(1.75f, buf.float, 0f)
        assertEquals(1.5f, buf.float, 0f)
        assertEquals(-2.5f, buf.float, 0f)
        assertEquals(3.25f, buf.float, 0f)
        assertEquals(12_345, buf.int)
        assertEquals(600, buf.short.toInt() and 0xffff)
        assertEquals(587, buf.short.toInt() and 0xffff)
        assertEquals(bytes.size, buf.position())
    }

    @Test
    fun encodeDebugFaceMeshMatchesRustLayout() {
        val points = ByteArray(478 * 2) { i -> (i % 251).toByte() }
        val frame = PosePacket.encodeDebug(9, 1_500_000L, 1, points)
        assertEquals(8 + 20 + 956, frame.size)
        assertArrayEquals("WPF1".toByteArray(Charsets.US_ASCII), frame.copyOfRange(0, 4))
        assertEquals(PosePacket.TYPE_DEBUG, frame[5].toInt())
        val buf = ByteBuffer.wrap(frame).order(ByteOrder.LITTLE_ENDIAN)
        buf.position(6)
        assertEquals(976, buf.short.toInt() and 0xffff)
        assertEquals(9, buf.int)
        assertEquals(1_500_000L, buf.long)
        assertEquals(1, buf.int)
        assertEquals(478, buf.short.toInt() and 0xffff)
        assertEquals(0, buf.short.toInt())
        val rest = ByteArray(956)
        buf.get(rest)
        assertArrayEquals(points, rest)
    }

    @Test
    fun flagsAndPingPongFrames() {
        val packet = sample()
        assertTrue(packet.faceValid())
        assertTrue(packet.calibrated())
        val lost = packet.copy(flags = PosePacket.FLAG_CALIBRATED)
        assertFalse(lost.faceValid())
        assertTrue(lost.calibrated())

        val ping = PosePacket.encodePing(7, 123_456L)
        assertEquals(PosePacket.PING_FRAME_LEN, ping.size)
        assertEquals("WPF1", String(ping.copyOfRange(0, 4), Charsets.US_ASCII))
        assertEquals(PosePacket.TYPE_PING, ping[5].toInt())

        val pongBytes = ByteBuffer.allocate(PosePacket.PONG_FRAME_LEN)
            .order(ByteOrder.LITTLE_ENDIAN)
            .put("WPF1".toByteArray(Charsets.US_ASCII))
            .put(1)
            .put(PosePacket.TYPE_PONG.toByte())
            .putShort(PosePacket.PONG_PAYLOAD_LEN.toShort())
            .putInt(7)
            .putLong(123_456L)
            .putLong(999_000L)
            .array()
        val pong = PosePacket.decodePong(pongBytes)
        assertNotNull(pong)
        assertEquals(7, pong!!.sequence)
        assertEquals(123_456L, pong.clientSendUs)
        assertEquals(999_000L, pong.serverSendUs)

        assertNull(PosePacket.decodePong(pongBytes.copyOf().also { it[0] = 'X'.code.toByte() }))
        assertNull(PosePacket.decodePong(pongBytes.copyOf(pongBytes.size - 1)))
    }
}
