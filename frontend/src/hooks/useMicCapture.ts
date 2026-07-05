import { useRef, useState, useCallback, useEffect } from 'react'

/**
 * Manages microphone capture using the Web Audio API.
 * Captures audio at 48kHz, sends chunks to the backend.
 */
interface UseMicCaptureOptions {
  onChunk: (audioBase64: string) => void
  isActive: boolean
}

function useMicCapture({ onChunk, isActive }: UseMicCaptureOptions) {
  const [deviceId, setDeviceId] = useState<string | null>(null)
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([])
  const streamRef = useRef<MediaStream | null>(null)
  const processorRef = useRef<ScriptProcessorNode | null>(null)
  const runningRef = useRef(false)

  const getAudioDevices = useCallback(async () => {
    try {
      // enumerateDevices() returns empty deviceId before getUserMedia permission.
      // Request permission first to get real device IDs.
      const tempStream = await navigator.mediaDevices.getUserMedia({ audio: true })
      tempStream.getTracks().forEach((t) => t.stop())

      const allDevices = await navigator.mediaDevices.enumerateDevices()
      const audioInputs = allDevices.filter((d) => d.kind === 'audioinput')
      setDevices(audioInputs)
      if (audioInputs.length > 0 && !deviceId) {
        setDeviceId(audioInputs[0].deviceId)
      }
      return audioInputs
    } catch {
      // Permission denied or no mic — return empty list
      return []
    }
    // Intentionally no dependencies — creates a stable function that always
    // enumerates fresh devices when called.
  }, [])

  const startCapture = useCallback(async () => {
    if (runningRef.current) return

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { deviceId: deviceId ? { exact: deviceId } : undefined },
      })
      streamRef.current = stream

      const audioCtx = new AudioContext({ sampleRate: 48000 })
      const source = audioCtx.createMediaStreamSource(stream)
      const processor = audioCtx.createScriptProcessor(4096, 1, 1)

      processor.onaudioprocess = (e) => {
        const inputData = e.inputBuffer.getChannelData(0)
        // Convert float32 to raw bytes
        const float32Array = new Float32Array(inputData)
        const byteLength = float32Array.byteLength * 4 // 4 bytes per float32
        const arrayBuffer = float32Array.buffer.slice(
          float32Array.byteOffset,
          float32Array.byteOffset + byteLength,
        )
        const base64 = btoa(
          Array.from(new Uint8Array(arrayBuffer))
            .map((b) => String.fromCharCode(b))
            .join(''),
        )
        onChunk(base64)
      }

      source.connect(processor)
      processor.connect(audioCtx.destination)
      processorRef.current = processor
      runningRef.current = true
    } catch (err) {
      console.error('Failed to start microphone:', err)
    }
  }, [deviceId, onChunk])

  const stopCapture = useCallback(() => {
    runningRef.current = false
    processorRef.current?.disconnect()
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    processorRef.current = null
  }, [])

  const selectDevice = useCallback((id: string) => {
    setDeviceId(id)
    stopCapture()
    if (isActive) {
      startCapture()
    }
  }, [isActive, stopCapture, startCapture])

  // Enumerate devices once on mount (triggers permission prompt)
  useEffect(() => {
    getAudioDevices()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    if (isActive) {
      startCapture()
    } else {
      stopCapture()
    }
    return stopCapture
  }, [isActive, startCapture, stopCapture])

  return { deviceId, devices, selectDevice, setDeviceId, isCapturing: runningRef.current }
}

export default useMicCapture
