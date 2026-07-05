import { useRef, useCallback, useEffect } from 'react'

/**
 * Manages TTS audio playback using the Web Audio API.
 * Buffers incoming base64-encoded WAV chunks and plays them sequentially.
 */
interface UseAudioPlaybackOptions {
  sinkId?: string | null
}

function useAudioPlayback(
  onPlaybackEnd?: () => void,
  options?: UseAudioPlaybackOptions,
) {
  const audioCtxRef = useRef<AudioContext | null>(null)
  const queueRef = useRef<string[]>([])
  const playingRef = useRef(false)
  const sinkIdRef = useRef(options?.sinkId ?? null)
  const onPlaybackEndRef = useRef(onPlaybackEnd)

  // Keep callback ref current
  useEffect(() => {
    onPlaybackEndRef.current = onPlaybackEnd
  }, [onPlaybackEnd])

  // Update sinkId when it changes
  useEffect(() => {
    sinkIdRef.current = options?.sinkId ?? null
  }, [options?.sinkId])

  const getAudioContext = useCallback(() => {
    if (!audioCtxRef.current || audioCtxRef.current.state === 'closed') {
      audioCtxRef.current = new AudioContext({ sampleRate: 48000 })
    }
    return audioCtxRef.current
  }, [])

  const playNext = useCallback(async () => {
    if (queueRef.current.length === 0) {
      playingRef.current = false
      onPlaybackEndRef.current?.()
      return
    }

    playingRef.current = true
    const base64 = queueRef.current.shift()!
    const audioBytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0))

    // Decode WAV data
    const audioBuffer = await getAudioContext().decodeAudioData(audioBytes.buffer)

    const ctx = getAudioContext()
    const source = ctx.createBufferSource()
    source.buffer = audioBuffer

    // Set output device if supported and a deviceId is available
    if (
      sinkIdRef.current &&
      typeof (source as unknown as { setSinkId: (id: string) => Promise<void> }).setSinkId === 'function'
    ) {
      try {
        await (source as unknown as { setSinkId: (id: string) => Promise<void> }).setSinkId(sinkIdRef.current)
      } catch {
        // Sink ID not supported — fall back to default
      }
    }

    source.connect(ctx.destination)

    await new Promise<void>((resolve) => {
      source.onended = () => resolve()
      source.start()
    })

    playNext()
  }, [getAudioContext])

  const enqueueAudio = useCallback((base64: string) => {
    queueRef.current.push(base64)
    if (!playingRef.current) {
      playNext()
    }
  }, [playNext])

  const stop = useCallback(() => {
    queueRef.current = []
    playingRef.current = false
    try {
      audioCtxRef.current?.close()
    } catch {
      // Ignore
    }
  }, [])

  // Cleanup on unmount
  useEffect(() => {
    return stop
  }, [stop])

  return { enqueueAudio, stop }
}

export default useAudioPlayback
