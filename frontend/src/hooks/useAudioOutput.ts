import { useState, useCallback, useEffect } from 'react'

/**
 * Manages audio output (speaker) device selection.
 * Uses AudioContext.setSinkId where available (Chrome/Edge 49+).
 */
interface UseAudioOutputReturn {
  deviceId: string | null
  devices: MediaDeviceInfo[]
  selectDevice: (id: string) => void
  isSupported: boolean
}

function useAudioOutput(): UseAudioOutputReturn {
  const [deviceId, setDeviceId] = useState<string | null>(null)
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([])
  const [isSupported, setIsSupported] = useState(false)

  const getAudioDevices = useCallback(async () => {
    try {
      // Request mic permission first — enumerateDevices() returns empty
      // deviceId values before any getUserMedia call (browser privacy).
      try {
        const tempStream = await navigator.mediaDevices.getUserMedia({ audio: true })
        tempStream.getTracks().forEach((t) => t.stop())
      } catch {
        // Permission denied — continue with whatever devices we can find
      }

      const allDevices = await navigator.mediaDevices.enumerateDevices()
      const audioOutputs = allDevices.filter((d) => d.kind === 'audiooutput')
      const audioInputs = allDevices.filter((d) => d.kind === 'audioinput')
      // Combine: audiooutput first, then audioinput as fallback
      const allAudio = [...audioOutputs, ...audioInputs]
      setDevices(allAudio)
      if (allAudio.length > 0 && !deviceId) {
        setDeviceId(allAudio[0].deviceId)
      }
      // setSinkId on AudioBufferSourceNode is only supported in Chromium browsers
      const ctx = new AudioContext()
      const source = ctx.createBufferSource()
      setIsSupported(typeof (source as unknown as { setSinkId: (id: string) => Promise<void> }).setSinkId === 'function')
      ctx.close()
      return allAudio
    } catch {
      setIsSupported(false)
      return []
    }
    // No dependencies — stable function that always enumerates fresh devices
  }, [])

  const selectDevice = useCallback((id: string) => {
    setDeviceId(id)
  }, [])

  useEffect(() => {
    getAudioDevices()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  return { deviceId, devices, selectDevice, isSupported }
}

export default useAudioOutput
