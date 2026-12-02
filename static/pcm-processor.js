class PCMProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const channels = inputs[0];
    if (channels && channels[0] && channels[0].length) {
      // Copy because the underlying buffer is reused by the audio thread.
      this.port.postMessage(channels[0].slice(0));
    }
    return true;
  }
}

registerProcessor("pcm-processor", PCMProcessor);
