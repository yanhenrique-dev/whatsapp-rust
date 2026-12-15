//! PCM and encoded-audio endpoints for WhatsApp calls.

#[cfg(feature = "voip-libopus")]
use opus::{Application, Bandwidth, Bitrate, Channels, Decoder, Encoder};
#[cfg(feature = "voip-libopus")]
use wacore::voip::{ForeignCodecError, depacketize_opus_from_mlow, packetize_opus_for_mlow};

// The audio endpoint traits live in the neutral contract (`wacore::voip_control::ports`), so a
// backend can be handed the platform's endpoints without the engine. Re-exported for the historical
// `whatsapp_rust::voip::audio::*` paths.
pub use wacore::voip_control::{AudioSink, AudioSource, EncodedAudioSink, EncodedAudioSource};

pub const WA_SAMPLE_RATE: u32 = 16_000;
/// 60 ms @ 16 kHz.
pub const WA_FRAME_SAMPLES: usize = 960;
/// Opus permits at most 120 ms in one packet; the decoder emits 16 kHz PCM.
pub const WA_DECODE_MAX_SAMPLES: usize = 1_920;
/// Standard Opus defaults for WhatsApp calls: 40 kbit/s at complexity 10 spends a little more CPU
/// and bandwidth for clearer speech than the earlier 24 kbit/s at complexity 5 while staying in
/// the bitrate range WhatsApp's Opus peers expect.
#[cfg(feature = "voip-libopus")]
const WA_STANDARD_BITRATE: i32 = 40_000;
#[cfg(feature = "voip-libopus")]
const WA_STANDARD_COMPLEXITY: i32 = 10;
/// The packet loss percentage the encoder optimizes its in-band FEC for: around one frame in ten.
#[cfg(feature = "voip-libopus")]
const WA_STANDARD_PACKET_LOSS_PERC: i32 = 10;
/// MLOW's CELT escape keeps its original settings: it has a different interoperability contract
/// with WhatsApp's MLOW peers, so it is not tuned alongside the standard encoder.
#[cfg(feature = "voip-libopus")]
const WA_MLOW_ESCAPE_BITRATE: i32 = 24_000;
#[cfg(feature = "voip-libopus")]
const WA_MLOW_ESCAPE_COMPLEXITY: i32 = 5;
#[cfg(feature = "voip-libopus")]
const OPUS_MAX_PACKET_BYTES: usize = 1_275;

#[cfg(feature = "voip-libopus")]
type Result<T, E = OpusAudioError> = std::result::Result<T, E>;

/// Failure while configuring or using the native Opus codec.
#[cfg(feature = "voip-libopus")]
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum OpusAudioError {
    #[error("opus encoder init: {0}")]
    EncoderInit(#[source] opus::Error),
    #[error("opus MLOW-escape encoder init: {0}")]
    MlowEncoderInit(#[source] opus::Error),
    #[error("opus set_max_bandwidth: {0}")]
    MaxBandwidth(#[source] opus::Error),
    #[error("opus set_bandwidth: {0}")]
    Bandwidth(#[source] opus::Error),
    #[error("opus set_bitrate: {0}")]
    Bitrate(#[source] opus::Error),
    #[error("opus set_complexity: {0}")]
    Complexity(#[source] opus::Error),
    #[error("opus set_dtx: {0}")]
    Dtx(#[source] opus::Error),
    #[error("opus set_inband_fec: {0}")]
    InbandFec(#[source] opus::Error),
    #[error("opus set_packet_loss_perc: {0}")]
    PacketLossPerc(#[source] opus::Error),
    #[error("WaOpusEncoder expects exactly {expected} samples, got {actual}")]
    FrameSize { expected: usize, actual: usize },
    #[error("opus encode: {0}")]
    Encode(#[source] opus::Error),
    #[error("packetize Opus for MLOW: {0}")]
    Packetize(#[source] wacore::voip::OpusMlowPacketError),
    #[error("opus decoder init: {0}")]
    DecoderInit(#[source] opus::Error),
    #[error("opus decode: {0}")]
    Decode(#[source] opus::Error),
    #[error("depacketize Opus from MLOW: {0}")]
    Depacketize(#[source] wacore::voip::OpusMlowPacketError),
}

/// Opus encoder with constructors for standard RTP and MLOW's compatible CELT escape.
#[cfg(feature = "voip-libopus")]
pub struct WaOpusEncoder {
    enc: Encoder,
    frame_samples: usize,
    require_mlow_escape: bool,
}

#[cfg(feature = "voip-libopus")]
impl WaOpusEncoder {
    pub fn new() -> Result<Self> {
        let mut enc = Encoder::new(WA_SAMPLE_RATE, Channels::Mono, Application::Voip)
            .map_err(OpusAudioError::EncoderInit)?;
        Self::finish_init(&mut enc, WA_STANDARD_BITRATE, WA_STANDARD_COMPLEXITY)?;
        enc.set_inband_fec(true)
            .map_err(OpusAudioError::InbandFec)?;
        enc.set_packet_loss_perc(WA_STANDARD_PACKET_LOSS_PERC)
            .map_err(OpusAudioError::PacketLossPerc)?;
        Ok(Self {
            enc,
            frame_samples: WA_FRAME_SAMPLES,
            require_mlow_escape: false,
        })
    }

    /// Configure libopus for the standard-Opus escape inside WhatsApp's MLOW RTP profile.
    pub fn new_mlow_escape() -> Result<Self> {
        let mut enc = Encoder::new(WA_SAMPLE_RATE, Channels::Mono, Application::LowDelay)
            .map_err(OpusAudioError::MlowEncoderInit)?;
        Self::finish_init(&mut enc, WA_MLOW_ESCAPE_BITRATE, WA_MLOW_ESCAPE_COMPLEXITY)?;
        enc.set_max_bandwidth(Bandwidth::Wideband)
            .map_err(OpusAudioError::MaxBandwidth)?;
        enc.set_bandwidth(Bandwidth::Wideband)
            .map_err(OpusAudioError::Bandwidth)?;
        Ok(Self {
            enc,
            frame_samples: WA_FRAME_SAMPLES,
            require_mlow_escape: true,
        })
    }

    fn finish_init(enc: &mut Encoder, bitrate: i32, complexity: i32) -> Result<()> {
        enc.set_bitrate(Bitrate::Bits(bitrate))
            .map_err(OpusAudioError::Bitrate)?;
        enc.set_complexity(complexity)
            .map_err(OpusAudioError::Complexity)?;
        enc.set_dtx(true).map_err(OpusAudioError::Dtx)?;
        Ok(())
    }

    /// Encode one mono frame at the rate selected by the constructor.
    pub fn encode(&mut self, pcm: &[i16]) -> Result<Vec<u8>> {
        if pcm.len() != self.frame_samples {
            return Err(OpusAudioError::FrameSize {
                expected: self.frame_samples,
                actual: pcm.len(),
            });
        }
        let mut payload = self
            .enc
            .encode_vec(pcm, OPUS_MAX_PACKET_BYTES)
            .map_err(OpusAudioError::Encode)?;
        if self.require_mlow_escape {
            packetize_opus_for_mlow(&mut payload).map_err(OpusAudioError::Packetize)?;
        }
        Ok(payload)
    }
}

/// Opus decoder (mono, 16 kHz).
#[cfg(feature = "voip-libopus")]
pub struct WaOpusDecoder {
    dec: Decoder,
    packet_scratch: Vec<u8>,
    pcm_scratch: Vec<i16>,
}

#[cfg(feature = "voip-libopus")]
impl WaOpusDecoder {
    pub fn new() -> Result<Self> {
        let dec =
            Decoder::new(WA_SAMPLE_RATE, Channels::Mono).map_err(OpusAudioError::DecoderInit)?;
        Ok(Self {
            dec,
            packet_scratch: Vec::with_capacity(OPUS_MAX_PACKET_BYTES),
            pcm_scratch: vec![0; WA_DECODE_MAX_SAMPLES],
        })
    }

    /// Decode one Opus frame to mono 16-bit PCM. The returned view is valid until the next decode.
    pub fn decode(&mut self, opus: &[u8]) -> Result<&[i16]> {
        Self::decode_packet(
            &mut self.dec,
            &mut self.pcm_scratch,
            opus,
            WA_DECODE_MAX_SAMPLES,
            false,
        )
    }

    /// Ask libopus for one concealed frame from the decoder's own state. An empty input makes
    /// `opus_decode` run packet-loss concealment. The returned view is valid until the next decode
    /// or conceal.
    pub fn conceal(&mut self) -> Result<&[i16]> {
        Self::decode_packet(
            &mut self.dec,
            &mut self.pcm_scratch,
            &[],
            WA_FRAME_SAMPLES,
            false,
        )
    }

    /// Recover the previous lost frame from the in-band FEC carried by `opus`, which is the next
    /// packet's payload. Returns an error when the packet carries no usable FEC copy.
    pub fn recover(&mut self, opus: &[u8], samples: usize) -> Result<&[i16]> {
        Self::decode_packet(&mut self.dec, &mut self.pcm_scratch, opus, samples, true)
    }

    fn decode_packet<'a>(
        dec: &mut Decoder,
        pcm_scratch: &'a mut Vec<i16>,
        opus: &[u8],
        scratch_samples: usize,
        fec: bool,
    ) -> Result<&'a [i16]> {
        pcm_scratch.resize(scratch_samples, 0);
        let n = dec
            .decode(opus, pcm_scratch, fec)
            .map_err(OpusAudioError::Decode)?;
        pcm_scratch.truncate(n);
        Ok(pcm_scratch)
    }

    /// Restore MLOW's CELT TOC and decode with stock libopus.
    pub fn decode_mlow_escape(&mut self, opus: &[u8]) -> Result<&[i16]> {
        self.packet_scratch.clear();
        self.packet_scratch.extend_from_slice(opus);
        depacketize_opus_from_mlow(&mut self.packet_scratch)
            .map_err(OpusAudioError::Depacketize)?;
        Self::decode_packet(
            &mut self.dec,
            &mut self.pcm_scratch,
            &self.packet_scratch,
            WA_DECODE_MAX_SAMPLES,
            false,
        )
    }
}

/// The platform's standard-Opus codec, handed to the engine so a call whose peer turns out to
/// speak Opus is decoded instead of reported silent.
///
/// `wacore` cannot link libopus: it builds for wasm32 and ESP32. This is the seam that keeps the
/// core portable while a native build still rescues the call. One instance per call, driven from
/// the drive-loop task, so no synchronisation is needed.
#[cfg(feature = "voip-libopus")]
pub(crate) struct LibopusAudioCodec {
    decoder: WaOpusDecoder,
    /// `None` for an instance the group factory built. A group decoder only ever decodes: outbound
    /// audio is encoded once, by the call-wide instance, so building an encoder per participant
    /// would multiply libopus setup and native state across the roster for something no call path
    /// can reach. `encode` reports it as a refusal, which is the honest answer for a decoder.
    encoder: Option<WaOpusEncoder>,
}

#[cfg(feature = "voip-libopus")]
impl LibopusAudioCodec {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            decoder: WaOpusDecoder::new()?,
            encoder: Some(WaOpusEncoder::new()?),
        })
    }

    /// The half a group participant needs, and the only half it can use.
    pub(crate) fn new_decoder_only() -> Result<Self> {
        Ok(Self {
            decoder: WaOpusDecoder::new()?,
            encoder: None,
        })
    }
}

/// Mints one decoder-only [`LibopusAudioCodec`] per group participant.
///
/// Zero-sized: every decoder is built from scratch, which is the point -- one shared instance would
/// carry one speaker's inter-frame state into the next. Decoder-only because outbound audio is
/// encoded once by the call-wide instance, so an encoder here is per-participant cost for a path
/// that does not exist.
#[cfg(feature = "voip-libopus")]
pub(crate) struct LibopusCodecFactory;

#[cfg(feature = "voip-libopus")]
impl wacore::voip::ForeignAudioCodecFactory for LibopusCodecFactory {
    fn create(&self) -> Option<Box<dyn wacore::voip::ForeignAudioCodec>> {
        match LibopusAudioCodec::new_decoder_only() {
            Ok(codec) => Some(Box::new(codec)),
            Err(e) => {
                // Reported as absence rather than as an error: the engine's answer to "no decoder"
                // is already an honest `AudioSilent`, and this participant gets exactly that.
                log::warn!("voip: libopus unavailable for a group participant: {e}");
                None
            }
        }
    }
}

#[cfg(feature = "voip-libopus")]
impl wacore::voip::ForeignAudioCodec for LibopusAudioCodec {
    fn decode(&mut self, payload: &[u8], out: &mut Vec<i16>) -> Result<(), ForeignCodecError> {
        let pcm = self
            .decoder
            .decode(payload)
            .map_err(|_| ForeignCodecError::InvalidPayload)?;
        out.extend_from_slice(pcm);
        Ok(())
    }

    fn conceal(&mut self, samples: usize, out: &mut Vec<i16>) {
        // libopus conceals into one 60 ms frame from its own decoder state, so a longer request
        // loops and a partial frame is truncated. On a decoder error (or a frame that makes no
        // progress), pad whatever is still missing with silence.
        let start = out.len();
        while out.len() - start < samples {
            let Ok(frame) = self.decoder.conceal() else {
                out.resize(start + samples, 0);
                return;
            };
            if frame.is_empty() {
                out.resize(start + samples, 0);
                return;
            }
            let remaining = samples - (out.len() - start);
            out.extend_from_slice(&frame[..frame.len().min(remaining)]);
        }
    }

    fn recover_previous(&mut self, payload: &[u8], samples: usize, out: &mut Vec<i16>) -> bool {
        match self.decoder.recover(payload, samples) {
            Ok(pcm) if !pcm.is_empty() => {
                out.extend_from_slice(pcm);
                true
            }
            _ => false,
        }
    }

    fn encode(&mut self, pcm: &[i16], out: &mut Vec<u8>) -> Result<(), ForeignCodecError> {
        let payload = self
            .encoder
            .as_mut()
            .ok_or(ForeignCodecError::BadFrameSize)?
            .encode(pcm)
            .map_err(|_| ForeignCodecError::BadFrameSize)?;
        out.extend_from_slice(&payload);
        Ok(())
    }
}

#[cfg(all(test, feature = "voip-libopus"))]
mod tests {
    use super::*;

    #[test]
    fn invalid_frame_and_packet_report_typed_errors() {
        let mut encoder = WaOpusEncoder::new().unwrap();
        assert!(matches!(
            encoder.encode(&[]),
            Err(OpusAudioError::FrameSize {
                expected: WA_FRAME_SAMPLES,
                actual: 0
            })
        ));
        let mut decoder = WaOpusDecoder::new().unwrap();
        let error = decoder.decode_mlow_escape(&[]).unwrap_err();
        assert!(matches!(
            error,
            OpusAudioError::Depacketize(wacore::voip::OpusMlowPacketError::Empty)
        ));
        assert!(std::error::Error::source(&error).is_some());
    }

    /// A 440 Hz sine over one 60 ms frame (mono, 16 kHz).
    fn sine_frame() -> Vec<i16> {
        (0..WA_FRAME_SAMPLES)
            .map(|i| {
                let t = i as f32 / WA_SAMPLE_RATE as f32;
                (16000.0 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()) as i16
            })
            .collect()
    }

    #[test]
    fn opus_round_trip_recovers_a_frame() {
        let mut enc = WaOpusEncoder::new().unwrap();
        let mut dec = WaOpusDecoder::new().unwrap();
        let pcm = sine_frame();
        let encoded = enc.encode(&pcm).unwrap();
        assert!(!encoded.is_empty(), "encoder produced bytes");
        let decoded = dec.decode(&encoded).unwrap();
        // Opus is lossy but frame-length preserving: one 60 ms frame decodes to 960 samples.
        assert_eq!(decoded.len(), WA_FRAME_SAMPLES);
    }

    #[test]
    fn silence_encodes_and_decodes() {
        let mut enc = WaOpusEncoder::new().unwrap();
        let mut dec = WaOpusDecoder::new().unwrap();
        let silence = vec![0i16; WA_FRAME_SAMPLES];
        let encoded = enc.encode(&silence).unwrap();
        let decoded = dec.decode(&encoded).unwrap();
        assert_eq!(decoded.len(), WA_FRAME_SAMPLES);
    }

    #[test]
    fn decoder_conceal_returns_a_frame_after_decode() {
        let mut enc = WaOpusEncoder::new().unwrap();
        let mut dec = WaOpusDecoder::new().unwrap();
        let encoded = enc.encode(&sine_frame()).unwrap();
        assert_eq!(dec.decode(&encoded).unwrap().len(), WA_FRAME_SAMPLES);

        let concealed = dec.conceal().unwrap();

        assert_eq!(concealed.len(), WA_FRAME_SAMPLES);
        assert!(concealed.iter().any(|&sample| sample != 0));
    }

    #[test]
    fn decoder_reuses_pcm_scratch() {
        let mut enc = WaOpusEncoder::new().unwrap();
        let mut dec = WaOpusDecoder::new().unwrap();
        let encoded = enc.encode(&sine_frame()).unwrap();

        let first = dec.decode(&encoded).unwrap().as_ptr();
        let second = dec.decode(&encoded).unwrap().as_ptr();

        assert_eq!(first, second);
    }

    #[test]
    fn mlow_escape_encoder_emits_celt_toc_and_60ms_packet() {
        let mut enc = WaOpusEncoder::new_mlow_escape().unwrap();
        let mut dec = WaOpusDecoder::new().unwrap();
        let pcm = sine_frame();
        let encoded = enc.encode(&pcm).unwrap();

        assert_eq!(encoded[0], 0xDD);
        assert_eq!(encoded[1] & 0x3F, 3);
        assert_eq!(
            dec.decode_mlow_escape(&encoded).unwrap().len(),
            WA_FRAME_SAMPLES
        );
    }

    #[test]
    fn mlow_escape_encoder_maps_opus_dtx_to_mlow_sid() {
        let mut enc = WaOpusEncoder::new_mlow_escape().unwrap();
        let silence = vec![0i16; WA_FRAME_SAMPLES];

        let encoded = (0..20)
            .map(|_| enc.encode(&silence).unwrap())
            .find(|packet| packet.as_slice() == [0x90]);

        assert!(
            encoded.is_some(),
            "Opus did not enter DTX within 1.2 seconds"
        );
    }

    #[test]
    fn mlow_escape_encoder_maps_initial_silence_to_mlow_sid() {
        let mut enc = WaOpusEncoder::new_mlow_escape().unwrap();
        let silence = vec![0i16; WA_FRAME_SAMPLES];

        assert_eq!(enc.encode(&silence).unwrap(), [0x90]);
    }

    #[test]
    fn standard_encoder_uses_call_quality_settings() {
        let mut enc = WaOpusEncoder::new().unwrap();

        assert_eq!(enc.enc.get_bitrate().unwrap(), Bitrate::Bits(40_000));
        assert_eq!(enc.enc.get_complexity().unwrap(), 10);
        assert!(enc.enc.get_dtx().unwrap());
        assert!(enc.enc.get_inband_fec().unwrap());
        assert_eq!(enc.enc.get_packet_loss_perc().unwrap(), 10);
    }

    #[test]
    fn standard_opus_recovers_a_lost_frame_from_the_next_packets_fec() {
        use wacore::voip::ForeignAudioCodec as _;

        let mut enc = WaOpusEncoder::new().unwrap();
        let mut codec = LibopusAudioCodec::new().unwrap();
        let frames: Vec<Vec<i16>> = (0..6)
            .map(|frame| {
                (0..WA_FRAME_SAMPLES)
                    .map(|index| {
                        let t = (frame * WA_FRAME_SAMPLES + index) as f32 / WA_SAMPLE_RATE as f32;
                        (8_000.0
                            * (std::f32::consts::TAU * 440.0 * (t + 0.13 * frame as f32)).sin())
                            as i16
                    })
                    .collect()
            })
            .collect();
        let packets: Vec<Vec<u8>> = frames.iter().map(|pcm| enc.encode(pcm).unwrap()).collect();
        let mut out = Vec::new();
        for packet in &packets[..3] {
            codec.decode(packet, &mut out).unwrap();
            out.clear();
        }
        let recovered = codec.recover_previous(&packets[4], WA_FRAME_SAMPLES, &mut out);
        assert!(
            recovered,
            "a standard Opus packet must carry in-band FEC for the frame before it"
        );
        assert_eq!(out.len(), WA_FRAME_SAMPLES);
        assert!(
            out.iter().any(|&sample| sample != 0),
            "the recovered frame must carry audio, not silence"
        );
    }

    #[test]
    fn mlow_escape_encoder_keeps_its_mlow_settings() {
        let mut enc = WaOpusEncoder::new_mlow_escape().unwrap();

        assert_eq!(enc.enc.get_bitrate().unwrap(), Bitrate::Bits(24_000));
        assert_eq!(enc.enc.get_complexity().unwrap(), 5);
        assert!(enc.enc.get_dtx().unwrap());
    }

    fn decoded_codec() -> LibopusAudioCodec {
        use wacore::voip::ForeignAudioCodec as _;

        let mut enc = WaOpusEncoder::new().unwrap();
        let encoded = enc.encode(&sine_frame()).unwrap();
        let mut codec = LibopusAudioCodec::new().unwrap();
        let mut out = Vec::new();
        codec.decode(&encoded, &mut out).unwrap();
        assert_eq!(out.len(), WA_FRAME_SAMPLES);
        codec
    }

    #[test]
    fn concealment_after_decoded_frame_is_not_silence() {
        use wacore::voip::ForeignAudioCodec as _;

        let mut codec = decoded_codec();
        let mut out = Vec::new();
        codec.conceal(WA_FRAME_SAMPLES, &mut out);

        assert_eq!(out.len(), WA_FRAME_SAMPLES);
        assert!(
            out.iter().any(|&sample| sample != 0),
            "libopus PLC should extrapolate the decoded frame instead of filling zeros"
        );
    }

    #[test]
    fn concealment_fills_whole_frames_and_truncates_the_last() {
        use wacore::voip::ForeignAudioCodec as _;

        let mut codec = decoded_codec();
        let mut out = vec![7i16; 3];
        codec.conceal(1_500, &mut out);

        assert_eq!(out.len(), 1_503);
        assert_eq!(&out[..3], &[7, 7, 7]);
        assert!(out[3..].iter().any(|&sample| sample != 0));
    }

    #[test]
    fn repeated_concealment_keeps_exact_length_each_time() {
        use wacore::voip::ForeignAudioCodec as _;

        let mut codec = decoded_codec();
        let mut out = Vec::new();
        for call in 0..4 {
            let before = out.len();
            codec.conceal(WA_FRAME_SAMPLES, &mut out);
            assert_eq!(out.len() - before, WA_FRAME_SAMPLES);
            if call < 2 {
                assert!(
                    out[before..].iter().any(|&sample| sample != 0),
                    "early concealed frames should still carry extrapolated audio"
                );
            }
        }
    }

    #[test]
    fn concealment_without_decoded_frame_pads_exact_length() {
        use wacore::voip::ForeignAudioCodec as _;

        let mut codec = LibopusAudioCodec::new().unwrap();
        let mut out = Vec::new();
        codec.conceal(WA_FRAME_SAMPLES, &mut out);

        assert_eq!(out.len(), WA_FRAME_SAMPLES);
        assert!(out.iter().all(|&sample| sample == 0));
    }
}
