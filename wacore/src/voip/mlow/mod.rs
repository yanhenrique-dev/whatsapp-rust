//! Pure-Rust codec for Meta's proprietary "smpl_audio_codec" (MLow), the Opus-forked
//! split-band CELP codec WhatsApp 1:1 calls use by default. Pinned against captured WASM decode
//! vectors (provenance in `testdata/PROVENANCE.md`).
//!
//! Both proprietary directions are implemented: the DECODER (stock Opus mis-decodes MLOW into
//! energy-correct noise) and the ENCODER. Compatible standard Opus/CELT can instead use MLOW's
//! in-profile escape. Every layer is validated byte-for-byte against captured vectors, the only real
//! guard since a wrong-but-consistent codec would otherwise pass round-trips.
//!
mod analysis;
mod decoder;
mod encode;
#[cfg(test)]
mod fixture;
mod golden;
mod multiframe;
mod param_decode_match;
mod params;
mod quality_metrics;
mod quality_tests;
mod rangecoder;
mod red;
mod smpl_cc_tables;
mod smpl_celp;
mod smpl_celpdec;
mod smpl_decode;
mod smpl_gains;
mod smpl_gennoise;
mod smpl_harm_postfilter;
mod smpl_harmcomb;
mod smpl_lpc;
mod smpl_lsf_quant;
mod smpl_lsf_seed;
mod smpl_mem;
mod smpl_nrgres;
mod smpl_perc;
mod smpl_pitch;
mod smpl_pitch_enc;
mod smpl_pitch_seed;
mod smpl_pulse;
mod smpl_signal_mode;
mod smpl_synth;
mod smpl_tables_blob;
mod smpl_vad;
mod toc;

/// Per-stage bench surface (see `analysis::stage_bench`). Reachable only so the in-tree benchmark
/// can attribute codec CPU per stage; not part of the consumer API, and compiled out entirely
/// without the `bench-internals` feature.
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub use analysis::stage_bench;
pub use decoder::{MlowDecoder, MlowFrameReport};
pub use encode::{MlowEncoder, MlowError};

/// Samples a bare MLOW RTP payload declares it carries at 16 kHz, if it is a well-formed active
/// MLOW packet at the codec's implemented operating point.
///
/// Used only as content evidence when a standard-Opus receiver receives MLOW bytes on the shared
/// PT 120. SID/DTX, the embedded-Opus escape, unsupported rates/durations and malformed multiframe
/// envelopes return `None`: those are not evidence about the peer's grammar.
pub(crate) fn declared_packet_samples(payload: &[u8]) -> Option<u32> {
    let declared_frame = |frame: &[u8]| -> Option<u32> {
        let toc = toc::parse_mlow_toc(*frame.first()?);
        if toc.std_opus
            || toc.sid
            || toc.sample_rate != 16_000
            || !matches!(toc.frame_ms, 20 | 60 | 120)
        {
            return None;
        }
        Some((16 * toc.frame_ms) as u32)
    };
    let total = if multiframe::is_multiframe(payload) {
        multiframe::split_multiframe(payload)
            .ok()?
            .into_iter()
            .try_fold(0u32, |sum, frame| Some(sum + declared_frame(frame)?))?
    } else {
        declared_frame(payload)?
    };
    (total > 0 && total <= 1_920).then_some(total)
}
