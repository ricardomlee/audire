use audire::{AudioBuffer, AudireError, Transcript};

#[test]
fn audio_buffer_validates_input_and_reports_duration() {
    assert_eq!(
        AudioBuffer::new(vec![0.0], 0).unwrap_err(),
        AudireError::InvalidSampleRate
    );
    assert_eq!(
        AudioBuffer::new(Vec::new(), 16_000).unwrap_err(),
        AudireError::EmptyAudio
    );

    let audio = AudioBuffer::new(vec![0.0; 32_000], 16_000).unwrap();
    assert_eq!(audio.duration_seconds(), 2.0);
}

#[test]
fn transcript_reports_real_time_factor() {
    let transcript = Transcript {
        text: "测试".into(),
        language: Some("zh".into()),
        duration_seconds: 10.0,
        processing_seconds: 2.5,
        segments: Vec::new(),
    };
    assert_eq!(transcript.real_time_factor(), Some(0.25));
}
